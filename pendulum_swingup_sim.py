"""
Cart-pole SWING-UP + BALANCE, simulated -- no hardware required.

Matches your real robot's constraints exactly, so a policy trained here can be
sanity-tested on hardware without redesigning the state/action space:

    - Angle-only observation: [sin(theta), cos(theta), theta_dot, last_action]
      (NO cart position / velocity -- you have no encoders, so the trained
      policy must never rely on them. This is standard for energy-based
      swing-up controllers anyway: classic swing-up laws only need pole
      angle + angular velocity, not cart state.)
    - Discrete bang-bang actions, same 5 actions as the hardware driver:
          0 full_reverse | 1 small_reverse | 2 stop | 3 small_forward | 4 full_forward
      Swing-up is naturally a bang-bang problem (pump energy each swing),
      so this action set isn't a simplification for the sim -- it's the
      right representation even in principle.

CONVENTION: theta = 0 is pole pointing straight UP (goal, unstable).
            theta = +/-pi is pole hanging straight DOWN (start, stable).
Episodes start hanging down; the agent must swing up AND then balance,
all within one continuous episode / one reward signal.

ABOUT CART DRIFT: since there's no position feedback, nothing here tries to
keep the cart centered -- by design, matching your real robot which is free
to roam. There's a small velocity-magnitude penalty (not a position penalty)
just to discourage the agent from learning to floor it forever once balanced;
zero out VELOCITY_PENALTY_WEIGHT below if you don't want even that.

DEPENDENCIES: pip3 install --break-system-packages torch numpy
"""

import math
import random
import argparse
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ============================== PHYSICS CONFIG ===============================

G = 9.81
CART_MASS = 0.6           # kg -- rough guess for a small 4-wheel chassis
POLE_MASS = 0.05          # kg
POLE_HALF_LEN = 0.15      # m, distance from pivot to pole center of mass

CART_FRICTION = 0.02      # viscous friction coefficient, cart translation
POLE_FRICTION = 0.002     # viscous friction coefficient, pole pivot

# Discrete action -> force (Newtons). Mirrors the hardware's PWM deadband
# split: "small" must be above stiction, "full" is max effort.
FULL_FORCE = 6.0
SMALL_FORCE = 2.2
ACTION_FORCES = {0: -FULL_FORCE, 1: -SMALL_FORCE, 2: 0.0, 3: SMALL_FORCE, 4: FULL_FORCE}
N_ACTIONS = 5

CONTROL_HZ = 50
DT = 1.0 / CONTROL_HZ
PHYSICS_SUBSTEPS = 10          # integrate physics finer than the control rate
SUB_DT = DT / PHYSICS_SUBSTEPS

MAX_EPISODE_SECONDS = 15
MAX_STEPS = int(MAX_EPISODE_SECONDS * CONTROL_HZ)

VELOCITY_PENALTY_WEIGHT = 0.0005   # discourages needless full-speed roaming; NOT a centering term
ACTION_CHANGE_PENALTY = 0.0        # set >0 if you want smoother/less chattery control

# Domain randomization ranges (helps sim-to-real transfer). Set RANDOMIZE=False
# to train against fixed nominal physics only.
RANDOMIZE = True
RANDOM_RANGES = {
    "cart_mass": (0.4, 0.9),
    "pole_mass": (0.03, 0.08),
    "pole_len": (0.10, 0.22),
    "cart_friction": (0.0, 0.05),
    "pole_friction": (0.0, 0.01),
    "force_scale": (0.85, 1.15),   # models motor/battery variance
}

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[pendulum_swingup_sim] Using device: {DEVICE}")

# ============================== ENVIRONMENT ==================================

class CartPoleSwingUpSim:
    """
    theta: 0 = upright (unstable, goal), +/-pi = hanging down (stable, start)
    State kept internally: x, x_dot, theta, theta_dot
    Observation exposed to the agent: [sin(theta), cos(theta), theta_dot, last_action]
    """

    def __init__(self, randomize=RANDOMIZE):
        self.randomize = randomize
        self._sample_physics_params()
        self.last_action = 2
        self.x = 0.0
        self.x_dot = 0.0
        self.theta = math.pi
        self.theta_dot = 0.0
        self.steps = 0

    def _sample_physics_params(self):
        if self.randomize:
            r = RANDOM_RANGES
            self.M = random.uniform(*r["cart_mass"])
            self.m = random.uniform(*r["pole_mass"])
            self.l = random.uniform(*r["pole_len"])
            self.b_cart = random.uniform(*r["cart_friction"])
            self.b_pole = random.uniform(*r["pole_friction"])
            self.force_scale = random.uniform(*r["force_scale"])
        else:
            self.M = CART_MASS
            self.m = POLE_MASS
            self.l = POLE_HALF_LEN
            self.b_cart = CART_FRICTION
            self.b_pole = POLE_FRICTION
            self.force_scale = 1.0

    def _obs(self):
        norm_theta_dot = self.theta_dot / 10.0          # rough normalization
        norm_last_action = (self.last_action - 2) / 2.0
        return np.array([
            math.sin(self.theta),
            math.cos(self.theta),
            norm_theta_dot,
            norm_last_action,
        ], dtype=np.float32)

    def reset(self):
        self._sample_physics_params()
        self.x = 0.0
        self.x_dot = 0.0
        # start hanging down, with a little noise so the agent can't memorize one trajectory
        self.theta = math.pi + random.uniform(-0.15, 0.15)
        self.theta_dot = random.uniform(-0.3, 0.3)
        self.last_action = 2
        self.steps = 0
        return self._obs()

    def _dynamics(self, x, x_dot, theta, theta_dot, force):
        M, m, l, g = self.M, self.m, self.l, G
        sin_t, cos_t = math.sin(theta), math.cos(theta)

        F_eff = force - self.b_cart * x_dot

        theta_ddot_num = (g * sin_t - cos_t * (
            (F_eff + m * l * theta_dot ** 2 * sin_t) / (M + m)
        )) - self.b_pole * theta_dot
        theta_ddot_den = l * (4.0 / 3.0 - (m * cos_t ** 2) / (M + m))
        theta_ddot = theta_ddot_num / theta_ddot_den

        x_ddot = (F_eff + m * l * (theta_dot ** 2 * sin_t - theta_ddot * cos_t)) / (M + m)

        return x_dot, x_ddot, theta_dot, theta_ddot

    def step(self, action_idx):
        force = ACTION_FORCES[action_idx] * self.force_scale
        self.last_action = action_idx

        for _ in range(PHYSICS_SUBSTEPS):
            dx, dxd, dth, dthd = self._dynamics(self.x, self.x_dot, self.theta, self.theta_dot, force)
            self.x += dx * SUB_DT
            self.x_dot += dxd * SUB_DT
            self.theta += dth * SUB_DT
            self.theta_dot += dthd * SUB_DT

        # keep theta in [-pi, pi] for a clean sin/cos observation
        self.theta = (self.theta + math.pi) % (2 * math.pi) - math.pi

        self.steps += 1

        upright_reward = math.cos(self.theta)  # +1 upright, -1 hanging
        vel_penalty = VELOCITY_PENALTY_WEIGHT * (self.x_dot ** 2)
        action_change_penalty = 0.0
        reward = upright_reward - vel_penalty - action_change_penalty

        # numerical safety net only -- NOT a training constraint, just prevents
        # the sim from diverging to absurd values if something goes unstable
        SAFETY_BOUND = 50.0
        done = self.steps >= MAX_STEPS or abs(self.x) > SAFETY_BOUND

        info = {"theta_deg": math.degrees(self.theta), "x": self.x, "x_dot": self.x_dot}
        return self._obs(), reward, done, info

# ============================== DQN AGENT ====================================

class QNetwork(nn.Module):
    def __init__(self, obs_dim=4, n_actions=N_ACTIONS):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, n_actions),
        )

    def forward(self, x):
        return self.net(x)

class ReplayBuffer:
    def __init__(self, capacity=100_000):
        self.buf = deque(maxlen=capacity)

    def push(self, s, a, r, s2, done):
        self.buf.append((s, a, r, s2, done))

    def sample(self, batch_size):
        batch = random.sample(self.buf, batch_size)
        s, a, r, s2, done = zip(*batch)
        return (np.array(s), np.array(a), np.array(r, dtype=np.float32),
                np.array(s2), np.array(done, dtype=np.float32))

    def __len__(self):
        return len(self.buf)

class DQNAgent:
    def __init__(self, obs_dim=4, n_actions=N_ACTIONS, lr=1e-3, gamma=0.99):
        self.q = QNetwork(obs_dim, n_actions).to(DEVICE)
        self.q_target = QNetwork(obs_dim, n_actions).to(DEVICE)
        self.q_target.load_state_dict(self.q.state_dict())
        self.opt = torch.optim.Adam(self.q.parameters(), lr=lr)
        self.gamma = gamma
        self.n_actions = n_actions
        self.buffer = ReplayBuffer()
        self.train_steps = 0

    def act(self, obs, epsilon):
        if random.random() < epsilon:
            return random.randrange(self.n_actions)
        with torch.no_grad():
            s = torch.tensor(obs, dtype=torch.float32, device=DEVICE).unsqueeze(0)
            return int(torch.argmax(self.q(s), dim=1).item())

    def update(self, batch_size=128, target_update_every=500):
        if len(self.buffer) < batch_size:
            return None
        s, a, r, s2, done = self.buffer.sample(batch_size)
        s = torch.tensor(s, dtype=torch.float32, device=DEVICE)
        a = torch.tensor(a, dtype=torch.int64, device=DEVICE).unsqueeze(1)
        r = torch.tensor(r, dtype=torch.float32, device=DEVICE)
        s2 = torch.tensor(s2, dtype=torch.float32, device=DEVICE)
        done = torch.tensor(done, dtype=torch.float32, device=DEVICE)

        q_vals = self.q(s).gather(1, a).squeeze(1)
        with torch.no_grad():
            next_q = self.q_target(s2).max(dim=1)[0]
            target = r + self.gamma * next_q * (1 - done)

        loss = F.smooth_l1_loss(q_vals, target)
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()

        self.train_steps += 1
        if self.train_steps % target_update_every == 0:
            self.q_target.load_state_dict(self.q.state_dict())
        return loss.item()

    def save(self, path):
        torch.save(self.q.state_dict(), path)

    def load(self, path):
        self.q.load_state_dict(torch.load(path, map_location=DEVICE))
        self.q_target.load_state_dict(self.q.state_dict())

# ============================== TRAIN LOOP ===================================

def train(n_episodes=2000, epsilon_start=1.0, epsilon_end=0.03, epsilon_decay_episodes=800,
          log_every=20, save_every=200):
    env = CartPoleSwingUpSim()
    agent = DQNAgent()

    best_avg_reward = -float("inf")
    recent_rewards = deque(maxlen=log_every)

    for ep in range(n_episodes):
        epsilon = max(epsilon_end, epsilon_start -
                      (epsilon_start - epsilon_end) * ep / epsilon_decay_episodes)
        obs = env.reset()
        ep_reward = 0.0
        steps_upright = 0  # how many steps ended with |theta| < ~15 deg, a proxy for "balanced"

        for step in range(MAX_STEPS):
            action = agent.act(obs, epsilon)
            next_obs, reward, done, info = env.step(action)
            agent.buffer.push(obs, action, reward, next_obs, done)
            agent.update()

            obs = next_obs
            ep_reward += reward
            if abs(info["theta_deg"]) < 15:
                steps_upright += 1

            if done:
                break

        recent_rewards.append(ep_reward)

        if (ep + 1) % log_every == 0:
            avg_r = sum(recent_rewards) / len(recent_rewards)
            print(f"Ep {ep+1}/{n_episodes} | avg_reward(last {log_every})={avg_r:.1f} | "
                  f"epsilon={epsilon:.3f} | last_ep_upright_steps={steps_upright} | "
                  f"buffer={len(agent.buffer)}")
            if avg_r > best_avg_reward:
                best_avg_reward = avg_r
                agent.save("swingup_dqn_best.pt")

        if (ep + 1) % save_every == 0:
            agent.save(f"swingup_dqn_ep{ep+1}.pt")

    agent.save("swingup_dqn_final.pt")
    print("Training complete. Saved swingup_dqn_final.pt (and swingup_dqn_best.pt).")
    return agent

def evaluate(agent, n_episodes=5, render_text=True):
    """Runs a few greedy (epsilon=0) episodes and prints a simple trajectory summary."""
    env = CartPoleSwingUpSim(randomize=False)  # nominal physics for a clean check
    for ep in range(n_episodes):
        obs = env.reset()
        ep_reward = 0.0
        max_upright_streak = 0
        cur_streak = 0
        for step in range(MAX_STEPS):
            action = agent.act(obs, epsilon=0.0)
            obs, reward, done, info = env.step(action)
            ep_reward += reward
            if abs(info["theta_deg"]) < 15:
                cur_streak += 1
                max_upright_streak = max(max_upright_streak, cur_streak)
            else:
                cur_streak = 0
            if done:
                break
        if render_text:
            print(f"Eval ep {ep+1}: reward={ep_reward:.1f}, "
                  f"longest_upright_streak={max_upright_streak} steps "
                  f"({max_upright_streak * DT:.1f}s)")

# ============================== ENTRY POINT ==================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--evaluate", type=str, default=None,
                         help="Path to a saved model checkpoint to evaluate")
    parser.add_argument("--episodes", type=int, default=2000)
    args = parser.parse_args()

    if args.train:
        trained_agent = train(n_episodes=args.episodes)
        evaluate(trained_agent)
    elif args.evaluate:
        agent = DQNAgent()
        agent.load(args.evaluate)
        evaluate(agent)
    else:
        print("Specify --train or --evaluate <checkpoint.pt>. See module docstring.")
