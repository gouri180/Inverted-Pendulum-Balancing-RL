"""
Visualize the cart-pole swing-up sim with matplotlib.

Runs one episode (using a trained DQN checkpoint, or random actions if you
don't have one yet) and renders it as an animated cart + pole, saved to a
GIF (or MP4 if ffmpeg is available). Also supports a live on-screen window
if you're running this on a machine with a display (not this sandbox).

USAGE
    # Animate a random policy (sanity-check the physics/rendering itself)
    python3 pendulum_visualize.py --random --save episode.gif

    # Animate a trained checkpoint from pendulum_swingup_sim.py
    python3 pendulum_visualize.py --checkpoint swingup_dqn_best.pt --save episode.gif

    # Live window instead of saving (only works with a display attached)
    python3 pendulum_visualize.py --checkpoint swingup_dqn_best.pt --live

DEPENDENCIES: pip3 install --break-system-packages matplotlib
    (uses Pillow for GIF -- bundled with matplotlib already;
     install ffmpeg separately if you want --format mp4)
"""

import argparse
import math

import numpy as np
import matplotlib
matplotlib.use("Agg")  # headless-safe; --live switches this at runtime
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import matplotlib.patches as patches

from pendulum_swingup_sim import CartPoleSwingUpSim, DQNAgent, DT, MAX_STEPS

# ============================== ROLLOUT ======================================

def rollout_episode(agent=None, randomize_physics=False, max_steps=MAX_STEPS):
    """
    Runs one episode and records state history for rendering.
    If agent is None, takes random actions (useful to sanity-check physics).
    """
    env = CartPoleSwingUpSim(randomize=randomize_physics)
    obs = env.reset()

    history = {"x": [], "theta": [], "reward": [], "action": []}
    total_reward = 0.0

    for step in range(max_steps):
        if agent is None:
            action = np.random.randint(0, 5)
        else:
            action = agent.act(obs, epsilon=0.0)  # greedy

        obs, reward, done, info = env.step(action)
        total_reward += reward

        history["x"].append(env.x)
        history["theta"].append(env.theta)
        history["reward"].append(reward)
        history["action"].append(action)

        if done:
            break

    print(f"Rollout finished: {step+1} steps, total_reward={total_reward:.1f}")
    return history

# ============================== RENDERING ====================================

def animate(history, pole_len_display=0.3, save_path=None, live=False, fps=None):
    """
    Draws a simple 2D side-view: a rectangular cart on a horizontal track,
    with a pole hinged at its center. Colors: cart body, pole, pivot dot,
    and a text readout of angle/step for debugging.
    """
    fps = fps or int(1 / DT)
    n_frames = len(history["x"])

    xs = np.array(history["x"])
    thetas = np.array(history["theta"])

    # Fixed view window: center on the cart's overall range of motion,
    # with fallback padding so a nearly-stationary cart still looks reasonable.
    x_min, x_max = xs.min(), xs.max()
    pad = max(1.0, (x_max - x_min) * 0.3)
    view_min, view_max = x_min - pad, x_max + pad

    cart_w, cart_h = 0.3, 0.15

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.set_xlim(view_min, view_max)
    ax.set_ylim(-0.5, 0.5)
    ax.set_aspect("equal")
    ax.axhline(0, color="gray", linewidth=1, zorder=0)  # ground/track line
    ax.set_title("Cart-Pole Swing-Up")
    ax.set_xticks([])
    ax.set_yticks([])

    cart_patch = patches.Rectangle((0, -cart_h / 2), cart_w, cart_h,
                                    facecolor="#3b6ea5", edgecolor="black", zorder=2)
    ax.add_patch(cart_patch)

    pole_line, = ax.plot([], [], linewidth=4, color="#c0392b", zorder=3)
    pivot_dot, = ax.plot([], [], marker="o", markersize=6, color="black", zorder=4)
    info_text = ax.text(0.02, 0.95, "", transform=ax.transAxes, fontsize=10,
                         verticalalignment="top", family="monospace")

    def init():
        cart_patch.set_xy((-cart_w / 2, -cart_h / 2))
        pole_line.set_data([], [])
        pivot_dot.set_data([], [])
        info_text.set_text("")
        return cart_patch, pole_line, pivot_dot, info_text

    def update(frame):
        x = xs[frame]
        theta = thetas[frame]

        cart_patch.set_xy((x - cart_w / 2, -cart_h / 2))

        # theta=0 is upright in our convention -> pole tip offset is
        # (sin(theta), cos(theta)) scaled by display length, pivoting at cart center
        pivot_x, pivot_y = x, 0.0
        tip_x = pivot_x + pole_len_display * math.sin(theta)
        tip_y = pivot_y + pole_len_display * math.cos(theta)

        pole_line.set_data([pivot_x, tip_x], [pivot_y, tip_y])
        pivot_dot.set_data([pivot_x], [pivot_y])

        info_text.set_text(
            f"step {frame:4d}/{n_frames}\n"
            f"theta {math.degrees(theta):+6.1f} deg\n"
            f"x     {x:+6.2f} m"
        )
        return cart_patch, pole_line, pivot_dot, info_text

    ani = animation.FuncAnimation(fig, update, frames=n_frames, init_func=init,
                                   interval=1000 / fps, blit=True)

    if live:
        matplotlib.use("TkAgg")  # requires a display; will error in headless envs
        plt.show()
        return

    if save_path is None:
        save_path = "episode.gif"

    if save_path.endswith(".gif"):
        ani.save(save_path, writer=animation.PillowWriter(fps=fps))
    elif save_path.endswith(".mp4"):
        ani.save(save_path, writer=animation.FFMpegWriter(fps=fps))
    else:
        raise ValueError("save_path must end in .gif or .mp4")

    plt.close(fig)
    print(f"Saved animation to {save_path}")

# ============================== ENTRY POINT ==================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default=None,
                         help="Path to a DQN checkpoint from pendulum_swingup_sim.py")
    parser.add_argument("--random", action="store_true",
                         help="Ignore checkpoint and just animate random actions")
    parser.add_argument("--save", type=str, default="episode.gif",
                         help="Output path, .gif or .mp4")
    parser.add_argument("--live", action="store_true",
                         help="Show a live window instead of saving (needs a display)")
    parser.add_argument("--nominal-physics", action="store_true",
                         help="Use fixed nominal physics instead of domain-randomized")
    args = parser.parse_args()

    if args.random or args.checkpoint is None:
        print("No checkpoint given (or --random set) -- animating random actions.")
        agent = None
    else:
        agent = DQNAgent()
        agent.load(args.checkpoint)

    history = rollout_episode(agent=agent, randomize_physics=not args.nominal_physics)
    animate(history, save_path=None if args.live else args.save, live=args.live)
