import time
import torch

from imu import MPU6050
from model import load_model

#########################################################

model = load_model("swingup_dqn_best.pt")

imu = MPU6050()

#########################################################

ACTION_NAMES = {

    0: "FULL REVERSE",

    1: "SMALL REVERSE",

    2: "STOP",

    3: "SMALL FORWARD",

    4: "FULL FORWARD"

}

#########################################################

CONTROL_HZ = 50

PERIOD = 1.0 / CONTROL_HZ

#########################################################

print("Controller Started")

while True:

    start = time.perf_counter()

    observation = imu.get_observation()

    state = torch.tensor(
        observation,
        dtype=torch.float32
    ).unsqueeze(0)

    with torch.no_grad():

        q = model(state)

        action = int(torch.argmax(q))

    imu.set_last_action(action)

    ##################################################
    # Send action to motor driver here
    ##################################################

    print("----------------------------------")
    print("Observation:", observation)
    print("Action:", action, ACTION_NAMES[action])

    elapsed = time.perf_counter() - start

    sleep_time = PERIOD - elapsed

    if sleep_time > 0:

        time.sleep(sleep_time)
