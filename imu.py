import math
import time
from smbus2 import SMBus


class MPU6050:

    MPU_ADDR = 0x68

    def __init__(self):

        self.bus = SMBus(1)

        self.bus.write_byte_data(self.MPU_ADDR, 0x6B, 0)

        time.sleep(0.1)

        self.theta = 0.0

        self.last_time = time.time()

        self.last_action = 2

    ######################################################

    def read_raw(self, reg):

        high = self.bus.read_byte_data(self.MPU_ADDR, reg)
        low = self.bus.read_byte_data(self.MPU_ADDR, reg + 1)

        value = (high << 8) | low

        if value > 32767:
            value -= 65536

        return value

    ######################################################

    def read_accel(self):

        ax = self.read_raw(0x3B) / 16384.0
        ay = self.read_raw(0x3D) / 16384.0
        az = self.read_raw(0x3F) / 16384.0

        return ax, ay, az

    ######################################################

    def read_gyro(self):

        gx = self.read_raw(0x43) / 131.0
        gy = self.read_raw(0x45) / 131.0
        gz = self.read_raw(0x47) / 131.0

        return gx, gy, gz

    ######################################################

    def update(self):

        now = time.time()

        dt = now - self.last_time

        self.last_time = now

        ax, ay, az = self.read_accel()

        gx, gy, gz = self.read_gyro()

        accel_angle = math.atan2(ay, az)

        gyro_rate = math.radians(gx)

        alpha = 0.98

        self.theta = (
            alpha * (self.theta + gyro_rate * dt)
            + (1 - alpha) * accel_angle
        )

        theta_dot = gyro_rate

        return self.theta, theta_dot

    ######################################################

    def get_observation(self):

        theta, theta_dot = self.update()

        obs = [

            math.sin(theta),

            math.cos(theta),

            theta_dot / 10.0,

            (self.last_action - 2) / 2.0

        ]

        return obs

    ######################################################

    def set_last_action(self, action):

        self.last_action = action
