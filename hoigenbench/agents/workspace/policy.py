"""Starter policy: holds the initial (seated) pose for the whole episode. Replace it with your controller.

Interface (API.md section 2): Policy(info) once, then act(obs) at 60 Hz -> an action, or None when you are done.
An action is a (nu,) array of targets (info["actuator_names"] order) or, as here, a dict with the targets and the
two channels: stiffness per group (info["stiffness_groups"]) and grip effort per finger (info["grip_channels"]).
"""
import numpy as np


class Policy:
    def __init__(self, info: dict):
        self.targets = np.asarray(info["init_targets"], dtype=np.float64).copy()
        sg, gc = info["stiffness_groups"], info["grip_channels"]
        self.stiffness = np.full(len(sg["names"]), float(sg["default"]))   # trunk, R_arm, L_arm, R_hand, L_hand, legs
        self.grip = np.full(len(gc["names"]), float(gc["default"]))        # R_thumb .. R_little, L_thumb .. L_little

    def act(self, obs: dict):
        return {"targets": self.targets.copy(), "stiffness": self.stiffness.copy(), "grip": self.grip.copy()}
