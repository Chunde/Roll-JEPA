import cv2
import numpy as np

POSE_KEYS = ("left_endpose", "left_gripper", "right_endpose", "right_gripper")


def rgb_chw(rgb, size):
    if rgb is None or rgb.ndim != 3 or rgb.shape[-1] != 3 or rgb.dtype != np.uint8:
        raise ValueError("Expected HWC uint8 RGB image")
    if rgb.shape[1::-1] != tuple(size):
        rgb = cv2.resize(rgb, tuple(size), interpolation=cv2.INTER_LINEAR)
    return rgb.transpose(2, 0, 1)


def observation_pose(endpose):
    fields = [np.asarray(endpose[k], dtype=np.float32).reshape(-1) for k in POSE_KEYS]
    if [x.size for x in fields] != [7, 1, 7, 1]:
        raise ValueError("Expected 7+1+7+1 endpose values")
    return np.concatenate(fields)
