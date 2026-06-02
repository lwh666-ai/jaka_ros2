import math

import numpy as np


def normalize_odd_kernel_size(value, minimum=1):
    size = max(minimum, int(value))
    if size % 2 == 0:
        size += 1
    return size


def parse_color_list(value):
    colors = []
    for item in str(value or '').replace(';', ',').split(','):
        color = item.strip().lower()
        if color:
            colors.append(color)
    return tuple(dict.fromkeys(colors))


def normalize_angle_deg(angle_deg):
    angle = float(angle_deg)
    while angle > 180.0:
        angle -= 360.0
    while angle <= -180.0:
        angle += 360.0
    return angle


def deviation_from_axis_aligned_deg(angle_deg):
    angle = abs(normalize_angle_deg(angle_deg)) % 90.0
    return min(angle, 90.0 - angle)


def normalize_vector_np(vector):
    vector = np.asarray(vector, dtype=np.float64)
    norm = float(np.linalg.norm(vector))
    if norm <= 1e-9:
        return vector
    return vector / norm


def deproject_pixel_to_point(u, v, depth_z, fx, fy, cx, cy):
    x = (float(u) - cx) * depth_z / fx
    y = (float(v) - cy) * depth_z / fy
    z = depth_z
    return x, y, z


def quaternion_from_yaw(yaw):
    half_yaw = float(yaw) * 0.5
    return 0.0, 0.0, math.sin(half_yaw), math.cos(half_yaw)


def marker_color(color_name):
    color = str(color_name or '').lower()
    if color == 'green':
        return 0.05, 1.0, 0.05
    if color == 'blue':
        return 0.05, 0.30, 1.0
    if color == 'yellow':
        return 1.0, 0.85, 0.05
    if color == 'red':
        return 1.0, 0.05, 0.05
    return 0.9, 0.9, 0.9


def first_existing(mapping, keys, default=None):
    for key in keys:
        if key in mapping and mapping[key] is not None:
            return mapping[key]
    return default
