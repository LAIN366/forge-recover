"""Align the recorded route with the MuJoCo transport scene."""

from pathlib import Path
import json

import numpy as np


SAFE_ROUTE_Y = -0.05


def load_aligned_route(route_path, start_xy, end_xy=None, samples=320):
    payload = json.loads(Path(route_path).read_text(encoding="utf-8"))
    raw = np.asarray(payload["/path_drl"][-1]["poses"], dtype=float)
    keep = np.r_[True, np.linalg.norm(np.diff(raw, axis=0), axis=1) > 1e-4]
    raw = raw[keep]
    distance = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(raw, axis=0), axis=1))]
    query = np.linspace(0.0, distance[-1], int(samples))
    route = np.column_stack([
        np.interp(query, distance, raw[:, axis]) for axis in range(2)
    ])
    route -= route[0]
    if end_xy is None:
        return route + np.asarray(start_xy, dtype=float)

    target = np.asarray(end_xy, dtype=float) - np.asarray(start_xy, dtype=float)
    source_yaw = np.arctan2(route[-1, 1], route[-1, 0])
    target_yaw = np.arctan2(target[1], target[0])
    yaw = target_yaw - source_yaw
    rotation = np.array([
        [np.cos(yaw), -np.sin(yaw)],
        [np.sin(yaw), np.cos(yaw)],
    ])
    route = route @ rotation.T
    route *= np.linalg.norm(target) / max(np.linalg.norm(route[-1]), 1e-6)
    route += np.asarray(start_xy, dtype=float)

    return np.vstack((start_xy, route, end_xy))
