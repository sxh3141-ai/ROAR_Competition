# -*- coding: utf-8 -*-
"""Respawn / teleport guard for submission.py (added 2026-11-13).

Why: the official runner respawns the car at the START pose after a major
collision (competition_runner.RoarCompetitionRule.respawn), but submission.py
keeps current_section and WaypointLine.prev_index from the crash site.
WaypointLine.find_closest_index only searches +-50 points around prev_index,
and section changes only fire within 2 waypoints of a section start, so the
car keeps steering at the old section's line from the start straight and
hits the wall again (live_s3s6_m20_run1: 56 collisions after one crash).

What: if the car moves more than TELEPORT_M in one control tick (physically
impossible: 300 km/h = 4.2 m per 0.05 s tick), re-localize globally:
closest primary waypoint, the section that contains it, and the
WaypointLine prev_index. In normal driving the trigger never fires, so the
controller is bit-for-bit unchanged.
Pure numpy/math, no CARLA dependency, so it can be unit-checked offline.
"""
import math

TELEPORT_M = 15.0


def moved_xy(prev_loc, loc):
    if prev_loc is None:
        return 0.0
    return math.hypot(float(loc[0]) - float(prev_loc[0]),
                      float(loc[1]) - float(prev_loc[1]))


def is_teleport(prev_loc, loc, threshold=TELEPORT_M):
    return prev_loc is not None and moved_xy(prev_loc, loc) > threshold


def closest_index(points_xy, loc):
    """Global nearest point; points_xy is a sequence of (x, y, ...)."""
    lx, ly = float(loc[0]), float(loc[1])
    best_i, best_d = 0, float("inf")
    for i, p in enumerate(points_xy):
        d = (float(p[0]) - lx) ** 2 + (float(p[1]) - ly) ** 2
        if d < best_d:
            best_d, best_i = d, i
    return best_i, math.sqrt(best_d)


def section_for_index(idx, section_starts):
    """Section i covers [start_i, start_{i+1}) on the closed lap."""
    n = len(section_starts)
    for i in range(n):
        a, b = section_starts[i], section_starts[(i + 1) % n]
        if a <= b:
            if a <= idx < b:
                return i
        elif idx >= a or idx < b:
            return i
    return 0
