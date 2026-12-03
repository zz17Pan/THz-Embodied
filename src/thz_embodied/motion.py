"""Continuous primitive durations, independent of the communication sample grid."""
import math

import numpy as np

# The return leg retraces the outbound heading curve after the in-place half turn.
ROUTES = {"straight": (1.25, 0.), "quarter-turn": (2.10, math.pi/2),
          "s-bend": (2.10, math.radians(-35))}
NODES, WEIGHTS = np.polynomial.legendre.leggauss(24)


def tangent(route, u):
    angle = ROUTES[route][1]
    if route == "s-bend":
        return angle*np.sin(np.pi*u)**2, angle*np.pi*np.sin(2*np.pi*u)
    return angle*u*u*(3-2*u), angle*6*u*(1-u)


def path_state(route, length, u, du):
    if route == "straight":
        return np.array([length*u, 0., 0.]), np.array([length*du, 0., 0.]), 0., 0.
    heading, slope = tangent(route, u)
    angles, _ = tangent(route, u*(NODES+1)/2)
    position = length*u/2*np.array([WEIGHTS@np.cos(angles), WEIGHTS@np.sin(angles), 0.])
    velocity = length*du*np.array([np.cos(heading), np.sin(heading), 0.])
    return position, velocity, heading, slope*du



def primitive_durations(world):
    """Cubic smoothstep durations determined by peak rates, in seconds."""
    travel = 1.5 * world["route_length_m"] / world["speed_mps"]
    route = world.get("route", "straight")
    max_slope = abs(ROUTES[route][1]) * (math.pi if route == "s-bend" else 1.5)
    travel = max(travel, 1.5*max_slope/world["turn_rate_radps"])
    lift = 1.5 * world["lift_height_m"] / world["lift_rate_mps"]
    turn = 1.5 * math.pi / world["turn_rate_radps"]
    return {"travel_out_s": travel, "lift_s": lift, "turn_s": turn,
            "return_s": travel, "total_s": 2 * travel + lift + turn}


def complete_task_frames(world, dt_s):
    """Smallest uniform grid including zero and physical task completion."""
    duration = primitive_durations(world)["total_s"]
    steps = math.ceil(duration / dt_s)
    # Correct division roundoff using the actual saved-grid multiplication.
    while steps * dt_s < duration:
        steps += 1
    while steps > 0 and (steps - 1) * dt_s >= duration:
        steps -= 1
    return steps + 1
