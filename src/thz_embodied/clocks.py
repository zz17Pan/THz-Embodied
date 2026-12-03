"""Convert decimal schedule seconds to the archived float64 communication grid."""
from decimal import Decimal

import numpy as np


def seconds(value):
    return Decimal(str(value))


def grid_stamp(nominal, dt):
    """Map a decimal schedule time to its float64 frame boundary.

    The frame grid stores q*dt as float64. A one-float adjustment preserves the delivery interval when decimal conversion would cross its boundary."""
    q = int((nominal / dt).to_integral_value())
    boundary = q*float(dt)
    difference = nominal - q*dt
    stamp = float(nominal)
    if difference == 0:
        return boundary
    if difference > 0 and stamp <= boundary:
        return np.nextafter(boundary, np.inf)
    if difference < 0 and stamp >= boundary:
        return np.nextafter(boundary, -np.inf)
    return stamp


def delivery_frames(times, arrival):
    """Find the first frame at or after each stored arrival."""
    return np.searchsorted(times, arrival, side="left")


def shift_arrivals(times, arrivals, delay):
    if not delay or len(times) < 2:
        return arrivals + delay
    dt = seconds(times[1])
    result = arrivals + delay
    # Decimal arithmetic resolves arrivals within a rounding step of a frame boundary.
    for i, stamp in enumerate(result):
        if not np.isfinite(stamp) or stamp > np.nextafter(times[-1], np.inf):
            continue
        q = round(float(stamp)/float(dt))
        boundary = q*float(dt)
        if abs(stamp-boundary) <= 4*np.spacing(boundary):
            before = float(arrivals[i])
            j = round(before/float(dt))
            nominal = j*dt if before == j*float(dt) else seconds(before)
            result[i] = grid_stamp(nominal + seconds(delay), dt)
    return result
