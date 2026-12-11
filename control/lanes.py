"""Vectorized lane geometry for MetaDrive's straight and circular lanes.

MetaDrive's own lane.local_coordinates() works on one point at a time. The safety filter
checks hundreds of predicted points per control step, so this module reproduces the same
formulas with NumPy (checked against MetaDrive 0.4.3's straight_lane.py and circular_lane.py).

Conventions (MetaDrive): lateral < 0 is LEFT of the lane center; lane index 0 is the leftmost
lane of a road; a positive steering action turns left (heading increases).
"""
import numpy as np


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class LaneSet:
    """The route lanes around the ego car (current road + next road), as flat arrays."""

    def __init__(self, lane_groups):
        kinds, params, widths, lengths, left_edge, right_edge = [], [], [], [], [], []
        for group in lane_groups:
            if not group:
                continue
            n = len(group)
            for i, lane in enumerate(group):
                if type(lane).__name__ == "CircularLane":
                    kinds.append(1)
                    params.append([lane.center[0], lane.center[1], lane.radius, lane.start_phase, lane.direction, 0.0])
                else:                        # StraightLane
                    kinds.append(0)
                    params.append([lane.start[0], lane.start[1], lane.direction[0], lane.direction[1],
                                   lane.direction_lateral[0], lane.direction_lateral[1]])
                widths.append(lane.width)
                lengths.append(lane.length)
                left_edge.append(i == 0)
                right_edge.append(i == n - 1)
        self.kind = np.array(kinds)
        self.p = np.array(params, dtype=float).reshape(-1, 6)
        self.width = np.array(widths, dtype=float)
        self.length = np.array(lengths, dtype=float)
        self.left_edge = np.array(left_edge)
        self.right_edge = np.array(right_edge)

    def __len__(self):
        return len(self.kind)

    def coords(self, xy):
        """xy: (..., 2) points -> s, lat, heading, curvature, each (n_lanes, ...)."""
        x, y = xy[..., 0], xy[..., 1]
        out_s, out_lat, out_h, out_k = [], [], [], []
        for kind, p in zip(self.kind, self.p):
            if kind == 0:
                dx, dy = x - p[0], y - p[1]
                s = dx * p[2] + dy * p[3]
                lat = dx * p[4] + dy * p[5]
                h = np.full_like(s, np.arctan2(p[3], p[2]))
                k = np.zeros_like(s)
            else:
                cx, cy, r, start, d = p[0], p[1], p[2], p[3], p[4]
                dx, dy = x - cx, y - cy
                phase = np.arctan2(dy, dx)
                s = wrap(d * (phase - start)) * r
                lat = (np.hypot(dx, dy) - r) * d
                h = phase + np.pi / 2 * d
                k = np.full_like(s, d / r)          # signed curvature: + for left turns
            out_s.append(s); out_lat.append(lat); out_h.append(h); out_k.append(k)
        return np.array(out_s), np.array(out_lat), np.array(out_h), np.array(out_k)

    def road_check(self, xy, margin):
        """True where a point is on the road (with `margin` metres from the outer road edges).

        A point counts as on the road if it lies inside some route lane (lanes of the same road
        overlap at their shared lines, so only the outer edges get the margin). Points beyond
        the known lanes (past the end of the next road) are not judged and count as on the road.
        """
        s, lat, _, _ = self.coords(xy)
        w = self.width[:, None]
        L = self.length[:, None]
        sh = (len(self),) + (1,) * (xy.ndim - 1)
        w, L = self.width.reshape(sh), self.length.reshape(sh)
        lo = -w / 2 + np.where(self.left_edge.reshape(sh), margin, -0.05)
        hi = w / 2 - np.where(self.right_edge.reshape(sh), margin, -0.05)
        in_s = (s >= -0.5) & (s <= L + 0.5)
        inside = in_s & (lat >= lo) & (lat <= hi)
        known = in_s.any(axis=0)
        return inside.any(axis=0) | ~known

    def nearest(self, xy):
        """For each point: lateral offset, lane heading and curvature of the lane it is in."""
        s, lat, h, k = self.coords(xy)
        L = self.length.reshape((len(self),) + (1,) * (xy.ndim - 1))
        score = np.abs(lat) + np.where((s >= -0.5) & (s <= L + 0.5), 0.0, 1e3)
        idx = np.argmin(score, axis=0)
        take = lambda a: np.take_along_axis(a, idx[None], axis=0)[0]
        return take(lat), take(h), take(k)
