"""
metrics.py — Crowd analytics computation.
Zone occupancy, density/LOS, flow rates, early-warning signals, spatial grid.

This file is identical in logic to the original POC metrics.py.
No Streamlit, no OpenCV drawing — pure numbers. Safe to unit-test standalone.
"""

import numpy as np

import config


def classify_los(density: float):
    """Return (label, hex_color) for a given crowd density (ppl/m²)."""
    for limit, label, color in config.LOS_BANDS:
        if density < limit:
            return label, color
    last = config.LOS_BANDS[-1]
    return last[1], last[2]


class CrowdAnalyticsEngine:
    """
    Stateful engine that accumulates data across frames for C3 (Event Ground).
    Call process_frame() once per video frame; it returns a complete metrics dict.
    """

    def __init__(self, fps: float):
        self.fps         = fps
        self.frame_count = 0

        self.track_history     = {}   # track_id -> list of (cx, cy)
        self.inside_zone_state = {}   # track_id -> bool

        self.total_in       = 0
        self.total_out      = 0
        self.in_timestamps  = []
        self.out_timestamps = []

        self.breach_count = 0
        self.in_breach    = False
        self.breach_log   = []

        self.trend_time    = []
        self.trend_density = []

    def process_frame(self, boxes, track_ids, zone_box,
                      grid_rows, grid_cols, params) -> dict:
        """
        Parameters
        ----------
        boxes      : Nx4 ndarray  xyxy pixel coords
        track_ids  : N  ndarray   integer track IDs
        zone_box   : (x1, y1, x2, y2) pixel coords of monitored zone
        grid_rows  : int
        grid_cols  : int
        params     : dict with keys
                        monitored_area_m2
                        max_safe_capacity
                        pixels_per_meter
                        critical_density_threshold
                        stagnation_time_threshold

        Returns
        -------
        dict  — everything the API / dashboard needs for this frame
        """
        self.frame_count += 1
        elapsed = self.frame_count / self.fps
        zx1, zy1, zx2, zy2 = zone_box

        current_count    = len(track_ids)
        people_in_zone   = 0
        velocities       = []
        angles           = []
        stagnant_count   = 0
        grid_counts      = [[0] * grid_cols for _ in range(grid_rows)]
        points_for_heatmap = []
        inside_flags     = []

        window_frames = max(1, int(self.fps * params["stagnation_time_threshold"]))

        for box, track_id in zip(boxes, track_ids):
            x1, y1, x2, y2 = box
            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)
            points_for_heatmap.append((cx, cy))

            is_inside = (zx1 <= cx <= zx2) and (zy1 <= cy <= zy2)
            inside_flags.append(is_inside)

            if is_inside:
                people_in_zone += 1
                gr = min(int(((cy - zy1) / max(zy2 - zy1, 1)) * grid_rows), grid_rows - 1)
                gc = min(int(((cx - zx1) / max(zx2 - zx1, 1)) * grid_cols), grid_cols - 1)
                grid_counts[gr][gc] += 1

            history = self.track_history.setdefault(track_id, [])
            history.append((cx, cy))
            if len(history) > config.TRACK_HISTORY_CAP:
                del history[: len(history) - config.TRACK_HISTORY_CAP]

            was_inside = self.inside_zone_state.get(track_id)
            if was_inside is not None:
                if is_inside and not was_inside:
                    self.total_in += 1
                    self.in_timestamps.append(elapsed)
                elif not is_inside and was_inside:
                    self.total_out += 1
                    self.out_timestamps.append(elapsed)
            self.inside_zone_state[track_id] = is_inside

            if len(history) > 1:
                prev_cx, prev_cy = history[-2]
                dx, dy = cx - prev_cx, cy - prev_cy
                dist_px = float(np.hypot(dx, dy))
                if is_inside:
                    velocities.append(dist_px * self.fps)
                    if dist_px > 2:
                        angles.append(np.arctan2(dy, dx))

            if is_inside and len(history) >= window_frames:
                pts     = history[-window_frames:]
                net_disp = float(np.hypot(pts[-1][0] - pts[0][0], pts[-1][1] - pts[0][1]))
                if net_disp < config.STAGNATION_PX_THRESHOLD:
                    stagnant_count += 1

        # ── density & capacity ──
        area           = params["monitored_area_m2"]
        density        = people_in_zone / area if area > 0 else 0.0
        los_label, los_color = classify_los(density)
        capacity       = params["max_safe_capacity"]
        utilization_pct = (people_in_zone / capacity * 100) if capacity > 0 else 0.0

        # ── flow & movement ──
        self.in_timestamps  = [t for t in self.in_timestamps  if elapsed - t <= 60]
        self.out_timestamps = [t for t in self.out_timestamps if elapsed - t <= 60]
        in_rate  = len(self.in_timestamps)
        out_rate = len(self.out_timestamps)
        conflict = (in_rate  >= config.CONFLICT_RATE_THRESHOLD and
                    out_rate >= config.CONFLICT_RATE_THRESHOLD)

        avg_velocity_mps = 0.0
        ppm = params["pixels_per_meter"]
        if velocities and ppm > 0:
            avg_velocity_mps = (sum(velocities) / len(velocities)) / ppm

        cumulative_footfall = self.total_in - self.total_out

        # ── turbulence ──
        turbulence_pct = 0.0
        if len(angles) >= 2:
            cos_sum   = sum(np.cos(a) for a in angles)
            sin_sum   = sum(np.sin(a) for a in angles)
            resultant = float(np.hypot(cos_sum, sin_sum)) / len(angles)
            turbulence_pct = (1 - resultant) * 100

        # ── breach detection ──
        if density >= params["critical_density_threshold"]:
            if not self.in_breach:
                self.breach_count += 1
                self.breach_log.append({
                    "time":    f"{elapsed:.1f}s",
                    "density": f"{density:.2f}",
                })
                self.breach_log = self.breach_log[-20:]
            self.in_breach = True
        else:
            self.in_breach = False

        # ── trend ──
        self.trend_time.append(elapsed)
        self.trend_density.append(density)
        if len(self.trend_time) > config.TREND_WINDOW:
            self.trend_time    = self.trend_time[-config.TREND_WINDOW:]
            self.trend_density = self.trend_density[-config.TREND_WINDOW:]

        return {
            "elapsed_seconds":    elapsed,
            "current_count":      current_count,
            "people_in_zone":     people_in_zone,
            "points_for_heatmap": points_for_heatmap,
            "inside_flags":       inside_flags,
            "grid_counts":        grid_counts,
            "density":            density,
            "los_label":          los_label,
            "los_color":          los_color,
            "utilization_pct":    utilization_pct,
            "in_rate":            in_rate,
            "out_rate":           out_rate,
            "conflict":           conflict,
            "avg_velocity_mps":   avg_velocity_mps,
            "total_in":           self.total_in,
            "total_out":          self.total_out,
            "cumulative_footfall": cumulative_footfall,
            "stagnant_count":     stagnant_count,
            "turbulence_pct":     turbulence_pct,
            "breach_count":       self.breach_count,
            "breach_log":         self.breach_log,
            "trend_time":         list(self.trend_time),
            "trend_density":      list(self.trend_density),
        }
