"""
cameras/vehicle_camera.py — Vehicle detection pipeline for C1, C2, and C4.

C1  (Bridge)     : vehicle inflow counting, type classification, plate log
C2  (Entry Gate) : vehicle + people in, plate log
C4  (Exit Gate)  : people out counting (no vehicles past entry gate)

Uses a horizontal tripwire line for in/out counting.
Plate recognition is handled by cameras/anpr.py and called optionally here.
"""

import base64
import time
from collections import defaultdict
from datetime import datetime
from typing import Optional

import cv2
import numpy as np

import config
from detection import (
    build_tracker_config,
    run_tracking,
    extract_boxes_and_ids,
    get_avg_confidence,
    compute_tripwire_y,
    draw_vehicle_detections,
    draw_tripwire,
    draw_detections,
)


class VehicleCamera:
    """
    Stateful vehicle / people counter for C1, C2, or C4.

    Parameters
    ----------
    model    : loaded YOLO model (shared, passed in from server.py)
    cam_id   : "c1", "c2", or "c4"
    fps      : video FPS (read from cv2.VideoCapture)
    anpr     : optional ANPRReader instance (cameras/anpr.py)
    """

    def __init__(self, model, cam_id: str, fps: float = 25.0, anpr=None):
        self.model = model
        self.cam_id = cam_id
        self.fps = fps
        self.anpr = anpr

        # Determine detection mode
        self.detect_vehicles = cam_id in ("c1", "c2")
        self.detect_people = cam_id in ("c2", "c4")

        # Tripwire counting state
        self._prev_cy: dict = {}  # track_id -> previous cy
        self.count_in = 0
        self.count_out = 0

        # Vehicle type counters
        self.type_counts = defaultdict(int)  # class_id -> count

        # Plate log
        self.plate_log: list = []  # [{"num":..,"type":..,"ts":..}]

        # Rate tracking (last 60 s)
        self._in_times: list = []
        self._out_times: list = []

        # Tracker
        self._tracker_path = None
        self._last_tk_key = None

        self._frame_count = 0

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def process(self, frame_bgr: np.ndarray, ui_params: dict) -> dict:
        """
        Parameters
        ----------
        frame_bgr : raw BGR frame
        ui_params : dict from dashboard (same keys as CrowdCamera)

        Returns
        -------
        dict with frame_b64, metrics, confidence_pct
        """
        self._frame_count += 1
        h, w = frame_bgr.shape[:2]
        now = time.time()
        tripwire_y = compute_tripwire_y(h)

        # Build / reuse tracker YAML
        tk_key = (
            ui_params.get("track_buffer", 30),
            ui_params.get("match_thresh", 0.80),
            ui_params.get("track_low_thresh", 0.10),
        )
        if tk_key != self._last_tk_key:
            self._tracker_path = build_tracker_config(*tk_key)
            self._last_tk_key = tk_key

        annotated = frame_bgr.copy()
        conf_pct = 0.0
        veh_boxes = np.empty((0, 4))
        veh_ids = np.empty((0,), int)
        veh_cls = np.empty((0,), int)
        ppl_boxes = np.empty((0, 4))
        ppl_ids = np.empty((0,), int)

        # ── Vehicle detection (C1, C2) ──
        if self.detect_vehicles:
            res_v = run_tracking(
                self.model,
                frame_bgr,
                confidence=ui_params.get("confidence_threshold", 0.40),
                nms_iou=ui_params.get("nms_iou", 0.70),
                imgsz=ui_params.get("imgsz", 640),
                use_tta=ui_params.get("use_tta", False),
                tracker_path=self._tracker_path,
                classes=config.VEHICLE_CLASSES,
            )
            veh_boxes, veh_ids, veh_cls = extract_boxes_and_ids(res_v)
            conf_pct = get_avg_confidence(res_v)

            # Tripwire crossing — vehicles
            for box, tid, cid in zip(veh_boxes, veh_ids, veh_cls):
                cx = int((box[0] + box[2]) / 2)
                cy = int((box[1] + box[3]) / 2)
                crossed, direction = self._check_tripwire(tid, cy, tripwire_y)
                if crossed:
                    if direction == "in":
                        self.count_in += 1
                        self._in_times.append(now)
                        self.type_counts[cid] += 1
                        # ANPR
                        if self.anpr and config.ANPR_ENABLED:
                            plate = self.anpr.read_plate(frame_bgr, box)
                            if plate:
                                self._log_plate(
                                    plate,
                                    config.VEHICLE_CLASS_NAMES.get(cid, "Vehicle"),
                                )
                    else:
                        self.count_out += 1
                        self._out_times.append(now)

            draw_vehicle_detections(annotated, veh_boxes, veh_ids, veh_cls)

        # ── People detection (C2 inbound, C4 exit) ──
        if self.detect_people:
            res_p = run_tracking(
                self.model,
                frame_bgr,
                confidence=ui_params.get("confidence_threshold", 0.40),
                nms_iou=ui_params.get("nms_iou", 0.70),
                imgsz=ui_params.get("imgsz", 640),
                use_tta=ui_params.get("use_tta", False),
                tracker_path=self._tracker_path,
                classes=[0],
            )
            ppl_boxes, ppl_ids, _ = extract_boxes_and_ids(res_p)
            if not self.detect_vehicles:
                conf_pct = get_avg_confidence(res_p)

            for box, tid in zip(ppl_boxes, ppl_ids):
                cx = int((box[0] + box[2]) / 2)
                cy = int((box[1] + box[3]) / 2)
                crossed, direction = self._check_tripwire(tid, cy, tripwire_y)
                if crossed:
                    if direction == "in":
                        self.count_in += 1
                        self._in_times.append(now)
                    else:
                        self.count_out += 1
                        self._out_times.append(now)

            # Draw people as simple boxes (green/gray, no zone here)
            if len(ppl_ids):
                draw_detections(
                    annotated,
                    ppl_boxes,
                    ppl_ids,
                    [True] * len(ppl_ids),
                    config.INSIDE_DOT_BGR,
                    config.OUTSIDE_DOT_BGR,
                )

        # Draw tripwire
        draw_tripwire(
            annotated,
            tripwire_y,
            label=f"{'Entry' if self.cam_id != 'c4' else 'Exit'} Count Line",
        )

        # Overlay counts
        cv2.putText(
            annotated,
            f"IN: {self.count_in}  OUT: {self.count_out}",
            (12, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        # Prune rate timestamps older than 60 s
        self._in_times = [t for t in self._in_times if now - t <= 60]
        self._out_times = [t for t in self._out_times if now - t <= 60]

        return {
            "frame_b64": _encode_jpeg(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)),
            "confidence_pct": round(conf_pct, 1),
            "metrics": {
                "count_in": self.count_in,
                "count_out": self.count_out,
                "rate_in_per_min": len(self._in_times),
                "rate_out_per_min": len(self._out_times),
                "type_counts": {
                    config.VEHICLE_CLASS_NAMES.get(k, str(k)): v
                    for k, v in self.type_counts.items()
                },
                "plate_log": self.plate_log[-10:],  # last 10 for dashboard
            },
        }

    def reset(self):
        """Reset all state — call when a new video is uploaded."""
        self._prev_cy = {}
        self.count_in = 0
        self.count_out = 0
        self.type_counts = defaultdict(int)
        self.plate_log = []
        self._in_times = []
        self._out_times = []
        self._frame_count = 0

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _check_tripwire(self, track_id: int, cy: int, wire_y: int):
        """
        Detect a crossing of the horizontal tripwire line.
        Returns (crossed: bool, direction: "in" | "out" | None).
        "in"  = moving downward (top → bottom, entering event area)
        "out" = moving upward   (bottom → top, leaving / exiting)
        """
        prev = self._prev_cy.get(track_id)
        self._prev_cy[track_id] = cy
        if prev is None:
            return False, None
        crossed_down = prev < wire_y <= cy
        crossed_up = prev > wire_y >= cy
        if crossed_down:
            return True, "in"
        if crossed_up:
            return True, "out"
        return False, None

    def _log_plate(self, plate_text: str, vehicle_type: str):
        ts = datetime.now().strftime("%H:%M")
        self.plate_log.insert(0, {"num": plate_text, "type": vehicle_type, "ts": ts})
        self.plate_log = self.plate_log[: config.ANPR_LOG_MAX_ENTRIES]


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------


def _encode_jpeg(rgb_array: np.ndarray, quality: int = None) -> str:
    if quality is None:
        quality = config.JPEG_STREAM_QUALITY
    bgr = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        return ""
    return base64.b64encode(buf.tobytes()).decode("utf-8")
