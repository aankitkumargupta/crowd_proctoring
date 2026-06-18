"""
cameras/crowd_camera.py — C3 Event Ground pipeline.

Wraps detection.py + metrics.py into a single per-frame callable.
The API server calls CrowdCamera.process(frame, params) and gets back
a complete metrics dict + annotated frame bytes ready for the dashboard.
"""

import base64
import tempfile

import cv2
import numpy as np

import config
from detection import (
    build_tracker_config,
    run_tracking,
    extract_boxes_and_ids,
    get_avg_confidence,
    compute_zone_box,
    draw_detections,
    draw_zone_frame,
    update_heatmap,
    render_heatmap,
)
from metrics import CrowdAnalyticsEngine


class CrowdCamera:
    """
    Stateful processor for C3 — Event Ground crowd feed.

    Usage
    -----
    cam = CrowdCamera(model, fps=25.0)
    result = cam.process(frame_bgr, ui_params)
    # result["frame_b64"]   — JPEG of annotated frame, base64-encoded
    # result["heatmap_b64"] — JPEG of heatmap frame, base64-encoded
    # result["metrics"]     — full dict from CrowdAnalyticsEngine
    """

    def __init__(self, model, fps: float = 25.0):
        self.model = model
        self.fps = fps
        self.engine = CrowdAnalyticsEngine(fps)
        self.heatmap = None  # float32 accumulator, initialised on first frame
        self._tracker_path = None
        self._last_params = {}  # cache to avoid rebuilding YAML every frame

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def process(self, frame_bgr: np.ndarray, ui_params: dict) -> dict:
        """
        Parameters
        ----------
        frame_bgr : raw BGR frame from cv2
        ui_params : dict sent by the dashboard, keys:
            confidence_threshold, nms_iou, imgsz, use_tta,
            track_buffer, match_thresh, track_low_thresh,
            zone_left_pct, zone_top_pct, zone_right_pct, zone_bottom_pct,
            heatmap_decay, heatmap_radius, heatmap_colormap,
            monitored_area_m2, max_safe_capacity, pixels_per_meter,
            critical_density_threshold, stagnation_time_threshold,
            grid_rows, grid_cols, show_heatmap

        Returns
        -------
        dict with keys: frame_b64, heatmap_b64, metrics, confidence_pct
        """
        h, w = frame_bgr.shape[:2]

        # Initialise heatmap accumulator on first frame
        if self.heatmap is None:
            self.heatmap = np.zeros((h, w), dtype=np.float32)

        # Rebuild tracker YAML only when tracker params change
        tracker_key = (
            ui_params.get("track_buffer", 30),
            ui_params.get("match_thresh", 0.80),
            ui_params.get("track_low_thresh", 0.10),
        )
        if tracker_key != self._last_params.get("tracker_key"):
            self._tracker_path = build_tracker_config(*tracker_key)
            self._last_params["tracker_key"] = tracker_key

        # Zone box
        zone_box = compute_zone_box(
            w,
            h,
            ui_params.get("zone_left_pct", config.DEFAULT_ZONE_LEFT_PCT),
            ui_params.get("zone_top_pct", config.DEFAULT_ZONE_TOP_PCT),
            ui_params.get("zone_right_pct", config.DEFAULT_ZONE_RIGHT_PCT),
            ui_params.get("zone_bottom_pct", config.DEFAULT_ZONE_BOTTOM_PCT),
        )

        # YOLO track — people only
        results = run_tracking(
            self.model,
            frame_bgr,
            confidence=ui_params.get("confidence_threshold", 0.40),
            nms_iou=ui_params.get("nms_iou", 0.70),
            imgsz=ui_params.get("imgsz", 640),
            use_tta=ui_params.get("use_tta", False),
            tracker_path=self._tracker_path,
            classes=[0],  # person only
        )
        boxes, track_ids, _ = extract_boxes_and_ids(results)
        conf_pct = get_avg_confidence(results)

        # Metrics
        params = {
            "monitored_area_m2": ui_params.get(
                "monitored_area_m2", config.DEFAULT_ZONE_AREA_M2
            ),
            "max_safe_capacity": ui_params.get(
                "max_safe_capacity", config.DEFAULT_MAX_CAPACITY
            ),
            "pixels_per_meter": ui_params.get(
                "pixels_per_meter", config.DEFAULT_PIXELS_PER_METER
            ),
            "critical_density_threshold": ui_params.get(
                "critical_density_threshold", config.DEFAULT_CRITICAL_DENSITY
            ),
            "stagnation_time_threshold": ui_params.get(
                "stagnation_time_threshold", config.DEFAULT_STAGNATION_SECONDS
            ),
        }
        grid_rows = ui_params.get("grid_rows", 3)
        grid_cols = ui_params.get("grid_cols", 3)
        m = self.engine.process_frame(
            boxes, track_ids, zone_box, grid_rows, grid_cols, params
        )

        # Draw annotated frame
        annotated = frame_bgr.copy()
        if len(track_ids):
            draw_detections(
                annotated,
                boxes,
                track_ids,
                m["inside_flags"],
                config.INSIDE_DOT_BGR,
                config.OUTSIDE_DOT_BGR,
            )
        draw_zone_frame(annotated, *zone_box, config.ZONE_COLOR_BGR)
        annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

        # Heatmap
        self.heatmap = update_heatmap(
            self.heatmap,
            ui_params.get("heatmap_decay", config.DEFAULT_HEATMAP_DECAY),
            m["points_for_heatmap"],
            ui_params.get("heatmap_radius", config.DEFAULT_HEATMAP_RADIUS),
        )
        colormap = ui_params.get("heatmap_colormap", config.DEFAULT_COLORMAP)
        heatmap_rgb = render_heatmap(
            self.heatmap, frame_bgr, colormap, zone_box, config.ZONE_COLOR_BGR
        )

        return {
            "frame_b64": _encode_jpeg(annotated_rgb),
            "heatmap_b64": _encode_jpeg(heatmap_rgb),
            "metrics": m,
            "confidence_pct": round(conf_pct, 1),
        }

    def reset(self):
        """Reset all state — call when a new video is uploaded to C3."""
        self.engine = CrowdAnalyticsEngine(self.fps)
        self.heatmap = None


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------


def _encode_jpeg(rgb_array: np.ndarray, quality: int = None) -> str:
    """Encode an RGB ndarray as a base64 JPEG string."""
    if quality is None:
        quality = config.JPEG_STREAM_QUALITY
    bgr = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        return ""
    return base64.b64encode(buf.tobytes()).decode("utf-8")
