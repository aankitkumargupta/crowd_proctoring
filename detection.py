"""
detection.py — YOLO model loading, ByteTrack config, per-frame tracking,
zone math, and all OpenCV drawing helpers.

Cleaned from the original POC:
  - Removed @st.cache_resource and all Streamlit imports
  - Model is loaded once and passed around explicitly
  - Everything else is identical to the original working code
"""

import os
import tempfile

import cv2
import numpy as np
from ultralytics import YOLO

import config


# ---------------------------------------------------------------------------
# Model loading  (call once at startup, reuse the returned object)
# ---------------------------------------------------------------------------

def load_model(weights_path: str = "models/yolo11n.pt") -> YOLO:
    """Load YOLO model from disk. Call once; pass the returned model around."""
    return YOLO(weights_path)


# ---------------------------------------------------------------------------
# ByteTrack YAML builder
# ---------------------------------------------------------------------------

def build_tracker_config(track_buffer: int, match_thresh: float, track_low_thresh: float) -> str:
    """Write a temporary ByteTrack YAML so tracker params are tunable at runtime."""
    content = (
        "tracker_type: bytetrack\n"
        f"track_high_thresh: {config.TRACK_HIGH_THRESH}\n"
        f"track_low_thresh: {track_low_thresh}\n"
        f"new_track_thresh: {config.NEW_TRACK_THRESH}\n"
        f"track_buffer: {track_buffer}\n"
        f"match_thresh: {match_thresh}\n"
        "fuse_score: True\n"
    )
    path = os.path.join(tempfile.gettempdir(), "event_cmd_bytetrack.yaml")
    with open(path, "w") as f:
        f.write(content)
    return path


# ---------------------------------------------------------------------------
# YOLO tracking  —  person tracking (C3) and vehicle tracking (C1, C2, C4)
# ---------------------------------------------------------------------------

def run_tracking(model, frame, confidence, nms_iou, imgsz, use_tta, tracker_path,
                 classes=None):
    """
    Run YOLO track on a single frame.
    classes: list of COCO class IDs to detect.
              None / [0] = people only (C3)
              config.VEHICLE_CLASSES = vehicles (C1, C2, C4)
    """
    if classes is None:
        classes = [0]
    return model.track(
        frame,
        persist=True,
        classes=classes,
        conf=confidence,
        iou=nms_iou,
        imgsz=imgsz,
        augment=use_tta,
        tracker=tracker_path,
        verbose=False,
    )


def extract_boxes_and_ids(results):
    """
    Pull xyxy boxes, track IDs, and class IDs from raw YOLO results.
    Returns (boxes ndarray Nx4, track_ids ndarray N, class_ids ndarray N).
    All arrays are empty (shape 0) if no detections.
    """
    import numpy as np
    r = results[0]
    if r.boxes.id is None:
        empty = np.empty((0,), dtype=int)
        return np.empty((0, 4)), empty, empty
    boxes      = r.boxes.xyxy.cpu().numpy()
    track_ids  = r.boxes.id.cpu().numpy().astype(int)
    class_ids  = r.boxes.cls.cpu().numpy().astype(int)
    return boxes, track_ids, class_ids


def get_avg_confidence(results) -> float:
    """Return mean detection confidence for the frame (0–100 %)."""
    r = results[0]
    if r.boxes.conf is None or len(r.boxes.conf) == 0:
        return 0.0
    return float(r.boxes.conf.cpu().numpy().mean()) * 100.0


# ---------------------------------------------------------------------------
# Zone / tripwire geometry
# ---------------------------------------------------------------------------

def compute_zone_box(width, height, left_pct, top_pct, right_pct, bottom_pct):
    x1 = int(width  * left_pct   / 100)
    y1 = int(height * top_pct    / 100)
    x2 = int(width  * right_pct  / 100)
    y2 = int(height * bottom_pct / 100)
    if x2 <= x1: x2 = x1 + 10
    if y2 <= y1: y2 = y1 + 10
    return x1, y1, x2, y2


def compute_tripwire_y(height: int) -> int:
    """Return the y-pixel for the horizontal counting tripwire."""
    return int(height * config.TRIPWIRE_Y_FRACTION)


# ---------------------------------------------------------------------------
# Drawing — people (C3)
# ---------------------------------------------------------------------------

def draw_detections(frame, boxes, track_ids, inside_flags, inside_color, outside_color):
    """Thin bounding box + track ID label per person detection."""
    for box, track_id, is_inside in zip(boxes, track_ids, inside_flags):
        x1, y1, x2, y2 = [int(v) for v in box]
        color = inside_color if is_inside else outside_color
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, f"#{track_id}", (x1, max(y1 - 6, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)


def draw_zone_frame(frame, x1, y1, x2, y2, color_bgr, label="Monitored Zone"):
    """Rectangle + small label tag for the zone boundary."""
    cv2.rectangle(frame, (x1, y1), (x2, y2), color_bgr, 2)
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    if y1 - th - 12 >= 0:
        tag_top, tag_bottom, text_y = y1 - th - 12, y1, y1 - 7
    else:
        tag_top, tag_bottom, text_y = y1, y1 + th + 12, y1 + th + 5
    cv2.rectangle(frame, (x1, tag_top), (x1 + tw + 14, tag_bottom), color_bgr, -1)
    cv2.putText(frame, label, (x1 + 7, text_y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# Drawing — vehicles (C1, C2, C4)
# ---------------------------------------------------------------------------

VEHICLE_COLORS = {
    2: config.VEHICLE_CAR_BGR,
    3: config.VEHICLE_2W_BGR,
    5: config.VEHICLE_BUS_BGR,
    7: config.VEHICLE_TRUCK_BGR,
}

def draw_vehicle_detections(frame, boxes, track_ids, class_ids):
    """Bounding box + class label + track ID for vehicle detections."""
    for box, tid, cid in zip(boxes, track_ids, class_ids):
        x1, y1, x2, y2 = [int(v) for v in box]
        color = VEHICLE_COLORS.get(cid, (200, 200, 200))
        label = config.VEHICLE_CLASS_NAMES.get(cid, "Vehicle")
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, f"{label} #{tid}", (x1, max(y1 - 6, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)


def draw_tripwire(frame, y_px: int, label: str = "Count Line"):
    """Horizontal counting tripwire line across the full frame width."""
    h, w = frame.shape[:2]
    cv2.line(frame, (0, y_px), (w, y_px), config.TRIPWIRE_BGR, 2)
    cv2.putText(frame, label, (10, y_px - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, config.TRIPWIRE_BGR, 1, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# Heatmap (C3)
# ---------------------------------------------------------------------------

def update_heatmap(accumulator, decay_rate, points, radius):
    """Decay existing heatmap and add Gaussian blobs at new detection points."""
    accumulator *= decay_rate
    h, w = accumulator.shape
    for cx, cy in points:
        blob = np.zeros((h, w), dtype=np.float32)
        cv2.circle(blob, (cx, cy), radius, 1.0, -1)
        blob = cv2.GaussianBlur(blob, (0, 0), sigmaX=radius / 2)
        accumulator += blob
    return accumulator


def render_heatmap(accumulator, base_frame_bgr, colormap_name,
                   zone_box=None, zone_color_bgr=None):
    """
    Blend heatmap over a grayscale version of the base frame.
    Returns an RGB image ready for encoding/streaming.
    """
    max_val = accumulator.max()
    if max_val > 0:
        normalized = np.clip((accumulator / max_val) * 255, 0, 255).astype(np.uint8)
    else:
        normalized = np.zeros_like(accumulator, dtype=np.uint8)

    colored       = cv2.applyColorMap(normalized, config.COLORMAP_OPTIONS[colormap_name])
    base_gray     = cv2.cvtColor(base_frame_bgr, cv2.COLOR_BGR2GRAY)
    base_gray_bgr = cv2.cvtColor(base_gray, cv2.COLOR_GRAY2BGR)
    blended       = cv2.addWeighted(base_gray_bgr, 0.35, colored, 0.65, 0)

    if zone_box is not None:
        x1, y1, x2, y2 = zone_box
        cv2.rectangle(blended, (x1, y1), (x2, y2), zone_color_bgr, 2)

    return cv2.cvtColor(blended, cv2.COLOR_BGR2RGB)
