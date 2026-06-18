"""
config.py — Central configuration for the Event Command Analytics system.
All tunable defaults, presets, thresholds, and constants live here.
Edit this file instead of hunting through camera or API logic.
"""

import cv2

# ---------------------------------------------------------------------------
# Page / API
# ---------------------------------------------------------------------------
PAGE_TITLE = "Event Command — Analytics"
PAGE_ICON = "◉"
API_HOST = "0.0.0.0"
API_PORT = 8000
WS_PATH = "/ws"  # WebSocket endpoint consumed by dashboard.html

# ---------------------------------------------------------------------------
# Camera roles  —  used by the API to know which pipeline to run per feed
# ---------------------------------------------------------------------------
CAMERA_ROLES = {
    "c1": "vehicle",  # Bridge     — vehicle inflow only
    "c2": "vehicle",  # Entry Gate — vehicles + people transition point
    "c3": "crowd",  # Event Ground — full crowd analytics
    "c4": "people",  # Exit Gate  — people exit count only
}

# ---------------------------------------------------------------------------
# Level of Service (Fruin scale)
# Each tuple: (upper density limit ppl/m², label, hex color)
# ---------------------------------------------------------------------------
LOS_BANDS = [
    (1.0, "A · Free Flow", "#16A34A"),
    (2.0, "B · Comfortable", "#16A34A"),
    (3.0, "C · Restricted", "#D97706"),
    (4.0, "D · Dense", "#D97706"),
    (6.0, "E · Very Dense", "#DC2626"),
    (float("inf"), "F · Crush Risk", "#991B1B"),
]

# ---------------------------------------------------------------------------
# Heatmap (C3)
# ---------------------------------------------------------------------------
COLORMAP_OPTIONS = {
    "JET": cv2.COLORMAP_JET,
    "HOT": cv2.COLORMAP_HOT,
    "INFERNO": cv2.COLORMAP_INFERNO,
    "TURBO": cv2.COLORMAP_TURBO,
}
DEFAULT_HEATMAP_DECAY = 0.92
DEFAULT_HEATMAP_RADIUS = 35
DEFAULT_COLORMAP = "JET"

# ---------------------------------------------------------------------------
# Zone boundary defaults (% of frame) — applied to all cameras initially
# ---------------------------------------------------------------------------
DEFAULT_ZONE_LEFT_PCT = 8
DEFAULT_ZONE_TOP_PCT = 8
DEFAULT_ZONE_RIGHT_PCT = 92
DEFAULT_ZONE_BOTTOM_PCT = 92

# ---------------------------------------------------------------------------
# Mass-gathering calibration defaults (C3)
# ---------------------------------------------------------------------------
DEFAULT_ZONE_AREA_M2 = 100.0
DEFAULT_MAX_CAPACITY = 250
DEFAULT_PIXELS_PER_METER = 50.0
DEFAULT_CRITICAL_DENSITY = 4.0
DEFAULT_STAGNATION_SECONDS = 5

GRID_MAP = {"2 x 2": (2, 2), "3 x 3": (3, 3), "4 x 4": (4, 4)}
DEFAULT_GRID_LAYOUT = "3 x 3"

STAGNATION_PX_THRESHOLD = 25
CONFLICT_RATE_THRESHOLD = 3  # people/min each direction to flag congestion
TREND_WINDOW = 200  # max data points kept in trend chart
CHART_REFRESH_EVERY = 5  # frames between chart redraws
TRACK_HISTORY_CAP = 200  # max stored positions per track

# ---------------------------------------------------------------------------
# Vehicle detection — YOLO class IDs
# COCO: 2=car, 3=motorcycle, 5=bus, 7=truck
# ---------------------------------------------------------------------------
VEHICLE_CLASSES = [2, 3, 5, 7]
VEHICLE_CLASS_NAMES = {2: "Car", 3: "2-Wheeler", 5: "Bus", 7: "Truck"}

# Tripwire line for vehicle/person counting (fraction of frame height)
# Vehicles / people crossing this horizontal line are counted
TRIPWIRE_Y_FRACTION = 0.55  # 55% down the frame

# ---------------------------------------------------------------------------
# ANPR (number plate recognition)
# ---------------------------------------------------------------------------
ANPR_ENABLED = False  # set False to skip OCR and save CPU
ANPR_MIN_CONFIDENCE = 0.3  # EasyOCR confidence threshold
ANPR_CROP_EXPAND_PX = 6  # expand vehicle box before cropping for OCR
ANPR_LOG_MAX_ENTRIES = 100  # max plate log entries kept per camera

# ---------------------------------------------------------------------------
# Detection-tuning camera presets
# ---------------------------------------------------------------------------
CAMERA_PRESETS = {
    "Angled / Oblique View": {
        "confidence_threshold": 0.40,
        "imgsz": 640,
        "nms_iou": 0.70,
        "use_tta": False,
        "track_buffer": 30,
        "match_thresh": 0.80,
        "track_low_thresh": 0.10,
    },
    "Top-Down / Overhead View": {
        "confidence_threshold": 0.25,
        "imgsz": 1280,
        "nms_iou": 0.45,
        "use_tta": True,
        "track_buffer": 60,
        "match_thresh": 0.70,
        "track_low_thresh": 0.05,
    },
}
DEFAULT_PRESET = "Angled / Oblique View"

# Fixed ByteTrack parameters (not exposed in UI)
TRACK_HIGH_THRESH = 0.5
NEW_TRACK_THRESH = 0.6

IMGSZ_OPTIONS = [480, 640, 800, 960, 1280, 1536]

# ---------------------------------------------------------------------------
# OpenCV drawing colors (BGR)
# ---------------------------------------------------------------------------
ZONE_COLOR_BGR = (235, 99, 37)  # orange-blue accent
INSIDE_DOT_BGR = (76, 175, 80)  # green for in-zone
OUTSIDE_DOT_BGR = (170, 170, 170)  # gray for out-of-zone
VEHICLE_CAR_BGR = (255, 200, 0)  # yellow
VEHICLE_BUS_BGR = (0, 180, 255)  # cyan
VEHICLE_TRUCK_BGR = (0, 120, 255)  # blue
VEHICLE_2W_BGR = (180, 0, 255)  # purple
TRIPWIRE_BGR = (0, 255, 200)  # green-cyan tripwire line

# ---------------------------------------------------------------------------
# Surge prediction — bridge-to-gate travel time
# ---------------------------------------------------------------------------
C1_TO_C2_SECONDS = 480  # ~8 minutes from bridge to entry gate (adjust per site)

# ---------------------------------------------------------------------------
# Performance tuning  —  critical for 8 GB RAM / single laptop
# ---------------------------------------------------------------------------

# Frame skipping — YOLO runs on 1 out of every N frames per camera.
# The dashboard receives frames at 5fps via WebSocket regardless,
# so skipping does not visibly affect the dashboard refresh rate.
#
#   1  = process every frame  (best accuracy, max CPU/RAM)
#   3  = process 1 in 3       (good balance for 1-2 cameras)
#   5  = process 1 in 5       (recommended for 3-4 cameras on 8 GB)
#
PROCESS_EVERY_N_FRAMES = 3  # used when 1-2 cameras are active
PROCESS_EVERY_N_FRAMES_MULTI = 5  # used when 3+ cameras are active

# Input frame resize before YOLO inference.
# Resizing reduces both RAM usage and YOLO preprocessing time.
# YOLO performs its own internal resize to imgsz — this is an
# additional pre-resize of the raw video frame.
#
# C3 (crowd)         — kept wider so small people remain detectable
# C1/C2/C4 (vehicle) — vehicles are large, lower res is fine
#
# Rule of thumb: set to your video's native width or lower.
# 1280 = 1080p downscaled  |  960 = good balance  |  640 = max savings
#
CROWD_INPUT_WIDTH = 960  # C3 — balance between detection and RAM
VEHICLE_INPUT_WIDTH = 640  # C1, C2, C4 — vehicles are big, 640 is enough

# JPEG encoding quality for WebSocket frame streaming (1-100).
# Lower = smaller payload = less network/browser overhead.
# 60 looks fine on the dashboard; drop to 50 if WebSocket is slow.
JPEG_STREAM_QUALITY = 60
