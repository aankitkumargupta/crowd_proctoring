# Event Command — Crowd & Traffic Analytics

Multi-camera event operations dashboard with real-time crowd analytics,
vehicle counting, and number plate recognition.

---

## Project Structure

```
event-command/
│
├── api/
│   ├── __init__.py
│   └── server.py               ← FastAPI + WebSocket backend
│
├── cameras/
│   ├── __init__.py
│   ├── anpr.py                 ← Number plate OCR via EasyOCR
│   ├── crowd_camera.py         ← C3: crowd detection, heatmap, density metrics
│   └── vehicle_camera.py       ← C1, C2, C4: vehicle/people counting, tripwire
│
├── frontend/
│   └── dashboard.html          ← Single-file HTML dashboard
│
├── models/
│   └── yolo11n.pt              ← YOLO detection weights
│
├── uploads/                    ← Video clips saved here on upload
│   ├── c1.mp4
│   ├── c3.mp4
│   └── c4.mp4
│
├── config.py                   ← All tunable defaults and constants
├── detection.py                ← YOLO loading, tracking, drawing helpers
├── metrics.py                  ← Crowd analytics engine (pure Python)
├── requirements.txt
└── README.md
```

---

## Setup

```bash
# 1. Create environment
conda create -n event-cmd python=3.10 -y
conda activate event-cmd

# 2. Navigate to project
cd "C:\Users\aanki\Downloads\Kumbh Proctoring V1\event-command"

# 3. Install dependencies
pip install -r requirements.txt
```

> Note: EasyOCR downloads ~100 MB of language weights on first run.
> To skip ANPR entirely, set `ANPR_ENABLED = False` in `config.py`

---

## Running

```bash
uvicorn api.server:app --host 0.0.0.0 --port 8000 --reload
```

Then open **http://localhost:8000** in your browser.

To stop the server press `Ctrl + C` in the terminal.

---

## Dashboard — Two Modes

The dashboard auto-detects which mode to run:

**LIVE** — backend is running at localhost:8000. Videos are uploaded to the
server, YOLO processes each frame, annotated frames with bounding boxes stream
back via WebSocket. All metrics are real.

**SIM** — backend is not running. Dashboard shows simulated data so the UI
can be demonstrated without a server. The badge in the top-right shows
`LIVE` or `SIM MODE` so you always know which is active.

---

## Camera Roles

```
C1 (Bridge)  →  C2 (Entry Gate)  →  C3 (Event Ground)  →  C4 (Exit Gate)
  Vehicles         Veh + People         People only           People only
```

| Camera | Location     | Detects              | Counts                         |
|--------|--------------|----------------------|--------------------------------|
| C1     | Bridge       | Vehicles             | Inflow by type + plates        |
| C2     | Entry Gate   | Vehicles + People    | Entry + vehicle plates         |
| C3     | Event Ground | People only          | Full crowd analytics + heatmap |
| C4     | Exit Gate    | People only          | Exit count                     |

**People currently inside = C2 entries − C4 exits**

Past the Entry Gate (C2), only people walk — no vehicles reach C3 or C4.

---

## What to Upload per Camera

| Camera | Best video to upload | What the system looks for |
|--------|---------------------|--------------------------|
| C1 | Road or bridge overhead shot with moving vehicles | Cars, buses, trucks crossing the tripwire line |
| C2 | Gate-level shot, vehicles and people entering | Vehicles + people crossing entry line |
| C3 | Open crowd area, angled or overhead | People density, movement, heatmap |
| C4 | People walking out through a gate | People crossing exit tripwire |

For a quick single-camera demo, upload any crowd video to **C3** —
it activates the most metrics on the dashboard.

You can also upload the same video to multiple cameras to see all
panels live during a demo — the system will not complain.

---

## Config Panel (per camera)

Each camera card on the dashboard has a **⚙ Config** button that opens
a settings panel. Changes send immediately to the backend via WebSocket.

### Detection Tuning
| Control | Default | What it does |
|---------|---------|-------------|
| Confidence | 0.40 | Minimum YOLO detection confidence. Lower = more detections, more false positives |
| NMS IoU | 0.70 | Lower = better separation of overlapping people/vehicles |
| Resolution (imgsz) | 640 | YOLO inference resolution. Higher = more accurate, slower |
| Test-Time Augmentation | Off | Better recall on hard angles. Only use on powerful hardware |

### ByteTrack
| Control | Default | What it does |
|---------|---------|-------------|
| Buffer (frames) | 30 | How long a lost track stays alive before being dropped |
| Match Threshold | 0.80 | Higher = stricter re-identification of existing tracks |
| Low-Conf Threshold | 0.10 | Minimum confidence for low-confidence track candidates |

### Zone Boundary (all cameras)
Defines the monitored area as a box on the frame as a percentage of frame size.
Occupancy and entry/exit counts are measured against this boundary.

### Heatmap Settings (C3 only)
| Control | Default | What it does |
|---------|---------|-------------|
| Decay Rate | 0.92 | Lower = trails fade faster, only recent activity shown |
| Point Radius (px) | 35 | Size of each person's heat blob |
| Colormap | JET | Colour scheme: JET, HOT, INFERNO, TURBO |

### Mass-Gathering Calibration (C3 only)
| Control | Default | What it does |
|---------|---------|-------------|
| Zone Area (m²) | 100 | Real-world area of the monitored zone |
| Max Safe Capacity | 250 | Used to calculate capacity utilization % |
| Scale (px/meter) | 50 | Converts pixel velocity to m/s |
| Critical Density | 4.0 | Density (ppl/m²) that triggers a breach alert |
| Stagnation Threshold (s) | 5 | Time before a stationary person is flagged |
| Grid Layout | 3×3 | Spatial breakdown grid: 2×2, 3×3, or 4×4 |

---

## Camera Angle Presets

Two presets are available in each camera's Config panel.
Selecting a preset fills all 7 detection parameters at once.
Every slider stays manually tunable after applying a preset.

| Preset | Confidence | Resolution | NMS IoU | TTA | Buffer | Best for |
|--------|-----------|------------|---------|-----|--------|----------|
| Angled / Oblique | 0.40 | 640 | 0.70 | Off | 30 | Side-on cameras |
| Top-Down | 0.25 | 1280 | 0.45 | On | 60 | Overhead cameras |

---

## Level of Service (Fruin Scale) — C3

| LOS | Density | Label | Colour |
|-----|---------|-------|--------|
| A | < 1.0 ppl/m² | Free Flow | Green |
| B | < 2.0 ppl/m² | Comfortable | Green |
| C | < 3.0 ppl/m² | Restricted | Amber |
| D | < 4.0 ppl/m² | Dense | Amber |
| E | < 6.0 ppl/m² | Very Dense | Red |
| F | ≥ 6.0 ppl/m² | Crush Risk | Dark Red |

---

## Performance Settings (config.py)

These constants control how aggressively the system reduces CPU and RAM usage.
They are the primary levers for tuning performance on different hardware.

```python
# Frame skipping — YOLO runs on 1 out of every N frames
PROCESS_EVERY_N_FRAMES       = 3   # when 1-2 cameras are active
PROCESS_EVERY_N_FRAMES_MULTI = 5   # when 3+ cameras are active

# Input frame resize before YOLO (maintains aspect ratio)
CROWD_INPUT_WIDTH            = 960  # C3 — higher res needed for small people
VEHICLE_INPUT_WIDTH          = 640  # C1/C2/C4 — vehicles are large, 640 is enough

# WebSocket JPEG quality (1-100)
JPEG_STREAM_QUALITY          = 60   # lower = smaller payload, faster streaming
```

### How frame skipping works
YOLO is skipped on non-processed frames entirely — the loop just sleeps.
The dashboard receives frames at 5fps via WebSocket regardless, so skipping
does not visibly affect the dashboard refresh rate. It only reduces the
frequency of detection updates.

### How input resize works
The raw video frame is resized to the configured width before being passed
to YOLO. YOLO performs its own internal resize to `imgsz` as well — this
is an additional pre-resize purely to reduce memory consumption.
C3 is kept at 960px so small people in a crowd remain detectable.
C1/C2/C4 use 640px since vehicles are large objects.

### Tuning for your hardware

| Hardware | `PROCESS_EVERY_N_FRAMES` | `CROWD_INPUT_WIDTH` | `VEHICLE_INPUT_WIDTH` | `JPEG_STREAM_QUALITY` |
|----------|--------------------------|---------------------|-----------------------|-----------------------|
| 8 GB RAM, no GPU | 3 / 5 (multi) | 960 | 640 | 60 |
| 16 GB RAM, no GPU | 2 / 3 (multi) | 1280 | 960 | 75 |
| 16 GB RAM + GPU | 1 / 1 | 1920 | 1280 | 85 |
| 32 GB RAM + GPU | 1 / 1 | 1920 | 1920 | 90 |

### Reverting to full quality on powerful hardware

Edit these values in `config.py`:

```python
PROCESS_EVERY_N_FRAMES       = 1     # process every single frame
PROCESS_EVERY_N_FRAMES_MULTI = 1     # no difference between 1 and multi-camera

CROWD_INPUT_WIDTH            = 1920  # full 1080p for C3
VEHICLE_INPUT_WIDTH          = 1280  # full width for vehicle cameras

JPEG_STREAM_QUALITY          = 85    # higher quality annotated frames
```

In the dashboard Config panel also set:
- **Resolution (imgsz)** → `1280` or `1536` for C3
- **Resolution (imgsz)** → `960` or `1280` for C1/C2/C4
- **Test-Time Augmentation** → On for C3

### Enabling GPU (CUDA)

If your machine has an NVIDIA GPU:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

YOLO automatically detects and uses the GPU — no code changes needed.
With GPU, all 4 cameras can run at full resolution and full FPS.

### RAM tip for 8 GB machines

Disable ANPR to free ~500 MB immediately:

```python
# In config.py
ANPR_ENABLED = False
```

Restart the server after any config.py change.

---

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/` | Serves dashboard.html |
| POST | `/upload/{cam_id}` | Upload video for c1 / c2 / c3 / c4 |
| WS | `/ws` | Streams JSON frame data at ~5 fps |

### WebSocket — params message (dashboard → server)
```json
{
  "cam_id": "c3",
  "params": {
    "confidence_threshold": 0.25,
    "nms_iou": 0.45,
    "imgsz": 1280,
    "use_tta": true,
    "track_buffer": 60,
    "match_thresh": 0.70,
    "track_low_thresh": 0.05,
    "monitored_area_m2": 100,
    "max_safe_capacity": 250,
    "critical_density_threshold": 4.0,
    "stagnation_time_threshold": 5,
    "grid_rows": 3,
    "grid_cols": 3
  }
}
```

---

## Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| ultralytics | ≥ 8.4.0 | YOLO11 detection + ByteTrack tracking |
| opencv-python | ≥ 4.8.0 | Frame reading, drawing, JPEG encoding |
| fastapi | ≥ 0.110.0 | REST API + WebSocket server |
| uvicorn | ≥ 0.29.0 | ASGI server |
| python-multipart | ≥ 0.0.9 | Required for FastAPI file uploads |
| easyocr | ≥ 1.7.0 | Number plate OCR (set ANPR_ENABLED=False to skip) |
| numpy | ≥ 1.24 | Array math |
| pandas | ≥ 2.0 | Data utilities |