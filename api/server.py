"""
api/server.py — FastAPI backend for the Event Command dashboard.

Performance optimisations for 8 GB RAM / single laptop:
  - Per-camera input resize  : C1/C2/C4 downscaled before YOLO (vehicles are big)
                               C3 kept at higher res for small-person detection
  - Frame skipping           : YOLO runs every N frames per camera (config.py)
  - ANPR disabled by default : saves ~500 MB EasyOCR model
  - JPEG quality tunable     : lower = less WebSocket bandwidth
"""

import asyncio
import json
import sys
import threading
import time
from pathlib import Path
from typing import Dict, Optional

import cv2
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, UploadFile, File
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from detection import load_model
from cameras.crowd_camera import CrowdCamera
from cameras.vehicle_camera import VehicleCamera
from cameras.anpr import get_anpr

# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

app = FastAPI(title="Event Command Analytics API")

FRONTEND_DIR = Path(__file__).parent.parent / "frontend"
UPLOAD_DIR = Path(__file__).parent.parent / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)

app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

# ---------------------------------------------------------------------------
# Shared state
# ---------------------------------------------------------------------------

model = None
anpr_reader = None
cameras: Dict[str, object] = {}

cam_state: Dict[str, dict] = {
    "c1": {"frame_b64": None, "metrics": {}, "confidence_pct": 0.0, "active": False},
    "c2": {"frame_b64": None, "metrics": {}, "confidence_pct": 0.0, "active": False},
    "c3": {
        "frame_b64": None,
        "heatmap_b64": None,
        "metrics": {},
        "confidence_pct": 0.0,
        "active": False,
    },
    "c4": {"frame_b64": None, "metrics": {}, "confidence_pct": 0.0, "active": False},
}

ui_params: Dict[str, dict] = {cid: {} for cid in ("c1", "c2", "c3", "c4")}

_threads: Dict[str, Optional[threading.Thread]] = {cid: None for cid in cam_state}
_stop_flags: Dict[str, threading.Event] = {cid: threading.Event() for cid in cam_state}
_frame_counters: Dict[str, int] = {cid: 0 for cid in cam_state}

# ---------------------------------------------------------------------------
# Startup
# ---------------------------------------------------------------------------


@app.on_event("startup")
def startup():
    global model, anpr_reader
    weights = Path(__file__).parent.parent / "models" / "yolo11n.pt"
    print(f"[startup] Loading YOLO from {weights} ...")
    model = load_model(str(weights))
    anpr_reader = get_anpr()
    cameras["c1"] = VehicleCamera(model, "c1", fps=25.0, anpr=anpr_reader)
    cameras["c2"] = VehicleCamera(model, "c2", fps=25.0, anpr=anpr_reader)
    cameras["c3"] = CrowdCamera(model, fps=25.0)
    cameras["c4"] = VehicleCamera(model, "c4", fps=25.0, anpr=None)
    print(
        f"[startup] Ready. Frame skip={config.PROCESS_EVERY_N_FRAMES}, ANPR={'on' if config.ANPR_ENABLED else 'off'}"
    )


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@app.get("/")
def serve_dashboard():
    return FileResponse(str(FRONTEND_DIR / "dashboard.html"))


@app.post("/upload/{cam_id}")
async def upload_video(cam_id: str, file: UploadFile = File(...)):
    if cam_id not in cam_state:
        return JSONResponse({"error": f"Unknown camera: {cam_id}"}, status_code=400)
    save_path = UPLOAD_DIR / f"{cam_id}.mp4"
    with open(save_path, "wb") as f:
        f.write(await file.read())
    _start_camera_thread(cam_id, str(save_path))
    return JSONResponse({"status": "ok", "cam_id": cam_id})


# ---------------------------------------------------------------------------
# WebSocket
# ---------------------------------------------------------------------------


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    try:
        while True:
            try:
                raw = await asyncio.wait_for(ws.receive_text(), timeout=0.01)
                msg = json.loads(raw)
                cam_id = msg.get("cam_id")
                if cam_id in ui_params and "params" in msg:
                    ui_params[cam_id].update(msg["params"])
            except asyncio.TimeoutError:
                pass
            except Exception:
                pass
            payload = _build_payload()
            await ws.send_text(json.dumps(payload))
            await asyncio.sleep(0.2)
    except WebSocketDisconnect:
        pass


# ---------------------------------------------------------------------------
# Background camera threads
# ---------------------------------------------------------------------------


def _start_camera_thread(cam_id: str, video_path: str):
    if _threads.get(cam_id) and _threads[cam_id].is_alive():
        _stop_flags[cam_id].set()
        _threads[cam_id].join(timeout=3)
    _stop_flags[cam_id].clear()
    _frame_counters[cam_id] = 0
    cameras[cam_id].reset()
    cam_state[cam_id]["active"] = True
    t = threading.Thread(target=_camera_loop, args=(cam_id, video_path), daemon=True)
    _threads[cam_id] = t
    t.start()


def _active_camera_count() -> int:
    return sum(1 for s in cam_state.values() if s["active"])


def _camera_loop(cam_id: str, video_path: str):
    """
    Per-camera processing loop with:
      - Frame skipping  : only runs YOLO every PROCESS_EVERY_N_FRAMES
      - Input resize    : C3 kept at higher res, C1/C2/C4 downscaled
      - Adaptive skip   : when >1 camera active, skips more aggressively
    """
    stop = _stop_flags[cam_id]
    cam = cameras[cam_id]

    # Per-camera input resolution cap (before YOLO)
    # C3 needs higher res to catch small people in a crowd
    # C1/C2/C4 vehicles are large — lower res is fine
    INPUT_W = {
        "c1": config.VEHICLE_INPUT_WIDTH,
        "c2": config.VEHICLE_INPUT_WIDTH,
        "c3": config.CROWD_INPUT_WIDTH,
        "c4": config.VEHICLE_INPUT_WIDTH,
    }[cam_id]

    while not stop.is_set():
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"[{cam_id}] Cannot open {video_path}")
            cam_state[cam_id]["active"] = False
            return

        fps_cap = cap.get(cv2.CAP_PROP_FPS) or 25.0
        orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        # Calculate resize dims maintaining aspect ratio
        if orig_w > INPUT_W:
            scale = INPUT_W / orig_w
            tgt_w = INPUT_W
            tgt_h = int(orig_h * scale)
        else:
            tgt_w, tgt_h = orig_w, orig_h

        print(f"[{cam_id}] {orig_w}x{orig_h} -> {tgt_w}x{tgt_h} @ {fps_cap:.1f}fps")

        frame_idx = 0

        while not stop.is_set():
            ok, frame = cap.read()
            if not ok:
                break

            frame_idx += 1

            # Adaptive frame skip — skip more when multiple cameras active
            active_cams = _active_camera_count()
            skip_n = config.PROCESS_EVERY_N_FRAMES
            if active_cams >= 3:
                skip_n = config.PROCESS_EVERY_N_FRAMES_MULTI  # more aggressive skip
            elif active_cams == 2:
                skip_n = max(config.PROCESS_EVERY_N_FRAMES, 2)

            if frame_idx % skip_n != 0:
                # Skip YOLO but maintain loop pace
                time.sleep(1.0 / fps_cap / skip_n)
                continue

            t0 = time.time()
            try:
                # Resize input frame to reduce memory + YOLO preprocessing cost
                if (tgt_w, tgt_h) != (orig_w, orig_h):
                    frame = cv2.resize(
                        frame, (tgt_w, tgt_h), interpolation=cv2.INTER_AREA
                    )

                result = cam.process(frame, ui_params[cam_id])

                cam_state[cam_id]["frame_b64"] = result.get("frame_b64")
                cam_state[cam_id]["confidence_pct"] = result.get("confidence_pct", 0.0)
                cam_state[cam_id]["metrics"] = result.get("metrics", {})
                if cam_id == "c3":
                    cam_state[cam_id]["heatmap_b64"] = result.get("heatmap_b64")

            except Exception as e:
                print(f"[{cam_id}] frame error: {e}")

            # Pace loop to avoid spinning at 100% CPU between YOLO calls
            elapsed = time.time() - t0
            sleep = max(0.01, (1.0 / fps_cap) * skip_n - elapsed)
            time.sleep(sleep)

        cap.release()

    cam_state[cam_id]["active"] = False


# ---------------------------------------------------------------------------
# Payload builder
# ---------------------------------------------------------------------------


def _build_payload() -> dict:
    c1 = cam_state["c1"]
    c2 = cam_state["c2"]
    c3 = cam_state["c3"]
    c4 = cam_state["c4"]
    m1 = c1.get("metrics", {})
    m2 = c2.get("metrics", {})
    m3 = c3.get("metrics", {})
    m4 = c4.get("metrics", {})

    people_inside = max(0, m2.get("count_in", 0) - m4.get("count_in", 0))
    breach_count = m3.get("breach_count", 0)
    alerts = {
        "critical": breach_count,
        "high": 1 if m3.get("conflict") else 0,
        "med": 1 if (m3.get("stagnant_count", 0) > 5) else 0,
        "low": 0,
    }

    return {
        "ts": time.time(),
        "cameras": {
            "c1": {
                "active": c1["active"],
                "frame_b64": c1["frame_b64"],
                "confidence_pct": c1["confidence_pct"],
                "total_in": m1.get("count_in", 0),
                "total_out": m1.get("count_out", 0),
                "rate_in": m1.get("rate_in_per_min", 0),
                "type_counts": m1.get("type_counts", {}),
                "plate_log": m1.get("plate_log", []),
            },
            "c2": {
                "active": c2["active"],
                "frame_b64": c2["frame_b64"],
                "confidence_pct": c2["confidence_pct"],
                "total_in": m2.get("count_in", 0),
                "rate_in": m2.get("rate_in_per_min", 0),
                "vehicles": sum(m2.get("type_counts", {}).values()),
                "plate_log": m2.get("plate_log", []),
            },
            "c3": {
                "active": c3["active"],
                "frame_b64": c3["frame_b64"],
                "heatmap_b64": c3.get("heatmap_b64"),
                "confidence_pct": c3["confidence_pct"],
                "count": m3.get("people_in_zone", 0),
                "density": m3.get("density", 0.0),
                "los_label": m3.get("los_label", "A · Free Flow"),
                "los_color": m3.get("los_color", "#16A34A"),
                "velocity": m3.get("avg_velocity_mps", 0.0),
                "stagnant": m3.get("stagnant_count", 0),
                "turbulence": m3.get("turbulence_pct", 0.0),
                "utilization": m3.get("utilization_pct", 0.0),
                "in_rate": m3.get("in_rate", 0),
                "out_rate": m3.get("out_rate", 0),
                "conflict": m3.get("conflict", False),
                "breach_count": m3.get("breach_count", 0),
                "breach_log": m3.get("breach_log", []),
                "grid_counts": m3.get("grid_counts", []),
                "trend_density": m3.get("trend_density", []),
                "trend_time": m3.get("trend_time", []),
            },
            "c4": {
                "active": c4["active"],
                "frame_b64": c4["frame_b64"],
                "confidence_pct": c4["confidence_pct"],
                "total_out": m4.get("count_in", 0),
                "rate_out": m4.get("rate_in_per_min", 0),
            },
        },
        "summary": {
            "people_inside": people_inside,
            "total_vehicles": m1.get("count_in", 0)
            + sum(m2.get("type_counts", {}).values()),
            "alerts": alerts,
            "confidence_avg": round(
                sum(s["confidence_pct"] for s in cam_state.values())
                / max(sum(1 for s in cam_state.values() if s["active"]), 1),
                1,
            ),
        },
    }
