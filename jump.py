import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter, find_peaks
import json
import tempfile
from fastapi import APIRouter, UploadFile, File, Query
from fastapi.responses import FileResponse
import os
import uuid

# Create a router (not a full app here)
router = APIRouter()

# ===============================
# Core Functions
# ===============================
GRAVITY = 9.80665
mp_pose = mp.solutions.pose

def extract_pelvis_signal(video_path):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    ys = []

    pose = mp_pose.Pose(static_image_mode=False, model_complexity=1,
                        min_detection_confidence=0.5)

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(image_rgb)
        pelvis_y = np.nan
        if results.pose_landmarks:
            lm = results.pose_landmarks.landmark
            lh, rh = lm[23], lm[24]
            pelvis_y = (lh.y + rh.y) / 2
        ys.append(pelvis_y)

    cap.release()
    pose.close()
    return np.array(ys), int(fps), (width, height)

def preprocess(y):
    nans = np.isnan(y)
    if nans.any():
        notnan = np.where(~nans)[0]
        y[nans] = np.interp(np.where(nans)[0], notnan, y[notnan])
    return savgol_filter(y, 31, 3)

def detect_candidates(y_smooth):
    inv = -y_smooth
    peaks, _ = find_peaks(inv, prominence=0.01, distance=10)
    return peaks

def find_takeoff_landing(y_smooth, apex, baseline, fps):
    n = len(y_smooth)
    takeoff, landing = None, None
    for i in range(apex-1, max(0, apex-int(0.6*fps)), -1):
        if y_smooth[i] > baseline and y_smooth[i+1] <= baseline:
            takeoff = i+1
            break
    for i in range(apex+1, min(n-1, apex+int(0.6*fps))):
        if y_smooth[i] > baseline and y_smooth[i-1] <= baseline:
            landing = i
            break
    return takeoff, landing

def compute_JH(tof):
    return GRAVITY * (tof**2) / 8.0

def strength_category(jh):
    if jh < 0.25: return "Low"
    elif jh < 0.40: return "Moderate"
    else: return "High"

# ===============================
# API Endpoint
# ===============================
@router.post("/analyze")
async def analyze_jump(video: UploadFile = File(...)):
    tmpdir = tempfile.mkdtemp()
    input_path = os.path.join(tmpdir, f"{uuid.uuid4()}_{video.filename}")
    with open(input_path, "wb") as f:
        f.write(await video.read())

    output_csv = os.path.join(tmpdir, "jump_results.csv")
    output_json = os.path.join(tmpdir, "jump_results.json")
    output_video = os.path.join(tmpdir, "annotated_output.mp4")

    # Run analysis
    ys, fps, frame_size = extract_pelvis_signal(input_path)
    y_smooth = preprocess(ys)
    baseline = np.median(sorted(y_smooth)[-int(0.1*len(y_smooth)):])
    apices = detect_candidates(y_smooth)

    jumps = []
    for i, apex in enumerate(apices):
        takeoff, landing = find_takeoff_landing(y_smooth, apex, baseline, fps)
        if takeoff is None or landing is None:
            continue
        tof = (landing - takeoff) / fps
        if 0.1 < tof < 1.5:
            jh = compute_JH(tof)
            jumps.append({
                "id": len(jumps)+1,
                "takeoff_frame": int(takeoff),
                "apex_frame": int(apex),
                "landing_frame": int(landing),
                "time_of_flight_s": float(tof),
                "jump_height_m": float(jh),
                "strength": strength_category(jh)
            })

    # Save CSV
    pd.DataFrame(jumps).to_csv(output_csv, index=False)

    # Save JSON summary
    summary, results = {}, {}
    if jumps:
        avg_jh = float(np.mean([j["jump_height_m"] for j in jumps]))
        avg_tof = float(np.mean([j["time_of_flight_s"] for j in jumps]))
        best_jump = max(jumps, key=lambda x: x["jump_height_m"])
        summary = {
            "total_jumps": len(jumps),
            "average_jump_height_m": avg_jh,
            "average_time_of_flight_s": avg_tof,
            "best_jump_height_m": float(best_jump["jump_height_m"]),
            "best_jump_id": best_jump["id"]
        }
        results = {"summary": summary, "jumps": jumps}
        with open(output_json, "w") as f:
            json.dump(results, f, indent=2)

    # Annotated video
    cap = cv2.VideoCapture(input_path)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_video, fourcc, fps, frame_size)
    idx = 0
    jump_map = {j["apex_frame"]: j for j in jumps}
    while True:
        ret, frame = cap.read()
        if not ret: break
        cv2.putText(frame, f"Total Jumps: {len([jj for jj in jumps if jj['apex_frame'] <= idx])}",
                    (20,40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,255), 2)
        if idx in jump_map:
            j = jump_map[idx]
            text = f"Jump#{j['id']} H:{j['jump_height_m']:.2f}m ToF:{j['time_of_flight_s']:.2f}s {j['strength']}"
            cv2.putText(frame, text, (20,80), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
        out.write(frame)
        idx += 1
    cap.release()
    out.release()

    # Inline JSON response for frontend
    return {
        "summary": summary,
        "jumps": jumps,
        "csv_download_url": f"/jumps/download/csv?path={output_csv}",
        "video_download_url": f"/jumps/download/video?path={output_video}"
    }

# ===============================
# Download endpoints (scoped to router)
# ===============================
@router.get("/download/csv")
def download_csv(path: str = Query(..., description="Path to CSV file")):
    return FileResponse(path, media_type="text/csv", filename="jump_results.csv")

@router.get("/download/video")
def download_video(path: str = Query(..., description="Path to MP4 file")):
    return FileResponse(path, media_type="video/mp4", filename="annotated_output.mp4")
