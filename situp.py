import cv2
import mediapipe as mp
import numpy as np
import csv, json, os
from tqdm import tqdm
from scipy.signal import find_peaks, savgol_filter
from fastapi import APIRouter, UploadFile, File
from fastapi.responses import FileResponse, JSONResponse

router = APIRouter()

# ------------------------
# Utility functions
# ------------------------
def angle_at_point(p1, p2, p3):
    a, b, c = np.array(p1), np.array(p2), np.array(p3)
    v1, v2 = a - b, c - b
    denom = (np.linalg.norm(v1) * np.linalg.norm(v2)) + 1e-8
    cosang = np.dot(v1, v2) / denom
    cosang = np.clip(cosang, -1.0, 1.0)
    return np.degrees(np.arccos(cosang))

def midpoint(p_left, p_right):
    return ((p_left[0] + p_right[0]) / 2, (p_left[1] + p_right[1]) / 2)

# ------------------------
# Core Processing
# ------------------------
def extract_angles(input_path):
    cap = cv2.VideoCapture(input_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

    mp_pose = mp.solutions.pose
    pose = mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)

    hip_angles, frames = [], []

    for _ in range(total_frames):
        ret, frame = cap.read()
        if not ret: break
        results = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        angle = None
        if results.pose_landmarks:
            lm = results.pose_landmarks.landmark
            def to_px(pt): return (pt.x*W, pt.y*H)
            shoulder = midpoint(to_px(lm[11]), to_px(lm[12]))
            hip = midpoint(to_px(lm[23]), to_px(lm[24]))
            knee = midpoint(to_px(lm[25]), to_px(lm[26]))
            angle = angle_at_point(shoulder, hip, knee)

        hip_angles.append(angle if angle else np.nan)
        frames.append(frame)

    cap.release(); pose.close()
    return np.array(hip_angles), frames, fps, (W,H)

def detect_reps(hip_angles, smooth_window=21, poly_order=3, min_peak_distance=20):
    valid_idx = ~np.isnan(hip_angles)
    hip_angles[~valid_idx] = np.interp(np.flatnonzero(~valid_idx),
                                       np.flatnonzero(valid_idx),
                                       hip_angles[valid_idx])
    smooth = savgol_filter(hip_angles, smooth_window, poly_order)

    peaks, _ = find_peaks(smooth, distance=min_peak_distance)
    valleys, _ = find_peaks(-smooth, distance=min_peak_distance)

    reps, vi, pi = 0, 0, 0
    transitions = []
    while vi < len(valleys) and pi < len(peaks):
        if valleys[vi] < peaks[pi]:
            reps += 1
            transitions.append((valleys[vi], peaks[pi], reps))
            vi += 1; pi += 1
        else:
            pi += 1
    return smooth, transitions, reps

def make_output_video(frames, smooth, transitions, fps, size, out_path="output.mp4"):
    W,H = size
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out_vid = cv2.VideoWriter(out_path, fourcc, fps, (W,H))

    rep_count, next_transition = 0, 0
    transition_frames = [t[1] for t in transitions]

    for i, frame in enumerate(frames):
        if i in transition_frames:
            rep_count = transitions[next_transition][2]
            next_transition += 1

        cv2.putText(frame, f"Hip Angle: {smooth[i]:.1f}", (10,30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1,(255,255,255),2)
        cv2.putText(frame, f"Sit-ups: {rep_count}", (10,70),
                    cv2.FONT_HERSHEY_SIMPLEX, 1,(0,255,0),2)
        out_vid.write(frame)

    out_vid.release()
    return out_path

# ------------------------
# API Route
# ------------------------
@router.post("/process")
async def process_situp(video: UploadFile = File(...)):
    # Save temp file
    input_path = f"temp_{video.filename}"
    with open(input_path, "wb") as f:
        f.write(await video.read())

    hip_angles, frames, fps, size = extract_angles(input_path)
    smooth, transitions, reps = detect_reps(hip_angles)

    # Outputs
    out_video = make_output_video(frames, smooth, transitions, fps, size, "output.mp4")

    # Save CSV
    csv_path = "results.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["frame","time_s","hip_angle","rep_count"])
        for i, ang in enumerate(smooth):
            writer.writerow([i, i/fps, ang, reps if i == len(smooth)-1 else ""])

    # Save JSON
    json_path = "results.json"
    rep_data = [{
        "rep_number": t[2],
        "start_frame": int(t[0]),
        "end_frame": int(t[1]),
        "min_angle": float(np.min(smooth[t[0]:t[1]+1])),
        "max_angle": float(np.max(smooth[t[0]:t[1]+1]))
    } for t in transitions]

    results = {
        "exercise": "situp",
        "summary": {
            "total_reps": reps,
            "duration_sec": len(smooth)/fps,
            "average_angle": float(np.nanmean(smooth)),
            "min_angle": float(np.nanmin(smooth)),
            "max_angle": float(np.nanmax(smooth))
        },
        "reps": rep_data
    }

    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)

    # Clean up input file
    os.remove(input_path)

    return {
        "summary": results["summary"],
        "reps": results["reps"],
        "csv_download_url": f"/situps/download/csv?path={csv_path}",
        "video_download_url": f"/situps/download/video?path={out_video}"
    }

# ------------------------
# Download endpoints
# ------------------------
@router.get("/download/csv")
def download_csv(path: str):
    return FileResponse(path, media_type="text/csv", filename="situp_results.csv")

@router.get("/download/video")
def download_video(path: str):
    return FileResponse(path, media_type="video/mp4", filename="situp_output.mp4")
