"""
PHASE 1: Vehicle Detection + Tracking + Counting
Run this FIRST. It detects vehicles, tracks them with ByteTrack,
counts unique vehicles, and saves an annotated video.
Mac-ready: auto-uses Apple Silicon (MPS) or CPU.

Usage:  python phase1_detect_track.py
Input:  traffic.mp4   (put a traffic video in this folder)
Output: output_phase1.mp4
"""

import cv2
import torch
from ultralytics import YOLO

# --- auto device (Apple Silicon MPS / CPU) ---
device = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"Using device: {device}")

# --- pretrained YOLOv8 (already knows vehicle classes from COCO) ---
model = YOLO("yolov8n.pt")          # n = fastest. use yolov8s.pt for better accuracy
VEHICLE_CLASSES = [2, 3, 5, 7]      # COCO: car, motorcycle, bus, truck

# --- video in/out ---
cap = cv2.VideoCapture("traffic.mp4")
w   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = int(cap.get(cv2.CAP_PROP_FPS)) or 25
out = cv2.VideoWriter("output_phase1.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

vehicle_ids = set()

while True:
    ok, frame = cap.read()
    if not ok:
        break

    # track() keeps IDs across frames using ByteTrack
    results = model.track(
        frame, persist=True, classes=VEHICLE_CLASSES,
        tracker="bytetrack.yaml", device=device, verbose=False
    )

    if results[0].boxes.id is not None:
        boxes = results[0].boxes.xyxy.cpu().numpy()
        ids   = results[0].boxes.id.cpu().numpy().astype(int)
        for (x1, y1, x2, y2), tid in zip(boxes, ids):
            x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))
            vehicle_ids.add(int(tid))
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"ID:{tid}", (x1, y1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    cv2.putText(frame, f"Total Vehicles: {len(vehicle_ids)}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
    out.write(frame)

cap.release()
out.release()
print(f"Done. Output saved to output_phase1.mp4. Total unique vehicles: {len(vehicle_ids)}")
