"""
PHASE 2: ANPR - read number plates for each tracked vehicle.
Builds on Phase 1: vehicle detect+track -> plate detect -> OCR -> save per vehicle.
Mac-ready (MPS/CPU).

NEEDS a license-plate detector model: license_plate_detector.pt
  - Download the pretrained one from the reference repo
    (computervisioneng/automatic-number-plate-recognition-python-yolov8), OR
  - Train your own YOLOv8 on a Roboflow "License Plate" dataset.

Usage:  python phase2_anpr.py
Output: annotated video + plates.csv (vehicle_id, plate, confidence)
"""

import cv2
import csv
import torch
import easyocr
from ultralytics import YOLO

device = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"Using device: {device}")

coco_model  = YOLO("yolov8n.pt")                 # vehicles
plate_model = YOLO("license_plate_detector.pt")  # plates (download/train)
reader      = easyocr.Reader(["en"], gpu=False)  # OCR (CPU; fine on Mac)

VEHICLE_CLASSES = [2, 3, 5, 7]


def read_plate(crop):
    """Return best (text, confidence) from a plate crop."""
    if crop is None or crop.size == 0:
        return "", 0.0
    best_text, best_conf = "", 0.0
    for _, text, conf in reader.readtext(crop):
        if conf > best_conf:
            best_text = "".join(ch for ch in text.upper() if ch.isalnum())
            best_conf = conf
    return best_text, best_conf


cap = cv2.VideoCapture("traffic.mp4")
plates = {}   # vehicle_id -> (plate_text, confidence)

while True:
    ok, frame = cap.read()
    if not ok:
        break

    results = coco_model.track(
        frame, persist=True, classes=VEHICLE_CLASSES,
        tracker="bytetrack.yaml", device=device, verbose=False
    )
    if results[0].boxes.id is None:
        continue

    boxes = results[0].boxes.xyxy.cpu().numpy()
    ids   = results[0].boxes.id.cpu().numpy().astype(int)

    for (x1, y1, x2, y2), tid in zip(boxes, ids):
        x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))
        vehicle_crop = frame[y1:y2, x1:x2]
        if vehicle_crop.size == 0:
            continue

        # find plate inside the vehicle box
        pres = plate_model(vehicle_crop, device=device, verbose=False)[0]
        for pb in pres.boxes.xyxy.cpu().numpy():
            px1, py1, px2, py2 = map(int, pb)
            plate_crop = vehicle_crop[py1:py2, px1:px2]
            text, conf = read_plate(plate_crop)
            # keep the best read per vehicle
            if text and conf > plates.get(int(tid), ("", 0.0))[1]:
                plates[int(tid)] = (text, conf)

cap.release()

with open("plates.csv", "w", newline="") as f:
    wr = csv.writer(f)
    wr.writerow(["vehicle_id", "plate", "confidence"])
    for tid, (text, conf) in sorted(plates.items()):
        wr.writerow([tid, text, round(conf, 2)])

print(f"Done. Read {len(plates)} plates. Saved to plates.csv")
