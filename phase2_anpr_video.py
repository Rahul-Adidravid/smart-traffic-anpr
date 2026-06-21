"""
PHASE 2 (VIDEO): Full inference video showing everything together:
  - Vehicle detection box + track ID
  - License plate box
  - Plate number text overlaid on the video
Also saves plates.csv.

Improvements over the basic version:
  - Plate crop is upscaled + grayscaled before OCR (better reads)
  - Confidence filtering (drops garbage reads)
  - Keeps the BEST plate per vehicle ID (stable text on screen)

Usage:  python phase2_anpr_video.py
Output: output_anpr.mp4  +  plates.csv
"""

import cv2
import csv
import torch
import easyocr
from ultralytics import YOLO

device = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"Using device: {device}")

coco_model  = YOLO("yolov8n.pt")
plate_model = YOLO("license_plate_detector.pt")
reader      = easyocr.Reader(["en"], gpu=False)

VEHICLE_CLASSES = [2, 3, 5, 7]
OCR_MIN_CONF    = 0.4          # ignore weak OCR reads

# best plate per vehicle id -> (text, confidence)
best_plate = {}


def ocr_plate(plate_crop):
    """Preprocess + OCR a plate crop. Returns (text, conf)."""
    if plate_crop is None or plate_crop.size == 0:
        return "", 0.0
    # preprocess: upscale 2x + grayscale -> better OCR
    plate_crop = cv2.resize(plate_crop, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2GRAY)
    best_text, best_conf = "", 0.0
    for _, text, conf in reader.readtext(gray):
        if conf > best_conf:
            best_text = "".join(ch for ch in text.upper() if ch.isalnum())
            best_conf = conf
    return best_text, best_conf


cap = cv2.VideoCapture("traffic.mp4")
w   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = int(cap.get(cv2.CAP_PROP_FPS)) or 25
out = cv2.VideoWriter("output_anpr.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

frame_no = 0
while True:
    ok, frame = cap.read()
    if not ok:
        break
    frame_no += 1

    results = coco_model.track(
        frame, persist=True, classes=VEHICLE_CLASSES,
        tracker="bytetrack.yaml", device=device, verbose=False
    )
    if results[0].boxes.id is not None:
        boxes = results[0].boxes.xyxy.cpu().numpy()
        ids   = results[0].boxes.id.cpu().numpy().astype(int)

        for (x1, y1, x2, y2), tid in zip(boxes, ids):
            x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))
            tid = int(tid)

            # draw VEHICLE box (green)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

            # find plate inside the vehicle box
            vehicle_crop = frame[y1:y2, x1:x2]
            if vehicle_crop.size > 0:
                pres = plate_model(vehicle_crop, device=device, verbose=False)[0]
                for pb in pres.boxes.xyxy.cpu().numpy():
                    px1, py1, px2, py2 = map(int, pb)
                    # plate coords in the FULL frame
                    fx1, fy1, fx2, fy2 = x1 + px1, y1 + py1, x1 + px2, y1 + py2
                    # draw PLATE box (blue)
                    cv2.rectangle(frame, (fx1, fy1), (fx2, fy2), (255, 0, 0), 2)

                    # OCR the plate crop
                    plate_crop = frame[fy1:fy2, fx1:fx2]
                    text, conf = ocr_plate(plate_crop)
                    if text and conf >= OCR_MIN_CONF:
                        # keep best read per vehicle id
                        if conf > best_plate.get(tid, ("", 0.0))[1]:
                            best_plate[tid] = (text, conf)

            # label: ID + best plate text so far
            plate_text = best_plate.get(tid, ("", 0.0))[0]
            label = f"ID:{tid}  {plate_text}"
            cv2.putText(frame, label, (x1, y1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    out.write(frame)

cap.release()
out.release()

with open("plates.csv", "w", newline="") as f:
    wr = csv.writer(f)
    wr.writerow(["vehicle_id", "plate", "confidence"])
    for tid, (text, conf) in sorted(best_plate.items()):
        wr.writerow([tid, text, round(conf, 2)])

print(f"Done. Annotated video: output_anpr.mp4 | Plates read: {len(best_plate)} (plates.csv)")
