# 🚗 Vehicle Detection, Tracking & ANPR (Automatic Number Plate Recognition)

A real-time computer vision system that **detects vehicles, tracks them across frames, locates their number plates, and reads the plate text** from traffic video. Built for smart-city / traffic-analytics use cases.

> Part of an ongoing Smart Traffic Monitoring system. Speed estimation and traffic-violation detection are on the roadmap (see below).

---

## 🎬 Demo

![demo](demo.gif)

*The system draws a box + unique ID on each vehicle, locates the number plate, and overlays the recognized plate number.*

---

## ✨ Features
- **Vehicle detection** — cars, buses, trucks, motorcycles (YOLOv8)
- **Multi-object tracking** — each vehicle gets a stable unique ID (ByteTrack)
- **Unique vehicle counting** — no double counting
- **License plate detection** — custom YOLOv8 plate model
- **Plate recognition (OCR)** — reads plate text (EasyOCR) with image preprocessing
- **Annotated output video** + **CSV export** of plate numbers per vehicle

---

## 🧠 How It Works (pipeline)

```
Video frame
   ↓
[1] Vehicle Detection      (YOLOv8, COCO pretrained)
   ↓
[2] Vehicle Tracking       (ByteTrack → unique ID per vehicle)
   ↓
[3] Plate Detection        (custom YOLOv8 plate model, inside each vehicle box)
   ↓
[4] Plate Recognition      (preprocess + EasyOCR → plate text)
   ↓
[5] Annotate video + log plates to CSV
```

**Key design choices**
- `model.track()` combines detection + tracking so each vehicle keeps the same ID across frames.
- The plate is detected *inside* each vehicle box, then cropped, upscaled and grayscaled before OCR for cleaner reads.
- The **best (highest-confidence) plate read per vehicle ID** is kept, so the displayed plate is stable.

---

## 🛠️ Tech Stack
`Python` · `YOLOv8 (Ultralytics)` · `ByteTrack` · `OpenCV` · `EasyOCR` · `PyTorch`

Runs on GPU (CUDA), Apple Silicon (MPS), or CPU — device is auto-detected.

---

## 📁 Project Structure
```
smart-traffic-anpr/
├── phase1_detect_track.py     # vehicle detection + tracking + counting
├── phase2_anpr.py             # ANPR → saves plates to CSV
├── phase2_anpr_video.py       # full inference VIDEO (box + ID + plate + text)
├── license_plate_detector.pt  # custom YOLOv8 license-plate model
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation

```bash
git clone https://github.com/Rahul-Adidravid/automatic-number-plate-detection-using-yolov8.git
cd automatic-number-plate-detection-using-yolov8

python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Add a traffic video named `traffic.mp4` in the folder.
(The vehicle model `yolov8n.pt` downloads automatically on first run.)

---

## ▶️ How to Run

**1. Vehicle detection + tracking + count**
```bash
python phase1_detect_track.py
# → output_phase1.mp4
```

**2. ANPR → plate numbers to CSV**
```bash
python phase2_anpr.py
# → plates.csv  (vehicle_id, plate, confidence)
```

**3. Full inference video (box + ID + plate + text overlaid)**
```bash
python phase2_anpr_video.py
# → output_anpr.mp4 + plates.csv
```

---

## 📊 Output
- **Annotated video** — vehicles boxed + tracked with IDs + plate boxes + recognized plate numbers
- **plates.csv** — each detected vehicle with its best-read plate number and confidence

---

## 🗺️ Roadmap
- [x] Vehicle detection + tracking + counting
- [x] License plate detection + OCR (ANPR)
- [ ] Speed estimation (reference-line method)
- [ ] Violation detection (speeding, wrong-way)
- [ ] Analytics dashboard + Docker deployment

---

## 🔒 Privacy Note
For real deployments, license plates and faces should be anonymized/blurred in stored output, in line with data-protection regulations (e.g., UAE PDPL).

---

## 👤 Author
**Rahul Adidravid** — Computer Vision / AI Engineer
📧 dravidrahul734@gmail.com · 🔗 [LinkedIn](https://linkedin.com/in/rahul-adidravid)
