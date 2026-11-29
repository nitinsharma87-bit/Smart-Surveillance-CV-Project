# AI-Powered Smart Surveillance and Object Detection System

A Computer Vision project that combines image processing, segmentation, feature extraction, face detection, YOLO object detection, motion detection, tracking and OCR into **one integrated application** with a live dashboard.

**Course:** Computer Vision | **University:** Sanskriti University
**Developed by:** Nitin Sharma
**Group members:** _(add names and enrollment numbers)_
**Guide / Faculty:** _(add name)_

---

## 1. Features

| # | Requirement | Implementation | File |
|---|---|---|---|
| 1 | Image processing | Load, resize, grayscale, CLAHE contrast enhancement, Gaussian denoise, histogram equalization | `modules/preprocessing.py` |
| 2 | Image segmentation | Canny and Sobel edges, Otsu and adaptive thresholding, contour-based object segmentation, KMeans colour segmentation | `modules/segmentation.py` |
| 3 | Feature extraction | HOG descriptor (scikit-image), HOG + SVM pedestrian detector (OpenCV), ORB keypoints | `modules/features.py` |
| 4 | Face detection | Viola-Jones with Haar Cascade Classifier | `modules/face_detection.py` |
| 5 | Object detection | Multi-object detection and classification with Ultralytics YOLOv8 | `modules/yolo_detector.py` |
| 6 | Motion detection | MOG2 background subtraction + Farneback dense optical flow | `modules/motion.py` |
| 7 | Object tracking | YOLO + ByteTrack persistent IDs, motion trails, from-scratch centroid tracker | `modules/tracking.py` |
| 8 | OCR | Tesseract with preprocessing (upscale, blur, Otsu) on images and video frames | `modules/ocr.py` |
| 9 | Dashboard | Streamlit app, annotated frames, stage views, Matplotlib charts, CSV log | `app.py`, `modules/visualization.py` |

**Smart surveillance extras:** motion alerts, restricted-zone intrusion alert (person inside a zone), per-frame CSV logging, FPS display.

## 2. Project Structure

```
smart_surveillance/
├── app.py                 # Streamlit dashboard (main application)
├── main_cli.py            # Command-line runner (image / video / webcam)
├── pipeline.py            # Integrates all 9 modules into one pipeline
├── generate_sample.py     # Creates a test image and video (no download needed)
├── requirements.txt
├── modules/
│   ├── preprocessing.py   ├── segmentation.py   ├── features.py
│   ├── face_detection.py  ├── yolo_detector.py  ├── motion.py
│   ├── tracking.py        ├── ocr.py            └── visualization.py
├── notebooks/colab_demo.ipynb   # Step-by-step demo for Google Colab
├── samples/               # put your test images / videos here
└── outputs/               # results, annotated video, detections_log.csv
```

## 3. Installation

### Step 1 - Python
Python 3.9 - 3.11 recommended.

```bash
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Linux / macOS
pip install -r requirements.txt
```

### Step 2 - Install Tesseract OCR (separate program)

- **Windows:** install from https://github.com/UB-Mannheim/tesseract/wiki, then set the path:
  `set TESSERACT_CMD=C:\Program Files\Tesseract-OCR\tesseract.exe`
- **Ubuntu / Colab:** `sudo apt install tesseract-ocr`
- **macOS:** `brew install tesseract`

If Tesseract is missing the project still runs; only the OCR module is skipped.

### Step 3 - YOLO weights
`yolov8n.pt` is downloaded automatically on the first run (internet needed once).

## 4. How to Run

**Dashboard (recommended for the demo)**
```bash
python generate_sample.py          # optional: creates samples/demo.mp4
streamlit run app.py
```
Choose *Image*, *Video file* or *Webcam* in the sidebar and toggle any module on or off.

**Command line**
```bash
python main_cli.py --source samples/demo.mp4 --show     # video, press q to quit
python main_cli.py --source 0 --show                    # webcam
python main_cli.py --source samples/sample_image.jpg    # single image
python main_cli.py --source samples/demo.mp4 --no-yolo  # skip YOLO if the PC is slow
```
Outputs are saved in `outputs/` (`result.mp4`, `result.jpg`, `detections_log.csv`).

**Google Colab:** upload the folder, open `notebooks/colab_demo.ipynb`, run all cells.
(Use `cv2_imshow` in Colab; `cv2.imshow` does not work there.)

## 5. How the Pipeline Works

```
Frame -> Resize -> CLAHE -> Grayscale
      -> Edges / Threshold -> HOG
      -> Haar faces
      -> YOLO + ByteTrack (objects, IDs, trails)
      -> MOG2 motion + optical flow
      -> OCR (every N frames)
      -> Alerts (motion, intrusion) -> Annotated frame -> Dashboard + CSV log
```

## 6. Algorithm Summary (for viva)

- **CLAHE:** histogram equalization on small tiles with a clip limit, so contrast improves locally without amplifying noise.
- **Canny:** Gaussian blur, gradients, non-maximum suppression, double threshold, hysteresis.
- **Otsu:** picks the threshold that minimizes intra-class variance of the histogram.
- **HOG:** image gradients are binned into orientation histograms per cell (8x8), normalized over blocks (16x16), concatenated into one feature vector; it works well with a linear SVM.
- **Viola-Jones:** Haar-like features, integral image for fast sums, AdaBoost selects the best features, and a cascade rejects non-faces early.
- **YOLO:** a single network pass divides the image into a grid and predicts boxes, confidence and class together; non-maximum suppression (IoU) removes duplicates.
- **MOG2:** models each pixel as a mixture of Gaussians; pixels that don't fit the background model are foreground. Shadows are marked 127 and removed.
- **Optical flow (Farneback):** estimates a dense per-pixel motion vector between two frames (polynomial expansion); shown as hue = direction, brightness = speed.
- **ByteTrack:** associates detections across frames using IoU and a Kalman filter, including low-confidence boxes, so IDs stay stable.
- **Tesseract OCR:** line and word segmentation followed by an LSTM recognizer; preprocessing (upscale, binarize) greatly improves accuracy.

## 7. Customization

- Restricted zone: in `pipeline.py` set `Config(zone=(0.5, 0.2, 1.0, 1.0))` (fractions of width and height).
- Larger YOLO model: `Config(yolo_weights="yolov8s.pt")`.
- OCR frequency: `Config(ocr_every=60)`.

## 8. Troubleshooting

| Problem | Fix |
|---|---|
| `TesseractNotFoundError` / OCR empty | Install Tesseract and set `TESSERACT_CMD` (see Installation) |
| Very slow video | Use `--no-yolo`, lower `--width 480`, or use `yolov8n.pt` |
| Webcam not opening | Try `--source 1`, close other apps using the camera |
| `cv2.imshow` error in Colab | Use `cv2_imshow` from `google.colab.patches` |
| No faces detected | Haar works best on frontal, well-lit faces of at least 40x40 px |
| YOLO weights fail to download | Check internet, or download `yolov8n.pt` manually into the project folder |

## 9. Deliverables Checklist

- [ ] Source code (this folder)
- [ ] Output screenshots and videos in `outputs/`
- [ ] Project report / documentation
- [ ] Final demo and viva preparation

## 10. Tech Stack

Python, OpenCV, NumPy, Matplotlib, Scikit-learn, scikit-image, Ultralytics YOLO, Haar Cascade, Tesseract OCR, Streamlit.
