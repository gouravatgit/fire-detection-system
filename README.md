<div align="center">

<img src="https://img.shields.io/badge/Python-3.10-3776AB?style=for-the-badge&logo=python&logoColor=white"/>
<img src="https://img.shields.io/badge/TensorFlow-2.21-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white"/>
<img src="https://img.shields.io/badge/OpenCV-4.11-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white"/>
<img src="https://img.shields.io/badge/EfficientNetB4-ImageNet_Fine--tuned-E25822?style=for-the-badge"/>
<img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge"/>

# 🔥 Fire Detection System

### Real-time fire detection using EfficientNetB4 deep learning + HSV color-based ROI localization

*A high-accuracy, low-latency fire detection pipeline that runs directly from your webcam.*

---

</div>

## ✨ Overview

This project implements a **production-grade fire detection system** that combines two complementary techniques:

| Technique | Role |
|---|---|
| **EfficientNetB4** (fine-tuned on fire images) | Global frame classification — *Is there fire in this frame?* |
| **HSV Color Masking** | Region-level localization — *Where is the fire?* |
| **Temporal Smoothing** | Rolling confidence averaging over 5 frames to eliminate false flickers |

The result is a fast, robust system with a **premium HUD overlay** showing real-time FPS, a confidence meter, fire alerts, and highlighted bounding boxes around detected flame regions.

---

## 🎯 Key Features

- 🧠 **EfficientNetB4 Deep Learning** — ImageNet pretrained, fine-tuned on a custom fire dataset with 2-phase training
- 🎯 **ROI-Level Detection** — Bounding boxes drawn on exact fire regions via HSV masking
- 📊 **Live HUD Overlay** — FPS counter, confidence meter, flashing red alert border, region scores
- ⏱️ **Temporal Smoothing** — 5-frame rolling average to prevent jitter and false positives
- 🛡️ **Graceful Fallback** — Auto-loads lightweight CNN (`fire_detection_model_v2.keras`) if main model unavailable
- 💾 **Screenshot Capture** — Press `S` to save a timestamped screenshot to the `captures/` folder
- ⚡ **Memory Optimized** — Low-resolution pipeline (320×240), TF memory growth, minimal CPU/RAM footprint

---

## 🏗️ Architecture

```
Webcam Frame (320×240)
        │
        ▼
┌───────────────────────┐
│  EfficientNetB4       │  ← Global frame classification
│  (Fire/No Fire)       │    Preprocess: 224×224 RGB
│  Confidence: 0.0–1.0  │
└───────────┬───────────┘
            │  confidence > 56% (threshold × 0.7)?
            ▼
┌───────────────────────┐
│  HSV Color Masking    │  ← Hue range: 0°–20°, 160°–180°
│  ROI Extraction       │    Morphological open/close to clean noise
│  Box Merging (IoU)    │    IoU box merger to reduce overlaps
└───────────┬───────────┘
            │  ROI confidence > 80%?
            ▼
┌───────────────────────┐
│  Temporal Smoothing   │  ← 5-frame rolling window
│  Fire Vote Buffer     │    Confirmed if fire in ≥ 3 of last 5 frames
└───────────┬───────────┘
            ▼
┌───────────────────────┐
│  Premium HUD Overlay  │  ← Draw boxes, FPS, confidence bar, alert
└───────────────────────┘
```

---

## 📦 Requirements

| Requirement | Version |
|---|---|
| Python | **3.10 only** (not 3.9, not 3.11+) |
| TensorFlow | 2.21 |
| OpenCV | 4.11 |
| NumPy | 2.2.6 |
| Webcam | Any USB or built-in camera |

> **⚠️ Note**: Python 3.10 is required. The script will refuse to run on other versions.

---

## 🚀 Quick Start

### 1. Clone the Repository

```bash
git clone https://github.com/gouravatgit/fire-detection-system.git
cd fire-detection-system
```

### 2. Set Up Python 3.10 Virtual Environment

```bash
# Create venv with Python 3.10
py -3.10 -m venv venv310

# Activate it
venv310\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 3. Download Model Weights

The trained EfficientNetB4 model (`fire_efficientnet.keras`, ~132 MB) is **not included** in the repository due to GitHub file size limits.

- **Option A**: Train the model yourself using `train_efficientnet.py` (requires the fire dataset)
- **Option B**: Download the pre-trained model and place it in the project root

The lightweight fallback model (`fire_detection_model_v2.keras`, ~2.7 MB) is included in the repository.

### 4. Run the Detector

**Recommended (Windows):**
```bash
# Double-click run.bat  OR  run from terminal:
run.bat
```

**Manual:**
```bash
venv310\Scripts\python.exe fire_detector.py
```

---

## 🎮 Controls

| Key | Action |
|---|---|
| `Q` | Quit the application |
| `S` | Save a timestamped screenshot to `captures/` |

---

## 🏋️ Training Your Own Model

If you have a fire dataset, you can train the EfficientNetB4 model:

```bash
# Ensure dataset is structured as:
# fire dataset/archive/fire_dataset/
#   ├── fire_images/
#   └── non_fire_images/

python train_efficientnet.py
```

**Training uses a 2-phase approach:**

| Phase | Details |
|---|---|
| **Phase 1** (5 epochs) | Backbone frozen — trains classifier head only with Adam lr=1e-3 |
| **Phase 2** (up to 20 epochs) | Top 60 EfficientNetB4 layers unfrozen — fine-tuning with Adam lr=1e-5 |

Features: data augmentation (flip, brightness, contrast, saturation, hue), class weight balancing, EarlyStopping, ReduceLROnPlateau, ModelCheckpoint.

---

## 📁 Project Structure

```
fire-detection-system/
│
├── fire_detector.py          # Main detection script (EfficientNetB4 + HUD)
├── train_efficientnet.py     # EfficientNetB4 training pipeline (2-phase)
├── model.py                  # Lightweight CNN model definition
├── train_model.py            # Training script for lightweight CNN
├── test_yolo.py              # YOLOv8 integration test
├── run.bat                   # Windows launcher (uses venv310)
│
├── fire_detection_model_v2.keras  # Trained lightweight CNN (fallback, ~2.7 MB)
├── fire_detection_model.h5        # Legacy model (h5 format)
│
├── requirements.txt          # Python dependencies
├── README.md                 # This file
└── .gitignore
```

---

## ⚙️ Configuration

Key parameters in `fire_detector.py` you can tune:

```python
CONF_THRESHOLD  = 0.80   # Minimum confidence to trigger fire alert (0.0–1.0)
CAM_WIDTH       = 320    # Webcam resolution width (lower = faster)
CAM_HEIGHT      = 240    # Webcam resolution height
SMOOTH_WINDOW   = 5      # Frames to average confidence over
FIRE_VOTE_MIN   = 3      # Minimum fire detections in window to confirm
```

---

## 🔬 How Accuracy Works

The system uses a **two-pass classification strategy**:

1. **Cheap global check**: Full frame fed to EfficientNetB4. If confidence is below 56%, skip ROI pass.
2. **Expensive ROI check**: HSV masking finds candidate fire regions. Each region is independently classified.
3. **Temporal gate**: A fire alert only shows if confirmed in ≥ 3 of the last 5 frames.

This dramatically reduces false positives (e.g., red objects, sunlight) while maintaining real-time performance.

---

## 📊 Performance Notes

| Condition | Expected FPS |
|---|---|
| CPU only, 320×240 | 10–20 FPS |
| With GPU | 30+ FPS |
| Inference every 2nd frame (`skip=2`) | Near real-time |

---

## 🤝 Contributing

Contributions are welcome! Feel free to open issues or pull requests for:
- Better fire datasets
- Model performance improvements
- Additional alert mechanisms (sound, email, SMS)
- Mobile or edge device support

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

<div align="center">

Made with ❤️ and 🔥 &nbsp;|&nbsp; [@gouravatgit](https://github.com/gouravatgit)

</div>
