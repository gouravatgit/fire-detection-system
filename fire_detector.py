"""
Fire Detector — EfficientNetB4 + Color-based ROI Localization
─────────────────────────────────────────────────────────────
• Uses EfficientNetB4 (ImageNet → fire fine-tuned) for high-accuracy classification
• Uses HSV color masking to generate fire region bounding boxes
• Premium HUD: FPS, confidence meter, alert flashing, per-region scores
• Press 'q' to quit | Press 's' to save a screenshot
"""

# ─── Core imports (must come first) ─────────────────────────────────────────
import sys
import subprocess
from collections import deque

# ─── Python version guard ─────────────────────────────────────────────────────
if sys.version_info < (3, 9) or sys.version_info >= (3, 13):
    print("="*55)
    print("  ERROR: Wrong Python version detected!")
    print(f"  Current: Python {sys.version}")
    print("  Required: Python 3.10 (venv310)")
    print("")
    print("  FIX: Double-click 'run.bat' to launch correctly.")
    print("       Do NOT run fire_detector.py directly.")
    print("="*55)
    input("Press Enter to exit...")
    sys.exit(1)

# ─── Auto-install missing packages (safe) ────────────────────────────────────
REQUIRED = [
    ("cv2",         "opencv-python"),
    ("numpy",       "numpy"),
    ("tensorflow",  "tensorflow"),
]

for module, package in REQUIRED:
    try:
        __import__(module)
    except ImportError:
        print(f"[setup] Installing missing package: {package} ...")
        result = subprocess.run(
            [sys.executable, "-m", "pip", "install", package, "--quiet"],
            capture_output=True, text=True
        )
        if result.returncode == 0:
            print(f"[setup] {package} installed successfully.")
        else:
            print(f"[ERROR] Could not install {package}.")
            print(f"        {result.stderr.strip()}")
            print("        Run 'run.bat' to use the correct Python environment.")
            input("Press Enter to exit...")
            sys.exit(1)

# ─── Standard imports ────────────────────────────────────────────────────────
import cv2
import numpy as np
import tensorflow as tf
import time
import os
import gc
from datetime import datetime

# ─── Limit TensorFlow memory usage (prevents RAM exhaustion) ─────────────────
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'   # suppress verbose TF logs
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'  # disable oneDNN to save memory
try:
    for gpu in tf.config.list_physical_devices('GPU'):
        tf.config.experimental.set_memory_growth(gpu, True)
except Exception:
    pass  # no GPU, fine

# ─── Fix Windows terminal encoding (emoji / UTF-8 support) ───────────────────
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
sys.stderr.reconfigure(encoding='utf-8', errors='replace')

# ─── Config ─────────────────────────────────────────────────────────────────
MODEL_PATH      = "fire_efficientnet.keras"         # EfficientNetB4 (132 MB) — primary (most accurate)
FALLBACK_MODEL  = "fire_detection_model_v2.keras"   # Lightweight CNN (2.7 MB) — fallback
IMG_SIZE        = (224, 224)
CAM_WIDTH       = 320    # low res to save RAM
CAM_HEIGHT      = 240
CONF_THRESHOLD  = 0.80       # Raised threshold → fewer false positives
FONT            = cv2.FONT_HERSHEY_DUPLEX
CAPTURE_DIR     = "captures"

# ─── Temporal smoothing ───────────────────────────────────────────────────────
SMOOTH_WINDOW   = 5    # rolling frames to average confidence over
FIRE_VOTE_MIN   = 3    # fire confirmed only if detected in ≥ N of last SMOOTH_WINDOW frames

# ─── Colors (BGR) ────────────────────────────────────────────────────────────
RED     = (0, 0, 220)
ORANGE  = (0, 120, 255)
GREEN   = (60, 220, 60)
WHITE   = (255, 255, 255)
BLACK   = (0, 0, 0)
CYAN    = (255, 220, 0)
YELLOW  = (0, 220, 255)
GRAY    = (150, 150, 150)

# ─── HSV fire color range ─────────────────────────────────────────────────────
FIRE_LOWER1 = np.array([0,   120, 120])
FIRE_UPPER1 = np.array([20,  255, 255])
FIRE_LOWER2 = np.array([160, 120, 120])
FIRE_UPPER2 = np.array([180, 255, 255])

def load_model():
    """Load best available model."""
    for path, name in [(MODEL_PATH, "EfficientNetB4 fire-tuned"),
                       (FALLBACK_MODEL, "CNN (lightweight)")]:
        if os.path.exists(path):
            try:
                model = tf.keras.models.load_model(path)
                print(f"[OK] Loaded: {name}  ({path})")
                return model, name
            except Exception as e:
                print(f"[WARN] Failed to load {name}: {e}")
    print("[ERROR] No model found. Exiting.")
    sys.exit(1)


def preprocess_for_efficientnet(roi):
    """Prepare a BGR ROI for EfficientNetB4 inference."""
    rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, IMG_SIZE).astype(np.float32)
    preprocessed = tf.keras.applications.efficientnet.preprocess_input(resized)
    return np.expand_dims(preprocessed, axis=0)


def preprocess_legacy(frame):
    """Prepare for the old CNN model (64x64 normalised)."""
    resized = cv2.resize(frame, (64, 64)).astype(np.float32) / 255.0
    return np.expand_dims(resized, axis=0)


def get_fire_regions(frame):
    """
    Return candidate bounding boxes using HSV fire-color masking.
    Filters noise with morphological ops.
    Falls back to full-frame if nothing found.
    """
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask1 = cv2.inRange(hsv, FIRE_LOWER1, FIRE_UPPER1)
    mask2 = cv2.inRange(hsv, FIRE_LOWER2, FIRE_UPPER2)
    mask  = cv2.bitwise_or(mask1, mask2)

    # Clean up
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    h, w = frame.shape[:2]
    min_area = (h * w) * 0.004   # at least 0.4% of frame

    boxes = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < min_area:
            continue
        x, y, bw, bh = cv2.boundingRect(c)
        # Slight padding
        pad = 12
        x = max(0, x - pad); y = max(0, y - pad)
        bw = min(w - x, bw + 2*pad); bh = min(h - y, bh + 2*pad)
        boxes.append((x, y, bw, bh))

    # Merge overlapping boxes
    if len(boxes) > 1:
        boxes = merge_boxes(boxes, iou_thresh=0.3)

    return boxes if boxes else [(0, 0, w, h)]   # fallback = whole frame


def iou(a, b):
    ax1, ay1, aw, ah = a; ax2, ay2 = ax1+aw, ay1+ah
    bx1, by1, bw, bh = b; bx2, by2 = bx1+bw, by1+bh
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2-ix1) * max(0, iy2-iy1)
    union = aw*ah + bw*bh - inter
    return inter / union if union > 0 else 0


def merge_boxes(boxes, iou_thresh=0.3):
    merged = []
    used   = [False] * len(boxes)
    for i, a in enumerate(boxes):
        if used[i]: continue
        x1, y1, w1, h1 = a
        x2, y2 = x1+w1, y1+h1
        for j, b in enumerate(boxes[i+1:], i+1):
            if used[j]: continue
            if iou(a, b) > iou_thresh:
                bx1, by1, bw1, bh1 = b
                x1 = min(x1, bx1); y1 = min(y1, by1)
                x2 = max(x2, bx1+bw1); y2 = max(y2, by1+bh1)
                used[j] = True
        merged.append((x1, y1, x2-x1, y2-y1))
        used[i] = True
    return merged


def draw_hud(frame, fps, fire_detected, max_conf, model_name, frame_count):
    h, w = frame.shape[:2]

    # ── Top bar ──
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 48), (10, 10, 10), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

    # Title
    cv2.putText(frame, "🔥 FIRE DETECTION SYSTEM", (12, 30),
                FONT, 0.65, ORANGE if fire_detected else WHITE, 1, cv2.LINE_AA)

    # FPS (top-right)
    fps_color = GREEN if fps >= 20 else YELLOW if fps >= 10 else RED
    fps_text = f"FPS: {fps:.1f}"
    tw, _ = cv2.getTextSize(fps_text, FONT, 0.55, 1)[0]
    cv2.putText(frame, fps_text, (w - tw - 12, 30), FONT, 0.55, fps_color, 1, cv2.LINE_AA)

    # ── Bottom bar ──
    overlay2 = frame.copy()
    cv2.rectangle(overlay2, (0, h - 44), (w, h), (10, 10, 10), -1)
    cv2.addWeighted(overlay2, 0.75, frame, 0.25, 0, frame)

    # Status
    if fire_detected:
        status_color = RED
        status_text  = f"⚠  FIRE DETECTED  ({max_conf*100:.1f}%)"
    else:
        status_color = GREEN
        status_text  = "✓  NO FIRE DETECTED"

    cv2.putText(frame, status_text, (12, h - 14), FONT, 0.62, status_color, 1, cv2.LINE_AA)

    # Model tag (bottom-right)
    tag = f"Model: {model_name.split()[0]}"
    tw2, _ = cv2.getTextSize(tag, FONT, 0.42, 1)[0]
    cv2.putText(frame, tag, (w - tw2 - 10, h - 14), FONT, 0.42, GRAY, 1, cv2.LINE_AA)

    # ── Confidence meter ──
    meter_x, meter_y, meter_w, meter_h = 12, 58, 160, 10
    cv2.rectangle(frame, (meter_x, meter_y), (meter_x+meter_w, meter_y+meter_h), (60,60,60), -1)
    fill_w = int(meter_w * max_conf)
    bar_color = RED if max_conf > CONF_THRESHOLD else ORANGE if max_conf > 0.4 else GREEN
    if fill_w > 0:
        cv2.rectangle(frame, (meter_x, meter_y),
                      (meter_x+fill_w, meter_y+meter_h), bar_color, -1)
    cv2.rectangle(frame, (meter_x, meter_y), (meter_x+meter_w, meter_y+meter_h), WHITE, 1)
    cv2.putText(frame, f"Conf: {max_conf*100:.0f}%",
                (meter_x + meter_w + 8, meter_y + 9), FONT, 0.38, WHITE, 1, cv2.LINE_AA)

    # ── Flashing red border when fire detected ──
    if fire_detected and (frame_count // 8) % 2 == 0:
        cv2.rectangle(frame, (0, 0), (w-1, h-1), RED, 4)

    cv2.putText(frame, "Press Q to quit | S to save", (12, h - 34),
                FONT, 0.36, GRAY, 1, cv2.LINE_AA)

    return frame


def draw_detection_box(frame, box, conf, is_model_detection=True):
    x, y, bw, bh = box
    color    = RED if is_model_detection else ORANGE
    # Shadow
    cv2.rectangle(frame, (x+2, y+2), (x+bw+2, y+bh+2), BLACK, 2)
    # Main box
    cv2.rectangle(frame, (x, y), (x+bw, y+bh), color, 2)

    # Corner marks
    t = 12
    for cx, cy, dx, dy in [(x,y,1,1),(x+bw,y,-1,1),(x,y+bh,1,-1),(x+bw,y+bh,-1,-1)]:
        cv2.line(frame, (cx, cy), (cx+dx*t, cy), color, 3)
        cv2.line(frame, (cx, cy), (cx, cy+dy*t), color, 3)

    # Label
    label = f"FIRE {conf*100:.0f}%"
    lw, lh = cv2.getTextSize(label, FONT, 0.5, 1)[0]
    cv2.rectangle(frame, (x, y-lh-8), (x+lw+8, y), color, -1)
    cv2.putText(frame, label, (x+4, y-5), FONT, 0.5, WHITE, 1, cv2.LINE_AA)


def main():
    os.makedirs(CAPTURE_DIR, exist_ok=True)

    # ── Load model ──
    model, model_name = load_model()
    is_efficientnet = "EfficientNet" in model_name

    print("\n[CAM] Opening webcam...")
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Could not open webcam.")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CAM_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_HEIGHT)
    gc.collect()  # free any lingering memory after model load

    print("[OK] Running! Press Q to quit, S to save screenshot.\n")

    fps         = 0.0
    frame_count = 0
    skip        = 2          # run model every N frames
    last_results: list = []  # carry over results on skipped frames
    last_global_conf = 0.0

    # ── Temporal smoothing buffers ──
    conf_history  = deque(maxlen=SMOOTH_WINDOW)   # rolling confidence scores
    fire_votes    = deque(maxlen=SMOOTH_WINDOW)   # rolling fire detection booleans

    prev_time = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Could not read frame.")
            break

        frame_count += 1

        # ── FPS ──
        now = time.time()
        fps = 1.0 / max(now - prev_time, 1e-6)
        prev_time = now

        fire_detected = False
        max_conf      = 0.0
        detections    = []   # list of (box, conf)

        if frame_count % skip == 0:
            last_results      = []
            last_global_conf  = 0.0

            # ── Global frame classification ──
            if is_efficientnet:
                inp = preprocess_for_efficientnet(frame)
            else:
                inp = preprocess_legacy(frame)

            raw = model.predict(inp, verbose=0)
            global_conf = float(raw[0][0]) if raw.ndim == 2 else float(raw[0])

            last_global_conf = global_conf

            if global_conf > CONF_THRESHOLD * 0.7:  # broad first-pass
                # ── ROI-level scoring with color-based bounding boxes ──
                boxes = get_fire_regions(frame)
                for box in boxes:
                    x, y, bw, bh = box
                    roi = frame[y:y+bh, x:x+bw]
                    if roi.size == 0:
                        continue
                    if is_efficientnet:
                        roi_inp = preprocess_for_efficientnet(roi)
                    else:
                        roi_inp = preprocess_legacy(roi)
                    roi_raw  = model.predict(roi_inp, verbose=0)
                    roi_conf = float(roi_raw[0][0]) if roi_raw.ndim == 2 else float(roi_raw[0])

                    if roi_conf > CONF_THRESHOLD:
                        last_results.append((box, roi_conf))

        detections  = last_results
        global_conf = last_global_conf
        raw_max_conf = max([c for _, c in detections], default=global_conf)

        # ── Temporal smoothing: update rolling buffers ──
        conf_history.append(raw_max_conf)
        raw_fire_this_frame = len(detections) > 0 or global_conf > CONF_THRESHOLD
        fire_votes.append(raw_fire_this_frame)

        # Smoothed values used for display and alerting
        max_conf      = sum(conf_history) / len(conf_history)          # averaged confidence
        fire_detected = sum(fire_votes) >= FIRE_VOTE_MIN               # majority vote

        # ── Draw detections ──
        display = frame.copy()
        for box, conf in detections:
            draw_detection_box(display, box, conf, is_model_detection=True)

        # ── Draw HUD ──
        display = draw_hud(display, fps, fire_detected, max_conf, model_name, frame_count)

        # ── Alert to console ──
        if fire_detected and frame_count % (skip * 10) == 0:
            print(f"[ALERT] FIRE DETECTED! Confidence: {max_conf*100:.1f}%")

        # ── Show ──
        cv2.imshow("Fire Detection — EfficientNetB4", display)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            ts  = datetime.now().strftime("%Y%m%d_%H%M%S")
            out = os.path.join(CAPTURE_DIR, f"fire_capture_{ts}.jpg")
            cv2.imwrite(out, display)
            print(f"[SAVED] Screenshot saved: {out}")

    cap.release()
    cv2.destroyAllWindows()
    print("[DONE] Stopped.")


if __name__ == "__main__":
    main()