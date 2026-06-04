"""
Train EfficientNetB4 (ImageNet pretrained) on the fire dataset.
Uses two-phase training:
  Phase 1 — freeze backbone, train top classifier (5 epochs)
  Phase 2 — unfreeze top 60 layers, fine-tune end-to-end (15 epochs)
Saves the best model to fire_efficientnet.keras
"""
import os, numpy as np, tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from sklearn.model_selection import train_test_split
import cv2

# ─── Config ─────────────────────────────────────────────────────────────────
IMG_SIZE   = (224, 224)
BATCH_SIZE = 16
DATASET    = "fire dataset/archive/fire_dataset"
MODEL_OUT  = "fire_efficientnet.keras"

# ─── Load images ─────────────────────────────────────────────────────────────
def load_dataset(dataset_path, img_size):
    images, labels = [], []
    for label, folder in enumerate(["non_fire_images", "fire_images"]):  # 0=no fire, 1=fire
        path = os.path.join(dataset_path, folder)
        for fname in os.listdir(path):
            if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            img = cv2.imread(os.path.join(path, fname))
            if img is None:
                continue
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, img_size)
            images.append(img)
            labels.append(label)
    return np.array(images, dtype=np.float32), np.array(labels, dtype=np.float32)

print("📦 Loading dataset...")
X, y = load_dataset(DATASET, IMG_SIZE)
print(f"   fire={int(y.sum())}  no_fire={int((y==0).sum())}  total={len(y)}")

# Class weights to handle imbalance
neg, pos = (y == 0).sum(), (y == 1).sum()
class_weight = {0: (pos + neg) / (2 * neg), 1: (pos + neg) / (2 * pos)}
print(f"   class_weight: {class_weight}")

# Train/val split
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.15, random_state=42, stratify=y
)

# ─── tf.data pipeline with augmentation ──────────────────────────────────────
def preprocess(img, label, augment=False):
    img = tf.cast(img, tf.float32)
    img = tf.keras.applications.efficientnet.preprocess_input(img)
    if augment:
        img = tf.image.random_flip_left_right(img)
        img = tf.image.random_brightness(img, 0.2)
        img = tf.image.random_contrast(img, 0.8, 1.2)
        img = tf.image.random_saturation(img, 0.7, 1.3)
        img = tf.image.random_hue(img, 0.05)
    return img, label

ds_train = (
    tf.data.Dataset.from_tensor_slices((X_train, y_train))
    .shuffle(1000)
    .map(lambda x, y: preprocess(x, y, augment=True), num_parallel_calls=tf.data.AUTOTUNE)
    .batch(BATCH_SIZE)
    .prefetch(tf.data.AUTOTUNE)
)
ds_val = (
    tf.data.Dataset.from_tensor_slices((X_val, y_val))
    .map(lambda x, y: preprocess(x, y, augment=False), num_parallel_calls=tf.data.AUTOTUNE)
    .batch(BATCH_SIZE)
    .prefetch(tf.data.AUTOTUNE)
)

# ─── Build model ─────────────────────────────────────────────────────────────
print("\n🏗  Building EfficientNetB4 model (ImageNet weights)...")
base = tf.keras.applications.EfficientNetB4(
    include_top=False, weights="imagenet", input_shape=(*IMG_SIZE, 3), pooling="avg"
)
base.trainable = False  # freeze in phase 1

inputs = tf.keras.Input(shape=(*IMG_SIZE, 3))
x = base(inputs, training=False)
x = layers.Dropout(0.4)(x)
x = layers.Dense(128, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(1e-4))(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(1, activation="sigmoid")(x)
model = models.Model(inputs, outputs)

# ─── Phase 1: Train classifier head ──────────────────────────────────────────
print("\n🔥 Phase 1: Training classifier head (5 epochs)...")
model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-3),
    loss="binary_crossentropy",
    metrics=["accuracy", tf.keras.metrics.AUC(name="auc"),
             tf.keras.metrics.Precision(name="precision"),
             tf.keras.metrics.Recall(name="recall")]
)
model.fit(
    ds_train, validation_data=ds_val,
    epochs=5, class_weight=class_weight, verbose=1
)

# ─── Phase 2: Fine-tune top layers ───────────────────────────────────────────
print("\n🔥 Phase 2: Fine-tuning top 60 layers of EfficientNetB4...")
base.trainable = True
for layer in base.layers[:-60]:
    layer.trainable = False

model.compile(
    optimizer=tf.keras.optimizers.Adam(1e-5),   # much lower LR for fine-tuning
    loss="binary_crossentropy",
    metrics=["accuracy", tf.keras.metrics.AUC(name="auc"),
             tf.keras.metrics.Precision(name="precision"),
             tf.keras.metrics.Recall(name="recall")]
)

cbs = [
    callbacks.EarlyStopping(monitor="val_auc", patience=5, mode="max",
                            restore_best_weights=True, verbose=1),
    callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=3,
                                min_lr=1e-7, verbose=1),
    callbacks.ModelCheckpoint(MODEL_OUT, monitor="val_auc", save_best_only=True,
                              mode="max", verbose=1),
]

history = model.fit(
    ds_train, validation_data=ds_val,
    epochs=20, callbacks=cbs, class_weight=class_weight, verbose=1
)

# ─── Evaluation ──────────────────────────────────────────────────────────────
print(f"\n✅ Best model saved to {MODEL_OUT}")
best_val_auc   = max(history.history.get("val_auc", [0]))
best_val_acc   = max(history.history.get("val_accuracy", [0]))
best_precision = max(history.history.get("val_precision", [0]))
best_recall    = max(history.history.get("val_recall", [0]))
print(f"   Best Val AUC:       {best_val_auc:.4f}")
print(f"   Best Val Accuracy:  {best_val_acc:.4f}")
print(f"   Best Val Precision: {best_precision:.4f}")
print(f"   Best Val Recall:    {best_recall:.4f}")
