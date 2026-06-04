import tensorflow as tf
from tensorflow.keras import layers, models
import numpy as np
import cv2
import os
from sklearn.model_selection import train_test_split

def create_fire_detection_model(input_shape=(64, 64, 3)):
    """
    Create an improved CNN model for fire detection with more layers and dropout.
    """
    model = models.Sequential([
        layers.Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        layers.Conv2D(128, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        layers.Flatten(),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(1, activation='sigmoid')  # Binary classification: fire or not
    ])

    model.compile(optimizer='adam',
                  loss='binary_crossentropy',
                  metrics=['accuracy'])

    return model

def preprocess_frame(frame, target_size=(64, 64)):
    """
    Preprocess a frame for model input.
    Resize and normalize the image.
    """
    resized = cv2.resize(frame, target_size)
    normalized = resized / 255.0
    return normalized  # batch dim added by caller

def load_dataset(dataset_path='fire dataset/archive/fire_dataset'):
    """
    Load images from the fire dataset.
    Assumes dataset_path has 'fire_images' and 'non_fire_images' subfolders.
    """
    images = []
    labels = []

    # Load fire images
    fire_path = os.path.join(dataset_path, 'fire_images')
    if os.path.exists(fire_path):
        for filename in os.listdir(fire_path):
            if filename.endswith('.png') or filename.endswith('.jpg'):
                img_path = os.path.join(fire_path, filename)
                img = cv2.imread(img_path)
                if img is not None:
                    img = cv2.resize(img, (64, 64))
                    images.append(img)
                    labels.append(1)  # Fire

    # Load non-fire images
    non_fire_path = os.path.join(dataset_path, 'non_fire_images')
    if os.path.exists(non_fire_path):
        for filename in os.listdir(non_fire_path):
            if filename.endswith('.png') or filename.endswith('.jpg'):
                img_path = os.path.join(non_fire_path, filename)
                img = cv2.imread(img_path)
                if img is not None:
                    img = cv2.resize(img, (64, 64))
                    images.append(img)
                    labels.append(0)  # No fire

    images = np.array(images)
    labels = np.array(labels)

    # Normalize images
    images = images / 255.0

    return images, labels

def train_model(epochs=10):
    """
    Train the fire detection model using the dataset.
    """
    print("Loading dataset...")
    images, labels = load_dataset()
    print(f"Loaded {len(images)} images.")

    if len(images) == 0:
        print("No images found in dataset. Please check the dataset path.")
        return None

    # Split into train and validation sets
    X_train, X_val, y_train, y_val = train_test_split(images, labels, test_size=0.2, random_state=42)

    print("Creating model...")
    model = create_fire_detection_model()

    print("Training model...")
    history = model.fit(X_train, y_train, epochs=epochs, validation_data=(X_val, y_val), verbose=1)

    print("Saving model...")
    model.save('fire_detection_model.h5')
    print("Model saved as 'fire_detection_model.h5'")

    return model
