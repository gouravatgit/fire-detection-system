from model import train_model

if __name__ == "__main__":
    print("Starting model training...")
    model = train_model(epochs=10)
    print("Training completed!")
    print("You can now run fire_detector.py to use the trained model for real-time fire detection.")
