import cv2
from ultralyticsplus import YOLO

def main():
    print("Loading YOLOv8 Fire Detection model...")
    model = YOLO('keremberke/yolov8s-fire-detection')
    print("Model names:", model.names)
    
if __name__ == "__main__":
    main()
