#!/usr/bin/env python3
"""
YOLOv8 Training Script for Thai Coin Detection
"""

import os
from ultralytics import YOLO

def train_yolov8():
    """Train YOLOv8 model on Thai coin dataset"""

    # Load a pre-trained YOLOv8 model
    model = YOLO('yolov8n.pt')  # You can use yolov8s.pt, yolov8m.pt, yolov8l.pt, yolov8x.pt for better accuracy

    # Path to the dataset configuration file
    data_config = "Thai coin Detection.v1i.yolov8/data.yaml"

    # Training parameters
    epochs = 100
    imgsz = 640
    batch_size = 16

    # Start training
    results = model.train(
        data=data_config,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch_size,
        save=True,
        project='runs/detect',
        name='thai_coin_detection',
        exist_ok=True,
        verbose=True
    )

    # Validate the model
    validation_results = model.val()

    print("Training completed!")
    print(f"Best model saved at: {model.trainer.best}")
    print(f"Validation mAP50: {validation_results.box.map50}")
    print(f"Validation mAP50-95: {validation_results.box.map}")

    return model

if __name__ == "__main__":
    # Check if dataset exists
    if not os.path.exists("Thai coin Detection.v1i.yolov8/data.yaml"):
        print("Error: Dataset not found. Please ensure 'Thai coin Detection.v1i.yolov8/data.yaml' exists.")
        exit(1)

    print("Starting YOLOv8 training for Thai coin detection...")
    trained_model = train_yolov8()
    print("Training process finished!")
