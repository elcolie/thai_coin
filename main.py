#!/usr/bin/env python3
"""
YOLOv8 Detection Script for Thai Coin Detection
Detects coins in input image and outputs:
1. Marked image with detected coins
2. Summary count of each coin class
"""

import os
import sys
import cv2
import json
from collections import Counter
from ultralytics import YOLO

# Class names mapping
CLASS_NAMES = {
    0: '0.25 Satang',
    1: '0.50 Satang',
    2: '1 Baht',
    3: '10 Baht',
    4: '2 Baht',
    5: '5 Baht'
}

def load_model(model_path):
    """Load the trained YOLOv8 model"""
    if not os.path.exists(model_path):
        print(f"Error: Model file not found at {model_path}")
        print("Please train the model first using train.py or provide a valid model path")
        return None

    try:
        model = YOLO(model_path)
        print(f"Model loaded successfully from {model_path}")
        return model
    except Exception as e:
        print(f"Error loading model: {e}")
        return None

def detect_coins(model, image_path, confidence_threshold=0.5):
    """Detect coins in the input image"""
    if not os.path.exists(image_path):
        print(f"Error: Input image not found at {image_path}")
        return None, None

    # Run inference
    results = model(image_path, conf=confidence_threshold)

    return results

def create_marked_image(results, output_path):
    """Create and save the marked image with detected coins"""
    # Get the first result (assuming single image)
    result = results[0]

    # Plot the results on the image
    annotated_image = result.plot()

    # Save the annotated image
    cv2.imwrite(output_path, annotated_image)
    print(f"Marked image saved to: {output_path}")

    return annotated_image

def create_summary_count(results, output_path):
    """Create and save summary count of detected objects"""
    result = results[0]

    # Count detections by class
    class_counts = Counter()

    if result.boxes is not None:
        for box in result.boxes:
            class_id = int(box.cls.item())
            class_name = CLASS_NAMES.get(class_id, f"Unknown_{class_id}")
            confidence = float(box.conf.item())
            class_counts[class_name] += 1

    # Calculate total value in Baht
    total_value = 0
    value_mapping = {
        '0.25 Satang': 0.0025,
        '0.50 Satang': 0.005,
        '1 Baht': 1.0,
        '2 Baht': 2.0,
        '5 Baht': 5.0,
        '10 Baht': 10.0
    }

    for coin_type, count in class_counts.items():
        if coin_type in value_mapping:
            total_value += value_mapping[coin_type] * count

    # Create summary dictionary
    summary = {
        "detection_summary": {
            "total_coins_detected": sum(class_counts.values()),
            "total_value_baht": round(total_value, 4),
            "coins_by_type": dict(class_counts)
        },
        "detection_details": []
    }

    # Add detailed detection information
    if result.boxes is not None:
        for i, box in enumerate(result.boxes):
            class_id = int(box.cls.item())
            class_name = CLASS_NAMES.get(class_id, f"Unknown_{class_id}")
            confidence = float(box.conf.item())
            x1, y1, x2, y2 = box.xyxy[0].tolist()

            detection_detail = {
                "detection_id": i + 1,
                "class": class_name,
                "confidence": round(confidence, 3),
                "bounding_box": {
                    "x1": round(x1, 1),
                    "y1": round(y1, 1),
                    "x2": round(x2, 1),
                    "y2": round(y2, 1)
                }
            }
            summary["detection_details"].append(detection_detail)

    # Save summary as JSON
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"Summary count saved to: {output_path}")

    # Print summary to console
    print("\n" + "="*50)
    print("DETECTION SUMMARY")
    print("="*50)
    print(f"Total coins detected: {summary['detection_summary']['total_coins_detected']}")
    print(f"Total value: {summary['detection_summary']['total_value_baht']} Baht")
    print("\nCoins by type:")
    for coin_type, count in summary['detection_summary']['coins_by_type'].items():
        value = value_mapping.get(coin_type, 0) * count
        print(f"  {coin_type}: {count} coins (Value: {value} Baht)")
    print("="*50)

    return summary

def main():
    """Main function to run coin detection"""
    if len(sys.argv) != 2:
        print("Usage: python main.py <input_image_path>")
        print("Example: python main.py input.jpg")
        sys.exit(1)

    input_image = sys.argv[1]

    # Check for trained model (look in common locations)
    model_paths = [
        "runs/detect/thai_coin_detection/weights/best.pt",
        "runs/detect/train/weights/best.pt",
        "best.pt",
        "yolov8n.pt"  # fallback to pretrained model
    ]

    model = None
    model_path_used = None

    for model_path in model_paths:
        if os.path.exists(model_path):
            model = load_model(model_path)
            if model is not None:
                model_path_used = model_path
                break

    if model is None:
        print("No suitable model found. Please train a model first using train.py")
        sys.exit(1)

    print(f"Using model: {model_path_used}")

    # Get base filename for output files
    base_name = os.path.splitext(os.path.basename(input_image))[0]

    # Output file paths
    marked_image_output = f"{base_name}_detected.jpg"
    summary_output = f"{base_name}_summary.json"

    print(f"Processing image: {input_image}")

    # Detect coins
    results = detect_coins(model, input_image)

    if results is None:
        print("Detection failed!")
        sys.exit(1)

    # Create outputs
    create_marked_image(results, marked_image_output)
    create_summary_count(results, summary_output)

    print(f"\nDetection completed successfully!")
    print(f"Outputs saved:")
    print(f"  1. Marked image: {marked_image_output}")
    print(f"  2. Summary count: {summary_output}")

if __name__ == "__main__":
    main()
