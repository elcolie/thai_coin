#!/usr/bin/env python3
"""
Custom YOLOv8 Detection Script for Thai Coin Detection
Processes single image and outputs:
1. Rectangle image with detected coins
2. Summary counting JSON file
"""

import os
import sys
import cv2
import json
import numpy as np
from collections import Counter
from ultralytics import YOLO
from datetime import datetime

# Class names mapping
CLASS_NAMES = {
    0: '.25 Satang',
    1: '.50 Satang',
    2: '1 Baht',
    3: '10 Baht',
    4: '2 Baht',
    5: '5 Baht'
}

# Thai coin values in Baht
COIN_VALUES = {
    '.25 Satang': 0.0025,
    '.50 Satang': 0.005,
    '1 Baht': 1.0,
    '2 Baht': 2.0,
    '5 Baht': 5.0,
    '10 Baht': 10.0
}

def load_trained_model():
    """Load the trained YOLOv8 model"""
    # Look for trained model in common locations
    model_paths = [
        "runs/detect/custom_thai_coin/weights/best.pt",
        "runs/detect/thai_coin_detection/weights/best.pt",
        "runs/detect/train/weights/best.pt",
        "best.pt",
        "yolov8n.pt"  # fallback to pretrained
    ]

    for model_path in model_paths:
        if os.path.exists(model_path):
            try:
                model = YOLO(model_path)
                print(f"Loaded model: {model_path}")
                return model, model_path
            except Exception as e:
                print(f"Failed to load {model_path}: {e}")
                continue

    print("No suitable model found. Please train a model first.")
    return None, None

def detect_coins(model, image_path, confidence_threshold=0.5):
    """Detect coins in the input image"""
    if not os.path.exists(image_path):
        print(f"Error: Input image not found at {image_path}")
        return None

    print(f"Processing image: {image_path}")

    # Run inference
    results = model(image_path, conf=confidence_threshold, verbose=False)

    return results[0]

def draw_rectangles(image_path, result, output_path):
    """Draw rectangles around detected coins and save the image"""
    # Load the original image
    image = cv2.imread(image_path)
    if image is None:
        print(f"Error: Could not load image {image_path}")
        return None

    # Create a copy for drawing
    annotated_image = image.copy()

    # Define colors for each class (BGR format)
    colors = {
        0: (255, 0, 0),    # Blue for .25 Satang
        1: (0, 255, 0),    # Green for .50 Satang
        2: (0, 0, 255),    # Red for 1 Baht
        3: (255, 255, 0),  # Cyan for 10 Baht
        4: (255, 0, 255),  # Magenta for 2 Baht
        5: (0, 255, 255)   # Yellow for 5 Baht
    }

    detection_count = 0

    if result.boxes is not None:
        for box in result.boxes:
            # Get bounding box coordinates
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)

            # Get class and confidence
            class_id = int(box.cls.item())
            confidence = float(box.conf.item())
            class_name = CLASS_NAMES.get(class_id, f"Unknown_{class_id}")

            # Get color for this class
            color = colors.get(class_id, (128, 128, 128))

            # Draw rectangle
            cv2.rectangle(annotated_image, (x1, y1), (x2, y2), color, 2)

            # Create label with class name and confidence
            label = f"{class_name}: {confidence:.2f}"

            # Calculate label size and position
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
            label_y = y1 - 10 if y1 - 10 > 10 else y1 + 20

            # Draw label background
            cv2.rectangle(annotated_image,
                         (x1, label_y - label_size[1] - 5),
                         (x1 + label_size[0] + 5, label_y + 5),
                         color, -1)

            # Draw label text
            cv2.putText(annotated_image, label, (x1 + 2, label_y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

            detection_count += 1

    # Add summary text at the top
    summary_text = f"Total Detections: {detection_count}"
    cv2.putText(annotated_image, summary_text, (10, 30),
               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
    cv2.putText(annotated_image, summary_text, (10, 30),
               cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 1)

    # Save the annotated image
    success = cv2.imwrite(output_path, annotated_image)

    if success:
        print(f"Rectangle image saved to: {output_path}")
        return annotated_image
    else:
        print(f"Error: Failed to save image to {output_path}")
        return None

def create_summary_json(result, input_image_path, model_path, output_path):
    """Create and save summary counting JSON file"""
    # Count detections by class
    class_counts = Counter()
    detection_details = []

    if result.boxes is not None:
        for i, box in enumerate(result.boxes):
            class_id = int(box.cls.item())
            class_name = CLASS_NAMES.get(class_id, f"Unknown_{class_id}")
            confidence = float(box.conf.item())
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(float)

            class_counts[class_name] += 1

            detection_details.append({
                "detection_id": i + 1,
                "class": class_name,
                "class_id": class_id,
                "confidence": round(confidence, 3),
                "bounding_box": {
                    "x1": round(float(x1), 1),
                    "y1": round(float(y1), 1),
                    "x2": round(float(x2), 1),
                    "y2": round(float(y2), 1)
                },
                "center": {
                    "x": round(float((x1 + x2) / 2), 1),
                    "y": round(float((y1 + y2) / 2), 1)
                }
            })

    # Calculate total value in Baht
    total_value = 0
    for coin_type, count in class_counts.items():
        if coin_type in COIN_VALUES:
            total_value += COIN_VALUES[coin_type] * count

    # Create comprehensive summary
    summary = {
        "processing_info": {
            "input_image": os.path.basename(input_image_path),
            "model_used": model_path,
            "processing_timestamp": datetime.now().isoformat(),
            "confidence_threshold": 0.5
        },
        "detection_summary": {
            "total_coins_detected": sum(class_counts.values()),
            "total_value_baht": round(total_value, 4),
            "coins_by_type": dict(class_counts)
        },
        "class_details": {
            "available_classes": list(CLASS_NAMES.values()),
            "coin_values_baht": COIN_VALUES
        },
        "detection_details": detection_details
    }

    # Calculate statistics per class
    class_statistics = {}
    for class_name in CLASS_NAMES.values():
        count = class_counts.get(class_name, 0)
        value = COIN_VALUES.get(class_name, 0) * count
        avg_confidence = 0

        if count > 0:
            confidences = [d["confidence"] for d in detection_details if d["class"] == class_name]
            avg_confidence = sum(confidences) / len(confidences) if confidences else 0

        class_statistics[class_name] = {
            "count": count,
            "total_value": round(value, 4),
            "average_confidence": round(avg_confidence, 3),
            "percentage_of_total": round((count / max(sum(class_counts.values()), 1)) * 100, 1)
        }

    summary["class_statistics"] = class_statistics

    # Save summary as JSON
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"Summary JSON saved to: {output_path}")

    return summary

def display_console_summary(summary):
    """Display formatted summary in console"""
    print("\n" + "="*60)
    print("THAI COIN DETECTION SUMMARY")
    print("="*60)

    proc_info = summary["processing_info"]
    det_summary = summary["detection_summary"]

    print(f"Input Image: {proc_info['input_image']}")
    print(f"Model Used: {proc_info['model_used']}")
    print(f"Processing Time: {proc_info['processing_timestamp']}")
    print(f"\nTotal Coins Detected: {det_summary['total_coins_detected']}")
    print(f"Total Value: {det_summary['total_value_baht']} Baht")

    print("\nDETECTION BY COIN TYPE:")
    print("-" * 60)
    print(f"{'Coin Type':<15} {'Count':<8} {'Value (Baht)':<12} {'Avg Conf':<10} {'%':<8}")
    print("-" * 60)

    for coin_type, stats in summary["class_statistics"].items():
        if stats["count"] > 0:
            print(f"{coin_type:<15} {stats['count']:<8} {stats['total_value']:<12} "
                  f"{stats['average_confidence']:<10} {stats['percentage_of_total']:<8}%")

    print("="*60)

def main():
    """Main detection function"""
    if len(sys.argv) != 2:
        print("Usage: python custom_run.py <input_image_path>")
        print("Example: python custom_run.py test_image.jpg")
        sys.exit(1)

    input_image = sys.argv[1]

    # Load the trained model
    model, model_path = load_trained_model()
    if model is None:
        sys.exit(1)

    # Get base filename for output files
    base_name = os.path.splitext(os.path.basename(input_image))[0]

    # Output file paths
    rectangle_image_output = f"{base_name}_rectangles.jpg"
    summary_json_output = f"{base_name}_summary.json"

    print(f"Processing: {input_image}")
    print(f"Outputs will be saved as:")
    print(f"  1. Rectangle image: {rectangle_image_output}")
    print(f"  2. Summary JSON: {summary_json_output}")

    # Detect coins
    result = detect_coins(model, input_image)

    if result is None:
        print("Detection failed!")
        sys.exit(1)

    # Create rectangle image
    annotated_image = draw_rectangles(input_image, result, rectangle_image_output)

    if annotated_image is None:
        print("Failed to create rectangle image!")
        sys.exit(1)

    # Create summary JSON
    summary = create_summary_json(result, input_image, model_path, summary_json_output)

    # Display console summary
    display_console_summary(summary)

    print(f"\nProcessing completed successfully!")
    print(f"Generated files:")
    print(f"  - {rectangle_image_output}")
    print(f"  - {summary_json_output}")

if __name__ == "__main__":
    main()
