#!/usr/bin/env python3
"""
Custom YOLOv8 Training Script for Thai Coin Detection
Trains on project-1-at-2025-09-01-07-09-f7738fd3 dataset and shows detailed results
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from ultralytics import YOLO
from sklearn.metrics import confusion_matrix, classification_report
import json
from pathlib import Path

# Class names from the dataset
CLASS_NAMES = ['.25 Satang', '.50 Satang', '1 Baht', '10 Baht', '2 Baht', '5 Baht']

def create_data_yaml():
    """Create a proper data.yaml file for training"""
    data_yaml_content = f"""
train: project-1-at-2025-09-01-07-09-f7738fd3/train/images
val: project-1-at-2025-09-01-07-09-f7738fd3/valid/images

nc: 6
names: {CLASS_NAMES}
"""

    with open('custom_data.yaml', 'w') as f:
        f.write(data_yaml_content.strip())

    print("Created custom_data.yaml for training")

def train_model():
    """Train YOLOv8 model on the custom dataset"""
    print("Starting YOLOv8 training...")

    # Load a pre-trained YOLOv8 model
    model = YOLO('yolov8n.pt')

    # Training parameters
    results = model.train(
        data='custom_data.yaml',
        epochs=100,
        imgsz=640,
        batch=16,
        name='custom_thai_coin',
        project='runs/detect',
        exist_ok=True,
        save=True,
        plots=True,
        val=True
    )

    print("Training completed!")
    return model, results

def validate_model(model):
    """Validate the model and get detailed metrics"""
    print("Running validation...")

    # Run validation
    metrics = model.val(data='custom_data.yaml')

    return metrics

def create_confusion_matrix(model, dataset_path):
    """Create and save confusion matrix"""
    print("Generating confusion matrix...")

    # Get validation dataset path
    val_images_path = os.path.join(dataset_path, 'valid', 'images')
    val_labels_path = os.path.join(dataset_path, 'valid', 'labels')

    if not os.path.exists(val_images_path):
        print(f"Validation images path not found: {val_images_path}")
        return

    # Get all validation images
    image_files = [f for f in os.listdir(val_images_path) if f.endswith(('.jpg', '.jpeg', '.png'))]

    y_true = []
    y_pred = []

    for img_file in image_files:
        img_path = os.path.join(val_images_path, img_file)
        label_file = img_file.rsplit('.', 1)[0] + '.txt'
        label_path = os.path.join(val_labels_path, label_file)

        # Run prediction
        results = model(img_path)

        # Get ground truth labels
        if os.path.exists(label_path):
            with open(label_path, 'r') as f:
                gt_labels = []
                for line in f.readlines():
                    if line.strip():
                        class_id = int(line.strip().split()[0])
                        gt_labels.append(class_id)

                # Get predicted labels
                pred_labels = []
                if results[0].boxes is not None:
                    for box in results[0].boxes:
                        pred_labels.append(int(box.cls.item()))

                # For simplicity, take the most common class in each image
                if gt_labels:
                    y_true.extend(gt_labels)
                if pred_labels:
                    y_pred.extend(pred_labels)

                # Pad shorter list to match lengths
                while len(y_pred) < len(y_true):
                    y_pred.append(-1)  # Unknown class
                while len(y_true) < len(y_pred):
                    y_true.append(-1)  # Unknown class

    if len(y_true) > 0 and len(y_pred) > 0:
        # Create confusion matrix
        cm = confusion_matrix(y_true, y_pred, labels=list(range(6)))

        # Plot confusion matrix
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
        plt.title('Confusion Matrix - Thai Coin Detection')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.tight_layout()
        plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.show()

        print("Confusion matrix saved as 'confusion_matrix.png'")
        return cm
    else:
        print("No valid predictions found for confusion matrix")
        return None

def calculate_precision_recall(model, dataset_path):
    """Calculate precision and recall for each class"""
    print("Calculating precision and recall...")

    val_images_path = os.path.join(dataset_path, 'valid', 'images')
    val_labels_path = os.path.join(dataset_path, 'valid', 'labels')

    if not os.path.exists(val_images_path):
        print(f"Validation images path not found: {val_images_path}")
        return

    image_files = [f for f in os.listdir(val_images_path) if f.endswith(('.jpg', '.jpeg', '.png'))]

    class_metrics = {i: {'tp': 0, 'fp': 0, 'fn': 0} for i in range(6)}

    for img_file in image_files:
        img_path = os.path.join(val_images_path, img_file)
        label_file = img_file.rsplit('.', 1)[0] + '.txt'
        label_path = os.path.join(val_labels_path, label_file)

        # Run prediction
        results = model(img_path, verbose=False)

        # Get ground truth
        gt_classes = set()
        if os.path.exists(label_path):
            with open(label_path, 'r') as f:
                for line in f.readlines():
                    if line.strip():
                        class_id = int(line.strip().split()[0])
                        gt_classes.add(class_id)

        # Get predictions
        pred_classes = set()
        if results[0].boxes is not None:
            for box in results[0].boxes:
                if box.conf.item() > 0.5:  # Confidence threshold
                    pred_classes.add(int(box.cls.item()))

        # Calculate TP, FP, FN for each class
        for class_id in range(6):
            if class_id in gt_classes and class_id in pred_classes:
                class_metrics[class_id]['tp'] += 1
            elif class_id not in gt_classes and class_id in pred_classes:
                class_metrics[class_id]['fp'] += 1
            elif class_id in gt_classes and class_id not in pred_classes:
                class_metrics[class_id]['fn'] += 1

    # Calculate precision and recall
    metrics_summary = {}
    for class_id, metrics in class_metrics.items():
        tp = metrics['tp']
        fp = metrics['fp']
        fn = metrics['fn']

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

        metrics_summary[CLASS_NAMES[class_id]] = {
            'precision': round(precision, 3),
            'recall': round(recall, 3),
            'f1_score': round(f1, 3),
            'support': tp + fn
        }

    return metrics_summary

def save_results(metrics_summary, confusion_matrix_data):
    """Save all results to a JSON file"""
    results = {
        'training_completed': True,
        'dataset': 'project-1-at-2025-09-01-07-09-f7738fd3',
        'classes': CLASS_NAMES,
        'metrics_per_class': metrics_summary,
        'confusion_matrix': confusion_matrix_data.tolist() if confusion_matrix_data is not None else None
    }

    with open('training_results.json', 'w') as f:
        json.dump(results, f, indent=2)

    print("Results saved to 'training_results.json'")

def display_results(metrics_summary):
    """Display formatted results"""
    print("\n" + "="*60)
    print("TRAINING AND VALIDATION RESULTS")
    print("="*60)
    print(f"Dataset: project-1-at-2025-09-01-07-09-f7738fd3")
    print(f"Classes: {len(CLASS_NAMES)}")
    print("\nPER-CLASS METRICS:")
    print("-"*60)
    print(f"{'Class':<15} {'Precision':<12} {'Recall':<12} {'F1-Score':<12} {'Support':<10}")
    print("-"*60)

    total_support = 0
    weighted_precision = 0
    weighted_recall = 0
    weighted_f1 = 0

    for class_name, metrics in metrics_summary.items():
        print(f"{class_name:<15} {metrics['precision']:<12} {metrics['recall']:<12} "
              f"{metrics['f1_score']:<12} {metrics['support']:<10}")

        support = metrics['support']
        total_support += support
        weighted_precision += metrics['precision'] * support
        weighted_recall += metrics['recall'] * support
        weighted_f1 += metrics['f1_score'] * support

    if total_support > 0:
        weighted_precision /= total_support
        weighted_recall /= total_support
        weighted_f1 /= total_support

        print("-"*60)
        print(f"{'WEIGHTED AVG':<15} {weighted_precision:<12.3f} {weighted_recall:<12.3f} "
              f"{weighted_f1:<12.3f} {total_support:<10}")

    print("="*60)
    print("Files generated:")
    print("- confusion_matrix.png")
    print("- training_results.json")
    print("- Model weights in runs/detect/custom_thai_coin/")

def main():
    """Main training function"""
    dataset_path = 'project-1-at-2025-09-01-07-09-f7738fd3'

    # Check if dataset exists
    if not os.path.exists(dataset_path):
        print(f"Error: Dataset not found at {dataset_path}")
        return

    # Create data configuration
    create_data_yaml()

    # Train the model
    model, training_results = train_model()

    # Validate the model
    validation_metrics = validate_model(model)

    # Create confusion matrix
    cm = create_confusion_matrix(model, dataset_path)

    # Calculate precision and recall
    metrics_summary = calculate_precision_recall(model, dataset_path)

    # Save results
    save_results(metrics_summary, cm)

    # Display results
    display_results(metrics_summary)

if __name__ == "__main__":
    main()
