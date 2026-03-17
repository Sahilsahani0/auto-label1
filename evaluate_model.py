# evaluate_model.py
from ultralytics import YOLO

# Load your trained model
model = YOLO('object_detection/custom_training/weights/best.pt')

# Run validation on your validation set
metrics = model.val(
    data='data.yaml',
    split='val',
    imgsz=640,
    device='mps',
    plots=True  # generates confusion matrix and other plots
)

print("\n=== Model Performance Metrics ===")
print(f"mAP50: {metrics.box.map50:.4f}")  # mAP at IoU=0.5
print(f"mAP50-95: {metrics.box.map:.4f}")  # mAP at IoU=0.5:0.95
print(f"Precision: {metrics.box.mp:.4f}")
print(f"Recall: {metrics.box.mr:.4f}")

# Per-class performance
if hasattr(metrics.box, 'ap_class_index'):
    print("\nPer-class AP50:")
    for i, class_name in enumerate(metrics.names.values()):
        ap = metrics.box.ap[i] if i < len(metrics.box.ap) else 0
        print(f"  {class_name}: {ap:.4f}")