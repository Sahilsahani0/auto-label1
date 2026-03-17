from ultralytics import YOLO
import os
from pathlib import Path

# Load your trained model - USING THE CORRECT PATH
model = YOLO('/Users/sahilnishad/Desktop/tool2/runs/detect/object_detection/custom_training/weights/best.pt')

# Directory containing new ima

input_dir = '/Users/sahilnishad/Desktop/tool2/new_images_to_label'
# Directory to save auto-generated labels
output_dir = '/Users/sahilnishad/Desktop/tool2/auto_generated_labels'
# Directory for visualizations
viz_dir = '/Users/sahilnishad/Desktop/tool2/auto_labeled_visualizations'

# Create output directories if they don't exist
os.makedirs(output_dir, exist_ok=True)
os.makedirs(viz_dir, exist_ok=True)

# Check if input directory exists
if not os.path.exists(input_dir):
    print(f"❌ ERROR: Input directory '{input_dir}' does not exist!")
    print(f"Please create it and add images to label:")
    print(f"mkdir -p '{input_dir}'")
    exit(1)

# Get all image files
image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
image_files = [f for f in os.listdir(input_dir) 
               if any(f.lower().endswith(ext) for ext in image_extensions)]

print(f"📸 Found {len(image_files)} images to process in: {input_dir}")
print("-" * 50)

# Statistics
total_images = len(image_files)
images_with_detections = 0
total_objects = 0

for image_file in image_files:
    print(f"Processing: {image_file}")
    
    # Run inference with confidence threshold (adjust if needed)
    results = model(os.path.join(input_dir, image_file), conf=0.25)
    
    # Get the first result
    result = results[0]
    
    if len(result.boxes) > 0:
        images_with_detections += 1
        num_objects = len(result.boxes)
        total_objects += num_objects
        
        # Save YOLO format labels
        label_filename = Path(image_file).stem + '.txt'
        label_path = os.path.join(output_dir, label_filename)
        
        with open(label_path, 'w') as f:
            for box in result.boxes:
                class_id = int(box.cls[0])
                xywhn = box.xywhn[0].tolist()
                confidence = float(box.conf[0])
                
                # Write in YOLO format
                line = f"{class_id} {xywhn[0]:.6f} {xywhn[1]:.6f} {xywhn[2]:.6f} {xywhn[3]:.6f}\n"
                f.write(line)
                
                print(f"  → Class {class_id} at [{xywhn[0]:.3f}, {xywhn[1]:.3f}] (conf: {confidence:.2f})")
        
        print(f"  ✓ Saved {num_objects} labels to: {label_filename}")
        
        # Save visualization
        result.save(filename=os.path.join(viz_dir, f"labeled_{image_file}"))
        print(f"  ✓ Saved visualization to: labeled_{image_file}")
    else:
        print(f"  ✗ No objects detected in {image_file}")
    
    print("-" * 30)

# Print summary
print("\n" + "=" * 50)
print("📊 AUTO-LABELING COMPLETE!")
print("=" * 50)
print(f"Total images processed: {total_images}")
print(f"Images with detections: {images_with_detections}")
print(f"Images without detections: {total_images - images_with_detections}")
print(f"Total objects detected: {total_objects}")
if images_with_detections > 0:
    print(f"Average objects per detected image: {total_objects/images_with_detections:.1f}")
print("=" * 50)
print(f"📁 Labels saved in: {output_dir}")
print(f"👁️ Visualizations saved in: {viz_dir}")
print(f"📝 Input images in: {input_dir}")
print("=" * 50)