#!/usr/bin/env python3
"""
Check the quality of generated logo images
"""
import os
from PIL import Image
import numpy as np

def check_image_quality(image_path):
    """Check if an image has actual content or is just black/empty"""
    try:
        img = Image.open(image_path)
        img_array = np.array(img)
        
        # Calculate statistics
        mean_brightness = img_array.mean()
        std_brightness = img_array.std()
        unique_colors = len(np.unique(img_array.reshape(-1, img_array.shape[2]), axis=0))
        
        print(f"Image: {os.path.basename(image_path)}")
        print(f"  Size: {img.size}")
        print(f"  Mode: {img.mode}")
        print(f"  Mean brightness: {mean_brightness:.2f}")
        print(f"  Std brightness: {std_brightness:.2f}")
        print(f"  Unique colors: {unique_colors}")
        
        if mean_brightness < 10:
            print("  Status: ❌ Very dark/black image")
        elif unique_colors < 10:
            print("  Status: ⚠️  Very few colors (might be simple)")
        else:
            print("  Status: ✅ Good quality image")
        
        print()
        
    except Exception as e:
        print(f"Error checking {image_path}: {e}")

def main():
    print("🔍 Checking Logo Image Quality")
    print("=" * 50)
    
    outputs_dir = "outputs"
    if not os.path.exists(outputs_dir):
        print("No outputs directory found")
        return
    
    image_files = [f for f in os.listdir(outputs_dir) if f.endswith('.png')]
    
    if not image_files:
        print("No PNG images found in outputs directory")
        return
    
    # Check the 5 most recent images
    image_files.sort(key=lambda x: os.path.getmtime(os.path.join(outputs_dir, x)), reverse=True)
    
    for image_file in image_files[:5]:
        image_path = os.path.join(outputs_dir, image_file)
        check_image_quality(image_path)

if __name__ == "__main__":
    main()
