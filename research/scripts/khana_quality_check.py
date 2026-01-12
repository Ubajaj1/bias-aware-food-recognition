import os
import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm
import glob
import random

def analyze_khana_quality(sample_per_class=20):
    """
    Deep dive into the Khana dataset quality.
    Handles files without extensions.
    """
    base_path = "research/data/raw/khana"
    categories = [d for d in os.listdir(base_path) if os.path.isdir(os.path.join(base_path, d))]
    
    print(f"--- 🔍 Deep Dive: Khana Dataset Quality (80 Classes found) ---")
    
    stats = []
    corrupted_files = []

    for cat in tqdm(categories, desc="Analyzing classes"):
        cat_path = os.path.join(base_path, cat)
        # Match all files since they don't have extensions
        all_files = [os.path.join(cat_path, f) for f in os.listdir(cat_path) if os.path.isfile(os.path.join(cat_path, f))]
        
        # Filter out .DS_Store
        img_files = [f for f in all_files if not f.endswith('.DS_Store')]
        
        if not img_files:
            continue
            
        sample_size = min(len(img_files), sample_per_class)
        sampled = random.sample(img_files, sample_size)
        
        for img_p in sampled:
            try:
                img = cv2.imread(img_p)
                if img is None:
                    corrupted_files.append(img_p)
                    continue
                
                h, w, c = img.shape
                brightness = np.mean(img)
                
                stats.append({
                    "class": cat,
                    "width": w,
                    "height": h,
                    "brightness": brightness,
                    "aspect_ratio": w / h,
                    "file_size_kb": os.path.getsize(img_p) / 1024
                })
            except Exception:
                corrupted_files.append(img_p)

    if not stats:
        print("❌ Still no valid images found! Check path and file permissions.")
        return

    df = pd.DataFrame(stats)
    
    print("\n--- 📈 Khana Quality Summary Statistics ---")
    summary = {
        "Total Sampled": len(df),
        "Avg Resolution": f"{int(df['width'].mean())}x{int(df['height'].mean())}",
        "Min Resolution": f"{df['width'].min()}x{df['height'].min()}",
        "Max Resolution": f"{df['width'].max()}x{df['height'].max()}",
        "Avg Brightness": f"{df['brightness'].mean():.2f} (0-255)",
        "Corrupted Files Found": len(corrupted_files),
    }
    
    for k, v in summary.items():
        print(f"{k}: {v}")

    # Check for "Low Quality" outliers
    low_res = df[df['width'] < 224]
    print(f"\n[⚠️] Quality Warnings:")
    print(f"- Small images (<224px): {len(low_res)} instances in sample.")
    
    # Analyze Class Imbalance in sample
    class_counts = df['class'].value_counts()
    print(f"- Classes with insufficient images in sample: {len(categories) - len(class_counts)}")

    os.makedirs("research/data_analysis/results", exist_ok=True)
    df.to_csv("research/data_analysis/results/khana_quality_detailed.csv", index=False)
    print("\n✅ detailed report: research/data_analysis/results/khana_quality_detailed.csv")

if __name__ == "__main__":
    analyze_khana_quality(sample_per_class=30)
