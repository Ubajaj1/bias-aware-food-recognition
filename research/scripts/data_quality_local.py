import os
import cv2
import pandas as pd
from tqdm import tqdm
import glob

def get_image_info(img_path):
    try:
        img = cv2.imread(img_path)
        if img is None:
            return None
        height, width, channels = img.shape
        return {"width": width, "height": height, "channels": channels, "size_kb": os.path.getsize(img_path) / 1024}
    except Exception:
        return None

def analyze_yolo_labels(label_dir):
    label_files = glob.glob(os.path.join(label_dir, "*.txt"))
    box_counts = []
    for lf in label_files:
        with open(lf, 'r') as f:
            lines = f.readlines()
            box_counts.append(len(lines))
    return box_counts

def assess_local_quality():
    base_raw = "research/data/raw"
    datasets = {
        "IndianFoodNet": os.path.join(base_raw, "IndianFoodNet.v1i.yolov8/train"),
        "IndianFood10": os.path.join(base_raw, "indianfood10.v1i.yolov8/train"),
        "Khana": os.path.join(base_raw, "khana")
    }

    report = []

    for name, path in datasets.items():
        print(f"Analyzing {name} at {path}...")
        if not os.path.exists(path):
            print(f"Skipping {name}, path not found.")
            continue

        # Sample images to save time, or analyze all if small
        img_files = glob.glob(os.path.join(path, "**/*.jpg"), recursive=True) + \
                    glob.glob(os.path.join(path, "**/*.jpeg"), recursive=True) + \
                    glob.glob(os.path.join(path, "**/*.png"), recursive=True)
        
        sample_size = min(len(img_files), 500)
        import random
        sampled_imgs = random.sample(img_files, sample_size)

        resolutions = []
        corrupted = 0
        for img_p in tqdm(sampled_imgs, desc=f"Sampling {name}"):
            info = get_image_info(img_p)
            if info:
                resolutions.append((info['width'], info['height']))
            else:
                corrupted += 1

        # Detection analysis
        avg_boxes = 0
        if "yolov8" in path.lower() or name != "Khana":
            label_dir = path.replace("images", "labels") if "images" in path else path.replace("train", "train/labels")
            # Adjustment for Roboflow structure
            if not os.path.exists(label_dir):
                label_dir = os.path.join(os.path.dirname(path), "labels") # Roboflow usually has images/train and labels/train
                # Let's try to find it
                test_path = path.replace("train", "train/labels")
                if os.path.exists(test_path): label_dir = test_path
            
            box_counts = analyze_yolo_labels(label_dir)
            if box_counts:
                avg_boxes = sum(box_counts) / len(box_counts)

        report.append({
            "Dataset": name,
            "Total Images (Est)": len(img_files),
            "Avg Resolution": f"{int(sum(r[0] for r in resolutions)/len(resolutions))}x{int(sum(r[1] for r in resolutions)/len(resolutions))}" if resolutions else "N/A",
            "Corrupted %": (corrupted / sample_size) * 100 if sample_size > 0 else 0,
            "Avg Boxes/Img": f"{avg_boxes:.2f}" if avg_boxes > 0 else "N/A (Classification)"
        })

    df_report = pd.DataFrame(report)
    print("\n--- 📊 Local Data Quality Baseline ---")
    print(df_report.to_string(index=False))
    
    # Save to CSV for the paper's 'Methodology' section
    os.makedirs("research/data_analysis/results", exist_ok=True)
    df_report.to_csv("research/data_analysis/results/local_quality_report.csv", index=False)

if __name__ == "__main__":
    assess_local_quality()
