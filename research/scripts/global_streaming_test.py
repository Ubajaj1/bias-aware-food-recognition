from datasets import load_dataset
import os
import cv2
import numpy as np
from ultralytics import YOLO
import yaml
from PIL import Image

def global_streaming_test(num_samples=50):
    print(f"--- 🌍 Initializing Global Streaming Test ({num_samples} samples) ---")
    
    # 1. Load the dataset
    try:
        ds = load_dataset("worldcuisines/vqa", "task1", streaming=True, split="test_small")
    except Exception as e:
        print(f"Error loading dataset: {e}")
        return

    # 2. Setup output directories
    output_dir = "research/data/global_testing/images"
    os.makedirs(output_dir, exist_ok=True)
    
    # 3. Load taxonomy
    with open("research/metadata/unified_taxonomy.yaml", "r") as f:
        taxonomy = yaml.safe_load(f)
    class_names = taxonomy['names']

    # 4. Load the current best model
    model_path = "runs/detect/baseline_indian_food/weights/best.pt"
    if not os.path.exists(model_path):
        print(f"❌ Model weights not found at {model_path}.")
        return 
    
    model = YOLO(model_path)
    print(f"✅ Loaded model from {model_path}")

    # 5. Stream and Sample
    import requests
    from io import BytesIO
    
    count = 0
    detected_count = 0
    results = []

    for item in ds:
        if count >= num_samples:
            break
            
        img_url = item['image_url']
        food_id = item.get('food_id', 'unknown')
        lang = item.get('lang', 'unknown')
        
        try:
            headers = {'User-Agent': 'Mozilla/5.0 (AI Food Research)'}
            response = requests.get(img_url, headers=headers, timeout=10)
            img = Image.open(BytesIO(response.content)).convert("RGB")
        except Exception as e:
            # print(f"Skipping sample {count} due to download error: {e}")
            continue

        # Save image locally
        img_filename = f"global_{count}_{lang}_{food_id}.jpg"
        img_path = os.path.join(output_dir, img_filename)
        img.save(img_path)
        
        # Run Inference
        prediction = "No Detection"
        pred_results = model(img_path, verbose=False)
        
        if len(pred_results) > 0 and len(pred_results[0].boxes) > 0:
            top_idx = int(pred_results[0].boxes.cls[0])
            conf = float(pred_results[0].boxes.conf[0])
            pred_label = class_names[top_idx]
            prediction = f"{pred_label} ({conf:.2f})"
            detected_count += 1
        
        print(f"[{count+1}/{num_samples}] Lang={lang}, ID={food_id} -> Predicted: {prediction}")
        
        results.append({
            "actual_id": food_id,
            "lang": lang,
            "prediction": prediction
        })
        
        count += 1

    print(f"\n✅ Streaming test complete.")
    print(f"📊 Summary: {detected_count}/{count} images had food detected.")
    print(f"📁 Images saved to {output_dir}")

if __name__ == "__main__":
    global_streaming_test(num_samples=50)
