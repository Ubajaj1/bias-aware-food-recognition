import os
import shutil
import yaml
from tqdm import tqdm
import random

def flatten_khana(sample_size=500):
    with open("research/metadata/unified_taxonomy.yaml", "r") as f:
        taxonomy = yaml.safe_load(f)
    
    class_to_id = {name: i for i, name in enumerate(taxonomy['names'])}
    khana_mapping = taxonomy['mapping']['Khana']
    
    src_base = "research/data/raw/khana"
    dst_base = "research/data/processed/khana_flat"
    os.makedirs(os.path.join(dst_base, "images"), exist_ok=True)
    os.makedirs(os.path.join(dst_base, "labels"), exist_ok=True)
    
    categories = [d for d in os.listdir(src_base) if os.path.isdir(os.path.join(src_base, d))]
    
    total_processed = 0
    
    for cat in tqdm(categories, desc="Flattening Khana"):
        norm_cat = khana_mapping.get(cat)
        if norm_cat not in class_to_id:
            print(f"Warning: category {cat} not in taxonomy.")
            continue
            
        cls_id = class_to_id[norm_cat]
        cat_path = os.path.join(src_base, cat)
        files = [f for f in os.listdir(cat_path) if os.path.isfile(os.path.join(cat_path, f)) and f != ".DS_Store"]
        
        # Sample if needed
        if len(files) > sample_size:
            files = random.sample(files, sample_size)
            
        for f in files:
            # Handle files without extensions - check if they are images
            # For simplicity, we'll append .jpg to the destination
            src_p = os.path.join(cat_path, f)
            new_name = f"{norm_cat}_{f}"
            if not new_name.endswith(".jpg"):
                new_name += ".jpg"
                
            dst_img_p = os.path.join(dst_base, "images", new_name)
            dst_lbl_p = os.path.join(dst_base, "labels", new_name.replace(".jpg", ".txt"))
            
            # Copy image
            shutil.copy2(src_p, dst_img_p)
            
            # Create dummy YOLO label (full image)
            with open(dst_lbl_p, "w") as lf:
                lf.write(f"{cls_id} 0.5 0.5 1.0 1.0\n")
            
            total_processed += 1

    print(f"✅ Flattened {total_processed} images from Khana into {dst_base}")

if __name__ == "__main__":
    flatten_khana(sample_size=300) # Slightly lower for speed/space during initial setup
