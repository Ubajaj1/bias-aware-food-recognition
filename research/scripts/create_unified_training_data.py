import os
import shutil
import yaml
from tqdm import tqdm
import random

def create_unified_dataset():
    # 1. Load Taxonomy
    with open("research/metadata/unified_taxonomy.yaml", "r") as f:
        taxonomy = yaml.safe_load(f)
    
    global_names = taxonomy['names']
    class_to_id = {name: i for i, name in enumerate(global_names)}
    
    # 2. Setup Destination
    dst_root = "research/data/training/dataset"
    for split in ['train', 'val']:
        os.makedirs(os.path.join(dst_root, "images", split), exist_ok=True)
        os.makedirs(os.path.join(dst_root, "labels", split), exist_ok=True)

    def process_roboflow_dataset(src_path, dataset_key, mapping):
        print(f"--- Processing {dataset_key} ---")
        # Roboflow structure: train/valid/test
        # We'll merge 'test' into 'val' for a stronger baseline eval
        splits = {'train': 'train', 'valid': 'val', 'test': 'val'}
        
        for roboflow_split, dst_split in splits.items():
            img_dir = os.path.join(src_path, roboflow_split, "images")
            lbl_dir = os.path.join(src_path, roboflow_split, "labels")
            
            if not os.path.exists(img_dir): continue
            
            files = [f for f in os.listdir(img_dir) if f.endswith(('.jpg', '.jpeg', '.png'))]
            for f in tqdm(files, desc=f"{dataset_key} {roboflow_split}"):
                # Copy Image
                src_img = os.path.join(img_dir, f)
                dst_img = os.path.join(dst_root, "images", dst_split, f"{dataset_key}_{f}")
                shutil.copy2(src_img, dst_img)
                
                # Remap and Copy Label
                lbl_name = os.path.splitext(f)[0] + ".txt"
                src_lbl = os.path.join(lbl_dir, lbl_name)
                dst_lbl = os.path.join(dst_root, "labels", dst_split, f"{dataset_key}_{lbl_name}")
                
                if os.path.exists(src_lbl):
                    with open(src_lbl, 'r') as fr:
                        lines = fr.readlines()
                    
                    with open(dst_lbl, 'w') as fw:
                        for line in lines:
                            parts = line.split()
                            if not parts: continue
                            local_id = int(parts[0])
                            
                            # Get normalized name from taxonomy mapping
                            norm_name = mapping.get(local_id)
                            if norm_name and norm_name in class_to_id:
                                global_id = class_to_id[norm_name]
                                fw.write(f"{global_id} {' '.join(parts[1:])}\n")

    # 3. Process IndianFoodNet
    process_roboflow_dataset(
        "research/data/raw/IndianFoodNet.v1i.yolov8", 
        "ifnet", 
        taxonomy['mapping']['IndianFoodNet']
    )

    # 4. Process indianfood10
    process_roboflow_dataset(
        "research/data/raw/indianfood10.v1i.yolov8", 
        "if10", 
        taxonomy['mapping']['indianfood10']
    )

    # 5. Process Khana (It's already flat and globally indexed)
    print("--- Processing Khana ---")
    khana_img_dir = "research/data/processed/khana_flat/images"
    khana_lbl_dir = "research/data/processed/khana_flat/labels"
    
    khana_files = [f for f in os.listdir(khana_img_dir) if f.endswith(".jpg")]
    random.shuffle(khana_files)
    
    # 80/20 split
    split_idx = int(len(khana_files) * 0.8)
    train_files = khana_files[:split_idx]
    val_files = khana_files[split_idx:]

    for f_list, split in [(train_files, 'train'), (val_files, 'val')]:
        for f in tqdm(f_list, desc=f"Khana {split}"):
            shutil.copy2(os.path.join(khana_img_dir, f), os.path.join(dst_root, "images", split, f))
            shutil.copy2(os.path.join(khana_lbl_dir, f.replace(".jpg", ".txt")), os.path.join(dst_root, "labels", split, f.replace(".jpg", ".txt")))

    # 6. Create data.yaml
    yolo_data = {
        'train': os.path.abspath(os.path.join(dst_root, "images/train")),
        'val': os.path.abspath(os.path.join(dst_root, "images/val")),
        'nc': len(global_names),
        'names': global_names
    }
    
    with open(os.path.join(dst_root, "data.yaml"), 'w') as f:
        yaml.dump(yolo_data, f, sort_keys=False)

    print(f"\n✅ Unified dataset created at {dst_root}")
    print(f"Total Images: {len(os.listdir(os.path.join(dst_root, 'images', 'train'))) + len(os.listdir(os.path.join(dst_root, 'images', 'val')))}")

if __name__ == "__main__":
    create_unified_dataset()
