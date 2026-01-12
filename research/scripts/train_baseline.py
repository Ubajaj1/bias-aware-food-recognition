from ultralytics import YOLO
import os

def train_baseline():
    # Path to the last checkpoint
    last_ckpt = "runs/detect/baseline_indian_food/weights/last.pt"
    
    if os.path.exists(last_ckpt):
        print(f"🔄 Resuming training from {last_ckpt}")
        model = YOLO(last_ckpt)
        results = model.train(resume=True)
    else:
        # 1. Load a pretrained YOLOv8n model
        model = YOLO('yolov8n.pt') 
        # 2. Path to our data.yaml
        data_path = os.path.abspath("research/data/training/dataset/data.yaml")
        # 3. Start Training
        results = model.train(
            data=data_path,
            epochs=30,
            imgsz=640,
            batch=16,
            name='baseline_indian_food',
            device='mps'
        )

    print("✅ Training complete. Results saved in 'runs/detect/baseline_indian_food'")

if __name__ == "__main__":
    train_baseline()
