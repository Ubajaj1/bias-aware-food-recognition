# Dataset Collection Guide

To build our **Bias-Aware Master Dataset**, we need to download the **Full ZIP** for each dataset (containing Train, Valid, and Test splits). 

### 1. IndianFoodNet (30 Classes)
- **Source:** [Roboflow Universe](https://universe.roboflow.com/ritu-agarwal-62g4w/indianfoodnet-30)
- **Format:** Choose **YOLOv8** when downloading.
- **Action:** Download the ZIP and extract its contents (train, valid, test, and data.yaml) into:
  - `research/data/raw/indian_food_net/`

### 2. IndianFood10/20 (Platters/Thalis)
- **Source:** [IndianFood10/20 Roboflow](https://universe.roboflow.com/ritu-agarwal-62g4w/indianfood10) (or Kaggle)
- **Format:** Choose **YOLOv8** format.
- **Action:** Extract its contents (train, valid, test) into:
  - `research/data/raw/indian_food_20/`

### 3. Khana (Scale/Taxonomy)
- **Source:** [Google Drive](https://drive.google.com/drive/folders/1PWyJdkizw5ABBd8BIAnr_FZq91YZ2Uo0?usp=sharing)
- **Action:** Extract the images into:
  - `research/data/raw/khana/`
  - *Note:* Khana doesn't come with detection folders; we will create them ourselves later.

---

### 🧠 Why are we downloading all three (Train/Val/Test)?

In research, we cannot just mix everything into one bucket. We will:
1.  **Keep them grouped:** We want to see if our model performs better on "IndianFoodNet Test Set" than on "IndianFood20 Test Set". This is how we find **Dataset Bias**.
2.  **Unify for Training:** When we actually start training, we will create a `Master_Train` folder that links to all the individual `train` folders.

### 📍 Next Steps after Downloading:
Once you have the files in the `raw/` folders, I will provide a script that:
- **Renames files** (e.g., `001.jpg` -> `ifn_001.jpg`) to avoid name collisions.
- **Aggregates labels** into a single master format.
- **Prepares the YOLOv8 config file.**
