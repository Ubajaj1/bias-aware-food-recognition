import os

label_dir = "research/data/raw/indianfood10.v1i.yolov8/train/labels"
files = sorted(os.listdir(label_dir))

mapping = {}
for f in files:
    if f.endswith(".txt"):
        prefix = f.split("_")[0]
        if prefix not in mapping:
            with open(os.path.join(label_dir, f), 'r') as file:
                line = file.readline()
                if line:
                    cls_id = line.split()[0]
                    mapping[prefix] = cls_id

# Invert mapping to get ID -> Name
id_to_name = {v: k for k, v in mapping.items()}
for i in range(10):
    print(f"{i}: {id_to_name.get(str(i), 'Unknown')}")
