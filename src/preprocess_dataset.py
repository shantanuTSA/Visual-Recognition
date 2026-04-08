import os
import json
from collections import Counter
from tqdm import tqdm

# ==========================================
# CONFIGURATION (FIXED PATHS)
# ==========================================

BASE_DIR = "/home/shantanu/Desktop/SEM 6/VR/Mini Project"

SOURCE_JSON_DIR = os.path.join(BASE_DIR, "data/train/annos")
SOURCE_IMAGE_DIR = os.path.join(BASE_DIR, "data/train/image")

OUTPUT_JSON_PATH = os.path.join(BASE_DIR, "master_train_annotations.json")

# ==========================================
# STEP 1: Find Top 5 Categories
# ==========================================

print(f"Scanning JSONs in: {SOURCE_JSON_DIR}")

json_files = [f for f in os.listdir(SOURCE_JSON_DIR) if f.endswith(".json")]

if not json_files:
    raise FileNotFoundError(f"No JSON files found in {SOURCE_JSON_DIR}")

category_counts = Counter()

for json_file in tqdm(json_files, desc="Counting Categories"):

    filepath = os.path.join(SOURCE_JSON_DIR, json_file)

    with open(filepath, "r") as f:
        data = json.load(f)

    for key, value in data.items():

        if key.startswith("item") and isinstance(value, dict):

            cat_name = value.get("category_name")

            if cat_name:
                category_counts[cat_name] += 1


top_5_tuples = category_counts.most_common(5)
top_5_classes = [cat for cat, _ in top_5_tuples]

print("\n--- Top 5 Categories ---")

for cat, count in top_5_tuples:
    print(f"{cat}: {count}")

# ==========================================
# STEP 2: Extract Valid Images
# ==========================================

print("\nBuilding master annotations...")

master_annotations = {}

image_counts_per_class = {cls: 0 for cls in top_5_classes}

total_valid_images = 0

for json_file in tqdm(json_files, desc="Processing Images"):

    img_file = json_file.replace(".json", ".jpg")

    img_path = os.path.join(SOURCE_IMAGE_DIR, img_file)

    if not os.path.exists(img_path):
        continue

    filepath = os.path.join(SOURCE_JSON_DIR, json_file)

    with open(filepath, "r") as f:
        data = json.load(f)

    filtered_items = []

    classes_in_this_image = set()

    for key, value in data.items():

        if key.startswith("item") and isinstance(value, dict):

            cat_name = value.get("category_name")

            if cat_name in top_5_classes:

                classes_in_this_image.add(cat_name)

                filtered_items.append({
                    "category_name": cat_name,
                    "category_id": value.get("category_id"),
                    "bounding_box": value.get("bounding_box"),
                    "segmentation": value.get("segmentation")
                })

    if filtered_items:

        master_annotations[img_path] = filtered_items

        total_valid_images += 1

        for cat in classes_in_this_image:
            image_counts_per_class[cat] += 1


# ==========================================
# STEP 3: Save Master JSON
# ==========================================

with open(OUTPUT_JSON_PATH, "w") as f:
    json.dump(master_annotations, f)

print(f"\nSaved annotations to: {OUTPUT_JSON_PATH}")
print(f"Total valid images retained: {total_valid_images}")

# ==========================================
# STEP 4: Compute Class Weights
# ==========================================

print("\n--- Class Weights (for BCEWithLogitsLoss) ---")

pos_weights = []

for cat in top_5_classes:

    pos_count = image_counts_per_class[cat]

    neg_count = total_valid_images - pos_count

    weight = neg_count / pos_count if pos_count > 0 else 0

    pos_weights.append(round(weight, 4))


print(f"Classes order: {top_5_classes}")
print(f"pos_weight tensor: torch.tensor({pos_weights})")
print("\nCopy this tensor into your training script.")