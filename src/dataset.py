import json
import os
from PIL import Image
import torch
from torch.utils.data import Dataset

class DeepFashionDataset(Dataset):
    def __init__(self, json_path, classes, transform=None):
        """
        Args:
            json_path: Path to the master JSON file.
            classes: List of the top 5 category names (Requirement 3.1).
            transform: Image transformations.
        """
        if not os.path.exists(json_path):
            raise FileNotFoundError(f"JSON file not found at {json_path}")

        with open(json_path) as f:
            full_annotations = json.load(f)

        self.classes = classes
        self.transform = transform
        self.image_paths = []
        self.annotations = {}

        # Requirement 3.1: Pruning
        # Only keep images that contain at least one of the top 5 categories
        for img_path, items in full_annotations.items():
            valid_items = [it for it in items if it["category_name"] in self.classes]
            if len(valid_items) > 0:
                self.image_paths.append(img_path)
                self.annotations[img_path] = valid_items

        print(f"✅ Dataset initialized. Found {len(self.image_paths)} images containing the top 5 categories.")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        
        # In a real environment, ensure the path is relative to your data folder
        image = Image.open(img_path).convert("RGB")

        if self.transform:
            image = self.transform(image)

        # Multi-label vector (Requirement 3.1 Classification)
        label = torch.zeros(len(self.classes))
        items = self.annotations[img_path]

        for item in items:
            cat = item["category_name"]
            if cat in self.classes:
                label[self.classes.index(cat)] = 1

        return image, label