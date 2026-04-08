"""
predictor.py — Student inference file for hidden evaluation.

╔══════════════════════════════════════════════════════════════════╗
║  DO NOT RENAME ANY FUNCTION.                                    ║
║  DO NOT CHANGE FUNCTION SIGNATURES.                             ║
║  DO NOT REMOVE ANY FUNCTION.                                    ║
║  DO NOT RENAME CLS_CLASS_MAPPING or SEG_CLASS_MAPPING.          ║
║  You may add helper functions / imports as needed.              ║
╚══════════════════════════════════════════════════════════════════╝

Tasks
-----
  Task 3.1  — Multi-label image-level classification (5 classes).
  Task 3.2  — Object detection + instance segmentation (5 classes).

You must implement ALL FOUR functions below.

Class Mappings
--------------
  Fill in the two dictionaries below (CLS_CLASS_MAPPING, SEG_CLASS_MAPPING)
  to map your model's output indices to the canonical category names.

  The canonical 5 categories (from the DeepFashion2 subset) are:
      short sleeve top, long sleeve top, trousers, shorts, skirt

  Your indices can be in any order, but the category name strings
  must match exactly (case-insensitive). Background class is optional
  but recommended for detection/segmentation models — the evaluator
  will automatically ignore it.

  Important: Masks must be at the ORIGINAL image resolution.
  If your model internally resizes images, resize the masks back
  to the input image dimensions before returning them.

Model Weights
-------------
  Place your trained weights inside  model_files/  as:
      model_files/cls.pt   (or cls.pth)   — classification model
      model_files/seg.pt   (or seg.pth)   — detection + segmentation model

Evaluation Metrics
------------------
  Classification : Macro F1-score  +  Per-label macro accuracy
  Detection      : mAP @ [0.5 : 0.05 : 0.95]
  Segmentation   : Per-class mIoU (macro-averaged)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
import torchvision.transforms as transforms
import torchvision.models as models
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor


# ═══════════════════════════════════════════════════════════════════
# CLASS MAPPINGS — FILL THESE IN
# ═══════════════════════════════════════════════════════════════════

# Classification: maps your model's output index → canonical class name.
# Must have exactly 5 entries (one per clothing class, NO background).
CLS_CLASS_MAPPING: Dict[int, str] = {
    0: "short sleeve top",
    1: "trousers",
    2: "shorts",
    3: "long sleeve top",
    4: "skirt",
}

# Detection + Segmentation: maps your model's output index → class name.
# Include background if your model outputs it (evaluator will ignore it).
SEG_CLASS_MAPPING: Dict[int, str] = {
    0: "background",
    1: "short sleeve top",
    2: "trousers",
    3: "shorts",
    4: "long sleeve top",
    5: "skirt",
}


# ═══════════════════════════════════════════════════════════════════
# Helper utilities (you may modify or add more)
# ═══════════════════════════════════════════════════════════════════

def _find_weights(folder: Path, stem: str) -> Path:
    """Return the first existing weights file matching stem.pt or stem.pth."""
    for ext in (".pt", ".pth"):
        candidate = folder / "model_files" / (stem + ext)
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"No weights file found for '{stem}' in {folder / 'model_files'}"
    )


def _load_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ═══════════════════════════════════════════════════════════════════
# TASK 3.1 — CLASSIFICATION
# ═══════════════════════════════════════════════════════════════════

def load_classification_model(folder: str, device: str) -> Any:
    """
    Load your trained classification model.

    Parameters
    ----------
    folder : str
        Absolute path to your submission folder (the one containing
        this predictor.py, model_files/, class_mapping_cls.json, etc.).
    device : str
        PyTorch device string, e.g. "cuda", "mps", or "cpu".

    Returns
    -------
    model : Any
        Whatever object your predict_classification function needs.
        This is passed directly as the first argument to
        predict_classification().
    """
    weights_path = _find_weights(Path(folder), 'cls')
    
    # 1. Initialize EfficientNet-B2 Skeleton
    net = models.efficientnet_b2(weights=None)
    
    # 2. Replace the final layer for our 5 categories
    num_ftrs = net.classifier[1].in_features
    net.classifier[1] = nn.Linear(num_ftrs, len(CLS_CLASS_MAPPING))
    
    # 3. Safely load the state dict
    checkpoint = torch.load(weights_path, map_location=device)
    state_dict = checkpoint.get('model_state_dict', checkpoint)
    net.load_state_dict(state_dict)
    
    net = net.to(device)
    net.eval()
    
    # Inference Transforms (EfficientNet-B2 expects 288x288 resolution)
    transform = transforms.Compose([
        transforms.Resize((288, 288)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    
    # Return a dictionary containing the network, transforms, and device
    return {'net': net, 'transform': transform, 'device': device}


def predict_classification(model: Any, images: List[Image.Image]) -> List[Dict]:
    """
    Run multi-label classification on a list of images.
    """
    net = model['net']
    transform = model['transform']
    device = model['device']
    
    results = []
    
    with torch.no_grad():
        for img in images:
            # Ensure RGB and prepare tensor
            img_tensor = transform(img.convert("RGB")).unsqueeze(0).to(device)
            
            # Only use autocast if on CUDA (GPU) to prevent CPU BFloat16 crashes
            if 'cuda' in device:
                with torch.amp.autocast('cuda'):
                    outputs = net(img_tensor)
            else:
                outputs = net(img_tensor)
            
            # Sigmoid converts logits to probabilities (0.0 to 1.0)
            probs = torch.sigmoid(outputs).cpu().numpy()[0]
            
            # Threshold at 0.5 to create a binary multi-label vector [1, 0, 0, 1, 0]
            preds = (probs > 0.5).astype(int).tolist()
            
            results.append({"labels": preds})
            
    return results


# ═══════════════════════════════════════════════════════════════════
# TASK 3.2 — DETECTION + INSTANCE SEGMENTATION
# ═══════════════════════════════════════════════════════════════════

def load_detection_model(folder: str, device: str) -> Any:
    """
    Load your trained detection + segmentation model.
    """
    weights_path = _find_weights(Path(folder), 'seg')
    
    # 1. Initialize Mask R-CNN Skeleton (ResNet-50-FPN)
    net = models.detection.maskrcnn_resnet50_fpn(weights=None)
    
    # 2. Modify Box Predictor (Number of classes includes background = 6)
    num_classes = len(SEG_CLASS_MAPPING) 
    in_features = net.roi_heads.box_predictor.cls_score.in_features
    net.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    
    # 3. Modify Mask Predictor
    in_features_mask = net.roi_heads.mask_predictor.conv5_mask.in_channels
    hidden_layer = 256
    net.roi_heads.mask_predictor = MaskRCNNPredictor(in_features_mask, hidden_layer, num_classes)
    
    # 4. Load Weights
    checkpoint = torch.load(weights_path, map_location=device)
    state_dict = checkpoint.get('model_state_dict', checkpoint)
    net.load_state_dict(state_dict)
    
    net = net.to(device)
    net.eval()
    
    # Return a dictionary containing the network and device
    return {'net': net, 'device': device}


def predict_detection_segmentation(
    model: Any,
    images: List[Image.Image],
) -> List[Dict]:
    """
    Run detection + instance segmentation on a list of images.
    """
    net = model['net']
    device = model['device']
    
    # Mask R-CNN handles normalization internally, it just needs a [0, 1] tensor
    transform = transforms.ToTensor()
    results = []
    
    # Confidence threshold to filter weak predictions
    CONFIDENCE_THRESHOLD = 0.5
    
    with torch.no_grad():
        for img in images:
            img_tensor = transform(img.convert("RGB")).to(device)
            
            # Only use autocast if on CUDA (GPU)
            if 'cuda' in device:
                with torch.amp.autocast('cuda'):
                    preds = net([img_tensor])[0]
            else:
                preds = net([img_tensor])[0]
            
            # Filter by confidence score
            keep = preds['scores'] > CONFIDENCE_THRESHOLD
            
            # Move isolated targets to CPU and convert to python lists
            boxes = preds['boxes'][keep].cpu().numpy().tolist()
            scores = preds['scores'][keep].cpu().numpy().tolist()
            labels = preds['labels'][keep].cpu().numpy().tolist()
            
            # Masks are returned as soft probabilities shape [N, 1, H, W]
            soft_masks = preds['masks'][keep].squeeze(1).cpu().numpy()
            
            # Binarize masks at 0.5 threshold and cast to uint8
            binary_masks = (soft_masks > 0.5).astype(np.uint8)
            
            # Convert the (N, H, W) numpy array into a list of (H, W) numpy arrays
            mask_list = [binary_masks[i] for i in range(binary_masks.shape[0])]
            
            results.append({
                "boxes": boxes,
                "scores": scores,
                "labels": labels,
                "masks": mask_list
            })
            
    return results