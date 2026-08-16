import os
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image

class AI4MARSDataset(Dataset):
    """
    PyTorch Dataset for the AI4MARS (Curiosity) dataset.
    
    Args:
        data_pairs (list): List of dictionaries containing matched 'image' and 'mask' paths.
        transforms (albumentations.Compose, optional): Albumentations transform pipeline.
    """
    
    def __init__(self, data_pairs: list, transforms=None):
        super().__init__()
        self.data_pairs = data_pairs
        self.transforms = transforms

    def __len__(self):
        return len(self.data_pairs)

    def __getitem__(self, idx):
        pair = self.data_pairs[idx]
        
        # 1. Load Image
        # Images could be .jpg, .png, etc. Convert to RGB for standard 3-channel CNN backbones.
        image = Image.open(pair['image']).convert("RGB")
        image_np = np.array(image)
        
        # 2. Load Mask
        # Masks are grayscale (mode L). Classes are 0,1,2,3, and 255 (ignore)
        mask = Image.open(pair['mask'])
        mask_np = np.array(mask, dtype=np.uint8)
        
        # 3. Apply Albumentations Transforms
        # Albumentations automatically uses nearest-neighbor interpolation for masks 
        # to ensure class IDs (0, 1, 2, 3, 255) are strictly preserved during resizing/rotation.
        if self.transforms:
            augmented = self.transforms(image=image_np, mask=mask_np)
            image_tensor = augmented['image']
            mask_tensor = augmented['mask']
        else:
            # Fallback if no transforms are provided (not recommended)
            # Swap channels (HWC -> CHW) for PyTorch
            image_tensor = torch.from_numpy(image_np.transpose(2, 0, 1)).float() / 255.0
            mask_tensor = torch.from_numpy(mask_np).long()
            
        # Ensure mask is LongTensor for CrossEntropyLoss
        mask_tensor = mask_tensor.long()
            
        return image_tensor, mask_tensor
