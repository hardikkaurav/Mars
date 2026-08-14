import os
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image

class AI4MARSDataset(Dataset):
    """
    PyTorch Dataset for the AI4MARS (Curiosity) dataset.
    
    Args:
        data_dir (str): Path to the `msl` directory containing `images` and `labels`.
        image_filenames (list): List of base filenames (e.g. "NLA_397681339EDR_F0020000AUT_04096M1").
        split (str): 'train' or 'test' (determines which label directory to load from).
        transforms (albumentations.Compose, optional): Albumentations transform pipeline.
        test_level (str): For test split, which agreement level to use (default: 'masked-gold-min1-100agree').
    """
    
    def __init__(self, data_dir: str, image_filenames: list, split: str = 'train', 
                 transforms=None, test_level: str = 'masked-gold-min1-100agree'):
        super().__init__()
        self.data_dir = data_dir
        self.image_filenames = image_filenames
        self.split = split
        self.transforms = transforms
        self.test_level = test_level
        
        self.images_dir = os.path.join(data_dir, 'images', 'edr')
        
        if split == 'train':
            self.labels_dir = os.path.join(data_dir, 'labels', 'train')
        elif split == 'test':
            self.labels_dir = os.path.join(data_dir, 'labels', 'test', test_level)
        else:
            raise ValueError(f"Unknown split: {split}")

    def __len__(self):
        return len(self.image_filenames)

    def __getitem__(self, idx):
        base_name = self.image_filenames[idx]
        
        # 1. Load Image
        # EDR images are .JPG and grayscale. We convert to RGB for standard 3-channel CNN backbones.
        img_path = os.path.join(self.images_dir, f"{base_name}.JPG")
        image = Image.open(img_path).convert("RGB")
        image_np = np.array(image)
        
        # 2. Load Mask
        # Training labels end in .png, Test labels end in _merged.png
        if self.split == 'test':
            mask_path = os.path.join(self.labels_dir, f"{base_name}_merged.png")
        else:
            mask_path = os.path.join(self.labels_dir, f"{base_name}.png")
            
        # Masks are grayscale (mode L). Classes are 0,1,2,3, and 255 (ignore)
        mask = Image.open(mask_path)
        mask_np = np.array(mask, dtype=np.uint8)
        
        # Note: We do NOT load MXY/RNG masks here because the train/test labels 
        # ALREADY have the rover and far regions set to 255 (ignore index).
        
        # 3. Apply Albumentations Transforms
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
