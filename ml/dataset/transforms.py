import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2

def get_train_transforms(image_size: int = 512):
    """
    Returns the Albumentations transformation pipeline for the training set.
    Includes spatial and pixel-level augmentations, resize, and normalization.
    """
    return A.Compose([
        # Resize image and mask to the target dimensions using nearest-neighbor for mask
        A.Resize(height=image_size, width=image_size, interpolation=cv2.INTER_LINEAR),
        
        # Spatial augmentations
        A.HorizontalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.Affine(scale=(0.9, 1.1), translate_percent=(-0.0625, 0.0625), rotate=(-15, 15), 
                 cval=0, cval_mask=255, p=0.5),
        
        # Pixel-level augmentations (only applied to the image, not the mask)
        A.RandomBrightnessContrast(p=0.2),
        
        # Normalize using standard ImageNet mean and std
        # Even though input is grayscale converted to RGB, ImageNet norm helps pretrained backbones
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        
        # Convert NumPy arrays to PyTorch Tensors
        ToTensorV2()
    ], is_check_shapes=False) # is_check_shapes=False avoids strict shape checks if single-channel mask is passed

def get_val_transforms(image_size: int = 512):
    """
    Returns the transformation pipeline for the validation/test set.
    Only includes resize and normalization (no augmentations).
    """
    return A.Compose([
        A.Resize(height=image_size, width=image_size, interpolation=cv2.INTER_LINEAR),
        A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ToTensorV2()
    ], is_check_shapes=False)
