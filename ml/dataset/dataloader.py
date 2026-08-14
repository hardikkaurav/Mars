import os
from glob import glob
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

from .dataset import AI4MARSDataset
from .transforms import get_train_transforms, get_val_transforms

def get_dataloaders(
    data_dir: str, 
    batch_size: int = 16, 
    num_workers: int = 4, 
    val_split: float = 0.2, 
    image_size: int = 512,
    test_level: str = 'masked-gold-min1-100agree',
    random_seed: int = 42
):
    """
    Orchestrates the train, validation, and test dataloaders.
    
    Args:
        data_dir (str): Base dataset directory (should contain 'msl/' inside).
        batch_size (int): Batch size for the dataloaders.
        num_workers (int): Number of worker threads for data loading.
        val_split (float): Fraction of the training data to use for validation.
        image_size (int): Target resize dimension.
        test_level (str): Agreement level for the test set.
        random_seed (int): Seed for reproducible train/val split.
        
    Returns:
        dict: Containing 'train', 'val', and 'test' DataLoaders.
    """
    
    msl_dir = os.path.join(data_dir, 'msl')
    
    # 1. Gather Training/Validation Filenames
    train_labels_dir = os.path.join(msl_dir, 'labels', 'train')
    # Use glob to find all training masks and extract their base names
    train_mask_files = glob(os.path.join(train_labels_dir, "*.png"))
    train_basenames = [os.path.basename(f).replace('.png', '') for f in train_mask_files]
    
    # Split the basenames into train and val
    train_names, val_names = train_test_split(
        train_basenames, 
        test_size=val_split, 
        random_state=random_seed
    )
    
    # 2. Gather Test Filenames
    test_labels_dir = os.path.join(msl_dir, 'labels', 'test', test_level)
    test_mask_files = glob(os.path.join(test_labels_dir, "*_merged.png"))
    test_names = [os.path.basename(f).replace('_merged.png', '') for f in test_mask_files]
    
    # 3. Create Dataset Instances
    train_dataset = AI4MARSDataset(
        data_dir=msl_dir,
        image_filenames=train_names,
        split='train',
        transforms=get_train_transforms(image_size)
    )
    
    val_dataset = AI4MARSDataset(
        data_dir=msl_dir,
        image_filenames=val_names,
        split='train',  # Still loaded from the train folder
        transforms=get_val_transforms(image_size)
    )
    
    test_dataset = AI4MARSDataset(
        data_dir=msl_dir,
        image_filenames=test_names,
        split='test',
        test_level=test_level,
        transforms=get_val_transforms(image_size)
    )
    
    # 4. Create DataLoaders
    # pin_memory=True speeds up host to device (GPU) memory transfer
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True, 
        num_workers=num_workers, 
        pin_memory=True,
        drop_last=True # Drops the last incomplete batch to maintain consistent tensor sizes
    )
    
    val_loader = DataLoader(
        val_dataset, 
        batch_size=batch_size, 
        shuffle=False, 
        num_workers=num_workers, 
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset, 
        batch_size=batch_size, 
        shuffle=False, 
        num_workers=num_workers, 
        pin_memory=True
    )
    
    return {
        'train': train_loader,
        'val': val_loader,
        'test': test_loader
    }
