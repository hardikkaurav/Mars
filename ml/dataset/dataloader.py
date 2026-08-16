import os
from glob import glob
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

from .dataset import AI4MARSDataset
from .transforms import get_train_transforms, get_val_transforms

def build_pairs(mask_dir, img_dir, is_test=False):
    """
    Scans the mask and image directories and builds matched pairs based on 
    the filename stem, ignoring case and extension.
    """
    mask_files = glob(os.path.join(mask_dir, "*.png"))
    
    # Supported image extensions case-insensitive
    valid_exts = {'.jpg', '.jpeg', '.png'}
    
    # Build image map: {stem: full_path}
    if not os.path.exists(img_dir):
        return [], 0, 0
        
    image_files = os.listdir(img_dir)
    image_map = {}
    for f in image_files:
        ext = os.path.splitext(f)[1].lower()
        if ext in valid_exts:
            base = os.path.splitext(f)[0]
            image_map[base] = os.path.join(img_dir, f)
            
    pairs = []
    missing_count = 0
    
    for mask_path in mask_files:
        mask_base = os.path.basename(mask_path)
        base = os.path.splitext(mask_base)[0]
        
        # Strip '_merged' suffix for test labels to match image stems
        if is_test:
            stem = base.replace('_merged', '')
        else:
            stem = base
            
        if stem in image_map:
            pairs.append({
                'image': image_map[stem],
                'mask': mask_path
            })
        else:
            missing_count += 1
            
    return pairs, len(mask_files), missing_count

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
    """
    msl_dir = os.path.join(data_dir, 'msl')
    images_dir = os.path.join(msl_dir, 'images', 'edr')
    
    # 1. Gather Training/Validation Pairs
    train_labels_dir = os.path.join(msl_dir, 'labels', 'train')
    train_all_pairs, total_train_masks, train_missing = build_pairs(train_labels_dir, images_dir, is_test=False)
    
    print(f"--- Training Data Pairing ---")
    print(f"Total training masks: {total_train_masks}")
    print(f"Matched images: {len(train_all_pairs)}")
    print(f"Missing images: {train_missing}")
    
    if len(train_all_pairs) == 0:
        raise ValueError("Failed to match any training images to masks! Check your dataset paths and filenames.")
        
    train_pairs, val_pairs = train_test_split(
        train_all_pairs, 
        test_size=val_split, 
        random_state=random_seed
    )
    
    # 2. Gather Test Pairs
    test_labels_dir = os.path.join(msl_dir, 'labels', 'test', test_level)
    test_pairs, total_test_masks, test_missing = build_pairs(test_labels_dir, images_dir, is_test=True)
    
    print(f"\n--- Test Data Pairing ({test_level}) ---")
    print(f"Total test masks: {total_test_masks}")
    print(f"Matched images: {len(test_pairs)}")
    print(f"Missing images: {test_missing}\n")
    
    # 3. Create Dataset Instances
    train_dataset = AI4MARSDataset(
        data_pairs=train_pairs,
        transforms=get_train_transforms(image_size)
    )
    
    val_dataset = AI4MARSDataset(
        data_pairs=val_pairs,
        transforms=get_val_transforms(image_size)
    )
    
    test_dataset = AI4MARSDataset(
        data_pairs=test_pairs,
        transforms=get_val_transforms(image_size)
    )
    
    # 4. Create DataLoaders
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, 
        num_workers=num_workers, pin_memory=True, drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, 
        num_workers=num_workers, pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False, 
        num_workers=num_workers, pin_memory=True
    )
    
    return {
        'train': train_loader,
        'val': val_loader,
        'test': test_loader
    }
