import argparse
import torch
from dataset.dataloader import get_dataloaders
import numpy as np
import time

def test(data_dir):
    print("Initializing dataloaders...")
    start = time.time()
    loaders = get_dataloaders(
        data_dir=data_dir, 
        batch_size=4, 
        num_workers=2, 
        image_size=512
    )
    print(f"Initialized in {time.time() - start:.2f}s")
    
    train_loader = loaders['train']
    print(f"Train batches: {len(train_loader)}")
    
    # Fetch one batch
    images, masks = next(iter(train_loader))
    
    print(f"Image tensor shape: {images.shape} (Expected: [4, 3, 512, 512])")
    print(f"Mask tensor shape: {masks.shape} (Expected: [4, 512, 512])")
    print(f"Image dtype: {images.dtype}, Mask dtype: {masks.dtype}")
    
    # Check unique values in the mask to ensure class indices and 255 (ignore) are preserved
    unique_vals = torch.unique(masks).numpy()
    print(f"Unique values in batch masks: {unique_vals}")
    
    assert images.shape == (4, 3, 512, 512)
    assert masks.shape == (4, 512, 512)
    print("Test passed successfully!")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Test AI4MARS Dataloaders")
    parser.add_argument("--data_dir", type=str, required=True, help="Path to AI4MARS dataset root")
    args = parser.parse_args()
    
    test(args.data_dir)
