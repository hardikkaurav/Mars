import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import torch
from collections import Counter

# Define AI4MARS specific classes and colors
AI4MARS_CLASSES = {
    0: 'Soil',
    1: 'Bedrock',
    2: 'Sand',
    3: 'Big Rock',
    255: 'NULL (Ignore)'
}

# Color mapping for visualization (RGB)
AI4MARS_COLORS = {
    0: [0.6, 0.4, 0.2],   # Brown for Soil
    1: [0.5, 0.5, 0.5],   # Gray for Bedrock
    2: [0.9, 0.8, 0.2],   # Yellow for Sand
    3: [0.8, 0.2, 0.2],   # Red for Big Rock
    255: [0.0, 0.0, 0.0]  # Black for NULL
}

def unnormalize(tensor: torch.Tensor, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
    """
    Reverses the ImageNet normalization for visualization.
    Converts a [C, H, W] PyTorch tensor back to a [H, W, C] numpy array in range [0, 1].
    """
    mean = torch.tensor(mean).view(3, 1, 1)
    std = torch.tensor(std).view(3, 1, 1)
    tensor = tensor * std + mean
    tensor = torch.clamp(tensor, 0, 1)
    return tensor.permute(1, 2, 0).cpu().numpy()

def decode_mask(mask: np.ndarray):
    """
    Converts a 2D integer mask into an RGB image using the AI4MARS_COLORS mapping.
    """
    rgb = np.zeros((mask.shape[0], mask.shape[1], 3), dtype=np.float32)
    for class_id, color in AI4MARS_COLORS.items():
        rgb[mask == class_id] = color
    return rgb

def visualize_sample(image_tensor: torch.Tensor, mask_tensor: torch.Tensor, title: str = "AI4MARS Sample"):
    """
    Displays the Original Image, Segmentation Mask, and Overlay side-by-side.
    """
    image_np = unnormalize(image_tensor)
    mask_np = mask_tensor.cpu().numpy()
    
    mask_rgb = decode_mask(mask_np)
    
    # Create overlay (blend image and mask)
    # Ignore NULL regions (255) in the overlay by keeping them as original image pixels
    overlay = image_np.copy()
    valid_mask = mask_np != 255
    overlay[valid_mask] = overlay[valid_mask] * 0.4 + mask_rgb[valid_mask] * 0.6
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle(title, fontsize=16)
    
    axes[0].imshow(image_np)
    axes[0].set_title("Original Image")
    axes[0].axis("off")
    
    axes[1].imshow(mask_rgb)
    axes[1].set_title("Segmentation Mask")
    axes[1].axis("off")
    
    axes[2].imshow(overlay)
    axes[2].set_title("Overlay")
    axes[2].axis("off")
    
    # Add a legend to the mask subplot
    handles = [plt.Rectangle((0,0),1,1, color=color) for color in AI4MARS_COLORS.values()]
    labels = list(AI4MARS_CLASSES.values())
    fig.legend(handles, labels, loc='lower center', ncol=5, bbox_to_anchor=(0.5, 0.0))
    
    plt.tight_layout(rect=[0, 0.05, 1, 1])
    plt.show()

def visualize_random_samples(dataloader, num_samples: int = 3):
    """
    Fetches a batch from the dataloader and plots random samples.
    """
    images, masks = next(iter(dataloader))
    batch_size = images.shape[0]
    num_samples = min(num_samples, batch_size)
    
    for i in range(num_samples):
        visualize_sample(images[i], masks[i], title=f"Random Sample {i+1}/{num_samples}")

def plot_dataset_statistics(dataloader, max_batches: int = 50):
    """
    Calculates and plots class pixel distribution over a subset of the dataset.
    Args:
        dataloader: PyTorch DataLoader
        max_batches (int): Limit the number of batches to compute stats quickly.
    """
    print(f"Calculating statistics over up to {max_batches} batches...")
    
    pixel_counts = Counter()
    total_pixels = 0
    
    for i, (images, masks) in enumerate(dataloader):
        if i >= max_batches:
            break
            
        # Flatten mask and count pixel values
        masks_np = masks.cpu().numpy().flatten()
        batch_counts = Counter(masks_np)
        pixel_counts.update(batch_counts)
        total_pixels += len(masks_np)
        
    print("Statistics calculation complete.")
    
    # Prepare data for plotting
    classes = []
    percentages = []
    colors = []
    
    for class_id, name in AI4MARS_CLASSES.items():
        count = pixel_counts.get(class_id, 0)
        pct = (count / total_pixels) * 100 if total_pixels > 0 else 0
        classes.append(name)
        percentages.append(pct)
        colors.append(AI4MARS_COLORS[class_id])
        
        print(f"Class: {name:15} | Pixels: {count:12,} | Percentage: {pct:5.2f}%")
        
    # Plotting Pixel Distribution
    plt.figure(figsize=(10, 6))
    bars = plt.bar(classes, percentages, color=colors, edgecolor='black')
    
    # Add percentage labels on top of bars
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, yval + 0.5, f"{yval:.1f}%", ha='center', va='bottom', fontsize=10)
        
    plt.title("Pixel Class Distribution in Dataset")
    plt.ylabel("Percentage of Total Pixels (%)")
    plt.ylim(0, 100)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    # Example usage script
    # To run this script: PYTHONPATH=.. python visualize.py
    from dataloader import get_dataloaders
    import os
    
    data_dir = '/Users/user/Downloads/ai4mars-dataset-merged-0.1'
    
    if os.path.exists(data_dir):
        print("Initializing dataloaders for visualization...")
        loaders = get_dataloaders(data_dir=data_dir, batch_size=4, num_workers=0)
        train_loader = loaders['train']
        
        print("Visualizing 2 random samples from the training set...")
        visualize_random_samples(train_loader, num_samples=2)
        
        print("\nPlotting dataset statistics...")
        plot_dataset_statistics(train_loader, max_batches=10)
    else:
        print(f"Dataset not found at {data_dir}. Cannot run example.")
