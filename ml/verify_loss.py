import torch
from training.loss import SemanticSegmentationLoss

def verify():
    print("Initializing SemanticSegmentationLoss...")
    loss_fn = SemanticSegmentationLoss(num_classes=4, ignore_index=255)
    
    print(f"Has class_weights attribute? {hasattr(loss_fn, 'class_weights')}")
    weights = loss_fn.class_weights.numpy()
    print(f"Weights length: {len(weights)}")
    print(f"Weights array: {weights}")
    
    # Dummy forward pass
    print("\nRunning dummy forward pass...")
    logits = torch.randn(2, 4, 512, 512)
    
    # Targets with classes 0, 1, 2, 3 and 255
    targets = torch.randint(0, 4, (2, 512, 512))
    targets[0, :256, :] = 255
    
    loss_val = loss_fn(logits, targets)
    print(f"Forward pass successful. Loss value: {loss_val.item():.4f}")

if __name__ == '__main__':
    verify()
