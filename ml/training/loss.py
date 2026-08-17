import torch
import torch.nn as nn
import torch.nn.functional as F

class DiceLoss(nn.Module):
    """
    Computes the multiclass Dice Loss.
    Handles the ignore_index so that masked pixels do not penalize the model.
    """
    def __init__(self, num_classes=4, ignore_index=255, smooth=1e-5):
        super().__init__()
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.smooth = smooth

    def forward(self, logits, targets):
        # logits: [B, C, H, W], targets: [B, H, W]
        probs = F.softmax(logits, dim=1)
        
        # Create a valid mask to ignore `ignore_index`
        valid_mask = (targets != self.ignore_index).float().unsqueeze(1) # [B, 1, H, W]
        
        total_loss = 0.0
        for c in range(self.num_classes):
            # Target mask for class c
            target_c = (targets == c).float().unsqueeze(1)
            
            # Predicted probability for class c
            prob_c = probs[:, c:c+1, :, :]
            
            # Mask out ignore index pixels
            target_c = target_c * valid_mask
            prob_c = prob_c * valid_mask
            
            # Calculate Dice for class c
            intersection = (prob_c * target_c).sum(dim=(2,3))
            union = prob_c.sum(dim=(2,3)) + target_c.sum(dim=(2,3))
            
            dice = (2. * intersection + self.smooth) / (union + self.smooth)
            # Loss is 1 - dice
            total_loss += (1.0 - dice).mean()
            
        return total_loss / self.num_classes

class SemanticSegmentationLoss(nn.Module):
    """
    Combined CrossEntropyLoss and DiceLoss.
    CrossEntropy provides stable gradients, while Dice Loss directly optimizes IoU 
    and handles class imbalance.
    """
    def __init__(self, num_classes=4, ignore_index=255, dice_weight=0.5, freqs=None):
        super().__init__()
        self.ignore_index = ignore_index
        self.dice_loss = DiceLoss(num_classes=num_classes, ignore_index=ignore_index)
        self.dice_weight = dice_weight
        
        # Default pixel frequencies for AI4MARS (Soil, Bedrock, Sand, Big Rock)
        if freqs is None:
            freqs = [0.20690, 0.27670, 0.06686, 0.00512]
            
        freqs_tensor = torch.tensor(freqs, dtype=torch.float32)
        # Inverse-square-root frequency weighting
        weights = 1.0 / torch.sqrt(freqs_tensor)
        # Normalize weights so their mean is 1.0
        weights = weights / weights.mean()
        
        # CrossEntropyLoss automatically registers `weight` as a buffer
        self.ce_loss = nn.CrossEntropyLoss(weight=weights, ignore_index=ignore_index)

    @property
    def class_weights(self):
        """Exposes the internal class weights cleanly so train.py doesn't depend on ce_loss."""
        return self.ce_loss.weight
        
    def forward(self, logits, targets):
        ce = self.ce_loss(logits, targets)
        dice = self.dice_loss(logits, targets)
        return ce * (1.0 - self.dice_weight) + dice * self.dice_weight
