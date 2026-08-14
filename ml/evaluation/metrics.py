import torch
import numpy as np

class SegmentationMetrics:
    """
    Tracks and computes Pixel Accuracy and Mean Intersection over Union (mIoU).
    Automatically ignores regions defined by `ignore_index` (e.g., rover body, far distances).
    """
    def __init__(self, num_classes=4, ignore_index=255):
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.confusion_matrix = np.zeros((num_classes, num_classes))
        
    def update(self, logits, targets):
        """
        Updates the confusion matrix with predictions and ground truth.
        """
        preds = torch.argmax(logits, dim=1) # [B, H, W]
        
        # Flatten tensors and mask out ignore index
        valid_mask = targets != self.ignore_index
        
        preds = preds[valid_mask].cpu().numpy()
        targets = targets[valid_mask].cpu().numpy()
        
        # Calculate confusion matrix using numpy bincount
        hist = np.bincount(
            self.num_classes * targets + preds, 
            minlength=self.num_classes**2
        )
        self.confusion_matrix += hist.reshape((self.num_classes, self.num_classes))
        
    def compute(self):
        """
        Computes pixel accuracy and mIoU based on the accumulated confusion matrix.
        Returns a dictionary of metrics.
        """
        # Intersection = diagonal of confusion matrix
        intersection = np.diag(self.confusion_matrix)
        
        # Pixel Accuracy: total correct pixels / total valid pixels
        total_valid = self.confusion_matrix.sum()
        pixel_acc = intersection.sum() / (total_valid + 1e-6)
        
        # IoU = Intersection / (Target Sum + Prediction Sum - Intersection)
        target_sum = self.confusion_matrix.sum(axis=1)
        pred_sum = self.confusion_matrix.sum(axis=0)
        
        union = target_sum + pred_sum - intersection
        iou_per_class = intersection / (union + 1e-6)
        
        # mIoU (excluding classes that have no ground truth or predictions in the batch/epoch)
        valid_classes = union > 0
        miou = np.mean(iou_per_class[valid_classes])
        
        return {
            'pixel_accuracy': pixel_acc,
            'miou': miou,
            'class_iou': iou_per_class.tolist()
        }
        
    def reset(self):
        """Resets the state for a new epoch."""
        self.confusion_matrix = np.zeros((self.num_classes, self.num_classes))
