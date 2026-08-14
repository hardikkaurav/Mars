import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet50, ResNet50_Weights
from torch.utils.tensorboard import SummaryWriter
from torch.amp import GradScaler

# -------------------------------------------------------------
# DeepLabV3+ Architecture
# -------------------------------------------------------------

class ASPPConv(nn.Sequential):
    def __init__(self, in_channels, out_channels, dilation):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, 3, padding=dilation, dilation=dilation, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

class ASPPPooling(nn.Sequential):
    def __init__(self, in_channels, out_channels):
        super().__init__(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        size = x.shape[-2:]
        for mod in self:
            x = mod(x)
        return F.interpolate(x, size=size, mode='bilinear', align_corners=False)

class ASPP(nn.Module):
    def __init__(self, in_channels, out_channels, atrous_rates):
        super().__init__()
        modules = []
        # 1x1 Conv
        modules.append(nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        ))
        # Atrous Convolutions
        for rate in atrous_rates:
            modules.append(ASPPConv(in_channels, out_channels, rate))
        # Global Average Pooling
        modules.append(ASPPPooling(in_channels, out_channels))
        
        self.convs = nn.ModuleList(modules)
        self.project = nn.Sequential(
            nn.Conv2d(len(self.convs) * out_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5)
        )

    def forward(self, x):
        res = [conv(x) for conv in self.convs]
        return self.project(torch.cat(res, dim=1))

class DeepLabV3Plus(nn.Module):
    """
    DeepLabV3+ with a torchvision ResNet50 backbone.
    Utilizes Atrous Spatial Pyramid Pooling (ASPP) and a low-level feature decoder.
    """
    def __init__(self, num_classes=4):
        super().__init__()
        
        # Load pre-trained ResNet50 backbone
        # Output stride 16 (replace_stride_with_dilation at layer4)
        backbone = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1, 
                            replace_stride_with_dilation=[False, False, True])
        
        # Low-level features: conv1 + layer1 (stride 4, 256 channels)
        self.low_level = nn.Sequential(
            backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool, backbone.layer1
        )
        
        # High-level features: layer2 + layer3 + layer4 (stride 16, 2048 channels)
        self.high_level = nn.Sequential(
            backbone.layer2, backbone.layer3, backbone.layer4
        )
        
        # ASPP module expects 2048 channels from ResNet50 layer4
        self.aspp = ASPP(in_channels=2048, out_channels=256, atrous_rates=[6, 12, 18])
        
        # Decoder
        self.low_level_proj = nn.Sequential(
            nn.Conv2d(256, 48, 1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True)
        )
        
        self.decoder = nn.Sequential(
            nn.Conv2d(256 + 48, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Conv2d(256, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Conv2d(256, num_classes, 1)
        )

    def forward(self, x):
        input_shape = x.shape[-2:]
        
        # Feature extraction
        low_level_feat = self.low_level(x)
        high_level_feat = self.high_level(low_level_feat)
        
        # ASPP
        x_aspp = self.aspp(high_level_feat)
        
        # Decode
        low_level_proj = self.low_level_proj(low_level_feat)
        x_aspp_up = F.interpolate(x_aspp, size=low_level_proj.shape[-2:], mode='bilinear', align_corners=False)
        
        x_concat = torch.cat([x_aspp_up, low_level_proj], dim=1)
        x_out = self.decoder(x_concat)
        
        # Final upsample
        out = F.interpolate(x_out, size=input_shape, mode='bilinear', align_corners=False)
        return out

# -------------------------------------------------------------
# Training Utilities (Checkpointing, Early Stopping, Context)
# -------------------------------------------------------------

class ModelCheckpoint:
    """Saves the best model based on validation mIoU."""
    def __init__(self, save_dir="checkpoints", model_name="deeplabv3plus_best.pth"):
        self.save_dir = save_dir
        self.model_name = model_name
        self.best_miou = 0.0
        os.makedirs(self.save_dir, exist_ok=True)
        
    def __call__(self, model, optimizer, epoch, miou):
        if miou > self.best_miou:
            self.best_miou = miou
            save_path = os.path.join(self.save_dir, self.model_name)
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'miou': miou
            }, save_path)
            print(f"Model saved to {save_path} (mIoU: {miou:.4f})")

class EarlyStopping:
    """Triggers early stopping if validation loss doesn't improve after `patience` epochs."""
    def __init__(self, patience=5, min_delta=0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False

    def __call__(self, val_loss):
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.counter = 0

class TrainingContext:
    """
    Provides context objects for modern PyTorch training:
    - TensorBoard SummaryWriter for logging metrics.
    - Mixed Precision GradScaler for memory efficiency and speed.
    """
    def __init__(self, log_dir="runs/ai4mars", use_amp=True, device="cuda"):
        self.writer = SummaryWriter(log_dir=log_dir)
        self.use_amp = use_amp
        self.device = device
        self.scaler = GradScaler('cuda') if use_amp and device == "cuda" else None

    def close(self):
        self.writer.close()
