import os
import argparse
import random
import time
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter

from dataset.dataloader import get_dataloaders
from models.model import DeepLabV3Plus, EarlyStopping
from training.loss import SemanticSegmentationLoss
from evaluation.metrics import SegmentationMetrics

def set_seed(seed):
    """Sets seed for reproducibility."""
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        # Optional: Force deterministic operations (can impact performance)
        # torch.backends.cudnn.deterministic = True
        # torch.backends.cudnn.benchmark = False

def main():
    parser = argparse.ArgumentParser(description="AI4MARS Semantic Segmentation Training")
    parser.add_argument("--data_dir", type=str, required=True, help="Path to AI4MARS dataset root")
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size per GPU")
    parser.add_argument("--learning_rate", type=float, default=1e-4, help="Initial learning rate")
    parser.add_argument("--weight_decay", type=float, default=1e-4, help="Weight decay for AdamW")
    parser.add_argument("--image_size", type=int, default=512, help="Image resize dimension")
    parser.add_argument("--num_workers", type=int, default=2, help="Number of dataloader workers")
    parser.add_argument("--val_split", type=float, default=0.2, help="Validation split ratio")
    parser.add_argument("--output_dir", type=str, default="./runs", help="Directory for logs and checkpoints")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume from")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--patience", type=int, default=10, help="Early stopping patience")
    
    args = parser.parse_args()
    set_seed(args.seed)
    
    # -------------------------------------------------------------
    # Device setup
    # -------------------------------------------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU Name: {torch.cuda.get_device_name(0)}")
        total_vram = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"Total VRAM: {total_vram:.2f} GB")

    # -------------------------------------------------------------
    # Dataloaders
    # -------------------------------------------------------------
    print("\nInitializing dataloaders...")
    loaders = get_dataloaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        val_split=args.val_split,
        image_size=args.image_size,
        random_seed=args.seed
    )
    train_loader = loaders['train']
    val_loader = loaders['val']
    
    # Explicitly remove test loader to guarantee absolutely no data leakage during training
    del loaders['test']

    # -------------------------------------------------------------
    # Model, Loss, Optimizer, Metrics
    # -------------------------------------------------------------
    model = DeepLabV3Plus(num_classes=4).to(device)
    
    # Uses existing default frequencies defined in SemanticSegmentationLoss for AI4MARS
    criterion = SemanticSegmentationLoss(num_classes=4, ignore_index=255).to(device)
    metrics = SegmentationMetrics(num_classes=4, ignore_index=255)
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    
    # Reduce learning rate when validation mIoU plateaus
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5)
    
    scaler = torch.amp.GradScaler('cuda') if device.type == 'cuda' else None
    
    # -------------------------------------------------------------
    # Checkpoint and Logging Setup
    # -------------------------------------------------------------
    ckpt_dir = os.path.join(args.output_dir, "checkpoints")
    log_dir = os.path.join(args.output_dir, "logs")
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    
    writer = SummaryWriter(log_dir=log_dir)
    early_stopping = EarlyStopping(patience=args.patience, min_delta=1e-4)

    start_epoch = 1
    best_miou = 0.0
    history = {'train_loss': [], 'val_loss': [], 'val_miou': []}
    
    # -------------------------------------------------------------
    # Resume Logic
    # -------------------------------------------------------------
    if args.resume and os.path.isfile(args.resume):
        print(f"\nResuming from checkpoint: {args.resume}")
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_miou = checkpoint['best_miou']
        if 'history' in checkpoint:
            history = checkpoint['history']
        print(f"Resumed successfully at epoch {start_epoch-1} with best mIoU: {best_miou:.4f}")

    # -------------------------------------------------------------
    # Print Pre-training Stats
    # -------------------------------------------------------------
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("\n" + "="*50)
    print("Pre-training Statistics")
    print("="*50)
    print(f"Train Samples:       {len(train_loader.dataset)}")
    print(f"Validation Samples:  {len(val_loader.dataset)}")
    print(f"Train Batches:       {len(train_loader)}")
    print(f"Validation Batches:  {len(val_loader)}")
    print(f"Model Parameters:    {num_params:,}")
    print(f"Device:              {device}")
    print(f"Batch Size:          {args.batch_size}")
    print(f"Image Size:          {args.image_size}x{args.image_size}")
    print(f"Learning Rate:       {args.learning_rate}")
    
    # We grab class weights safely from the loss module buffer
    class_weights = criterion.class_weights.cpu().numpy()
    print(f"Class Weights:       Soil: {class_weights[0]:.3f}, Bedrock: {class_weights[1]:.3f}, Sand: {class_weights[2]:.3f}, Big Rock: {class_weights[3]:.3f}")
    print("="*50 + "\n")

    # -------------------------------------------------------------
    # Training Loop
    # -------------------------------------------------------------
    for epoch in range(start_epoch, args.epochs + 1):
        print(f"Epoch {epoch}/{args.epochs}")
        print("-" * 30)
        
        # Train
        model.train()
        train_loss = 0.0
        
        for batch_idx, (images, masks) in enumerate(train_loader):
            images, masks = images.to(device), masks.to(device)
            
            optimizer.zero_grad()
            
            if scaler:
                with torch.autocast(device_type=device.type):
                    logits = model(images)
                    loss = criterion(logits, masks)
                    
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                logits = model(images)
                loss = criterion(logits, masks)
                loss.backward()
                optimizer.step()
                
            train_loss += loss.item()
            
        avg_train_loss = train_loss / len(train_loader)
        
        # Validation
        model.eval()
        val_loss = 0.0
        metrics.reset()
        
        with torch.no_grad():
            for images, masks in val_loader:
                images, masks = images.to(device), masks.to(device)
                
                if scaler:
                    with torch.autocast(device_type=device.type):
                        logits = model(images)
                        loss = criterion(logits, masks)
                else:
                    logits = model(images)
                    loss = criterion(logits, masks)
                    
                val_loss += loss.item()
                metrics.update(logits, masks)
                
        avg_val_loss = val_loss / len(val_loader)
        val_metrics = metrics.compute()
        miou = val_metrics['miou']
        class_iou = val_metrics['class_iou']
        
        history['train_loss'].append(avg_train_loss)
        history['val_loss'].append(avg_val_loss)
        history['val_miou'].append(miou)
        
        # Scheduler & Early Stopping
        scheduler.step(miou)
        early_stopping(avg_val_loss)
        
        # Logging
        current_lr = optimizer.param_groups[0]['lr']
        writer.add_scalar('Loss/train', avg_train_loss, epoch)
        writer.add_scalar('Loss/val', avg_val_loss, epoch)
        writer.add_scalar('Metrics/mIoU', miou, epoch)
        writer.add_scalar('LearningRate', current_lr, epoch)
        
        # Map class IoU based on index: 0=Soil, 1=Bedrock, 2=Sand, 3=Big Rock
        soil_iou, bedrock_iou, sand_iou, bigrock_iou = class_iou[0], class_iou[1], class_iou[2], class_iou[3]
        writer.add_scalar('IoU_Class/Soil', soil_iou, epoch)
        writer.add_scalar('IoU_Class/Bedrock', bedrock_iou, epoch)
        writer.add_scalar('IoU_Class/Sand', sand_iou, epoch)
        writer.add_scalar('IoU_Class/BigRock', bigrock_iou, epoch)
        
        # Print summary
        print(f"Train Loss:   {avg_train_loss:.4f}")
        print(f"Val Loss:     {avg_val_loss:.4f}")
        print(f"mIoU:         {miou:.4f}")
        print(f"Soil IoU:     {soil_iou:.4f}")
        print(f"Bedrock IoU:  {bedrock_iou:.4f}")
        print(f"Sand IoU:     {sand_iou:.4f}")
        print(f"Big Rock IoU: {bigrock_iou:.4f}")
        print(f"LR:           {current_lr:.2e}\n")
        
        # Checkpointing
        checkpoint_state = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'best_miou': max(best_miou, miou),
            'history': history,
            'config': vars(args)
        }
        
        latest_path = os.path.join(ckpt_dir, "latest_checkpoint.pth")
        torch.save(checkpoint_state, latest_path)
        
        if miou > best_miou:
            best_miou = miou
            best_path = os.path.join(ckpt_dir, "best_model.pth")
            torch.save(checkpoint_state, best_path)
            print(f"--> Saved new best model to {best_path} (mIoU: {best_miou:.4f})\n")
            
        if early_stopping.early_stop:
            print(f"Early stopping triggered after {epoch} epochs due to plateauing validation loss.")
            break
            
    writer.close()
    print("Training complete!")

if __name__ == '__main__':
    main()
