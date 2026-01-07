"""
Training script for learned image compression model.
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
import pandas as pd
from pathlib import Path
from tqdm import tqdm
import time

from src.model import create_model
from src.dataset import create_dataloaders
from src.metrics import MetricsCalculator, psnr, compute_ssim
from src.utils import set_seed, load_config, save_config, get_device, count_parameters


class RateDistortionLoss(nn.Module):
    """
    Rate-distortion loss for learned compression.
    
    Loss = Distortion + λ * Rate
    
    where:
      - Distortion = L1 + α * LPIPS (perceptual loss)
      - Rate = bpp proxy from entropy model
    """
    
    def __init__(self, lambda_rate=0.01, lpips_weight=0.1, device='cpu'):
        super().__init__()
        self.lambda_rate = lambda_rate
        self.lpips_weight = lpips_weight
        
        # Losses
        self.l1_loss = nn.L1Loss()
        
        # Initialize LPIPS if available
        try:
            import lpips
            self.lpips_fn = lpips.LPIPS(net='vgg').to(device)
            self.lpips_fn.eval()
            print("Using LPIPS perceptual loss")
        except ImportError:
            print("Warning: lpips not available, skipping perceptual loss")
            self.lpips_fn = None
    
    def forward(self, original, reconstructed, bpp):
        """
        Compute rate-distortion loss.
        
        Args:
            original: Original image [B, C, H, W]
            reconstructed: Reconstructed image [B, C, H, W]
            bpp: Bits per pixel (scalar or tensor)
        
        Returns:
            dict: Loss components
        """
        # Distortion: L1 loss
        l1 = self.l1_loss(reconstructed, original)
        
        # Perceptual loss (LPIPS) - compute without gradients for speed
        lpips_loss = 0.0
        if self.lpips_fn is not None:
            # Convert [0, 1] to [-1, 1] for LPIPS
            with torch.no_grad():
                orig_scaled = original * 2.0 - 1.0
                recon_scaled = reconstructed * 2.0 - 1.0
                lpips_loss = self.lpips_fn(recon_scaled, orig_scaled).mean()
        
        # Total distortion
        distortion = l1 + self.lpips_weight * lpips_loss
        
        # Rate term
        rate = bpp if isinstance(bpp, torch.Tensor) else torch.tensor(bpp, device=original.device)
        
        # Total loss
        total_loss = distortion + self.lambda_rate * rate
        
        return {
            'total': total_loss,
            'distortion': distortion,
            'l1': l1,
            'lpips': lpips_loss,
            'rate': rate
        }


def train_epoch(model, train_loader, criterion, optimizer, device, epoch, scaler=None, use_amp=False):
    """Train for one epoch."""
    model.train()
    
    # MPS optimization: enable benchmarking for M2 Pro
    if device.type == 'mps':
        torch.mps.empty_cache()
    
    metrics_list = []
    progress = tqdm(train_loader, desc=f"Epoch {epoch}")
    
    for batch_idx, batch in enumerate(progress):
        # Move data to device
        images = batch['image'].to(device)
        coords = batch['coords'].to(device)
        metadata = {
            'angle1': batch['metadata']['angle1'].to(device),
            'angle2': batch['metadata']['angle2'].to(device)
        }
        
        # Forward pass with mixed precision
        optimizer.zero_grad(set_to_none=True)  # More efficient than zero_grad()
        
        if use_amp and device.type == 'cuda':
            # Mixed precision for CUDA only (MPS doesn't support autocast yet)
            with torch.cuda.amp.autocast():
                output = model(images, coords, metadata)
                loss_dict = criterion(images, output['reconstructed'], output['bpp'])
                loss = loss_dict['total']
        else:
            output = model(images, coords, metadata)
            loss_dict = criterion(images, output['reconstructed'], output['bpp'])
            loss = loss_dict['total']
        
        # Backward pass
        if use_amp and scaler is not None and device.type == 'cuda':
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        
        # Clear MPS cache every 10 batches to prevent memory fragmentation
        if device.type == 'mps' and batch_idx % 10 == 0:
            torch.mps.empty_cache()
        
        # Compute metrics
        with torch.no_grad():
            psnr_value = psnr(images, output['reconstructed'])
            ssim_value = compute_ssim(images, output['reconstructed'])
        
        # Log metrics
        metrics = {
            'loss': loss.item(),
            'distortion': loss_dict['distortion'].item(),
            'l1': loss_dict['l1'].item(),
            'rate': loss_dict['rate'].item() if isinstance(loss_dict['rate'], torch.Tensor) else loss_dict['rate'],
            'bpp': output['bpp'].item() if isinstance(output['bpp'], torch.Tensor) else output['bpp'],
            'psnr': psnr_value,
            'ssim': ssim_value
        }
        metrics_list.append(metrics)
        
        # Update progress bar
        progress.set_postfix({
            'loss': f"{metrics['loss']:.4f}",
            'psnr': f"{metrics['psnr']:.2f}",
            'bpp': f"{metrics['bpp']:.4f}"
        })
    
    # Compute epoch averages
    avg_metrics = {}
    for key in metrics_list[0].keys():
        avg_metrics[key] = sum(m[key] for m in metrics_list) / len(metrics_list)
    
    return avg_metrics


@torch.no_grad()
def validate(model, val_loader, criterion, device, max_batches=None):
    """Validate the model."""
    model.eval()
    
    metrics_list = []
    progress = tqdm(val_loader, desc="Validating")
    
    for batch_idx, batch in enumerate(progress):
        if max_batches and batch_idx >= max_batches:
            break
        
        # Move data to device
        images = batch['image'].to(device)
        coords = batch['coords'].to(device)
        metadata = {
            'angle1': batch['metadata']['angle1'].to(device),
            'angle2': batch['metadata']['angle2'].to(device)
        }
        
        # Forward pass
        output = model(images, coords, metadata)
        
        # Compute loss
        loss_dict = criterion(images, output['reconstructed'], output['bpp'])
        
        # Compute metrics
        psnr_value = psnr(images, output['reconstructed'])
        ssim_value = compute_ssim(images, output['reconstructed'])
        
        metrics = {
            'loss': loss_dict['total'].item(),
            'distortion': loss_dict['distortion'].item(),
            'l1': loss_dict['l1'].item(),
            'rate': loss_dict['rate'].item() if isinstance(loss_dict['rate'], torch.Tensor) else loss_dict['rate'],
            'bpp': output['bpp'].item() if isinstance(output['bpp'], torch.Tensor) else output['bpp'],
            'psnr': psnr_value,
            'ssim': ssim_value
        }
        metrics_list.append(metrics)
    
    # Compute averages
    avg_metrics = {}
    for key in metrics_list[0].keys():
        avg_metrics[key] = sum(m[key] for m in metrics_list) / len(metrics_list)
    
    return avg_metrics


def train(config):
    """Main training function."""
    
    # Set seed for reproducibility
    set_seed(config['seed'])
    
    # Device
    device = get_device()
    
    # Create output directories
    exp_name = config.get('experiment_name', 'default')
    checkpoint_dir = Path(config['paths']['checkpoints']) / exp_name
    log_dir = Path(config['paths']['logs']) / exp_name
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    
    # Save config
    save_config(config, log_dir / 'config.yaml')
    
    # Create dataloaders
    print("Creating dataloaders...")
    train_loader, val_loader, _ = create_dataloaders(
        train_csv="data/splits/train.csv",
        val_csv="data/splits/val.csv",
        config=config,
        batch_size=config['training']['batch_size'],
        num_workers=config['training']['num_workers']
    )
    
    # Create model
    print("Creating model...")
    model = create_model(config).to(device)
    num_params = count_parameters(model)
    print(f"Model parameters: {num_params:,} ({num_params/1e6:.2f}M)")
    
    # Loss function
    criterion = RateDistortionLoss(
        lambda_rate=config['training']['lambda_rate'],
        lpips_weight=config['training']['distortion_losses'].get('lpips', 0.1),
        device=device
    )
    
    # Optimizer
    optimizer_name = config['training']['optimizer']
    if optimizer_name == 'AdamW':
        optimizer = optim.AdamW(
            model.parameters(),
            lr=config['training']['learning_rate'],
            weight_decay=config['training']['weight_decay']
        )
    else:
        optimizer = optim.Adam(
            model.parameters(),
            lr=config['training']['learning_rate']
        )
    
    # Learning rate scheduler
    scheduler_type = config['training']['lr_scheduler']
    if scheduler_type == 'cosine':
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=config['training']['epochs'],
            eta_min=1e-6
        )
    else:
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=0.5,
            patience=5,
            verbose=True
        )
    
    # Tensorboard writer
    writer = SummaryWriter(log_dir / 'tensorboard')
    
    # Mixed precision training setup
    use_amp = config['training'].get('use_amp', False)
    scaler = torch.cuda.amp.GradScaler() if use_amp and device.type == 'cuda' else None
    if use_amp:
        if device.type == 'cuda':
            print("Using automatic mixed precision (AMP) training")
        else:
            print("Note: AMP only supported on CUDA, running in full precision on MPS")
            use_amp = False
    
    # Training loop
    print(f"\nStarting training for {config['training']['epochs']} epochs...")
    print("=" * 60)
    
    best_val_loss = float('inf')
    best_epoch = 0
    early_stopping_patience = config['training'].get('early_stopping_patience', 0)
    epochs_without_improvement = 0
    train_history = []
    val_history = []
    
    for epoch in range(1, config['training']['epochs'] + 1):
        start_time = time.time()
        
        # Train
        train_metrics = train_epoch(model, train_loader, criterion, optimizer, device, epoch, scaler, use_amp)
        
        # Validate
        if epoch % config['training']['validate_every'] == 0:
            val_metrics = validate(model, val_loader, criterion, device, max_batches=50)
        else:
            val_metrics = None
        
        # Update learning rate
        if scheduler_type == 'cosine':
            scheduler.step()
        elif val_metrics:
            scheduler.step(val_metrics['loss'])
        
        epoch_time = time.time() - start_time
        
        # Logging
        print(f"\nEpoch {epoch}/{config['training']['epochs']} - {epoch_time:.1f}s")
        print(f"  Train: Loss={train_metrics['loss']:.4f} | PSNR={train_metrics['psnr']:.2f} | BPP={train_metrics['bpp']:.4f}")
        
        if val_metrics:
            print(f"  Val:   Loss={val_metrics['loss']:.4f} | PSNR={val_metrics['psnr']:.2f} | BPP={val_metrics['bpp']:.4f}")
        
        # Tensorboard logging
        for key, value in train_metrics.items():
            writer.add_scalar(f'train/{key}', value, epoch)
        
        if val_metrics:
            for key, value in val_metrics.items():
                writer.add_scalar(f'val/{key}', value, epoch)
        
        writer.add_scalar('learning_rate', optimizer.param_groups[0]['lr'], epoch)
        
        # Save metrics to history
        train_metrics['epoch'] = epoch
        train_history.append(train_metrics)
        
        if val_metrics:
            val_metrics['epoch'] = epoch
            val_history.append(val_metrics)
        
        # Save checkpoint
        if epoch % config['training']['save_every'] == 0:
            checkpoint_path = checkpoint_dir / f'checkpoint_epoch{epoch}.pth'
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_metrics': train_metrics,
                'config': config
            }, checkpoint_path)
            print(f"  Saved checkpoint: {checkpoint_path}")
        
        # Save best model
        if val_metrics and val_metrics['loss'] < best_val_loss:
            best_val_loss = val_metrics['loss']
            best_epoch = epoch
            epochs_without_improvement = 0
            best_model_path = checkpoint_dir / 'best_model.pth'
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_metrics': val_metrics,
                'config': config
            }, best_model_path)
            print(f"  New best model saved (val_loss={best_val_loss:.4f})")
        elif val_metrics:
            epochs_without_improvement += 1
            if early_stopping_patience > 0:
                print(f"  No improvement for {epochs_without_improvement}/{early_stopping_patience} epochs")
        
        # Early stopping check
        if early_stopping_patience > 0 and epochs_without_improvement >= early_stopping_patience:
            print(f"\n{'='*60}")
            print(f"Early stopping triggered after {epoch} epochs")
            print(f"Best model was at epoch {best_epoch} with val_loss={best_val_loss:.4f}")
            print(f"{'='*60}")
            break
    
    # Save training history
    train_df = pd.DataFrame(train_history)
    train_df.to_csv(log_dir / 'train_metrics.csv', index=False)
    
    if val_history:
        val_df = pd.DataFrame(val_history)
        val_df.to_csv(log_dir / 'val_metrics.csv', index=False)
    
    writer.close()
    
    print("\n" + "=" * 60)
    print("Training complete!")
    print(f"Best validation loss: {best_val_loss:.4f} (epoch {best_epoch})")
    print(f"Total epochs trained: {len(train_history)}")
    if early_stopping_patience > 0 and epochs_without_improvement >= early_stopping_patience:
        print(f"Stopped early due to no improvement for {early_stopping_patience} epochs")
    print(f"Checkpoints saved to: {checkpoint_dir}")
    print(f"Logs saved to: {log_dir}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Train learned compression model")
    parser.add_argument('--config', type=str, default='configs/default.yaml',
                       help='Path to config file')
    parser.add_argument('--exp_name', type=str, default='default',
                       help='Experiment name')
    parser.add_argument('--lambda_rate', type=float, default=None,
                       help='Rate-distortion lambda (overrides config)')
    
    args = parser.parse_args()
    
    # Load config
    config = load_config(args.config)
    config['experiment_name'] = args.exp_name
    
    if args.lambda_rate is not None:
        config['training']['lambda_rate'] = args.lambda_rate
    
    # Train
    train(config)
