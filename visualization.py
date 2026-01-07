"""
Visualization module for generating dissertation figures.
"""
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from pathlib import Path
import torch
from PIL import Image

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.size'] = 10


def plot_training_curves(csv_path, save_dir, exp_name):
    """
    Plot training curves (loss, PSNR, SSIM, BPP vs epoch).
    
    Args:
        csv_path: Path to train_metrics.csv
        save_dir: Directory to save figures
        exp_name: Experiment name
    """
    df = pd.read_csv(csv_path)
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    # Loss curve
    axes[0, 0].plot(df['epoch'], df['loss'], linewidth=2, color='#2E86AB')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Total Loss')
    axes[0, 0].set_title('Training Loss')
    axes[0, 0].grid(True, alpha=0.3)
    
    # PSNR curve
    axes[0, 1].plot(df['epoch'], df['psnr'], linewidth=2, color='#A23B72')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('PSNR (dB)')
    axes[0, 1].set_title('Peak Signal-to-Noise Ratio')
    axes[0, 1].grid(True, alpha=0.3)
    
    # SSIM curve
    axes[1, 0].plot(df['epoch'], df['ssim'], linewidth=2, color='#F18F01')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('SSIM')
    axes[1, 0].set_title('Structural Similarity Index')
    axes[1, 0].grid(True, alpha=0.3)
    
    # BPP curve
    axes[1, 1].plot(df['epoch'], df['bpp'], linewidth=2, color='#C73E1D')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Bits per Pixel')
    axes[1, 1].set_title('Compression Rate')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.suptitle(f'Training Curves - {exp_name}', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    save_path = save_dir / f'{exp_name}_training_curves.png'
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()
    
    print(f"Saved training curves to {save_path}")


def plot_rate_distortion_curve(results_dict, save_path, metric='psnr'):
    """
    Plot rate-distortion curve comparing different models/methods.
    
    Args:
        results_dict: Dict of {model_name: [(bpp, metric_value), ...]}
        save_path: Path to save figure
        metric: Metric to plot ('psnr', 'ssim', 'lpips')
    """
    plt.figure(figsize=(10, 6))
    
    colors = plt.cm.Set2(np.linspace(0, 1, len(results_dict)))
    
    for idx, (model_name, points) in enumerate(results_dict.items()):
        bpp_values = [p[0] for p in points]
        metric_values = [p[1] for p in points]
        
        plt.plot(bpp_values, metric_values, 'o-', linewidth=2, markersize=8,
                label=model_name, color=colors[idx])
    
    plt.xlabel('Bits per Pixel (bpp)', fontsize=12)
    
    if metric == 'psnr':
        plt.ylabel('PSNR (dB)', fontsize=12)
        plt.title('Rate-Distortion Curve (PSNR)', fontsize=14, fontweight='bold')
    elif metric == 'ssim':
        plt.ylabel('SSIM', fontsize=12)
        plt.title('Rate-Distortion Curve (SSIM)', fontsize=14, fontweight='bold')
    elif metric == 'lpips':
        plt.ylabel('LPIPS (lower is better)', fontsize=12)
        plt.title('Rate-Distortion Curve (LPIPS)', fontsize=14, fontweight='bold')
    
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()
    
    print(f"Saved rate-distortion curve to {save_path}")


def plot_image_comparison(original, reconstructions_dict, save_path, titles=None):
    """
    Create side-by-side comparison of original and reconstructed images.
    
    Args:
        original: Original image [H, W, 3] or [3, H, W] tensor
        reconstructions_dict: Dict of {method_name: reconstructed_image}
        save_path: Path to save figure
        titles: Optional dict of {method_name: custom_title}
    """
    num_methods = len(reconstructions_dict) + 1  # +1 for original
    
    fig, axes = plt.subplots(1, num_methods, figsize=(4*num_methods, 4))
    
    if num_methods == 2:
        axes = [axes[0], axes[1]]
    
    # Convert original to numpy if needed
    if isinstance(original, torch.Tensor):
        if original.ndim == 3 and original.shape[0] == 3:
            original = original.permute(1, 2, 0)
        original = original.cpu().numpy()
    
    # Clip to [0, 1]
    original = np.clip(original, 0, 1)
    
    # Plot original
    axes[0].imshow(original)
    axes[0].set_title('Original', fontsize=12, fontweight='bold')
    axes[0].axis('off')
    
    # Plot reconstructions
    for idx, (method_name, recon) in enumerate(reconstructions_dict.items(), 1):
        # Convert to numpy if needed
        if isinstance(recon, torch.Tensor):
            if recon.ndim == 3 and recon.shape[0] == 3:
                recon = recon.permute(1, 2, 0)
            recon = recon.cpu().numpy()
        
        recon = np.clip(recon, 0, 1)
        
        axes[idx].imshow(recon)
        
        # Use custom title if provided
        if titles and method_name in titles:
            title = titles[method_name]
        else:
            title = method_name
        
        axes[idx].set_title(title, fontsize=12, fontweight='bold')
        axes[idx].axis('off')
    
    plt.tight_layout()
    
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()
    
    print(f"Saved image comparison to {save_path}")


def plot_ablation_results(ablation_df, save_path):
    """
    Plot ablation study results showing impact of different components.
    
    Args:
        ablation_df: DataFrame with columns ['method', 'psnr', 'ssim', 'bpp']
        save_path: Path to save figure
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    methods = ablation_df['method']
    
    # PSNR comparison
    axes[0].bar(range(len(methods)), ablation_df['psnr'], color='#2E86AB')
    axes[0].set_xticks(range(len(methods)))
    axes[0].set_xticklabels(methods, rotation=45, ha='right')
    axes[0].set_ylabel('PSNR (dB)', fontsize=12)
    axes[0].set_title('PSNR Comparison', fontsize=12, fontweight='bold')
    axes[0].grid(True, alpha=0.3, axis='y')
    
    # SSIM comparison
    axes[1].bar(range(len(methods)), ablation_df['ssim'], color='#A23B72')
    axes[1].set_xticks(range(len(methods)))
    axes[1].set_xticklabels(methods, rotation=45, ha='right')
    axes[1].set_ylabel('SSIM', fontsize=12)
    axes[1].set_title('SSIM Comparison', fontsize=12, fontweight='bold')
    axes[1].grid(True, alpha=0.3, axis='y')
    
    # BPP comparison
    axes[2].bar(range(len(methods)), ablation_df['bpp'], color='#F18F01')
    axes[2].set_xticks(range(len(methods)))
    axes[2].set_xticklabels(methods, rotation=45, ha='right')
    axes[2].set_ylabel('BPP', fontsize=12)
    axes[2].set_title('Compression Rate', fontsize=12, fontweight='bold')
    axes[2].grid(True, alpha=0.3, axis='y')
    
    plt.suptitle('Ablation Study Results', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()
    
    print(f"Saved ablation results to {save_path}")


def plot_per_scene_performance(results_df, save_path, metric='psnr'):
    """
    Plot per-scene performance breakdown.
    
    Args:
        results_df: DataFrame with columns ['scene_id', 'method', metric]
        save_path: Path to save figure
        metric: Metric to plot
    """
    plt.figure(figsize=(12, 6))
    
    # Get unique methods
    methods = results_df['method'].unique()
    
    for method in methods:
        method_data = results_df[results_df['method'] == method]
        plt.plot(method_data['scene_id'], method_data[metric], 'o-', 
                linewidth=2, markersize=6, label=method, alpha=0.8)
    
    plt.xlabel('Scene ID', fontsize=12)
    plt.ylabel(metric.upper(), fontsize=12)
    plt.title(f'Per-Scene {metric.upper()} Performance', fontsize=14, fontweight='bold')
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()
    
    print(f"Saved per-scene performance to {save_path}")


def create_dissertation_figures(experiment_dir):
    """
    Generate all dissertation figures for a given experiment.
    
    Args:
        experiment_dir: Directory containing logs and results
    """
    exp_dir = Path(experiment_dir)
    exp_name = exp_dir.name
    figures_dir = exp_dir / 'figures'
    figures_dir.mkdir(exist_ok=True)
    
    print(f"Generating dissertation figures for experiment: {exp_name}")
    print("=" * 60)
    
    # Training curves
    train_csv = exp_dir / 'train_metrics.csv'
    if train_csv.exists():
        print("Generating training curves...")
        plot_training_curves(train_csv, figures_dir, exp_name)
    
    print("\n" + "=" * 60)
    print(f"Figures saved to: {figures_dir}")


if __name__ == "__main__":
    # Example usage
    print("Visualization module loaded successfully")
    
    # Example: Plot training curves
    # plot_training_curves('logs/default/train_metrics.csv', 'figures/', 'default')
    
    # Example: Rate-distortion curve
    # results = {
    #     'Learned (λ=0.01)': [(0.1, 28.5), (0.2, 30.2), (0.5, 32.8)],
    #     # Baseline codecs data can be added here
    #     'WebP': [(0.1, 25.8), (0.2, 28.1), (0.5, 30.8)]
    # }
    # plot_rate_distortion_curve(results, 'figures/rd_curve.png', 'psnr')
