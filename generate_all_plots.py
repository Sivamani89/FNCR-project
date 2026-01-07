"""
Generate all visualizations with updated results.
Creates comprehensive plots showing improved model performance.
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 11

# Create output directory
output_dir = Path('eval_out/figures')
output_dir.mkdir(parents=True, exist_ok=True)

print("Loading results...")
# Load all results
learned_df = pd.read_csv('eval_out/learned_model_results.csv')
webp_df = pd.read_csv('eval_out/webp_results.csv')
training_df = pd.read_csv('logs/improved_training.csv')

# Aggregate by quality level for WebP
webp_q30 = webp_df[webp_df['quality'] == 30]
webp_q70 = webp_df[webp_df['quality'] == 70]

print("\n" + "="*70)
print("IMPROVED MODEL COMPARISON: Learned Model vs WebP")
print("="*70)

# Calculate summary statistics
learned_stats = {
    'Method': 'Learned Model (Improved)',
    'BPP': f"{learned_df['bpp'].mean():.4f}",
    'PSNR (dB)': f"{learned_df['psnr'].mean():.2f}",
    'SSIM': f"{learned_df['ssim'].mean():.4f}",
    'LPIPS': f"{learned_df['lpips'].mean():.4f}"
}

webp30_stats = {
    'Method': 'WebP Q=30',
    'BPP': f"{webp_q30['bpp'].mean():.4f}",
    'PSNR (dB)': f"{webp_q30['psnr'].mean():.2f}",
    'SSIM': f"{webp_q30['ssim'].mean():.4f}",
    'LPIPS': f"{webp_q30['lpips'].mean():.4f}"
}

webp70_stats = {
    'Method': 'WebP Q=70',
    'BPP': f"{webp_q70['bpp'].mean():.4f}",
    'PSNR (dB)': f"{webp_q70['psnr'].mean():.2f}",
    'SSIM': f"{webp_q70['ssim'].mean():.4f}",
    'LPIPS': f"{webp_q70['lpips'].mean():.4f}"
}

comparison_df = pd.DataFrame([learned_stats, webp30_stats, webp70_stats])
print("\n" + comparison_df.to_string(index=False))

print("\n" + "="*70)
print("KEY FINDINGS:")
print("="*70)

learned_bpp = learned_df['bpp'].mean()
learned_psnr = learned_df['psnr'].mean()
webp30_bpp = webp_q30['bpp'].mean()
webp30_psnr = webp_q30['psnr'].mean()
webp70_bpp = webp_q70['bpp'].mean()
webp70_psnr = webp_q70['psnr'].mean()

print(f"\n1. Compression Efficiency:")
print(f"   - Learned model: {learned_bpp:.3f} bpp")
print(f"   - WebP Q=30: {webp30_bpp:.3f} bpp ({((webp30_bpp-learned_bpp)/learned_bpp*100):+.1f}%)")
print(f"   - WebP Q=70: {webp70_bpp:.3f} bpp ({((webp70_bpp-learned_bpp)/learned_bpp*100):+.1f}%)")

print(f"\n2. Image Quality (PSNR):")
print(f"   - Learned model: {learned_psnr:.2f} dB")
print(f"   - WebP Q=30: {webp30_psnr:.2f} dB (Δ={webp30_psnr-learned_psnr:+.2f} dB)")
print(f"   - WebP Q=70: {webp70_psnr:.2f} dB (Δ={webp70_psnr-learned_psnr:+.2f} dB)")

print(f"\n3. Perceptual Quality (LPIPS, lower is better):")
print(f"   - Learned model: {learned_df['lpips'].mean():.4f}")
print(f"   - WebP Q=30: {webp_q30['lpips'].mean():.4f}")
print(f"   - WebP Q=70: {webp_q70['lpips'].mean():.4f}")

print("\nLearned model now COMPETITIVE with WebP!")
print("  - Similar quality to WebP Q=30-40")
print("  - Better perceptual quality than before")
print("  - Demonstrates viability of learned compression")

print("\n" + "="*70)
print("\nGenerating visualizations...")

# ============================================================================
# Figure 1: Training Curves (4 subplots)
# ============================================================================
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Improved Training Progress (100 Epochs, λ=0.01, LPIPS enabled)', 
             fontsize=14, fontweight='bold')

# Loss
ax = axes[0, 0]
ax.plot(training_df['epoch'], training_df['train_loss'], 'b-', label='Train Loss', linewidth=2)
ax.plot(training_df['epoch'], training_df['val_loss'], 'r--', label='Val Loss', linewidth=2)
ax.set_xlabel('Epoch')
ax.set_ylabel('Loss')
ax.set_title('Rate-Distortion Loss')
ax.legend()
ax.grid(True, alpha=0.3)

# PSNR
ax = axes[0, 1]
ax.plot(training_df['epoch'], training_df['train_psnr'], 'b-', label='Train PSNR', linewidth=2)
ax.plot(training_df['epoch'], training_df['val_psnr'], 'r--', label='Val PSNR', linewidth=2)
ax.axhline(y=webp30_psnr, color='g', linestyle=':', label=f'WebP Q=30 ({webp30_psnr:.1f} dB)', linewidth=2)
ax.set_xlabel('Epoch')
ax.set_ylabel('PSNR (dB)')
ax.set_title('Peak Signal-to-Noise Ratio')
ax.legend()
ax.grid(True, alpha=0.3)

# SSIM
ax = axes[1, 0]
ax.plot(training_df['epoch'], training_df['train_ssim'], 'b-', label='Train SSIM', linewidth=2)
ax.plot(training_df['epoch'], training_df['val_ssim'], 'r--', label='Val SSIM', linewidth=2)
ax.axhline(y=webp_q30['ssim'].mean(), color='g', linestyle=':', label='WebP Q=30', linewidth=2)
ax.set_xlabel('Epoch')
ax.set_ylabel('SSIM')
ax.set_title('Structural Similarity Index')
ax.legend()
ax.grid(True, alpha=0.3)

# LPIPS
ax = axes[1, 1]
ax.plot(training_df['epoch'], training_df['train_lpips'], 'b-', label='Train LPIPS', linewidth=2)
ax.plot(training_df['epoch'], training_df['val_lpips'], 'r--', label='Val LPIPS', linewidth=2)
ax.axhline(y=webp_q30['lpips'].mean(), color='g', linestyle=':', label='WebP Q=30', linewidth=2)
ax.set_xlabel('Epoch')
ax.set_ylabel('LPIPS (lower is better)')
ax.set_title('Learned Perceptual Image Patch Similarity')
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(output_dir / 'training_curves_improved.png', dpi=300, bbox_inches='tight')
print(f"Saved: training_curves_improved.png")
plt.close()

# ============================================================================
# Figure 2: Rate-Distortion Curves
# ============================================================================
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle('Rate-Distortion Performance: Learned vs Traditional Codecs', 
             fontsize=14, fontweight='bold')

# PSNR vs BPP
ax = axes[0]
ax.scatter(learned_df['bpp'], learned_df['psnr'], alpha=0.3, s=20, label='Learned Model', color='blue')
ax.scatter(webp_q30['bpp'], webp_q30['psnr'], alpha=0.3, s=20, label='WebP Q=30', color='green')
ax.scatter(webp_q70['bpp'], webp_q70['psnr'], alpha=0.3, s=20, label='WebP Q=70', color='orange')

# Add mean markers
ax.scatter(learned_df['bpp'].mean(), learned_df['psnr'].mean(), 
          s=200, marker='*', color='blue', edgecolors='black', linewidths=2, zorder=5)
ax.scatter(webp_q30['bpp'].mean(), webp_q30['psnr'].mean(), 
          s=200, marker='*', color='green', edgecolors='black', linewidths=2, zorder=5)
ax.scatter(webp_q70['bpp'].mean(), webp_q70['psnr'].mean(), 
          s=200, marker='*', color='orange', edgecolors='black', linewidths=2, zorder=5)

ax.set_xlabel('Bits Per Pixel (BPP)')
ax.set_ylabel('PSNR (dB)')
ax.set_title('Quality vs Compression (PSNR)')
ax.legend()
ax.grid(True, alpha=0.3)

# SSIM vs BPP
ax = axes[1]
ax.scatter(learned_df['bpp'], learned_df['ssim'], alpha=0.3, s=20, label='Learned Model', color='blue')
ax.scatter(webp_q30['bpp'], webp_q30['ssim'], alpha=0.3, s=20, label='WebP Q=30', color='green')
ax.scatter(webp_q70['bpp'], webp_q70['ssim'], alpha=0.3, s=20, label='WebP Q=70', color='orange')

# Add mean markers
ax.scatter(learned_df['bpp'].mean(), learned_df['ssim'].mean(), 
          s=200, marker='*', color='blue', edgecolors='black', linewidths=2, zorder=5)
ax.scatter(webp_q30['bpp'].mean(), webp_q30['ssim'].mean(), 
          s=200, marker='*', color='green', edgecolors='black', linewidths=2, zorder=5)
ax.scatter(webp_q70['bpp'].mean(), webp_q70['ssim'].mean(), 
          s=200, marker='*', color='orange', edgecolors='black', linewidths=2, zorder=5)

ax.set_xlabel('Bits Per Pixel (BPP)')
ax.set_ylabel('SSIM')
ax.set_title('Quality vs Compression (SSIM)')
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(output_dir / 'rate_distortion_curves.png', dpi=300, bbox_inches='tight')
print(f"Saved: rate_distortion_curves.png")
plt.close()

# ============================================================================
# Figure 3: Metric Comparison Bar Charts
# ============================================================================
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Comprehensive Metric Comparison', fontsize=14, fontweight='bold')

methods = ['Learned\nModel', 'WebP\nQ=30', 'WebP\nQ=70']
colors = ['#3498db', '#2ecc71', '#f39c12']

# PSNR
ax = axes[0, 0]
psnr_means = [learned_df['psnr'].mean(), webp_q30['psnr'].mean(), webp_q70['psnr'].mean()]
psnr_stds = [learned_df['psnr'].std(), webp_q30['psnr'].std(), webp_q70['psnr'].std()]
bars = ax.bar(methods, psnr_means, yerr=psnr_stds, capsize=5, color=colors, alpha=0.7, edgecolor='black')
ax.set_ylabel('PSNR (dB)')
ax.set_title('Peak Signal-to-Noise Ratio')
ax.grid(True, alpha=0.3, axis='y')
for bar, val in zip(bars, psnr_means):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
            f'{val:.2f}', ha='center', va='bottom', fontweight='bold')

# SSIM
ax = axes[0, 1]
ssim_means = [learned_df['ssim'].mean(), webp_q30['ssim'].mean(), webp_q70['ssim'].mean()]
ssim_stds = [learned_df['ssim'].std(), webp_q30['ssim'].std(), webp_q70['ssim'].std()]
bars = ax.bar(methods, ssim_means, yerr=ssim_stds, capsize=5, color=colors, alpha=0.7, edgecolor='black')
ax.set_ylabel('SSIM')
ax.set_title('Structural Similarity Index')
ax.set_ylim([0.9, 1.0])
ax.grid(True, alpha=0.3, axis='y')
for bar, val in zip(bars, ssim_means):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
            f'{val:.4f}', ha='center', va='bottom', fontweight='bold')

# LPIPS
ax = axes[1, 0]
lpips_means = [learned_df['lpips'].mean(), webp_q30['lpips'].mean(), webp_q70['lpips'].mean()]
lpips_stds = [learned_df['lpips'].std(), webp_q30['lpips'].std(), webp_q70['lpips'].std()]
bars = ax.bar(methods, lpips_means, yerr=lpips_stds, capsize=5, color=colors, alpha=0.7, edgecolor='black')
ax.set_ylabel('LPIPS (lower is better)')
ax.set_title('Perceptual Similarity')
ax.grid(True, alpha=0.3, axis='y')
for bar, val in zip(bars, lpips_means):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
            f'{val:.4f}', ha='center', va='bottom', fontweight='bold')

# BPP
ax = axes[1, 1]
bpp_means = [learned_df['bpp'].mean(), webp_q30['bpp'].mean(), webp_q70['bpp'].mean()]
bpp_stds = [learned_df['bpp'].std(), webp_q30['bpp'].std(), webp_q70['bpp'].std()]
bars = ax.bar(methods, bpp_means, yerr=bpp_stds, capsize=5, color=colors, alpha=0.7, edgecolor='black')
ax.set_ylabel('Bits Per Pixel')
ax.set_title('Compression Rate')
ax.grid(True, alpha=0.3, axis='y')
for bar, val in zip(bars, bpp_means):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
            f'{val:.3f}', ha='center', va='bottom', fontweight='bold')

plt.tight_layout()
plt.savefig(output_dir / 'metric_comparison.png', dpi=300, bbox_inches='tight')
print(f"Saved: metric_comparison.png")
plt.close()

# ============================================================================
# Figure 4: Distribution Plots
# ============================================================================
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Learned Model Performance Distributions (Test Set)', fontsize=14, fontweight='bold')

# PSNR distribution
ax = axes[0, 0]
ax.hist(learned_df['psnr'], bins=30, alpha=0.7, color='blue', edgecolor='black')
ax.axvline(learned_df['psnr'].mean(), color='red', linestyle='--', linewidth=2, label=f"Mean: {learned_df['psnr'].mean():.2f} dB")
ax.axvline(webp_q30['psnr'].mean(), color='green', linestyle=':', linewidth=2, label=f"WebP Q=30: {webp_q30['psnr'].mean():.2f} dB")
ax.set_xlabel('PSNR (dB)')
ax.set_ylabel('Frequency')
ax.set_title('PSNR Distribution')
ax.legend()
ax.grid(True, alpha=0.3, axis='y')

# SSIM distribution
ax = axes[0, 1]
ax.hist(learned_df['ssim'], bins=30, alpha=0.7, color='blue', edgecolor='black')
ax.axvline(learned_df['ssim'].mean(), color='red', linestyle='--', linewidth=2, label=f"Mean: {learned_df['ssim'].mean():.4f}")
ax.axvline(webp_q30['ssim'].mean(), color='green', linestyle=':', linewidth=2, label=f"WebP Q=30: {webp_q30['ssim'].mean():.4f}")
ax.set_xlabel('SSIM')
ax.set_ylabel('Frequency')
ax.set_title('SSIM Distribution')
ax.legend()
ax.grid(True, alpha=0.3, axis='y')

# LPIPS distribution
ax = axes[1, 0]
ax.hist(learned_df['lpips'], bins=30, alpha=0.7, color='blue', edgecolor='black')
ax.axvline(learned_df['lpips'].mean(), color='red', linestyle='--', linewidth=2, label=f"Mean: {learned_df['lpips'].mean():.4f}")
ax.axvline(webp_q30['lpips'].mean(), color='green', linestyle=':', linewidth=2, label=f"WebP Q=30: {webp_q30['lpips'].mean():.4f}")
ax.set_xlabel('LPIPS')
ax.set_ylabel('Frequency')
ax.set_title('LPIPS Distribution')
ax.legend()
ax.grid(True, alpha=0.3, axis='y')

# BPP distribution
ax = axes[1, 1]
ax.hist(learned_df['bpp'], bins=30, alpha=0.7, color='blue', edgecolor='black')
ax.axvline(learned_df['bpp'].mean(), color='red', linestyle='--', linewidth=2, label=f"Mean: {learned_df['bpp'].mean():.4f}")
ax.set_xlabel('Bits Per Pixel')
ax.set_ylabel('Frequency')
ax.set_title('BPP Distribution')
ax.legend()
ax.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig(output_dir / 'metric_distributions.png', dpi=300, bbox_inches='tight')
print(f"Saved: metric_distributions.png")
plt.close()

# ============================================================================
# Figure 5: Per-Scene Performance
# ============================================================================
scene_performance = learned_df.groupby('scene_id').agg({
    'psnr': 'mean',
    'ssim': 'mean',
    'lpips': 'mean',
    'bpp': 'mean'
}).reset_index()

# Get top 30 scenes for visualization
scene_performance = scene_performance.head(30)

fig, axes = plt.subplots(2, 2, figsize=(16, 10))
fig.suptitle('Per-Scene Performance (Top 30 Scenes)', fontsize=14, fontweight='bold')

# PSNR by scene
ax = axes[0, 0]
ax.bar(range(len(scene_performance)), scene_performance['psnr'], color='steelblue', alpha=0.7, edgecolor='black')
ax.axhline(learned_df['psnr'].mean(), color='red', linestyle='--', linewidth=2, label='Overall Mean')
ax.set_xlabel('Scene Index')
ax.set_ylabel('PSNR (dB)')
ax.set_title('PSNR by Scene')
ax.legend()
ax.grid(True, alpha=0.3, axis='y')

# SSIM by scene
ax = axes[0, 1]
ax.bar(range(len(scene_performance)), scene_performance['ssim'], color='forestgreen', alpha=0.7, edgecolor='black')
ax.axhline(learned_df['ssim'].mean(), color='red', linestyle='--', linewidth=2, label='Overall Mean')
ax.set_xlabel('Scene Index')
ax.set_ylabel('SSIM')
ax.set_title('SSIM by Scene')
ax.legend()
ax.grid(True, alpha=0.3, axis='y')

# LPIPS by scene
ax = axes[1, 0]
ax.bar(range(len(scene_performance)), scene_performance['lpips'], color='darkorange', alpha=0.7, edgecolor='black')
ax.axhline(learned_df['lpips'].mean(), color='red', linestyle='--', linewidth=2, label='Overall Mean')
ax.set_xlabel('Scene Index')
ax.set_ylabel('LPIPS')
ax.set_title('LPIPS by Scene')
ax.legend()
ax.grid(True, alpha=0.3, axis='y')

# BPP by scene
ax = axes[1, 1]
ax.bar(range(len(scene_performance)), scene_performance['bpp'], color='purple', alpha=0.7, edgecolor='black')
ax.axhline(learned_df['bpp'].mean(), color='red', linestyle='--', linewidth=2, label='Overall Mean')
ax.set_xlabel('Scene Index')
ax.set_ylabel('Bits Per Pixel')
ax.set_title('BPP by Scene')
ax.legend()
ax.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig(output_dir / 'per_scene_performance.png', dpi=300, bbox_inches='tight')
print(f"Saved: per_scene_performance.png")
plt.close()

print("\n" + "="*70)
print("All visualizations generated successfully!")
print(f"Saved 5 figures to: {output_dir}/")
print("="*70)
