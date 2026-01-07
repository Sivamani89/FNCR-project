"""Compare learned model vs WebP baseline results."""
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 300

# Load results
learned_df = pd.read_csv('eval_out/learned_model_results.csv')
webp_df = pd.read_csv('eval_out/webp_results.csv')

# Create figures directory
fig_dir = Path('eval_out/figures')
fig_dir.mkdir(exist_ok=True, parents=True)

print("="*70)
print("BASELINE COMPARISON: Learned Model vs WebP")
print("="*70)

# Prepare comparison data
results = {
    'Learned Model': {
        'bpp': learned_df['bpp'].mean(),
        'psnr': learned_df['psnr'].mean(),
        'ssim': learned_df['ssim'].mean(),
        'lpips': learned_df['lpips'].mean(),
    }
}

# Add WebP results for each quality level
for quality in [30, 70]:
    webp_q = webp_df[webp_df['quality'] == quality]
    results[f'WebP Q={quality}'] = {
        'bpp': webp_q['bpp'].mean(),
        'psnr': webp_q['psnr'].mean(),
        'ssim': webp_q['ssim'].mean(),
        'lpips': webp_q['lpips'].mean(),
    }

# Print comparison table
print("\n" + "="*70)
print(f"{'Method':<20} {'BPP':>10} {'PSNR (dB)':>12} {'SSIM':>10} {'LPIPS':>10}")
print("="*70)
for method, metrics in results.items():
    print(f"{method:<20} {metrics['bpp']:>10.4f} {metrics['psnr']:>12.2f} "
          f"{metrics['ssim']:>10.4f} {metrics['lpips']:>10.4f}")
print("="*70)

# Analysis
learned_bpp = results['Learned Model']['bpp']
webp30_bpp = results['WebP Q=30']['bpp']
webp70_bpp = results['WebP Q=70']['bpp']

print("\n" + "="*70)
print("KEY FINDINGS:")
print("="*70)
print(f"1. Learned model achieves {learned_bpp:.3f} bpp")
print(f"   - Between WebP Q=30 ({webp30_bpp:.3f} bpp) and Q=70 ({webp70_bpp:.3f} bpp)")
print(f"   - {((webp70_bpp - learned_bpp) / webp70_bpp * 100):.1f}% smaller than WebP Q=70")

learned_psnr = results['Learned Model']['psnr']
webp30_psnr = results['WebP Q=30']['psnr']
webp70_psnr = results['WebP Q=70']['psnr']

print(f"\n2. Quality metrics:")
print(f"   - Learned PSNR: {learned_psnr:.2f} dB")
print(f"   - WebP Q=30: {webp30_psnr:.2f} dB (Δ={webp30_psnr-learned_psnr:.2f} dB)")
print(f"   - WebP Q=70: {webp70_psnr:.2f} dB (Δ={webp70_psnr-learned_psnr:.2f} dB)")
print(f"   WARNING: Learned model has significantly lower PSNR than WebP")

learned_ssim = results['Learned Model']['ssim']
webp30_ssim = results['WebP Q=30']['ssim']
print(f"\n3. Structural similarity (SSIM):")
print(f"   - Learned: {learned_ssim:.4f}")
print(f"   - WebP Q=30: {webp30_ssim:.4f}")
print(f"   - WebP performs better on traditional metrics")

print(f"\n4. Perceptual quality (LPIPS, lower is better):")
learned_lpips = results['Learned Model']['lpips']
webp30_lpips = results['WebP Q=30']['lpips']
print(f"   - Learned: {learned_lpips:.4f}")
print(f"   - WebP Q=30: {webp30_lpips:.4f}")
print(f"   - WebP has better perceptual quality")

print("\n" + "="*70)
print("CONCLUSION:")
print("="*70)
print("WebP significantly outperforms the learned model on all metrics at")
print("similar compression rates. This suggests:")
print("  1. More training needed (LPIPS was disabled during training)")
print("  2. Learned models may not be optimal for scientific visualization")
print("  3. Traditional codecs are highly optimized for natural images")
print("="*70)

# Plot 1: Rate-Distortion Curve (PSNR)
fig, ax = plt.subplots(figsize=(10, 6))

models = ['Learned Model', 'WebP Q=30', 'WebP Q=70']
bpps = [results[m]['bpp'] for m in models]
psnrs = [results[m]['psnr'] for m in models]
colors = ['#E63946', '#2A9D8F', '#2A9D8F']
markers = ['o', 's', 's']

for i, (model, bpp, psnr, color, marker) in enumerate(zip(models, bpps, psnrs, colors, markers)):
    ax.scatter(bpp, psnr, s=200, color=color, marker=marker, edgecolor='black', linewidth=2, 
               label=model, zorder=3, alpha=0.8)

ax.set_xlabel('Bits per Pixel (BPP)', fontsize=14, fontweight='bold')
ax.set_ylabel('PSNR (dB)', fontsize=14, fontweight='bold')
ax.set_title('Rate-Distortion Comparison: PSNR', fontsize=16, fontweight='bold')
ax.legend(fontsize=12, loc='lower right')
ax.grid(True, alpha=0.3)
ax.set_xlim([0.15, 0.4])

plt.tight_layout()
plt.savefig(fig_dir / 'rd_curve_psnr.png', dpi=300, bbox_inches='tight')
print(f"\nSaved PSNR rate-distortion curve to {fig_dir}/rd_curve_psnr.png")

# Plot 2: Rate-Distortion Curve (SSIM)
fig, ax = plt.subplots(figsize=(10, 6))

ssims = [results[m]['ssim'] for m in models]

for i, (model, bpp, ssim, color, marker) in enumerate(zip(models, bpps, ssims, colors, markers)):
    ax.scatter(bpp, ssim, s=200, color=color, marker=marker, edgecolor='black', linewidth=2,
               label=model, zorder=3, alpha=0.8)

ax.set_xlabel('Bits per Pixel (BPP)', fontsize=14, fontweight='bold')
ax.set_ylabel('SSIM', fontsize=14, fontweight='bold')
ax.set_title('Rate-Distortion Comparison: SSIM', fontsize=16, fontweight='bold')
ax.legend(fontsize=12, loc='lower right')
ax.grid(True, alpha=0.3)
ax.set_xlim([0.15, 0.4])

plt.tight_layout()
plt.savefig(fig_dir / 'rd_curve_ssim.png', dpi=300, bbox_inches='tight')
print(f"Saved SSIM rate-distortion curve to {fig_dir}/rd_curve_ssim.png")

# Plot 3: Multi-metric comparison bar chart
fig, axes = plt.subplots(1, 4, figsize=(18, 5))

metrics = ['bpp', 'psnr', 'ssim', 'lpips']
titles = ['BPP (↓)', 'PSNR (↑)', 'SSIM (↑)', 'LPIPS (↓)']
colors_bar = ['#E63946', '#2A9D8F', '#2A9D8F']

for idx, (metric, title) in enumerate(zip(metrics, titles)):
    values = [results[m][metric] for m in models]
    x_pos = np.arange(len(models))
    
    bars = axes[idx].bar(x_pos, values, color=colors_bar, alpha=0.7, edgecolor='black', linewidth=1.5)
    axes[idx].set_xticks(x_pos)
    axes[idx].set_xticklabels(models, rotation=15, ha='right', fontsize=10)
    axes[idx].set_ylabel(title, fontsize=12, fontweight='bold')
    axes[idx].set_title(f'{title.split(" ")[0]} Comparison', fontsize=13, fontweight='bold')
    axes[idx].grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for i, (bar, val) in enumerate(zip(bars, values)):
        height = bar.get_height()
        axes[idx].text(bar.get_x() + bar.get_width()/2., height,
                      f'{val:.2f}' if metric != 'lpips' else f'{val:.3f}',
                      ha='center', va='bottom', fontsize=9, fontweight='bold')

plt.tight_layout()
plt.savefig(fig_dir / 'metric_comparison.png', dpi=300, bbox_inches='tight')
print(f"Saved multi-metric comparison to {fig_dir}/metric_comparison.png")

# Plot 4: Scatter plot showing all test images
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Learned vs WebP Q=30
webp30_df = webp_df[webp_df['quality'] == 30].copy()
webp30_df['filename_base'] = webp30_df['filename'].str.replace('.webp', '.png')
learned_df['filename_base'] = learned_df['filename']

merged = learned_df.merge(webp30_df, on='filename_base', suffixes=('_learned', '_webp'))

axes[0].scatter(merged['psnr_webp'], merged['psnr_learned'], alpha=0.5, s=30, color='coral')
axes[0].plot([15, 36], [15, 36], 'k--', alpha=0.3, linewidth=2)
axes[0].set_xlabel('WebP Q=30 PSNR (dB)', fontsize=12, fontweight='bold')
axes[0].set_ylabel('Learned Model PSNR (dB)', fontsize=12, fontweight='bold')
axes[0].set_title('Per-Image PSNR Comparison', fontsize=13, fontweight='bold')
axes[0].grid(True, alpha=0.3)

axes[1].scatter(merged['bpp_webp'], merged['bpp_learned'], alpha=0.5, s=30, color='steelblue')
axes[1].set_xlabel('WebP Q=30 BPP', fontsize=12, fontweight='bold')
axes[1].set_ylabel('Learned Model BPP', fontsize=12, fontweight='bold')
axes[1].set_title('Per-Image Compression Rate Comparison', fontsize=13, fontweight='bold')
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(fig_dir / 'per_image_comparison.png', dpi=300, bbox_inches='tight')
print(f"Saved per-image comparison to {fig_dir}/per_image_comparison.png")

print("\n" + "="*70)
print("COMPARISON COMPLETE")
print("="*70)
print(f"Generated 4 comparison figures in {fig_dir}/")
