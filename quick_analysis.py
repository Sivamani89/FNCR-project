"""Quick analysis of learned model results."""
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Load results
df = pd.read_csv('eval_out/learned_model_results.csv')

# Print summary statistics
print("="*60)
print("LEARNED MODEL EVALUATION SUMMARY")
print("="*60)
print(f"Number of test images: {len(df)}")
print("\nMetric Statistics:")
print(df[['psnr', 'ssim', 'ms_ssim', 'lpips', 'bpp']].describe())

# Create figures directory
fig_dir = Path('eval_out/figures')
fig_dir.mkdir(exist_ok=True, parents=True)

# Plot 1: Metric distributions
fig, axes = plt.subplots(2, 3, figsize=(15, 10))
sns.set_style("whitegrid")

metrics = ['psnr', 'ssim', 'ms_ssim', 'lpips', 'bpp']
titles = ['PSNR (dB)', 'SSIM', 'MS-SSIM', 'LPIPS (↓)', 'BPP']

for i, (metric, title) in enumerate(zip(metrics, titles)):
    row = i // 3
    col = i % 3
    axes[row, col].hist(df[metric], bins=30, edgecolor='black', alpha=0.7)
    axes[row, col].axvline(df[metric].mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {df[metric].mean():.3f}')
    axes[row, col].set_xlabel(title)
    axes[row, col].set_ylabel('Frequency')
    axes[row, col].set_title(f'{title} Distribution')
    axes[row, col].legend()
    axes[row, col].grid(True, alpha=0.3)

# Hide unused subplot
axes[1, 2].axis('off')

plt.tight_layout()
plt.savefig(fig_dir / 'learned_model_metric_distributions.png', dpi=300, bbox_inches='tight')
print(f"\nSaved metric distributions to {fig_dir}/learned_model_metric_distributions.png")

# Plot 2: Per-scene performance
scene_stats = df.groupby('scene_id')[['psnr', 'ssim', 'bpp']].mean().sort_values('psnr')

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

axes[0].barh(range(len(scene_stats)), scene_stats['psnr'], color='steelblue')
axes[0].set_xlabel('PSNR (dB)')
axes[0].set_ylabel('Scene ID')
axes[0].set_title('Average PSNR per Scene')
axes[0].set_yticks([])
axes[0].grid(True, alpha=0.3)

axes[1].barh(range(len(scene_stats)), scene_stats['ssim'], color='coral')
axes[1].set_xlabel('SSIM')
axes[1].set_ylabel('Scene ID')
axes[1].set_title('Average SSIM per Scene')
axes[1].set_yticks([])
axes[1].grid(True, alpha=0.3)

axes[2].barh(range(len(scene_stats)), scene_stats['bpp'], color='seagreen')
axes[2].set_xlabel('BPP')
axes[2].set_ylabel('Scene ID')
axes[2].set_title('Average BPP per Scene')
axes[2].set_yticks([])
axes[2].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(fig_dir / 'per_scene_performance.png', dpi=300, bbox_inches='tight')
print(f"Saved per-scene performance to {fig_dir}/per_scene_performance.png")

# Plot 3: Quality vs Compression trade-off
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# PSNR vs BPP
ax1.scatter(df['bpp'], df['psnr'], alpha=0.5, s=30)
ax1.set_xlabel('Bits per Pixel (BPP)')
ax1.set_ylabel('PSNR (dB)')
ax1.set_title('Quality vs Compression (PSNR)')
ax1.grid(True, alpha=0.3)

# SSIM vs BPP
ax2.scatter(df['bpp'], df['ssim'], alpha=0.5, s=30, color='coral')
ax2.set_xlabel('Bits per Pixel (BPP)')
ax2.set_ylabel('SSIM')
ax2.set_title('Quality vs Compression (SSIM)')
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(fig_dir / 'quality_vs_compression.png', dpi=300, bbox_inches='tight')
print(f"Saved quality vs compression to {fig_dir}/quality_vs_compression.png")

print("\n" + "="*60)
print("ANALYSIS COMPLETE")
print("="*60)
