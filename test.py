"""
Test/Evaluation Script
======================
Evaluate trained models on the test set.
"""

import torch
import numpy as np
from pathlib import Path
import pandas as pd
from PIL import Image
from tqdm import tqdm
import json
import logging

from src.dataset import VORTEXDataset, create_dataloaders
from src.model import FCNRImproved
from src.metrics import MetricsCalculator
from src.baselines import evaluate_baseline
from src.utils import load_config, get_device

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def test_learned_model(
    checkpoint_path: str,
    config: dict,
    save_reconstructions: bool = True,
    save_dir: str = "eval_out"
) -> pd.DataFrame:
    """
    Evaluate learned compression model on test set.
    
    Args:
        checkpoint_path: Path to model checkpoint
        config: Configuration dict
        save_reconstructions: Whether to save reconstructed images
        save_dir: Directory to save results
        
    Returns:
        DataFrame with per-image results
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(exist_ok=True, parents=True)
    
    # Create reconstruction directory
    if save_reconstructions:
        recon_dir = save_dir / "reconstructions" / "learned"
        recon_dir.mkdir(exist_ok=True, parents=True)
    
    device = get_device()
    logger.info(f"Using device: {device}")
    
    # Load test dataset
    test_csv = Path(config['data']['splits_dir']) / "test.csv"
    _, _, test_loader = create_dataloaders(
        train_csv="data/splits/train.csv",
        val_csv="data/splits/val.csv", 
        test_csv=str(test_csv),
        config=config,
        batch_size=1,
        num_workers=2
    )
    
    # Load model
    model = FCNRImproved(config['model']).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    logger.info(f"Loaded model from {checkpoint_path}")
    logger.info(f"Checkpoint epoch: {checkpoint.get('epoch', 'unknown')}")
    
    # Initialize metrics calculator
    metrics_calc = MetricsCalculator(device=device)
    
    # Evaluate on test set
    results = []
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(test_loader, desc="Evaluating test set")):
            # Unpack batch
            images = batch['image'].to(device)
            coords = batch['coords'].to(device)
            
            # Move metadata to device
            metadata = {}
            if 'metadata' in batch:
                metadata = {
                    'angle1': batch['metadata']['angle1'].to(device),
                    'angle2': batch['metadata']['angle2'].to(device)
                }
            
            # Forward pass
            output = model(images, coords, metadata)
            recon = output['reconstructed']
            bpp_proxy = output['bpp']
            
            # Compute metrics
            batch_metrics = metrics_calc.compute_all(
                images,
                recon,
                bpp_value=bpp_proxy
            )
            
            # Get image metadata
            if 'metadata' in batch:
                filename = batch['metadata']['filename'][0] if isinstance(batch['metadata']['filename'], list) else batch['metadata']['filename']
                if 'angle1' in batch['metadata']:
                    scene_id = batch['metadata']['angle1'][0].item()
                else:
                    scene_id = 'unknown'
            else:
                filename = 'unknown'
                scene_id = 'unknown'
            
            # Store results (convert tensors to floats)
            result = {
                'filename': filename,
                'scene_id': scene_id if scene_id is not None else 'unknown',
                'psnr': float(batch_metrics['psnr']),
                'ssim': float(batch_metrics['ssim']),
                'ms_ssim': float(batch_metrics['ms_ssim']),
                'lpips': float(batch_metrics['lpips']),
                'bpp': float(batch_metrics['bpp']) if isinstance(batch_metrics['bpp'], torch.Tensor) else batch_metrics['bpp']
            }
            results.append(result)
            
            # Save reconstruction
            if save_reconstructions:
                recon_np = recon[0].cpu().numpy().transpose(1, 2, 0)
                recon_np = np.clip(recon_np * 255, 0, 255).astype(np.uint8)
                
                save_path = recon_dir / filename
                Image.fromarray(recon_np).save(save_path)
    
    # Convert to DataFrame
    df = pd.DataFrame(results)
    
    # Save results
    results_path = save_dir / "learned_model_results.csv"
    df.to_csv(results_path, index=False)
    logger.info(f"Saved results to {results_path}")
    
    # Print summary statistics
    print("\n" + "="*60)
    print("LEARNED MODEL TEST SET RESULTS")
    print("="*60)
    print(f"Number of images: {len(df)}")
    print(f"\nAverage Metrics:")
    print(f"  PSNR:    {df['psnr'].mean():.2f} ± {df['psnr'].std():.2f} dB")
    print(f"  SSIM:    {df['ssim'].mean():.4f} ± {df['ssim'].std():.4f}")
    print(f"  MS-SSIM: {df['ms_ssim'].mean():.4f} ± {df['ms_ssim'].std():.4f}")
    print(f"  LPIPS:   {df['lpips'].mean():.4f} ± {df['lpips'].std():.4f}")
    print(f"  BPP:     {df['bpp'].mean():.4f} ± {df['bpp'].std():.4f}")
    print("="*60 + "\n")
    
    return df


def test_baseline_codec(
    codec_name: str,
    config: dict,
    quality_levels: list = [10, 30, 50, 70, 90],
    save_reconstructions: bool = True,
    save_dir: str = "eval_out"
) -> pd.DataFrame:
    """
    Evaluate traditional codec on test set.
    
    Args:
        codec_name: Name of codec ("webp", "avif")
        config: Configuration dict
        quality_levels: List of quality parameters to evaluate
        save_reconstructions: Whether to save reconstructed images
        save_dir: Directory to save results
        
    Returns:
        DataFrame with per-image, per-quality results
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(exist_ok=True, parents=True)
    
    # Create reconstruction directory
    if save_reconstructions:
        recon_dir = save_dir / "reconstructions" / codec_name
        recon_dir.mkdir(exist_ok=True, parents=True)
    
    device = get_device()
    
    # Load test dataset
    test_csv = Path(config['data']['splits_dir']) / "test.csv"
    df_test = pd.read_csv(test_csv)
    
    # Initialize metrics calculator
    metrics_calc = MetricsCalculator(device=device)
    
    # Evaluate on test set
    results = []
    
    for idx, row in tqdm(df_test.iterrows(), total=len(df_test), 
                        desc=f"Evaluating {codec_name}"):
        # Load original image
        image_path = Path(config['data']['raw_dir']) / row['filename']
        image = np.array(Image.open(image_path))
        
        # Test at each quality level
        codec_results = evaluate_baseline(
            codec_name,
            image,
            quality_levels=quality_levels
        )
        
        # Compute metrics for each quality
        for r in codec_results:
            quality = r['quality']
            bpp = r['bpp']
            recon = r['reconstructed']
            
            # Convert to torch tensors [0, 1]
            image_tensor = torch.from_numpy(image.astype(np.float32) / 255.0)
            image_tensor = image_tensor.permute(2, 0, 1).unsqueeze(0).to(device)
            
            recon_tensor = torch.from_numpy(recon.astype(np.float32) / 255.0)
            recon_tensor = recon_tensor.permute(2, 0, 1).unsqueeze(0).to(device)
            
            # Compute metrics
            batch_metrics = metrics_calc.compute_all(
                image_tensor,
                recon_tensor,
                bpp_value=bpp
            )
            
            # Store results
            result = {
                'filename': row['filename'],
                'scene_id': row.get('angle1', 'unknown'),
                'codec': codec_name,
                'quality': quality,
                'psnr': batch_metrics['psnr'],
                'ssim': batch_metrics['ssim'],
                'ms_ssim': batch_metrics['ms_ssim'],
                'lpips': batch_metrics['lpips'],
                'bpp': bpp
            }
            results.append(result)
            
            # Save reconstruction (only at highest quality to save space)
            if save_reconstructions and quality == max(quality_levels):
                save_path = recon_dir / f"q{quality}_{row['filename']}"
                Image.fromarray(recon).save(save_path)
    
    # Convert to DataFrame
    df = pd.DataFrame(results)
    
    # Save results
    results_path = save_dir / f"{codec_name}_results.csv"
    df.to_csv(results_path, index=False)
    logger.info(f"Saved {codec_name} results to {results_path}")
    
    # Print summary statistics per quality
    print("\n" + "="*60)
    print(f"{codec_name.upper()} TEST SET RESULTS")
    print("="*60)
    
    for quality in quality_levels:
        df_q = df[df['quality'] == quality]
        print(f"\nQuality = {quality}:")
        print(f"  PSNR:    {df_q['psnr'].mean():.2f} ± {df_q['psnr'].std():.2f} dB")
        print(f"  SSIM:    {df_q['ssim'].mean():.4f} ± {df_q['ssim'].std():.4f}")
        print(f"  LPIPS:   {df_q['lpips'].mean():.4f} ± {df_q['lpips'].std():.4f}")
        print(f"  BPP:     {df_q['bpp'].mean():.4f} ± {df_q['bpp'].std():.4f}")
    
    print("="*60 + "\n")
    
    return df


def compare_models(
    learned_results: pd.DataFrame,
    baseline_results: dict,
    save_dir: str = "eval_out"
):
    """
    Compare learned model against baselines.
    
    Args:
        learned_results: Results from learned model
        baseline_results: Dict of {codec_name: results_df}
        save_dir: Directory to save comparison
    """
    save_dir = Path(save_dir)
    
    # Aggregate learned model results
    learned_avg = {
        'model': 'Learned (FCNR)',
        'bpp': learned_results['bpp'].mean(),
        'psnr': learned_results['psnr'].mean(),
        'ssim': learned_results['ssim'].mean(),
        'lpips': learned_results['lpips'].mean()
    }
    
    # Aggregate baseline results
    comparison = [learned_avg]
    
    for codec_name, df in baseline_results.items():
        # Group by quality level
        for quality in df['quality'].unique():
            df_q = df[df['quality'] == quality]
            
            comparison.append({
                'model': f"{codec_name.upper()} (Q={quality})",
                'bpp': df_q['bpp'].mean(),
                'psnr': df_q['psnr'].mean(),
                'ssim': df_q['ssim'].mean(),
                'lpips': df_q['lpips'].mean()
            })
    
    # Create comparison DataFrame
    df_comparison = pd.DataFrame(comparison)
    df_comparison = df_comparison.sort_values('bpp')
    
    # Save
    comparison_path = save_dir / "model_comparison.csv"
    df_comparison.to_csv(comparison_path, index=False)
    logger.info(f"Saved comparison to {comparison_path}")
    
    # Print comparison table
    print("\n" + "="*80)
    print("MODEL COMPARISON (sorted by BPP)")
    print("="*80)
    print(f"{'Model':<25} {'BPP':<10} {'PSNR (dB)':<12} {'SSIM':<10} {'LPIPS':<10}")
    print("-" * 80)
    
    for _, row in df_comparison.iterrows():
        print(f"{row['model']:<25} {row['bpp']:<10.4f} {row['psnr']:<12.2f} "
              f"{row['ssim']:<10.4f} {row['lpips']:<10.4f}")
    
    print("="*80 + "\n")
    
    return df_comparison


if __name__ == "__main__":
    """Example usage."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Test compression models")
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to learned model checkpoint')
    parser.add_argument('--config', type=str, default='configs/default.yaml',
                       help='Path to config file')
    parser.add_argument('--baselines', nargs='+', 
                       default=['webp'],
                       help='Baseline codecs to evaluate')
    parser.add_argument('--quality_levels', nargs='+', type=int,
                       default=[10, 30, 50, 70, 90],
                       help='Quality levels for baselines')
    parser.add_argument('--save_dir', type=str, default='eval_out',
                       help='Directory to save results')
    parser.add_argument('--no_reconstructions', action='store_true',
                       help='Skip saving reconstructions')
    
    args = parser.parse_args()
    
    # Load config
    config = load_config(args.config)
    
    # Test learned model
    print("Evaluating learned model...")
    learned_df = test_learned_model(
        args.checkpoint,
        config,
        save_reconstructions=not args.no_reconstructions,
        save_dir=args.save_dir
    )
    
    # Test baselines
    baseline_results = {}
    for codec in args.baselines:
        print(f"\nEvaluating {codec}...")
        baseline_df = test_baseline_codec(
            codec,
            config,
            quality_levels=args.quality_levels,
            save_reconstructions=not args.no_reconstructions,
            save_dir=args.save_dir
        )
        baseline_results[codec] = baseline_df
    
    # Compare models
    print("\nGenerating comparison...")
    comparison_df = compare_models(
        learned_df,
        baseline_results,
        save_dir=args.save_dir
    )
    
    print("\nEvaluation complete!")
    print(f"Results saved to {args.save_dir}/")
