"""
Main entry point for Orion Star learned compression project.
"""
import argparse
from pathlib import Path

from src.utils import load_config
from src.train import train
# Lazy imports for test and visualization to speed up startup
# from src.test import test_learned_model, test_baseline_codec, compare_models
# from src.visualization import ...


def main():
    """Main function to handle different modes of operation."""
    parser = argparse.ArgumentParser(
        description="Orion Star - Learned Image Compression for Scientific Visualization"
    )
    
    parser.add_argument('mode', choices=['train', 'test', 'visualize'],
                       help='Mode of operation')
    parser.add_argument('--config', type=str, default='configs/default.yaml',
                       help='Path to configuration file')
    parser.add_argument('--exp_name', type=str, default='default',
                       help='Experiment name')
    parser.add_argument('--checkpoint', type=str, default=None,
                       help='Path to checkpoint (for test/visualize)')
    parser.add_argument('--lambda_rate', type=float, default=None,
                       help='Rate-distortion trade-off parameter (overrides config)')
    parser.add_argument('--baselines', nargs='+', default=['webp'],
                       help='Baseline codecs to evaluate (test mode)')
    parser.add_argument('--quality_levels', nargs='+', type=int,
                       default=[10, 30, 50, 70, 90],
                       help='Quality levels for baselines (test mode)')
    parser.add_argument('--save_dir', type=str, default='eval_out',
                       help='Output directory (test/visualize modes)')
    parser.add_argument('--no_reconstructions', action='store_true',
                       help='Skip saving reconstructions (test mode)')
    
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    config['experiment_name'] = args.exp_name
    
    if args.lambda_rate is not None:
        config['training']['lambda_rate'] = args.lambda_rate
    
    # Execute based on mode
    if args.mode == 'train':
        print("=" * 60)
        print("TRAINING MODE")
        print("=" * 60)
        train(config)
    
    elif args.mode == 'test':
        print("=" * 60)
        print("TESTING MODE")
        print("=" * 60)
        
        # Lazy import to avoid slow scipy/seaborn loading
        from src.test import test_learned_model, test_baseline_codec, compare_models
        
        if args.checkpoint is None:
            print("Error: --checkpoint required for test mode")
            exit(1)
        
        # Test learned model
        print("\n[1/3] Evaluating learned model...")
        learned_df = test_learned_model(
            args.checkpoint,
            config,
            save_reconstructions=not args.no_reconstructions,
            save_dir=args.save_dir
        )
        
        # Test baselines
        baseline_results = {}
        for i, codec in enumerate(args.baselines, start=2):
            print(f"\n[{i}/3] Evaluating {codec}...")
            baseline_df = test_baseline_codec(
                codec,
                config,
                quality_levels=args.quality_levels,
                save_reconstructions=not args.no_reconstructions,
                save_dir=args.save_dir
            )
            baseline_results[codec] = baseline_df
        
        # Compare models
        print(f"\n[3/3] Generating comparison...")
        comparison_df = compare_models(
            learned_df,
            baseline_results,
            save_dir=args.save_dir
        )
        
        print(f"\nEvaluation complete! Results saved to {args.save_dir}/")
    
    elif args.mode == 'visualize':
        print("=" * 60)
        print("VISUALIZATION MODE")
        print("=" * 60)
        
        # Lazy import to avoid slow scipy/seaborn loading
        from src.visualization import (
            plot_training_curves,
            plot_rate_distortion_curve,
            plot_image_comparison,
            plot_ablation_results
        )
        
        # Generate all dissertation figures
        figures_dir = Path(args.save_dir) / "figures"
        figures_dir.mkdir(exist_ok=True, parents=True)
        
        print(f"\nGenerating dissertation figures in {figures_dir}/")
        print("Note: This requires completed training and evaluation results.")
        print("Use 'train' mode first, then 'test' mode, then 'visualize'.")
        
        # Check if log files exist
        logs_dir = Path("logs") / config['experiment_name']
        if not logs_dir.exists():
            print(f"\nWarning: No training logs found at {logs_dir}")
            print("Please run training first.")
            exit(1)
        
        # Generate training curves
        print("\n[1/4] Plotting training curves...")
        plot_training_curves(
            str(logs_dir / "train_metrics.csv"),
            str(figures_dir),
            args.exp_name
        )
        
        # Check if evaluation results exist
        eval_dir = Path(args.save_dir)
        comparison_file = eval_dir / "model_comparison.csv"
        
        if comparison_file.exists():
            print("[2/4] Plotting rate-distortion curves...")
            plot_rate_distortion_curve(
                str(comparison_file),
                save_path=str(figures_dir / "rate_distortion.png")
            )
            
            print("[3/4] Creating image comparisons...")
            # TODO: Add specific image comparison logic
            print("(Skipping - implement specific comparison logic)")
            
            print("[4/4] Generating ablation study plots...")
            # TODO: Add ablation study logic
            print("(Skipping - requires multiple trained models)")
        else:
            print(f"\nWarning: No evaluation results found at {eval_dir}")
            print("Please run test mode first.")
        
        print(f"\nFigures saved to {figures_dir}/")


if __name__ == '__main__':
    main()

