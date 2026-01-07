"""
Data splitting script for VORTEX visualization dataset.
Performs scene-based splitting to prevent data leakage.
"""
import os
import re
import pandas as pd
import numpy as np
from pathlib import Path
import yaml


def parse_filename(filename):
    """Extract metadata from VORTEX filename.
    
    Format: VORTS_{sim_id}_{angle1}_{angle2}_{x}_{y}_{z}.png
    
    Args:
        filename: Image filename (with or without path)
    
    Returns:
        dict: Metadata extracted from filename
    """
    pattern = r'VORTS_(\d+)_([-\d.]+)_([-\d.]+)_([-\d.]+)_([-\d.]+)_([-\d.]+)\.png'
    match = re.search(pattern, filename)
    
    if not match:
        raise ValueError(f"Filename {filename} does not match expected pattern")
    
    sim_id, angle1, angle2, x, y, z = match.groups()
    
    return {
        'filename': os.path.basename(filename),
        'filepath': filename,
        'sim_id': int(sim_id),
        'angle1': float(angle1),
        'angle2': float(angle2),
        'x': float(x),
        'y': float(y),
        'z': float(z),
        'scene_id': f"{float(angle1):.6f}"  # Use angle1 as scene identifier
    }


def create_splits(data_dir, output_dir, train_ratio=0.70, val_ratio=0.15, 
                 test_ratio=0.15, seed=42):
    """Create scene-based train/val/test splits.
    
    Args:
        data_dir: Directory containing raw PNG images
        output_dir: Directory to save split CSV files
        train_ratio: Proportion of scenes for training
        val_ratio: Proportion of scenes for validation
        test_ratio: Proportion of scenes for testing
        seed: Random seed for reproducibility
    """
    # Set random seed
    np.random.seed(seed)
    
    # Find all PNG files
    data_path = Path(data_dir)
    image_files = sorted(data_path.glob("*.png"))
    
    print(f"Found {len(image_files)} images in {data_dir}")
    
    if len(image_files) == 0:
        raise ValueError(f"No PNG files found in {data_dir}")
    
    # Parse all filenames
    metadata_list = []
    for img_file in image_files:
        try:
            metadata = parse_filename(str(img_file))
            metadata_list.append(metadata)
        except ValueError as e:
            print(f"Warning: {e}")
            continue
    
    # Create DataFrame
    df = pd.DataFrame(metadata_list)
    print(f"Successfully parsed {len(df)} images")
    
    # Get unique scenes (based on angle1)
    unique_scenes = df['scene_id'].unique()
    num_scenes = len(unique_scenes)
    print(f"Found {num_scenes} unique scenes")
    
    # Shuffle scenes
    np.random.shuffle(unique_scenes)
    
    # Split scenes
    n_train = int(num_scenes * train_ratio)
    n_val = int(num_scenes * val_ratio)
    
    train_scenes = unique_scenes[:n_train]
    val_scenes = unique_scenes[n_train:n_train + n_val]
    test_scenes = unique_scenes[n_train + n_val:]
    
    print(f"\nSplit statistics:")
    print(f"  Train: {len(train_scenes)} scenes ({len(train_scenes)/num_scenes*100:.1f}%)")
    print(f"  Val:   {len(val_scenes)} scenes ({len(val_scenes)/num_scenes*100:.1f}%)")
    print(f"  Test:  {len(test_scenes)} scenes ({len(test_scenes)/num_scenes*100:.1f}%)")
    
    # Assign images to splits
    df['split'] = 'unknown'
    df.loc[df['scene_id'].isin(train_scenes), 'split'] = 'train'
    df.loc[df['scene_id'].isin(val_scenes), 'split'] = 'val'
    df.loc[df['scene_id'].isin(test_scenes), 'split'] = 'test'
    
    # Count images per split
    split_counts = df['split'].value_counts()
    print(f"\nImage distribution:")
    print(f"  Train: {split_counts.get('train', 0)} images")
    print(f"  Val:   {split_counts.get('val', 0)} images")
    print(f"  Test:  {split_counts.get('test', 0)} images")
    
    # Verify no overlap
    assert len(set(train_scenes) & set(val_scenes)) == 0, "Train-Val scene overlap!"
    assert len(set(train_scenes) & set(test_scenes)) == 0, "Train-Test scene overlap!"
    assert len(set(val_scenes) & set(test_scenes)) == 0, "Val-Test scene overlap!"
    print("\nVerified: No scene overlap between splits")
    
    # Save splits
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    for split_name in ['train', 'val', 'test']:
        split_df = df[df['split'] == split_name]
        output_file = output_path / f"{split_name}.csv"
        split_df.to_csv(output_file, index=False)
        print(f"Saved {len(split_df)} images to {output_file}")
    
    # Save full dataset with split labels
    full_output = output_path / "full_dataset.csv"
    df.to_csv(full_output, index=False)
    print(f"Saved full dataset metadata to {full_output}")
    
    # Save split summary
    summary = {
        'total_images': len(df),
        'total_scenes': num_scenes,
        'seed': seed,
        'splits': {
            'train': {'scenes': len(train_scenes), 'images': int(split_counts.get('train', 0))},
            'val': {'scenes': len(val_scenes), 'images': int(split_counts.get('val', 0))},
            'test': {'scenes': len(test_scenes), 'images': int(split_counts.get('test', 0))}
        }
    }
    
    summary_file = output_path / "split_summary.yaml"
    with open(summary_file, 'w') as f:
        yaml.dump(summary, f, default_flow_style=False)
    print(f"Saved split summary to {summary_file}")
    
    return df


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Create scene-based data splits")
    parser.add_argument("--data_dir", type=str, default="data/raw",
                       help="Directory containing raw images")
    parser.add_argument("--output_dir", type=str, default="data/splits",
                       help="Directory to save split files")
    parser.add_argument("--train_ratio", type=float, default=0.70,
                       help="Proportion of scenes for training")
    parser.add_argument("--val_ratio", type=float, default=0.15,
                       help="Proportion of scenes for validation")
    parser.add_argument("--test_ratio", type=float, default=0.15,
                       help="Proportion of scenes for testing")
    parser.add_argument("--seed", type=int, default=42,
                       help="Random seed for reproducibility")
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("VORTEX Dataset Splitting")
    print("=" * 60)
    
    create_splits(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed
    )
    
    print("\n" + "=" * 60)
    print("Splitting complete!")
    print("=" * 60)
