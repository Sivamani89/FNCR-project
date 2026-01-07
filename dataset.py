"""
Dataset loader for VORTEX visualization images with Fourier encoding.
"""
import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
from PIL import Image
from pathlib import Path
import torchvision.transforms as transforms


class FourierFeatureEncoding:
    """Fourier feature encoding for positional information.
    
    Maps (x, y) coordinates to high-frequency sinusoidal features:
    [sin(2π * σ^0 * x), cos(2π * σ^0 * x), ..., sin(2π * σ^(L-1) * x), cos(2π * σ^(L-1) * x)]
    
    This helps neural networks learn high-frequency details.
    """
    
    def __init__(self, num_features=128, scale=10.0):
        """Initialize Fourier encoding.
        
        Args:
            num_features: Number of Fourier features (total features = num_features * 4)
            scale: Frequency scale parameter (controls frequency range)
        """
        self.num_features = num_features
        self.scale = scale
        
        # Generate frequency bands (exponentially spaced)
        frequencies = 2.0 ** torch.linspace(0, scale, num_features)
        self.register_buffer = frequencies
        
    def encode(self, coords):
        """Encode coordinates to Fourier features.
        
        Args:
            coords: Tensor of shape [..., 2] containing (x, y) coordinates in [0, 1]
        
        Returns:
            Tensor of shape [..., num_features * 4] with Fourier features
        """
        # Generate frequency bands
        frequencies = 2.0 ** torch.linspace(0, self.scale, self.num_features, 
                                            device=coords.device)
        
        # Expand dimensions for broadcasting
        # coords: [..., 2] -> [..., 2, 1]
        # frequencies: [num_features] -> [1, ..., 1, num_features]
        coords_expanded = coords.unsqueeze(-1)
        freqs_expanded = frequencies.view([1] * (coords.ndim - 1) + [self.num_features])
        
        # Compute 2π * frequency * coordinate
        angles = 2 * np.pi * coords_expanded * freqs_expanded
        
        # Apply sin and cos
        features = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-2)
        
        # Flatten last two dimensions
        features = features.reshape(features.shape[:-2] + (-1,))
        
        return features


class VORTEXDataset(Dataset):
    """Dataset loader for VORTEX visualization images.
    
    Loads images, extracts metadata from filenames, and generates conditioning inputs.
    """
    
    def __init__(self, csv_path, image_size=256, patch_size=None, 
                 use_fourier=True, fourier_features=128, fourier_scale=10.0,
                 augment=False):
        """Initialize VORTEX dataset.
        
        Args:
            csv_path: Path to CSV file with image metadata
            image_size: Target image size (for resize)
            patch_size: If provided, extract random patches of this size (for training)
            use_fourier: Whether to use Fourier encoding for coordinates
            fourier_features: Number of Fourier features
            fourier_scale: Frequency scale for Fourier encoding
            augment: Whether to apply data augmentation (training only)
        """
        self.df = pd.read_csv(csv_path)
        self.image_size = image_size
        self.patch_size = patch_size
        self.use_fourier = use_fourier
        self.augment = augment
        
        # Fourier encoding
        if use_fourier:
            self.fourier_encoder = FourierFeatureEncoding(fourier_features, fourier_scale)
        
        # Image transforms
        self.to_tensor = transforms.ToTensor()
        
        # Augmentation (only for training)
        if augment:
            self.aug_transform = transforms.Compose([
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
            ])
        else:
            self.aug_transform = None
        
        print(f"Loaded dataset with {len(self.df)} images")
    
    def __len__(self):
        return len(self.df)
    
    def _generate_coordinates(self, height, width):
        """Generate normalized (x, y) coordinates for each pixel.
        
        Args:
            height: Image height
            width: Image width
        
        Returns:
            Tensor of shape [height, width, 2] with coordinates in [0, 1]
        """
        y_coords = torch.linspace(0, 1, height)
        x_coords = torch.linspace(0, 1, width)
        
        # Create meshgrid
        yy, xx = torch.meshgrid(y_coords, x_coords, indexing='ij')
        
        # Stack to create [H, W, 2]
        coords = torch.stack([xx, yy], dim=-1)
        
        return coords
    
    def _compute_ray_directions(self, angle1, angle2, height, width):
        """Compute per-pixel ray directions from viewing angles.
        
        Args:
            angle1: First viewing angle (degrees)
            angle2: Second viewing angle (degrees)
            height: Image height
            width: Image width
        
        Returns:
            Tensor of shape [height, width, 3] with ray directions
        """
        # Convert angles to radians
        theta = np.radians(angle1)
        phi = np.radians(angle2)
        
        # Camera direction (simplified - assumes perspective projection)
        cam_dir = np.array([
            np.cos(theta) * np.cos(phi),
            np.sin(theta) * np.cos(phi),
            np.sin(phi)
        ])
        
        # For each pixel, compute ray direction
        # Simplified: use small perturbations around camera direction
        y_coords = torch.linspace(-1, 1, height)
        x_coords = torch.linspace(-1, 1, width)
        yy, xx = torch.meshgrid(y_coords, x_coords, indexing='ij')
        
        # Create ray directions (simplified model)
        rays = torch.zeros(height, width, 3)
        rays[:, :, 0] = cam_dir[0] + 0.1 * xx
        rays[:, :, 1] = cam_dir[1] + 0.1 * yy
        rays[:, :, 2] = cam_dir[2]
        
        # Normalize
        rays = rays / torch.norm(rays, dim=-1, keepdim=True)
        
        return rays
    
    def __getitem__(self, idx):
        """Get a single data sample.
        
        Returns:
            dict: Contains 'image', 'coords', 'metadata', and optionally 'rays'
        """
        row = self.df.iloc[idx]
        
        # Load image
        img_path = Path(row['filepath'])
        img = Image.open(img_path).convert('RGB')
        
        # Resize if needed
        if img.size != (self.image_size, self.image_size):
            img = img.resize((self.image_size, self.image_size), Image.Resampling.LANCZOS)
        
        # Apply augmentation if enabled
        if self.aug_transform:
            img = self.aug_transform(img)
        
        # Convert to tensor [C, H, W]
        img_tensor = self.to_tensor(img)
        
        # Extract patch if specified
        if self.patch_size:
            c, h, w = img_tensor.shape
            top = torch.randint(0, h - self.patch_size + 1, (1,)).item()
            left = torch.randint(0, w - self.patch_size + 1, (1,)).item()
            
            img_tensor = img_tensor[:, top:top+self.patch_size, left:left+self.patch_size]
            height, width = self.patch_size, self.patch_size
        else:
            _, height, width = img_tensor.shape
        
        # Generate coordinates [H, W, 2]
        coords = self._generate_coordinates(height, width)
        
        # Apply Fourier encoding if enabled
        if self.use_fourier:
            coords_encoded = self.fourier_encoder.encode(coords)
        else:
            coords_encoded = coords
        
        # Compute ray directions (optional, can be slow)
        # rays = self._compute_ray_directions(row['angle1'], row['angle2'], height, width)
        
        # Metadata
        metadata = {
            'filename': row['filename'],
            'angle1': torch.tensor(row['angle1'], dtype=torch.float32),
            'angle2': torch.tensor(row['angle2'], dtype=torch.float32),
            'scene_id': row['scene_id'],
        }
        
        return {
            'image': img_tensor,
            'coords': coords_encoded,
            'metadata': metadata
        }


def create_dataloaders(train_csv, val_csv, test_csv=None, config=None, batch_size=16, 
                       num_workers=4):
    """Create train/val/test dataloaders.
    
    Args:
        train_csv: Path to training CSV
        val_csv: Path to validation CSV
        test_csv: Path to test CSV (optional)
        config: Configuration dict (optional)
        batch_size: Batch size
        num_workers: Number of dataloader workers
    
    Returns:
        tuple: (train_loader, val_loader, test_loader)
    """
    if config is None:
        config = {}
    
    # Extract config parameters
    image_size = config.get('data', {}).get('image_size', 256)
    patch_size = config.get('training', {}).get('patch_size', 256)
    fourier_features = config.get('model', {}).get('fourier_features', 128)
    fourier_scale = config.get('model', {}).get('fourier_scale', 10.0)
    use_fourier = config.get('model', {}).get('use_xy', True)
    
    # Training dataset with augmentation and patching
    train_dataset = VORTEXDataset(
        train_csv,
        image_size=image_size,
        patch_size=patch_size,
        use_fourier=use_fourier,
        fourier_features=fourier_features,
        fourier_scale=fourier_scale,
        augment=True
    )
    
    # Validation dataset (no augmentation, full images)
    val_dataset = VORTEXDataset(
        val_csv,
        image_size=image_size,
        patch_size=None,  # Use full images for validation
        use_fourier=use_fourier,
        fourier_features=fourier_features,
        fourier_scale=fourier_scale,
        augment=False
    )
    
    # Test dataset (if provided)
    test_dataset = None
    if test_csv:
        test_dataset = VORTEXDataset(
            test_csv,
            image_size=image_size,
            patch_size=None,
            use_fourier=use_fourier,
            fourier_features=fourier_features,
            fourier_scale=fourier_scale,
            augment=False
        )
    
    # Create dataloaders
    # Note: pin_memory=False for MPS (Apple Silicon), persistent_workers for speed
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=False,  # Disabled for MPS compatibility
        drop_last=True,  # Drop last incomplete batch
        persistent_workers=True if num_workers > 0 else False  # Keep workers alive
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=1,  # Process one image at a time for validation
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,  # Disabled for MPS compatibility
        persistent_workers=True if num_workers > 0 else False
    )
    
    test_loader = None
    if test_dataset:
        test_loader = DataLoader(
            test_dataset,
            batch_size=1,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True
        )
    
    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    # Test the dataset loader
    print("Testing VORTEXDataset...")
    
    dataset = VORTEXDataset(
        csv_path="data/splits/train.csv",
        image_size=256,
        patch_size=256,
        use_fourier=True,
        augment=False
    )
    
    # Get a sample
    sample = dataset[0]
    
    print(f"\nSample data:")
    print(f"  Image shape: {sample['image'].shape}")
    print(f"  Coords shape: {sample['coords'].shape}")
    print(f"  Metadata: {sample['metadata']}")
    
    print("\nDataset test passed!")
