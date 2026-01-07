"""
FCNR-style learned image compression model with conditional decoding.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class ConvBlock(nn.Module):
    """Convolutional block with activation and normalization."""
    
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, 
                 activation=True, norm=True):
        super().__init__()
        padding = kernel_size // 2
        
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding)
        self.norm = nn.BatchNorm2d(out_channels) if norm else nn.Identity()
        self.activation = nn.LeakyReLU(0.2, inplace=True) if activation else nn.Identity()
    
    def forward(self, x):
        return self.activation(self.norm(self.conv(x)))


class Encoder(nn.Module):
    """Encoder network: Image -> Latent representation."""
    
    def __init__(self, in_channels=3, latent_channels=128, 
                 channels=[64, 128, 256, 512]):
        super().__init__()
        
        layers = []
        prev_channels = in_channels
        
        for ch in channels:
            # Downsample with stride 2
            layers.extend([
                ConvBlock(prev_channels, ch, kernel_size=3, stride=2),
                ConvBlock(ch, ch, kernel_size=3, stride=1)
            ])
            prev_channels = ch
        
        # Final convolution to latent space
        layers.append(
            nn.Conv2d(prev_channels, latent_channels, kernel_size=3, padding=1)
        )
        
        self.encoder = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.encoder(x)


class Decoder(nn.Module):
    """Decoder network: Latent + Conditioning -> Reconstructed image."""
    
    def __init__(self, latent_channels=128, conditioning_channels=0,
                 out_channels=3, channels=[512, 256, 128, 64]):
        super().__init__()
        
        # First convolution combines latent and conditioning
        in_ch = latent_channels + conditioning_channels
        
        layers = []
        prev_channels = in_ch
        
        for i, ch in enumerate(channels):
            # Upsample with transpose convolution
            layers.extend([
                nn.ConvTranspose2d(prev_channels, ch, kernel_size=4, stride=2, padding=1),
                ConvBlock(ch, ch, kernel_size=3, stride=1)
            ])
            prev_channels = ch
        
        # Final convolution to RGB
        layers.append(
            nn.Conv2d(prev_channels, out_channels, kernel_size=3, padding=1)
        )
        
        self.decoder = nn.Sequential(*layers)
    
    def forward(self, latent, conditioning=None):
        """
        Args:
            latent: [B, C_latent, H, W] encoded features
            conditioning: [B, C_cond, H, W] conditioning features (optional)
        """
        if conditioning is not None:
            x = torch.cat([latent, conditioning], dim=1)
        else:
            x = latent
        
        return torch.sigmoid(self.decoder(x))


class QuantizationLayer(nn.Module):
    """Straight-through quantization with additive noise during training."""
    
    def __init__(self, noise_std=0.5):
        super().__init__()
        self.noise_std = noise_std
    
    def forward(self, x, training=True):
        """
        Args:
            x: Input tensor
            training: If True, add noise; if False, round
        
        Returns:
            Quantized tensor
        """
        if training:
            # Add uniform noise during training (differentiable approximation)
            noise = torch.rand_like(x) - 0.5
            return x + noise * self.noise_std
        else:
            # Round during inference (straight-through estimator)
            return x + (torch.round(x) - x).detach()


class EntropyEstimator(nn.Module):
    """Estimate bits per pixel (bpp) from quantized latents."""
    
    def __init__(self):
        super().__init__()
    
    def forward(self, latents):
        """
        Estimate bpp using histogram-based entropy.
        
        Args:
            latents: [B, C, H, W] quantized latent representation
        
        Returns:
            float: Estimated bits per pixel
        """
        B, C, H, W = latents.shape
        
        # Simple entropy estimation: assume uniform distribution
        # More sophisticated: use learned entropy model
        
        # Estimate range of values
        latent_min = latents.min()
        latent_max = latents.max()
        value_range = latent_max - latent_min + 1
        
        # Entropy = log2(range) * channels
        bits_per_latent_pixel = torch.log2(value_range + 1) * C
        
        # Account for downsampling factor
        downscale_factor = 256 // H  # Assuming input is 256x256
        bpp = bits_per_latent_pixel / (downscale_factor ** 2)
        
        return bpp.mean()


class FCNRImproved(nn.Module):
    """
    Learned image compression with conditional decoding.
    
    Architecture:
        1. Encoder: Image [3, H, W] -> Latent [C, H/16, W/16]
        2. Quantizer: Add noise (train) or round (eval)
        3. Decoder: Latent + Conditioning -> Reconstructed [3, H, W]
        4. Entropy estimator: Compute bpp proxy
    """
    
    def __init__(self, config):
        super().__init__()
        
        # Extract config
        latent_channels = config.get('latent_channels', 128)
        encoder_channels = config.get('encoder_channels', [64, 128, 256, 512])
        decoder_channels = config.get('decoder_channels', [512, 256, 128, 64])
        
        # Feature flags
        self.use_xy = config.get('use_xy', True)
        self.use_view = config.get('use_view', True)
        self.use_rays = config.get('use_rays', False)
        self.use_tf = config.get('use_tf', False)
        
        # Fourier encoding parameters
        self.fourier_features = config.get('fourier_features', 128)
        
        # Components
        self.encoder = Encoder(3, latent_channels, encoder_channels)
        self.quantizer = QuantizationLayer(noise_std=0.5)
        self.entropy_estimator = EntropyEstimator()
        
        # Compute conditioning channels
        conditioning_channels = 0
        if self.use_xy:
            # Fourier encoded coordinates
            conditioning_channels += self.fourier_features * 4  # sin/cos for x and y
        if self.use_view:
            # View angle embedding
            self.view_embedding = nn.Linear(2, 64)
            conditioning_channels += 64
        
        self.decoder = Decoder(latent_channels, conditioning_channels, 3, decoder_channels)
        
        # Downscale factor (encoder has 4 stride-2 layers)
        self.downscale_factor = 2 ** len(encoder_channels)
    
    def _prepare_conditioning(self, coords, metadata, latent_size):
        """
        Prepare conditioning inputs for decoder.
        
        Args:
            coords: [B, H, W, F] Fourier-encoded coordinates
            metadata: Dict with 'angle1' and 'angle2'
            latent_size: (H_latent, W_latent)
        
        Returns:
            Tensor [B, C_cond, H_latent, W_latent] or None
        """
        B = coords.shape[0]
        H_latent, W_latent = latent_size
        conditioning_list = []
        
        if self.use_xy:
            # Downsample coordinates to latent resolution
            # coords: [B, H, W, F] -> [B, F, H, W]
            coords_permuted = coords.permute(0, 3, 1, 2)
            
            # Downsample using adaptive avg pooling
            coords_downsampled = F.adaptive_avg_pool2d(coords_permuted, (H_latent, W_latent))
            conditioning_list.append(coords_downsampled)
        
        if self.use_view:
            # Global view angle embedding
            angle1 = metadata['angle1'].unsqueeze(1)  # [B, 1]
            angle2 = metadata['angle2'].unsqueeze(1)  # [B, 1]
            angles = torch.cat([angle1, angle2], dim=1)  # [B, 2]
            
            view_embed = self.view_embedding(angles)  # [B, 64]
            
            # Broadcast to spatial dimensions
            view_embed = view_embed.view(B, -1, 1, 1).expand(-1, -1, H_latent, W_latent)
            conditioning_list.append(view_embed)
        
        if len(conditioning_list) > 0:
            return torch.cat(conditioning_list, dim=1)
        else:
            return None
    
    def forward(self, image, coords, metadata):
        """
        Forward pass through the compression model.
        
        Args:
            image: [B, 3, H, W] input image
            coords: [B, H, W, F] Fourier-encoded coordinates
            metadata: Dict with angle information
        
        Returns:
            dict: {
                'reconstructed': [B, 3, H, W] reconstructed image,
                'bpp': float, estimated bits per pixel,
                'latent': [B, C, H', W'] quantized latents
            }
        """
        # Encode
        latent = self.encoder(image)
        
        # Quantize
        latent_quantized = self.quantizer(latent, training=self.training)
        
        # Estimate bitrate
        bpp = self.entropy_estimator(latent_quantized)
        
        # Prepare conditioning
        _, _, H_latent, W_latent = latent_quantized.shape
        conditioning = self._prepare_conditioning(coords, metadata, (H_latent, W_latent))
        
        # Decode
        reconstructed = self.decoder(latent_quantized, conditioning)
        
        return {
            'reconstructed': reconstructed,
            'bpp': bpp,
            'latent': latent_quantized
        }


def create_model(config):
    """Create compression model from config.
    
    Args:
        config: Configuration dict
    
    Returns:
        FCNRImproved model
    """
    model_config = config.get('model', {})
    model = FCNRImproved(model_config)
    return model


if __name__ == "__main__":
    # Test the model
    print("Testing FCNRImproved model...")
    
    config = {
        'latent_channels': 128,
        'encoder_channels': [64, 128, 256, 512],
        'decoder_channels': [512, 256, 128, 64],
        'use_xy': True,
        'use_view': True,
        'use_rays': False,
        'use_tf': False,
        'fourier_features': 128
    }
    
    model = FCNRImproved(config)
    
    # Create dummy inputs
    B, H, W = 2, 256, 256
    image = torch.randn(B, 3, H, W)
    coords = torch.randn(B, H, W, 512)  # Fourier encoded
    metadata = {
        'angle1': torch.randn(B),
        'angle2': torch.randn(B)
    }
    
    # Forward pass
    output = model(image, coords, metadata)
    
    print(f"\nModel output:")
    print(f"  Reconstructed shape: {output['reconstructed'].shape}")
    print(f"  BPP: {output['bpp']:.4f}")
    print(f"  Latent shape: {output['latent'].shape}")
    
    # Count parameters
    num_params = sum(p.numel() for p in model.parameters())
    print(f"\nTotal parameters: {num_params:,} ({num_params/1e6:.2f}M)")
    
    print("\nModel test passed!")
