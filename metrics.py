"""
Metrics for image compression evaluation.
"""
import torch
import torch.nn.functional as F
import numpy as np
from pytorch_msssim import ssim, ms_ssim


def psnr(img1, img2, max_val=1.0):
    """
    Compute Peak Signal-to-Noise Ratio (PSNR).
    
    Args:
        img1: First image tensor [B, C, H, W] or [C, H, W]
        img2: Second image tensor (same shape)
        max_val: Maximum pixel value (1.0 for normalized images)
    
    Returns:
        float: PSNR in dB
    """
    mse = F.mse_loss(img1, img2)
    
    if mse == 0:
        return float('inf')
    
    psnr_value = 20 * torch.log10(torch.tensor(max_val) / torch.sqrt(mse))
    return psnr_value.item()


def compute_ssim(img1, img2, data_range=1.0):
    """
    Compute Structural Similarity Index (SSIM).
    
    Args:
        img1: First image tensor [B, C, H, W]
        img2: Second image tensor (same shape)
        data_range: Maximum pixel value
    
    Returns:
        float: SSIM value in [0, 1]
    """
    # Ensure 4D tensors
    if img1.ndim == 3:
        img1 = img1.unsqueeze(0)
    if img2.ndim == 3:
        img2 = img2.unsqueeze(0)
    
    ssim_value = ssim(img1, img2, data_range=data_range, size_average=True)
    return ssim_value.item()


def compute_ms_ssim(img1, img2, data_range=1.0):
    """
    Compute Multi-Scale Structural Similarity Index (MS-SSIM).
    
    Args:
        img1: First image tensor [B, C, H, W]
        img2: Second image tensor (same shape)
        data_range: Maximum pixel value
    
    Returns:
        float: MS-SSIM value in [0, 1]
    """
    # Ensure 4D tensors
    if img1.ndim == 3:
        img1 = img1.unsqueeze(0)
    if img2.ndim == 3:
        img2 = img2.unsqueeze(0)
    
    ms_ssim_value = ms_ssim(img1, img2, data_range=data_range, size_average=True)
    return ms_ssim_value.item()


class LPIPSMetric:
    """
    Learned Perceptual Image Patch Similarity (LPIPS) metric.
    Uses VGG features to measure perceptual distance.
    """
    
    def __init__(self, net='vgg', device='cpu'):
        """
        Initialize LPIPS metric.
        
        Args:
            net: Network to use ('vgg', 'alex', or 'squeeze')
            device: Device to run on
        """
        try:
            import lpips
            self.lpips_fn = lpips.LPIPS(net=net).to(device)
            self.lpips_fn.eval()
        except ImportError:
            print("Warning: lpips not installed. Install with: pip install lpips")
            self.lpips_fn = None
        
        self.device = device
    
    def __call__(self, img1, img2):
        """
        Compute LPIPS distance.
        
        Args:
            img1: First image tensor [B, C, H, W] or [C, H, W]
            img2: Second image tensor (same shape)
        
        Returns:
            float: LPIPS distance (lower is better)
        """
        if self.lpips_fn is None:
            return 0.0
        
        # Ensure 4D tensors
        if img1.ndim == 3:
            img1 = img1.unsqueeze(0)
        if img2.ndim == 3:
            img2 = img2.unsqueeze(0)
        
        # LPIPS expects images in [-1, 1]
        # If images are in [0, 1], convert to [-1, 1]
        if img1.max() <= 1.0:
            img1 = img1 * 2.0 - 1.0
        if img2.max() <= 1.0:
            img2 = img2 * 2.0 - 1.0
        
        with torch.no_grad():
            lpips_value = self.lpips_fn(img1, img2)
        
        return lpips_value.mean().item()


def compute_bpp(encoded_size_bytes, image_height, image_width):
    """
    Compute bits per pixel (bpp) from encoded file size.
    
    Args:
        encoded_size_bytes: Size of encoded file in bytes
        image_height: Image height in pixels
        image_width: Image width in pixels
    
    Returns:
        float: Bits per pixel
    """
    total_pixels = image_height * image_width
    total_bits = encoded_size_bytes * 8
    return total_bits / total_pixels


class MetricsCalculator:
    """
    Unified metrics calculator for compression evaluation.
    """
    
    def __init__(self, device='cpu', use_lpips=True):
        """
        Initialize metrics calculator.
        
        Args:
            device: Device to run metrics on
            use_lpips: Whether to compute LPIPS (requires lpips package)
        """
        self.device = device
        
        if use_lpips:
            try:
                self.lpips_metric = LPIPSMetric(net='vgg', device=device)
            except Exception as e:
                print(f"Warning: Could not initialize LPIPS: {e}")
                self.lpips_metric = None
        else:
            self.lpips_metric = None
    
    def compute_all(self, original, reconstructed, bpp_value=None):
        """
        Compute all metrics for a pair of images.
        
        Args:
            original: Original image tensor [B, C, H, W] or [C, H, W]
            reconstructed: Reconstructed image tensor (same shape)
            bpp_value: Pre-computed bpp (optional)
        
        Returns:
            dict: Dictionary with all computed metrics
        """
        # Ensure tensors are on the correct device
        original = original.to(self.device)
        reconstructed = reconstructed.to(self.device)
        
        metrics = {}
        
        # PSNR
        metrics['psnr'] = psnr(original, reconstructed)
        
        # SSIM
        metrics['ssim'] = compute_ssim(original, reconstructed)
        
        # MS-SSIM
        try:
            metrics['ms_ssim'] = compute_ms_ssim(original, reconstructed)
        except Exception as e:
            print(f"Warning: MS-SSIM computation failed: {e}")
            metrics['ms_ssim'] = 0.0
        
        # LPIPS
        if self.lpips_metric is not None:
            metrics['lpips'] = self.lpips_metric(original, reconstructed)
        else:
            metrics['lpips'] = 0.0
        
        # BPP
        if bpp_value is not None:
            metrics['bpp'] = bpp_value
        
        return metrics
    
    def format_metrics(self, metrics):
        """
        Format metrics dictionary for pretty printing.
        
        Args:
            metrics: Dictionary of metric values
        
        Returns:
            str: Formatted string
        """
        lines = []
        for key, value in metrics.items():
            if isinstance(value, float):
                lines.append(f"{key.upper()}: {value:.4f}")
            else:
                lines.append(f"{key.upper()}: {value}")
        return " | ".join(lines)


if __name__ == "__main__":
    # Test metrics
    print("Testing metrics...")
    
    # Create dummy images
    original = torch.rand(1, 3, 256, 256)
    reconstructed = original + torch.randn_like(original) * 0.1
    
    # Initialize calculator
    calculator = MetricsCalculator(device='cpu', use_lpips=False)
    
    # Compute metrics
    metrics = calculator.compute_all(original, reconstructed, bpp_value=0.5)
    
    print("\nComputed metrics:")
    print(calculator.format_metrics(metrics))
    
    print("\nMetrics test passed!")
