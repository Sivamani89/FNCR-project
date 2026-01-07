"""
Traditional Codec Baselines for Comparison
==========================================
WebP compression at various quality levels.
"""

import numpy as np
import cv2
from PIL import Image
import io
from pathlib import Path
from typing import Dict, List, Tuple
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class WebPCodec:
    """WebP encoder/decoder using OpenCV."""
    
    def __init__(self):
        """Initialize WebP codec."""
        self.name = "WebP"
        
    def encode(
        self,
        image: np.ndarray,
        quality: float = 90.0
    ) -> Tuple[bytes, float]:
        """
        Encode image to WebP.
        
        Args:
            image: Input image (H, W, 3) in [0, 255] uint8
            quality: Quality parameter (0-100, higher is better)
            
        Returns:
            Tuple of (compressed_bytes, bpp)
        """
        # Ensure uint8
        if image.dtype != np.uint8:
            image = (np.clip(image, 0, 255)).astype(np.uint8)
        
        # Convert RGB to BGR for OpenCV
        image_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        
        # Encode to WebP
        success, buffer = cv2.imencode(
            '.webp',
            image_bgr,
            [cv2.IMWRITE_WEBP_QUALITY, int(quality)]
        )
        
        if not success:
            raise RuntimeError("WebP encoding failed")
        
        compressed_bytes = buffer.tobytes()
        
        # Calculate bpp
        num_pixels = image.shape[0] * image.shape[1]
        bpp = (len(compressed_bytes) * 8) / num_pixels
        
        logger.info(f"WebP encoded: quality={quality}, "
                   f"size={len(compressed_bytes)} bytes, bpp={bpp:.4f}")
        
        return compressed_bytes, bpp
    
    def decode(
        self,
        compressed_bytes: bytes
    ) -> np.ndarray:
        """
        Decode WebP image.
        
        Args:
            compressed_bytes: Compressed image bytes
            
        Returns:
            Decoded image (H, W, 3) in [0, 255] uint8
        """
        # Decode from bytes
        buffer = np.frombuffer(compressed_bytes, dtype=np.uint8)
        image_bgr = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
        
        if image_bgr is None:
            raise RuntimeError("WebP decoding failed")
        
        # Convert BGR to RGB
        image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        
        return image


class AVIFCodec:
    """AVIF encoder/decoder using pillow-avif-plugin."""
    
    def __init__(self):
        """Initialize AVIF codec."""
        self.name = "AVIF"
        
    def encode(
        self,
        image: np.ndarray,
        quality: float = 90.0
    ) -> Tuple[bytes, float]:
        """
        Encode image to AVIF.
        
        Args:
            image: Input image (H, W, 3) in [0, 255] uint8
            quality: Quality parameter (0-100, higher is better)
            
        Returns:
            Tuple of (compressed_bytes, bpp)
        """
        # Ensure uint8
        if image.dtype != np.uint8:
            image = (np.clip(image, 0, 255)).astype(np.uint8)
        
        # Convert to PIL Image
        pil_image = Image.fromarray(image, mode='RGB')
        
        # Encode to AVIF
        buffer = io.BytesIO()
        pil_image.save(
            buffer,
            format='AVIF',
            quality=int(quality)
        )
        
        compressed_bytes = buffer.getvalue()
        
        # Calculate bpp
        num_pixels = image.shape[0] * image.shape[1]
        bpp = (len(compressed_bytes) * 8) / num_pixels
        
        logger.info(f"AVIF encoded: quality={quality}, "
                   f"size={len(compressed_bytes)} bytes, bpp={bpp:.4f}")
        
        return compressed_bytes, bpp
    
    def decode(
        self,
        compressed_bytes: bytes
    ) -> np.ndarray:
        """
        Decode AVIF image.
        
        Args:
            compressed_bytes: Compressed image bytes
            
        Returns:
            Decoded image (H, W, 3) in [0, 255] uint8
        """
        # Decode from bytes
        buffer = io.BytesIO(compressed_bytes)
        pil_image = Image.open(buffer)
        
        # Convert to numpy array
        image = np.array(pil_image)
        
        return image


def get_codec(codec_name: str):
    """
    Get codec instance by name.
    
    Args:
        codec_name: One of ["webp", "avif"]
        
    Returns:
        Codec instance
    """
    codec_name = codec_name.lower()
    
    if codec_name == "webp":
        return WebPCodec()
    elif codec_name == "avif":
        return AVIFCodec()
    else:
        raise ValueError(f"Unknown codec: {codec_name}. "
                        f"Choose from ['webp', 'avif']")



def evaluate_baseline(
    codec_name: str,
    image: np.ndarray,
    quality_levels: List[float] = [10, 30, 50, 70, 90]
) -> List[Dict]:
    """
    Evaluate baseline codec at multiple quality levels.
    
    Args:
        codec_name: Codec to use
        image: Input image (H, W, 3) in [0, 255] uint8
        quality_levels: List of quality parameters to try
        
    Returns:
        List of dicts with keys: quality, bpp, reconstructed_image
    """
    codec = get_codec(codec_name)
    results = []
    
    for quality in quality_levels:
        # Encode
        compressed_bytes, bpp = codec.encode(image, quality=quality)
        
        # Decode
        reconstructed = codec.decode(compressed_bytes)
        
        results.append({
            'quality': quality,
            'bpp': bpp,
            'compressed_bytes': compressed_bytes,
            'reconstructed': reconstructed
        })
        
        logger.info(f"{codec_name} @ quality={quality}: bpp={bpp:.4f}")
    
    return results


if __name__ == "__main__":
    """Test baseline codecs on a sample image."""
    import matplotlib.pyplot as plt
    from src.metrics import psnr
    
    # Load a test image
    print("Testing baseline codecs...")
    test_image_path = "data/raw/VORTS_0001_-11.640723_-138.189685_-0.652955_-0.201774_-0.730026.png"
    
    if not Path(test_image_path).exists():
        print(f"Test image not found: {test_image_path}")
        print("Please provide a valid image path.")
        exit(1)
    
    # Load image
    image = np.array(Image.open(test_image_path))
    print(f"Loaded image: shape={image.shape}, dtype={image.dtype}")
    
    # Test each codec
    for codec_name in ["webp"]:
        print(f"\n{'='*60}")
        print(f"Testing {codec_name.upper()}")
        print(f"{'='*60}")
        
        results = evaluate_baseline(
            codec_name,
            image,
            quality_levels=[30, 60, 90]
        )
        
        # Print results
        print(f"\n{codec_name.upper()} Results:")
        print(f"{'Quality':<10} {'BPP':<10} {'PSNR (dB)':<12}")
        print("-" * 35)
        
        for r in results:
            psnr_val = psnr(
                r['reconstructed'].astype(np.float32) / 255.0,
                image.astype(np.float32) / 255.0
            )
            print(f"{r['quality']:<10} {r['bpp']:<10.4f} {psnr_val:<12.2f}")
    
    print("\nBaseline codecs test complete!")
