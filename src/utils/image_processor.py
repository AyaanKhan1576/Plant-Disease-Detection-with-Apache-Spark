"""
Image processing utilities for feature extraction.

Provides:
- Image loading and conversion
- Resizing and grayscale conversion
- Feature vector generation
- Normalization
"""

import numpy as np
from pathlib import Path
from typing import Tuple, Optional
from PIL import Image

from src.config.settings import Config
from src.utils.logger import get_logger


logger = get_logger("ImageProcessor")


class ImageProcessor:
    """Handles image processing and feature extraction."""

    @staticmethod
    def load_image(image_path: str) -> Optional[Image.Image]:
        """
        Load an image from file.

        Args:
            image_path (str): Path to image file.

        Returns:
            Image or None: PIL Image object or None if loading fails.
        """
        try:
            return Image.open(image_path)
        except Exception as e:
            logger.warning(f"Failed to load image {image_path}: {str(e)}")
            return None

    @staticmethod
    def convert_to_grayscale(image: Image.Image) -> Image.Image:
        """
        Convert image to grayscale.

        Args:
            image (Image): PIL Image object.

        Returns:
            Image: Grayscale PIL Image.
        """
        if image.mode != "L":
            return image.convert("L")
        return image

    @staticmethod
    def resize_image(
        image: Image.Image, size: int = None
    ) -> Image.Image:
        """
        Resize image to fixed dimensions.

        Args:
            image (Image): PIL Image object.
            size (int): Target size (will be size x size). Defaults to Config.IMAGE_SIZE.

        Returns:
            Image: Resized PIL Image.
        """
        size = size or Config.IMAGE_SIZE
        if image.size != (size, size):
            return image.resize((size, size), Image.Resampling.BILINEAR)
        return image

    @staticmethod
    def image_to_array(image: Image.Image) -> np.ndarray:
        """
        Convert PIL Image to numpy array.

        Args:
            image (Image): PIL Image object.

        Returns:
            np.ndarray: Image as numpy array.
        """
        return np.array(image, dtype=np.float32)

    @staticmethod
    def flatten_image(array: np.ndarray) -> np.ndarray:
        """
        Flatten 2D image array to 1D feature vector.

        Args:
            array (np.ndarray): 2D image array.

        Returns:
            np.ndarray: Flattened 1D array.
        """
        return array.flatten()

    @staticmethod
    def normalize_features(
        array: np.ndarray, method: str = "minmax"
    ) -> np.ndarray:
        """
        Normalize feature values.

        Args:
            array (np.ndarray): Feature array.
            method (str): Normalization method ('minmax' or 'zscore').

        Returns:
            np.ndarray: Normalized array.
        """
        if method == "minmax":
            # Scale to [0, 1]
            min_val = np.min(array)
            max_val = np.max(array)
            if max_val - min_val == 0:
                return np.zeros_like(array)
            return (array - min_val) / (max_val - min_val)
        elif method == "zscore":
            # Standardize to mean=0, std=1
            mean = np.mean(array)
            std = np.std(array)
            if std == 0:
                return np.zeros_like(array)
            return (array - mean) / std
        else:
            raise ValueError(f"Unknown normalization method: {method}")

    @staticmethod
    def process_image(
        image_path: str, size: int = None, normalize: bool = True
    ) -> Optional[np.ndarray]:
        """
        Complete image processing pipeline: load → grayscale → resize → flatten → normalize.

        Args:
            image_path (str): Path to image.
            size (int): Target image size. Defaults to Config.IMAGE_SIZE.
            normalize (bool): Whether to normalize features.

        Returns:
            np.ndarray or None: Feature vector or None if processing fails.
        """
        try:
            # Load image
            image = ImageProcessor.load_image(image_path)
            if image is None:
                return None

            # Convert to grayscale
            image = ImageProcessor.convert_to_grayscale(image)

            # Resize
            image = ImageProcessor.resize_image(image, size)

            # Convert to array
            array = ImageProcessor.image_to_array(image)

            # Flatten
            features = ImageProcessor.flatten_image(array)

            # Normalize
            if normalize:
                features = ImageProcessor.normalize_features(features)

            return features

        except Exception as e:
            logger.warning(f"Error processing image {image_path}: {str(e)}")
            return None

    @staticmethod
    def get_image_metadata(image_path: str) -> dict:
        """
        Extract metadata from an image.

        Args:
            image_path (str): Path to image.

        Returns:
            dict: Image metadata (size, mode, format).
        """
        try:
            image = ImageProcessor.load_image(image_path)
            if image is None:
                return {}

            return {
                "width": image.width,
                "height": image.height,
                "mode": image.mode,
                "format": image.format or "JPEG",
            }
        except Exception as e:
            logger.warning(f"Error extracting metadata from {image_path}: {str(e)}")
            return {}

    @staticmethod
    def validate_image(image_path: str) -> bool:
        """
        Check if file is a valid image.

        Args:
            image_path (str): Path to image.

        Returns:
            bool: True if valid image, False otherwise.
        """
        try:
            image = ImageProcessor.load_image(image_path)
            return image is not None
        except Exception:
            return False


def process_image_batch(image_paths: list) -> Tuple[list, list]:
    """
    Process multiple images in batch.

    Args:
        image_paths (list): List of image paths.

    Returns:
        Tuple[list, list]: (successfully_processed_features, failed_paths)
    """
    features = []
    failed = []

    for path in image_paths:
        feature_vector = ImageProcessor.process_image(path)
        if feature_vector is not None:
            features.append(feature_vector)
        else:
            failed.append(path)

    return features, failed


if __name__ == "__main__":
    logger.info("Image processor utilities loaded successfully")
