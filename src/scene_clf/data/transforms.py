"""Augmentation / preprocessing pipelines.

Training augmentation targets the variation named in the competition
brief (lighting, season, colour, viewpoint) without inventing scenes the
data never shows: geometric flips/rotations and moderate crops and
colour jitter.

The 'heavy' augmentation pipeline adds stronger regularisation used by
the high-accuracy training configs (RandomErasing, perspective, Gaussian
blur).
"""

from __future__ import annotations

from torchvision import transforms

from ..constants import IMAGENET_MEAN, IMAGENET_STD


def build_train_transforms(image_size: int) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.RandomResizedCrop(image_size, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(degrees=45),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def build_heavy_train_transforms(image_size: int) -> transforms.Compose:
    """Stronger augmentation for high-accuracy transfer-learning models.

    Includes RandomErasing, perspective warp, and Gaussian blur on top of
    the standard augmentations.  Aerial / satellite images benefit from
    all dihedral symmetries (rotations of 90° plus flips), so we include
    RandomRotation(90) in addition to the flips.
    """
    return transforms.Compose(
        [
            transforms.RandomResizedCrop(image_size, scale=(0.6, 1.0), ratio=(0.9, 1.1)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(degrees=90),
            transforms.RandomPerspective(distortion_scale=0.15, p=0.3),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05),
            transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            transforms.RandomErasing(p=0.25, scale=(0.02, 0.15)),
        ]
    )


def build_eval_transforms(image_size: int) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
