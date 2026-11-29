
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


IMAGE_SIZE = 256
MASK_THRESHOLD = 128

# ImageNet normalisation values for the pretrained ResNet34 encoder.
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# RGB fill colour approximating the ImageNet mean.
PADDING_COLOR = (124, 116, 104)


class KvasirDataset(Dataset):
    def __init__(
        self,
        image_dir,
        mask_dir,
        filenames,
        image_size=IMAGE_SIZE,
    ):
        self.image_dir = Path(image_dir)
        self.mask_dir = Path(mask_dir)
        self.filenames = list(filenames)
        self.image_size = image_size

        if not self.image_dir.exists():
            raise FileNotFoundError(self.image_dir)

        if not self.mask_dir.exists():
            raise FileNotFoundError(self.mask_dir)

    def __len__(self):
        return len(self.filenames)

    def _resize_and_pad(self, array, interpolation, fill_value):
        height, width = array.shape[:2]

        scale = min(
            self.image_size / width,
            self.image_size / height,
        )

        new_width = max(1, round(width * scale))
        new_height = max(1, round(height * scale))

        resized = cv2.resize(
            array,
            (new_width, new_height),
            interpolation=interpolation,
        )

        remaining_width = self.image_size - new_width
        remaining_height = self.image_size - new_height

        left = remaining_width // 2
        right = remaining_width - left
        top = remaining_height // 2
        bottom = remaining_height - top

        padded = cv2.copyMakeBorder(
            resized,
            top,
            bottom,
            left,
            right,
            cv2.BORDER_CONSTANT,
            value=fill_value,
        )

        return padded

    def __getitem__(self, index):
        filename = self.filenames[index]

        image_path = self.image_dir / filename
        mask_path = self.mask_dir / filename

        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

        if image is None:
            raise ValueError(f"Could not read image: {image_path}")

        if mask is None:
            raise ValueError(f"Could not read mask: {mask_path}")

        if image.shape[:2] != mask.shape[:2]:
            raise ValueError(
                f"Image and mask dimensions differ: {filename}"
            )

        # OpenCV loads images as BGR. Convert to RGB.
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Preserve aspect ratio and pad both to image_size x image_size.
        image = self._resize_and_pad(
            image,
            interpolation=cv2.INTER_LINEAR,
            fill_value=PADDING_COLOR,
        )

        mask = self._resize_and_pad(
            mask,
            interpolation=cv2.INTER_NEAREST,
            fill_value=0,
        )

        # Convert JPEG mask values into binary segmentation labels.
        mask = (mask >= MASK_THRESHOLD).astype(np.float32)

        # Scale image pixels to [0, 1].
        image = image.astype(np.float32) / 255.0

        # Apply ImageNet normalisation.
        image = (image - IMAGENET_MEAN) / IMAGENET_STD

        # Convert image from HWC to CHW.
        image = np.transpose(image, (2, 0, 1))

        # Add a channel dimension to the mask.
        mask = np.expand_dims(mask, axis=0)

        image_tensor = torch.from_numpy(
            np.ascontiguousarray(image)
        )

        mask_tensor = torch.from_numpy(
            np.ascontiguousarray(mask)
        )

        return image_tensor, mask_tensor, filename
