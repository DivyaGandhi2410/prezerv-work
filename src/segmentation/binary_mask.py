import cv2
import numpy as np


def generate_binary_mask(gray_image):
    """
    Generate clean binary mask
    from engineering drawing.
    """

    # Adaptive Threshold
    binary = cv2.adaptiveThreshold(
        gray_image,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        15,
        3
    )

    # Morphological Opening
    # Removes tiny noise
    kernel_open = np.ones((2, 2), np.uint8)

    opened = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        kernel_open
    )

    # Morphological Closing
    # Connects small gaps
    kernel_close = np.ones((3, 3), np.uint8)

    closed = cv2.morphologyEx(
        opened,
        cv2.MORPH_CLOSE,
        kernel_close
    )

    return {
        "binary": binary,
        "opened": opened,
        "closed": closed
    }