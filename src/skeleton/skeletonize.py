import cv2
import numpy as np

from skimage.morphology import skeletonize


def perform_skeletonization(binary_image):
    """
    Convert binary utility mask
    into 1-pixel-wide skeleton.
    """

    # Convert to boolean
    binary_bool = binary_image > 0

    # Skeletonization
    skeleton = skeletonize(binary_bool)

    # Convert boolean to uint8
    skeleton_uint8 = (skeleton * 255).astype(np.uint8)

    # Optional cleanup
    kernel = np.ones((2, 2), np.uint8)

    cleaned = cv2.morphologyEx(
        skeleton_uint8,
        cv2.MORPH_OPEN,
        kernel
    )

    return {
        "skeleton": skeleton_uint8,
        "cleaned_skeleton": cleaned
    }