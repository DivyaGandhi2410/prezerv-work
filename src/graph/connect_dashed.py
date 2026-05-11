import cv2
import numpy as np


def connect_dashed_lines(binary_image):

    # Convert to grayscale if needed
    if len(binary_image.shape) == 3:

        gray = cv2.cvtColor(
            binary_image,
            cv2.COLOR_BGR2GRAY
        )

    else:
        gray = binary_image.copy()

    # Ensure binary
    _, binary = cv2.threshold(
        gray,
        127,
        255,
        cv2.THRESH_BINARY
    )

    # ------------------------------------
    # HORIZONTAL GAP CONNECTION
    # ------------------------------------

    horizontal_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (25, 1)
    )

    connected = cv2.morphologyEx(
        binary,
        cv2.MORPH_CLOSE,
        horizontal_kernel
    )

    return connected