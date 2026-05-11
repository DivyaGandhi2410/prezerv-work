import cv2
import numpy as np


def apply_morphology(binary_image):

    # -----------------------------
    # REMOVE SMALL NOISE
    # -----------------------------
    open_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (2, 2)
    )

    opened = cv2.morphologyEx(
        binary_image,
        cv2.MORPH_OPEN,
        open_kernel
    )

    # -----------------------------
    # CONNECT SMALL LINE GAPS
    # -----------------------------
    close_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (5, 3)
    )

    closed = cv2.morphologyEx(
        opened,
        cv2.MORPH_CLOSE,
        close_kernel
    )

    return {
        "opened": opened,
        "closed": closed
    }