import cv2
import numpy as np


def remove_unwanted_text(image):

    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Binary inverse
    _, thresh = cv2.threshold(
        gray,
        180,
        255,
        cv2.THRESH_BINARY_INV
    )

    # Connected components
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        thresh,
        connectivity=8
    )

    # Create clean mask
    cleaned = np.zeros_like(gray)

    # Keep only long structures
    for i in range(1, num_labels):

        x = stats[i, cv2.CC_STAT_LEFT]
        y = stats[i, cv2.CC_STAT_TOP]
        w = stats[i, cv2.CC_STAT_WIDTH]
        h = stats[i, cv2.CC_STAT_HEIGHT]
        area = stats[i, cv2.CC_STAT_AREA]

        # ------------------------------------------------
        # REMOVE SMALL TEXT OBJECTS
        # ------------------------------------------------
        # Most text is small compact component
        # Utility lines are long/thin
        # ------------------------------------------------

        keep = False

        # Keep long horizontal structures
        if w > 40 and h < 15:
            keep = True

        # Keep long vertical structures
        if h > 40 and w < 15:
            keep = True

        # Keep very large structures
        if area > 500:
            keep = True

        if keep:

            cleaned[labels == i] = 255

    # Morphological closing
    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (15, 3)
    )

    cleaned = cv2.morphologyEx(
        cleaned,
        cv2.MORPH_CLOSE,
        kernel
    )

    # Convert back to BGR
    cleaned_bgr = cv2.cvtColor(
        cleaned,
        cv2.COLOR_GRAY2BGR
    )

    return {
        "cleaned_text_removed": cleaned
    }