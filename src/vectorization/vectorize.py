import cv2
import numpy as np


def vectorize_skeleton(skeleton_image):

    # ---------------------------------
    # ENSURE GRAYSCALE
    # ---------------------------------
    if len(skeleton_image.shape) == 3:

        gray = cv2.cvtColor(
            skeleton_image,
            cv2.COLOR_BGR2GRAY
        )

    else:
        gray = skeleton_image.copy()

    # ---------------------------------
    # ENSURE BINARY
    # ---------------------------------
    _, binary = cv2.threshold(
        gray,
        127,
        255,
        cv2.THRESH_BINARY
    )

    # ---------------------------------
    # FIND CONTOURS
    # ---------------------------------
    contours, _ = cv2.findContours(
        binary,
        cv2.RETR_LIST,
        cv2.CHAIN_APPROX_NONE
    )

    polylines = []

    for contour in contours:

        # Ignore tiny contours
        if len(contour) < 10:
            continue

        points = []

        for pt in contour:

            x, y = pt[0]

            points.append((int(x), int(y)))

        polylines.append(points)

    return polylines