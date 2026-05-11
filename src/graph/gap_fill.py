import cv2
import math
import numpy as np


def euclidean_distance(p1, p2):

    return math.sqrt(
        (p1[0] - p2[0]) ** 2 +
        (p1[1] - p2[1]) ** 2
    )


def is_horizontal(p1, p2, tolerance=10):

    return abs(p1[1] - p2[1]) < tolerance


def connect_endpoints(
    skeleton_image,
    endpoints,
    max_distance=35
):

    output = cv2.cvtColor(
        skeleton_image,
        cv2.COLOR_GRAY2BGR
    )

    connected_pairs = []

    for i in range(len(endpoints)):

        p1 = endpoints[i]

        for j in range(i + 1, len(endpoints)):

            p2 = endpoints[j]

            dist = euclidean_distance(p1, p2)

            # Only connect nearby horizontal utilities
            if (
                dist < max_distance and
                is_horizontal(p1, p2)
            ):

                cv2.line(
                    output,
                    p1,
                    p2,
                    (255, 255, 255),
                    1
                )

                connected_pairs.append((p1, p2))

    return {
        "gap_filled": output,
        "connections": connected_pairs
    }