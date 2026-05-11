import cv2
import numpy as np


def detect_nodes(skeleton_image):

    # Ensure binary
    skeleton = skeleton_image > 0

    # Convert to uint8
    skeleton = skeleton.astype(np.uint8)

    endpoints = []
    junctions = []

    rows, cols = skeleton.shape

    # Check all pixels except border
    for y in range(1, rows - 1):
        for x in range(1, cols - 1):

            # Current pixel must be white
            if skeleton[y, x] == 1:

                # Extract 3x3 neighborhood
                neighborhood = skeleton[
                    y - 1:y + 2,
                    x - 1:x + 2
                ]

                # Count neighbors
                neighbor_count = np.sum(neighborhood) - 1

                # Endpoint
                if neighbor_count == 1:
                    endpoints.append((x, y))

                # Junction
                elif neighbor_count >= 3:
                    junctions.append((x, y))

    return {
        "endpoints": endpoints,
        "junctions": junctions
    }


def visualize_nodes(image, endpoints, junctions):

    output = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    # Draw endpoints in RED
    for (x, y) in endpoints:

        cv2.circle(
            output,
            (x, y),
            3,
            (0, 0, 255),
            -1
        )

    # Draw junctions in GREEN
    for (x, y) in junctions:

        cv2.circle(
            output,
            (x, y),
            3,
            (0, 255, 0),
            -1
        )

    return output