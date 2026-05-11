import cv2
import numpy as np
from collections import deque


def get_neighbors(x, y, shape):

    neighbors = []

    for dy in [-1, 0, 1]:

        for dx in [-1, 0, 1]:

            if dx == 0 and dy == 0:
                continue

            nx = x + dx
            ny = y + dy

            if (
                0 <= nx < shape[1]
                and
                0 <= ny < shape[0]
            ):
                neighbors.append((nx, ny))

    return neighbors


def extract_labeled_utilities(
    utility_image,
    labels
):

    # ---------------------------------
    # ENSURE GRAYSCALE
    # ---------------------------------
    if len(utility_image.shape) == 3:

        gray = cv2.cvtColor(
            utility_image,
            cv2.COLOR_BGR2GRAY
        )

    else:
        gray = utility_image.copy()

    # ---------------------------------
    # THRESHOLD
    # ---------------------------------
    _, binary = cv2.threshold(
        gray,
        127,
        255,
        cv2.THRESH_BINARY
    )

    # ---------------------------------
    # OUTPUT
    # ---------------------------------
    output = np.zeros(
        (binary.shape[0], binary.shape[1], 3),
        dtype=np.uint8
    )

    # ---------------------------------
    # TRACE EACH LABEL
    # ---------------------------------
    for item in labels:

        label = item["label"]

        x = item["x"]
        y = item["y"]

        # ---------------------------------
        # FIND NEAREST SKELETON PIXEL
        # ---------------------------------
        seed = None

        radius = 30

        for dy in range(-radius, radius):

            for dx in range(-radius, radius):

                nx = x + dx
                ny = y + dy

                if (
                    nx < 0 or
                    ny < 0 or
                    nx >= binary.shape[1]
                    or
                    ny >= binary.shape[0]
                ):
                    continue

                if binary[ny, nx] > 0:

                    seed = (nx, ny)
                    break

            if seed is not None:
                break

        if seed is None:
            continue

        # ---------------------------------
        # BFS PATH TRACING
        # ---------------------------------
        queue = deque([seed])

        visited = set()

        if label == "E":
            color = (0, 0, 255)

        else:
            color = (255, 0, 0)

        while queue:

            px, py = queue.popleft()

            if (px, py) in visited:
                continue

            visited.add((px, py))

            # draw ONLY line pixel
            output[py, px] = color

            neighbors = get_neighbors(
                px,
                py,
                binary.shape
            )

            for nx, ny in neighbors:

                if binary[ny, nx] > 0:

                    if (nx, ny) not in visited:

                        queue.append((nx, ny))

    # ---------------------------------
    # SLIGHT THICKENING FOR VISIBILITY
    # ---------------------------------
    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (2, 2)
    )

    output = cv2.dilate(
        output,
        kernel,
        iterations=1
    )

    return output