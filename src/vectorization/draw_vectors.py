import cv2
import numpy as np


def draw_polylines(shape, polylines):

    canvas = np.zeros(
        (shape[0], shape[1], 3),
        dtype=np.uint8
    )

    for line in polylines:

        for i in range(len(line) - 1):

            pt1 = line[i]
            pt2 = line[i + 1]

            cv2.line(
                canvas,
                pt1,
                pt2,
                (255, 255, 255),
                1
            )

    return canvas