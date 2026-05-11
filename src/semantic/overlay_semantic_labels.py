import cv2


def overlay_semantic_labels(
    semantic_image,
    labels
):

    output = semantic_image.copy()

    for item in labels:

        label = item["label"]

        x = item["x"]
        y = item["y"]

        # ---------------------------------
        # COLOR
        # ---------------------------------
        if label == "E":

            color = (0, 0, 255)

        else:

            color = (255, 0, 0)

        # ---------------------------------
        # DRAW LABEL
        # ---------------------------------
        cv2.putText(
            output,
            label,
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            color,
            2
        )

        # Optional small circle
        cv2.circle(
            output,
            (x, y),
            4,
            color,
            -1
        )

    return output