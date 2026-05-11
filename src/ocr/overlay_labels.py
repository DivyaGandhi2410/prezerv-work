import cv2


def overlay_labels(image, labels):

    output = image.copy()

    # Convert grayscale → BGR if needed
    if len(output.shape) == 2:

        output = cv2.cvtColor(
            output,
            cv2.COLOR_GRAY2BGR
        )

    for item in labels:

        label = item["label"]

        x = item["x"]
        y = item["y"]
        h = item["h"]

        # E = RED
        if label == "E":
            color = (0, 0, 255)

        # U = BLUE
        else:
            color = (255, 0, 0)

        cv2.putText(
            output,
            label,
            (x, y + h),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2
        )

    return output