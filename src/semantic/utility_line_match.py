import cv2
import numpy as np


def point_to_segment_distance(px, py, x1, y1, x2, y2):
    line_len_sq = (x2 - x1) ** 2 + (y2 - y1) ** 2

    if line_len_sq == 0:
        return np.sqrt((px - x1) ** 2 + (py - y1) ** 2)

    t = max(0, min(1, ((px - x1) * (x2 - x1) + (py - y1) * (y2 - y1)) / line_len_sq))

    proj_x = x1 + t * (x2 - x1)
    proj_y = y1 + t * (y2 - y1)

    return np.sqrt((px - proj_x) ** 2 + (py - proj_y) ** 2)


def utility_line_match(skeleton_image, labels):
    if len(skeleton_image.shape) == 3:
        gray = cv2.cvtColor(skeleton_image, cv2.COLOR_BGR2GRAY)
    else:
        gray = skeleton_image.copy()

    _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)

    lines = cv2.HoughLinesP(
        binary,
        rho=1,
        theta=np.pi / 180,
        threshold=20,
        minLineLength=35,
        maxLineGap=80
    )

    output = np.zeros((binary.shape[0], binary.shape[1], 3), dtype=np.uint8)

    if lines is None:
        print("[WARN] No Hough lines detected")
        return output

    candidate_lines = []

    for line in lines:
        x1, y1, x2, y2 = line[0]

        length = np.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)
        if length < 40:
            continue

        angle = abs(np.degrees(np.arctan2(y2 - y1, x2 - x1)))

        # keep mostly horizontal lines
        if angle > 20:
            continue

        candidate_lines.append((x1, y1, x2, y2))

    print(f"[INFO] Candidate horizontal lines: {len(candidate_lines)}")

    for item in labels:
        label = item["label"]

        # use label center, not top-left
        lx = item["x"] + item["w"] // 2
        ly = item["y"] + item["h"] // 2

        matched = []

        for line in candidate_lines:
            x1, y1, x2, y2 = line

            min_x = min(x1, x2) - 80
            max_x = max(x1, x2) + 80

            # label must be horizontally near the line range
            if not (min_x <= lx <= max_x):
                continue

            vertical_distance = abs(((y1 + y2) // 2) - ly)

            # label is usually close above/below utility line
            if vertical_distance <= 20:
                matched.append(line)

        if len(matched) == 0:
            print(f"[WARN] No line matched for label {label} at ({lx},{ly})")
            continue

        xs = []
        ys = []

        for x1, y1, x2, y2 in matched:
            xs.extend([x1, x2])
            ys.extend([y1, y2])

        start_x = min(xs)
        end_x = max(xs)
        avg_y = int(np.mean(ys))

        color = (0, 0, 255) if label == "E" else (255, 0, 0)

        cv2.line(
            output,
            (start_x, avg_y),
            (end_x, avg_y),
            color,
            3
        )

    return output