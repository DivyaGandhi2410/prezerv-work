import cv2
import pytesseract

pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)


def detect_utility_labels(image):

    labels = []

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    data = pytesseract.image_to_data(
        gray,
        output_type=pytesseract.Output.DICT,
        config='--psm 11'
    )

    n = len(data['text'])

    for i in range(n):

        text = data['text'][i].strip()

        if text not in ['E', 'U']:
            continue

        x = data['left'][i]
        y = data['top'][i]
        w = data['width'][i]
        h = data['height'][i]

        labels.append({
            "label": text,
            "x": x,
            "y": y,
            "w": w,
            "h": h
        })

    return labels