import cv2
import numpy as np


def preprocess_image(image_path):
    # Load image
    img = cv2.imread(image_path)

    if img is None:
        raise ValueError("Image not found!")

    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # CLAHE enhancement
    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    enhanced = clahe.apply(gray)

    # Denoising
    denoised = cv2.fastNlMeansDenoising(
        enhanced,
        None,
        10,
        7,
        21
    )

    # Sharpening kernel
    kernel = np.array([
        [-1, -1, -1],
        [-1,  9, -1],
        [-1, -1, -1]
    ])

    sharpened = cv2.filter2D(
        denoised,
        -1,
        kernel
    )

    return {
        "original": img,
        "gray": gray,
        "enhanced": enhanced,
        "denoised": denoised,
        "sharpened": sharpened
    }