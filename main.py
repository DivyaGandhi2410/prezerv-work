import cv2
import os

from src.preprocessing.preprocess import preprocess_image
from src.vectorization.vectorize import vectorize_skeleton
from src.vectorization.draw_vectors import draw_polylines
from src.ocr.detect_labels import detect_utility_labels
from src.ocr.overlay_labels import overlay_labels
from src.graph.connect_dashed import connect_dashed_lines
from src.segmentation.binary_mask import generate_binary_mask
from src.skeleton.skeletonize import perform_skeletonization
from src.preprocessing.morphology import apply_morphology
from src.graph.connect_dashed import connect_dashed_lines
from src.ocr.remove_text import remove_unwanted_text
from src.semantic.overlay_semantic_labels import (
    overlay_semantic_labels
)
from src.semantic.utility_line_match import (
    utility_line_match
)
from src.semantic.extract_labeled_lines import (
    extract_labeled_utilities
)
from src.graph.detect_nodes import (
    detect_nodes,
    visualize_nodes
)
from src.graph.gap_fill import connect_endpoints

# Input image
IMAGE_PATH = "data/raw/test.png"

original_image = cv2.imread(IMAGE_PATH)

if original_image is None:
    print("[ERROR] Failed to load original image")
    exit()
print(type(original_image))
# Create output folder
os.makedirs("data/processed", exist_ok=True)


# -----------------------------
# PREPROCESSING
# -----------------------------
results = preprocess_image(IMAGE_PATH)

for name, image in results.items():

    save_path = f"data/processed/{name}.png"

    cv2.imwrite(save_path, image)

    print(f"[INFO] Saved: {save_path}")

# -----------------------------
# OCR TEXT REMOVAL
# -----------------------------
text_results = remove_unwanted_text(results["original"])

for name, image in text_results.items():

    # Skip non-image data
    if name == "labels":
        continue

    save_path = f"data/processed/{name}.png"

    cv2.imwrite(save_path, image)

    print(f"[INFO] Saved: {save_path}")

# Convert cleaned image to grayscale
#cleaned_gray = cv2.cvtColor(
 #   text_results["cleaned_text_removed"],
 #   cv2.COLOR_BGR2GRAY
#)
cleaned_gray = text_results["cleaned_text_removed"]
gray_image = cleaned_gray

# -----------------------------
# BINARY IMAGE
# -----------------------------
binary_results = generate_binary_mask(
    text_results["cleaned_text_removed"]
)

for name, image in binary_results.items():

    save_path = f"data/processed/{name}.png"

    cv2.imwrite(save_path, image)

    print(f"[INFO] Saved: {save_path}")


# -----------------------------
# MORPHOLOGICAL PROCESSING
# -----------------------------
morphology_results = apply_morphology(
    binary_results["binary"]
)

for name, image in morphology_results.items():

    save_path = f"data/processed/{name}.png"

    cv2.imwrite(save_path, image)

    print(f"[INFO] Saved: {save_path}")


# -----------------------------
# CONNECT DASHED UTILITIES
# -----------------------------
connected_dashed = connect_dashed_lines(
    morphology_results["closed"]
)

cv2.imwrite(
    "data/processed/dashed_connected.png",
    connected_dashed
)

print("[INFO] Dashed Lines Connected")


# -----------------------------
# SKELETONIZATION
# -----------------------------
skeleton_results = perform_skeletonization(
    connected_dashed
)

for name, image in skeleton_results.items():

    save_path = f"data/processed/{name}.png"

    cv2.imwrite(save_path, image)

    print(f"[INFO] Saved: {save_path}")

print("[INFO] Skeletonization Completed Successfully")
# -----------------------------
# NODE DETECTION
# -----------------------------
skeleton_image = skeleton_results["skeleton"]

node_results = detect_nodes(skeleton_image)

endpoints = node_results["endpoints"]
junctions = node_results["junctions"]

print(f"[INFO] Endpoints Detected: {len(endpoints)}")
print(f"[INFO] Junctions Detected: {len(junctions)}")

node_visualization = visualize_nodes(
    skeleton_image,
    endpoints,
    junctions
)

cv2.imwrite(
    "data/processed/nodes_detected.png",
    node_visualization
)

print("[INFO] Node Visualization Saved")

# -----------------------------
# GRAPH-BASED GAP FILLING
# -----------------------------
gap_results = connect_endpoints(
    skeleton_image,
    endpoints,
    max_distance=20
)

gap_filled = gap_results["gap_filled"]

cv2.imwrite(
    "data/processed/gap_filled.png",
    gap_filled
)

print(
    f"[INFO] Connections Made: "
    f"{len(gap_results['connections'])}"
)

print("[INFO] Gap Filling Completed")

# -----------------------------
# VECTORIZATION
# -----------------------------
polylines = vectorize_skeleton(
    gap_filled
)

print(f"[INFO] Vector Polylines: {len(polylines)}")

vector_visual = draw_polylines(
    gap_filled.shape,
    polylines
)

cv2.imwrite(
    "data/processed/vectorized.png",
    vector_visual
)

print("[INFO] Vectorization Completed")

# -----------------------------
# DETECT UTILITY LABELS
# -----------------------------
labels = detect_utility_labels(
    original_image
)

print(f"[INFO] Labels Detected: {len(labels)}")


# -----------------------------
# SEMANTIC VECTOR MATCHING
# -----------------------------
semantic_output = utility_line_match(
    gap_filled,
    labels
)

cv2.imwrite(
    "data/processed/semantic_utilities.png",
    semantic_output
)

print("[INFO] Semantic Vector Matching Completed")

# -----------------------------
# FINAL SEMANTIC OVERLAY
# -----------------------------
semantic_overlay = overlay_semantic_labels(
    semantic_output,
    labels
)

cv2.imwrite(
    "data/processed/semantic_overlay.png",
    semantic_overlay
)

print("[INFO] Semantic Overlay Saved")

# -----------------------------
# LABEL OVERLAY
# -----------------------------
final_overlay = overlay_labels(
    gap_filled,
    labels
)

cv2.imwrite(
    "data/processed/final_overlay.png",
    final_overlay
)

print("[INFO] Final Overlay Saved")