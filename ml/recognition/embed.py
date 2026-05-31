"""
embed.py — Step 1: Load buffalo_sc model and extract a 512-d face embedding.

buffalo_sc is a lightweight InsightFace model pack containing:
  - det_500m   : RetinaFace detector  (finds face bounding boxes + 5 landmarks)
  - w600k_mbf  : MobileFaceNet recogniser (outputs 512-d L2-normalised embedding)

Usage:
    python embed.py path/to/face.jpg
    python embed.py                    # uses built-in webcam snapshot
"""

import sys
import numpy as np
import cv2
from insightface.app import FaceAnalysis


# ── 1. Load the model pack ────────────────────────────────────────────────────
#   name='buffalo_sc' downloads ~20 MB on first run to ~/.insightface/models/
#   det_size=(112,112) matches your project's input spec exactly
#   ctx_id=0  → GPU if available;  set providers to CPU explicitly if needed
app = FaceAnalysis(
    name="buffalo_sc",
    providers=["CPUExecutionProvider"],   # swap to CUDAExecutionProvider for GPU
)
app.prepare(ctx_id=0, det_size=(112, 112))
print("[INFO] buffalo_sc loaded successfully.\n")


# ── 2. Load image ─────────────────────────────────────────────────────────────
if len(sys.argv) > 1:
    img_path = sys.argv[1]
    img = cv2.imread(img_path)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {img_path}")
    print(f"[INFO] Loaded image: {img_path}  shape={img.shape}")
else:
    # Fallback: grab a single frame from webcam
    print("[INFO] No image path given — capturing from webcam (press any key)…")
    cap = cv2.VideoCapture(0)
    ret, img = cap.read()
    cap.release()
    if not ret:
        raise RuntimeError("Webcam capture failed.")
    print(f"[INFO] Captured frame shape={img.shape}")


# ── 3. Run detection + embedding in one call ──────────────────────────────────
#   app.get() returns a list of Face objects, one per detected face.
#   Each Face has: .bbox, .kps (landmarks), .det_score, .embedding (512-d ndarray)
img = cv2.resize(img, (640, 640))
faces = app.get(img)

if len(faces) == 0:
    print("[ERROR] No face detected. Try a clearer/closer photo.")
    sys.exit(1)

if len(faces) > 1:
    print(f"[WARN] {len(faces)} faces detected — using the highest-confidence one.")
    faces = sorted(faces, key=lambda f: f.det_score, reverse=True)

face = faces[0]


# ── 4. Inspect the embedding ──────────────────────────────────────────────────
embedding: np.ndarray = face.embedding   # shape: (512,)  dtype: float32

print(f"Embedding shape : {embedding.shape}")
print(f"Embedding dtype : {embedding.dtype}")
print(f"L2 norm         : {np.linalg.norm(embedding):.6f}  (should be ≈ 1.0 — already normalised)")
print(f"Min / Max       : {embedding.min():.4f} / {embedding.max():.4f}")
print(f"\nFirst 10 values :\n{embedding[:10]}\n")
print(f"Full 512-d embedding:\n{embedding}")

# Detection metadata
print(f"\nDetection score : {face.det_score:.4f}")
print(f"Bounding box    : {face.bbox.astype(int)}")