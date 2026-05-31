"""
match.py — Step 3: Load all embeddings from embeddings.db and match a new
           face embedding against them using cosine similarity.

Since embeddings are L2-normalised, cosine similarity = dot product.

Usage:
    python match.py --image "ml/recognition/images/Malhar1.jpeg"   # known person
    python match.py --image "path/to/stranger.jpg"                  # unknown person
    python match.py                                                  # webcam snapshot
"""

import argparse
import sqlite3
import sys
import numpy as np
import cv2
from insightface.app import FaceAnalysis


# ── Config ─────────────────────────────────────────────────────────────────────
DB_PATH   = "embeddings.db"
THRESHOLD = 0.6    # cosine similarity cutoff — above = known, below = unknown


# ── Load model ─────────────────────────────────────────────────────────────────
print("[INFO] Loading buffalo_sc…")
app = FaceAnalysis(name="buffalo_sc", providers=["CPUExecutionProvider"])
app.prepare(ctx_id=0, det_size=(112, 112))
print("[INFO] Model ready.\n")


# ── Load all enrolled embeddings from DB ───────────────────────────────────────
conn = sqlite3.connect(DB_PATH)
rows = conn.execute("SELECT name, embedding FROM embeddings").fetchall()
conn.close()

if len(rows) == 0:
    print("[ERROR] No enrollments found in embeddings.db. Run enroll first.")
    sys.exit(1)

enrolled_names      = []
enrolled_embeddings = []

for name, blob in rows:
    emb = np.frombuffer(blob, dtype=np.float32).copy()
    emb /= np.linalg.norm(emb)   # ensure normalised
    enrolled_names.append(name)
    enrolled_embeddings.append(emb)

enrolled_matrix = np.stack(enrolled_embeddings, axis=0)  # (N, 512)
print(f"[INFO] Loaded {len(enrolled_names)} enrolled people: {enrolled_names}\n")


# ── Get query image ────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--image", default=None, help="Path to query image (omit for webcam)")
args = parser.parse_args()

if args.image:
    img = cv2.imread(args.image)
    if img is None:
        raise FileNotFoundError(f"Could not read: {args.image}")
    print(f"[INFO] Loaded image: {args.image}")
else:
    print("[INFO] No image given — capturing from webcam…")
    cap = cv2.VideoCapture(0)
    ret, img = cap.read()
    cap.release()
    if not ret:
        raise RuntimeError("Webcam capture failed.")
    print("[INFO] Webcam frame captured.")

img = cv2.resize(img, (640, 640))


# ── Detect face + extract embedding ───────────────────────────────────────────
faces = app.get(img)

if len(faces) == 0:
    print("[RESULT] No face detected in image.")
    sys.exit(1)

if len(faces) > 1:
    faces = sorted(faces, key=lambda f: f.det_score, reverse=True)
    print(f"[WARN] {len(faces)} faces detected — using highest confidence.")

face      = faces[0]
query_emb = face.embedding.astype(np.float32)
query_emb /= np.linalg.norm(query_emb)   # normalise


# ── Cosine similarity against all enrolled embeddings ─────────────────────────
# Since both query and enrolled are unit vectors: cosine_sim = dot product
similarities = enrolled_matrix @ query_emb   # (N,)

best_idx   = int(np.argmax(similarities))
best_score = float(similarities[best_idx])
best_name  = enrolled_names[best_idx]

# Print all scores for transparency
print("Similarity scores:")
for name, score in zip(enrolled_names, similarities):
    marker = " ← best" if name == best_name else ""
    print(f"  {name:15s}  {score:.4f}{marker}")

print()

# ── Decision ───────────────────────────────────────────────────────────────────
if best_score >= THRESHOLD:
    print(f"[RESULT] ✓ MATCH — {best_name}  (score={best_score:.4f})")
else:
    print(f"[RESULT] ✗ UNKNOWN  (best score={best_score:.4f} for '{best_name}', threshold={THRESHOLD})")