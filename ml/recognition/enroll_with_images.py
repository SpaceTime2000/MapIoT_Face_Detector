"""
enroll_from_image.py — Enroll a person from a folder of images.
Averages embeddings across all matching images for a robust representation.

Usage:
    python enroll_from_image.py --name "Malhar" --folder "ml/recognition/images" --prefix "Malhar"
    python enroll_from_image.py --name "Mumma"  --folder "ml/recognition/images" --prefix "Mumma"
"""

import argparse
import sqlite3
import os
import numpy as np
import cv2
from insightface.app import FaceAnalysis


DB_PATH = "embeddings.db"

parser = argparse.ArgumentParser()
parser.add_argument("--name",   required=True, help="Person's name to enroll")
parser.add_argument("--folder", required=True, help="Folder containing images")
parser.add_argument("--prefix", required=True, help="Filename prefix e.g. 'Malhar' matches Malhar1.jpeg, Malhar2.jpeg...")
args = parser.parse_args()

# ── Load model ─────────────────────────────────────────────────────────────────
print("[INFO] Loading buffalo_sc…")
app = FaceAnalysis(name="buffalo_sc", providers=["CPUExecutionProvider"])
app.prepare(ctx_id=0, det_size=(112, 112))
print("[INFO] Model ready.\n")

# ── Find matching images ───────────────────────────────────────────────────────
all_files = os.listdir(args.folder)
matched   = sorted([
    f for f in all_files
    if f.startswith(args.prefix) and f.lower().endswith((".jpg", ".jpeg", ".png"))
])

if len(matched) == 0:
    print(f"[ERROR] No images found in '{args.folder}' with prefix '{args.prefix}'")
    exit(1)

print(f"[INFO] Found {len(matched)} images: {matched}\n")

# ── Extract embedding from each image ─────────────────────────────────────────
embeddings = []

for fname in matched:
    fpath = os.path.join(args.folder, fname)
    img   = cv2.imread(fpath)
    if img is None:
        print(f"  [WARN] Could not read {fname} — skipping.")
        continue

    # Resize to 640x640 to match detector anchor grid
    img = cv2.resize(img, (640, 640))

    faces = app.get(img)

    if len(faces) == 0:
        print(f"  [WARN] No face detected in {fname} — skipping.")
        continue

    if len(faces) > 1:
        print(f"  [WARN] Multiple faces in {fname} — using highest confidence.")
        faces = sorted(faces, key=lambda f: f.det_score, reverse=True)

    face      = faces[0]
    embedding = face.embedding.astype(np.float32)

    # Normalise — this version of buffalo_sc returns unnormalised embeddings
    embedding /= np.linalg.norm(embedding)

    embeddings.append(embedding)
    print(f"  ✓ {fname}  det_score={face.det_score:.3f}  norm={np.linalg.norm(face.embedding):.2f}")

if len(embeddings) == 0:
    print("[ERROR] No valid embeddings extracted. Check your images.")
    exit(1)

# ── Average and re-normalise ───────────────────────────────────────────────────
stack      = np.stack(embeddings, axis=0)   # (N, 512)
mean_embed = stack.mean(axis=0)             # (512,)
mean_embed /= np.linalg.norm(mean_embed)    # re-normalise after averaging

print(f"\n[INFO] Mean embedding from {len(embeddings)} images.  norm={np.linalg.norm(mean_embed):.6f}")

# ── Save to DB ─────────────────────────────────────────────────────────────────
conn = sqlite3.connect(DB_PATH)
cur  = conn.cursor()
cur.execute("""
    CREATE TABLE IF NOT EXISTS embeddings (
        id        INTEGER PRIMARY KEY AUTOINCREMENT,
        name      TEXT NOT NULL,
        embedding BLOB NOT NULL
    )
""")

# Remove existing entry for this person if re-enrolling
cur.execute("DELETE FROM embeddings WHERE name = ?", (args.name,))

blob = mean_embed.tobytes()
cur.execute("INSERT INTO embeddings (name, embedding) VALUES (?, ?)", (args.name, blob))
conn.commit()
conn.close()

print(f"[INFO] '{args.name}' enrolled successfully → {DB_PATH}")