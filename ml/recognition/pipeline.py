"""
pipeline.py — Step 4: Live face recognition pipeline.
Camera opens → face detected → embedding extracted → matched → name shown.

GREEN = known person
RED   = Unknown

Press Q to quit.
"""

import sqlite3
import numpy as np
import cv2
from insightface.app import FaceAnalysis


# ── Config ─────────────────────────────────────────────────────────────────────
DB_PATH   = "embeddings.db"
THRESHOLD = 0.6


# ── Load model ─────────────────────────────────────────────────────────────────
print("[INFO] Loading buffalo_sc…")
app = FaceAnalysis(name="buffalo_sc", providers=["CPUExecutionProvider"])
app.prepare(ctx_id=0, det_size=(112, 112))
print("[INFO] Model ready.")


# ── Load enrolled embeddings ───────────────────────────────────────────────────
conn = sqlite3.connect(DB_PATH)
rows = conn.execute("SELECT name, embedding FROM embeddings").fetchall()
conn.close()

if len(rows) == 0:
    raise RuntimeError("No enrollments in embeddings.db. Run enroll first.")

enrolled_names = []
enrolled_embeddings = []

for name, blob in rows:
    emb = np.frombuffer(blob, dtype=np.float32).copy()
    emb /= np.linalg.norm(emb)
    enrolled_names.append(name)
    enrolled_embeddings.append(emb)

enrolled_matrix = np.stack(enrolled_embeddings, axis=0)  # (N, 512)
print(f"[INFO] Loaded {len(enrolled_names)} people: {enrolled_names}")
print("[INFO] Camera starting — press Q to quit.\n")


# ── Matching function ──────────────────────────────────────────────────────────
def match(embedding):
    emb = embedding.astype(np.float32)
    emb /= np.linalg.norm(emb)
    scores   = enrolled_matrix @ emb
    best_idx = int(np.argmax(scores))
    best_score = float(scores[best_idx])
    if best_score >= THRESHOLD:
        return enrolled_names[best_idx], best_score
    return "Unknown", best_score


# ── Live pipeline ──────────────────────────────────────────────────────────────
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Cannot open webcam.")

# Process every Nth frame to keep UI responsive on CPU
PROCESS_EVERY = 3
frame_count    = 0
last_results   = []   # cache results between processed frames

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1
    display = frame.copy()

    if frame_count % PROCESS_EVERY == 0:
        # Resize for detector
        img_resized = cv2.resize(frame, (640, 640))
        faces = app.get(img_resized)

        # Scale bbox back to original frame size
        h, w = frame.shape[:2]
        sx, sy = w / 640, h / 640

        last_results = []
        for face in faces:
            name, score = match(face.embedding)

            # Scale bounding box back to display frame
            x1, y1, x2, y2 = face.bbox
            x1 = int(x1 * sx); y1 = int(y1 * sy)
            x2 = int(x2 * sx); y2 = int(y2 * sy)

            last_results.append((name, score, x1, y1, x2, y2))

    # Draw cached results on every frame
    for name, score, x1, y1, x2, y2 in last_results:
        is_known = name != "Unknown"
        color    = (0, 255, 0) if is_known else (0, 0, 255)
        label    = f"{name} ({score:.2f})"

        # Bounding box
        cv2.rectangle(display, (x1, y1), (x2, y2), color, 2)

        # Label background
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
        cv2.rectangle(display, (x1, y1 - th - 10), (x1 + tw + 4, y1), color, -1)

        # Label text
        cv2.putText(display, label, (x1 + 2, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    # HUD
    cv2.putText(display, "Q to quit", (10, display.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

    cv2.imshow("Face Recognition", display)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
print("[INFO] Pipeline stopped.")