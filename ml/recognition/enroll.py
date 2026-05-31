"""
enroll.py — Step 2: Enroll a person by capturing 5 photos, averaging embeddings,
            and storing in SQLite (embeddings.db).

Usage:
    python enroll.py --name "Alice"
    python enroll.py --name "Bob" --photos 5   # default is 5

Controls (camera window):
    SPACE  → capture current frame
    Q      → quit without saving
"""

import argparse
import sqlite3
import numpy as np
import cv2
from insightface.app import FaceAnalysis


# ── Config ────────────────────────────────────────────────────────────────────
DB_PATH     = "embeddings.db"
N_CAPTURES  = 5          # how many shots to average


# ── 1. Parse name ─────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--name",   required=True, help="Person's name to enroll")
parser.add_argument("--photos", type=int, default=N_CAPTURES,
                    help="Number of captures to average (default: 5)")
args = parser.parse_args()
name      = args.name.strip()
n_captures = args.photos


# ── 2. Load model ─────────────────────────────────────────────────────────────
print("[INFO] Loading buffalo_sc…")
app = FaceAnalysis(name="buffalo_sc", providers=["CPUExecutionProvider"])
app.prepare(ctx_id=0, det_size=(112, 112))
print("[INFO] Model ready.\n")


# ── 3. Init / verify DB ───────────────────────────────────────────────────────
conn = sqlite3.connect(DB_PATH)
cur  = conn.cursor()
cur.execute("""
    CREATE TABLE IF NOT EXISTS embeddings (
        id        INTEGER PRIMARY KEY AUTOINCREMENT,
        name      TEXT    NOT NULL,
        embedding BLOB    NOT NULL       -- 512 float32 stored as raw bytes
    )
""")
conn.commit()


# ── 4. Camera capture loop ────────────────────────────────────────────────────
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Cannot open webcam.")

collected   = []   # list of valid 512-d embeddings
print(f"[INFO] Enrolling: '{name}'")
print(f"[INFO] Press SPACE to capture ({n_captures} needed). Press Q to quit.\n")

while len(collected) < n_captures:
    ret, frame = cap.read()
    if not ret:
        continue

    # Detect faces on every frame for live feedback
    faces = app.get(frame)

    # Draw UI overlay
    display = frame.copy()
    status   = f"Captured: {len(collected)}/{n_captures}"

    if len(faces) == 0:
        cv2.putText(display, "No face detected", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
    elif len(faces) > 1:
        cv2.putText(display, "Multiple faces — ensure only you are in frame",
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
    else:
        face = faces[0]
        # Draw bounding box
        x1, y1, x2, y2 = face.bbox.astype(int)
        cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(display, f"Score: {face.det_score:.2f}", (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    cv2.putText(display, status, (20, display.shape[0] - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
    cv2.putText(display, f"Enrolling: {name}", (20, display.shape[0] - 55),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
    cv2.imshow("Enrollment", display)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        print("[INFO] Quit — enrollment cancelled.")
        cap.release()
        cv2.destroyAllWindows()
        conn.close()
        exit(0)

    if key == ord(" "):
        if len(faces) != 1:
            print("[WARN] Need exactly one face in frame — skipping.")
            continue

        face      = faces[0]
        embedding = face.embedding   # (512,) float32, already L2-normalised

        collected.append(embedding)
        print(f"  ✓ Captured {len(collected)}/{n_captures}  "
              f"(det_score={face.det_score:.3f})")

cap.release()
cv2.destroyAllWindows()


# ── 5. Average embeddings ─────────────────────────────────────────────────────
# Averaging normalised vectors and re-normalising gives a stable "mean face"
# representation that's more robust than any single shot.
stack       = np.stack(collected, axis=0)   # (5, 512)
mean_embed  = stack.mean(axis=0)            # (512,)
mean_embed /= np.linalg.norm(mean_embed)    # re-normalise after averaging

print(f"\n[INFO] Mean embedding computed.  norm={np.linalg.norm(mean_embed):.6f}")


# ── 6. Save to DB ─────────────────────────────────────────────────────────────
blob = mean_embed.astype(np.float32).tobytes()   # 512 × 4 bytes = 2048 bytes
cur.execute("INSERT INTO embeddings (name, embedding) VALUES (?, ?)", (name, blob))
conn.commit()
conn.close()

print(f"[INFO] '{name}' enrolled successfully → {DB_PATH}")
print(f"[INFO] Run again with a different --name to enroll more people.")