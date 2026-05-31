# Face Recognition — Week 1

Live face recognition pipeline using [InsightFace](https://github.com/deepinsight/insightface) (`buffalo_sc` model).

## What it does

Camera opens → face detected → 512-d embedding extracted → matched against enrolled faces → name shown in **GREEN** if known, **RED** if unknown.

---

## Setup

```bash
# Create virtual environment (Python 3.11 recommended)
py -3.11 -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Mac/Linux

# Install dependencies
pip install insightface opencv-python numpy==1.26.4 onnxruntime
```

> **Note:** On first run, InsightFace will auto-download the `buffalo_sc` model (~20 MB) to `~/.insightface/models/`.

---

## Scripts

### `embed.py` — Test embedding extraction
Loads buffalo_sc and prints the 512-d face embedding for a given image.

```bash
python ml/recognition/embed.py path/to/photo.jpg
python ml/recognition/embed.py   # uses webcam if no image given
```

---

### `enroll.py` — Enroll a person via webcam
Opens camera, press **Space** to capture 5 photos. Averages embeddings and saves to `embeddings.db`.

```bash
python ml/recognition/enroll.py --name "Tanish"
```

---

### `enroll_with_images.py` — Enroll a person from saved images
Takes all images in a folder matching a prefix, averages their embeddings, saves to `embeddings.db`.

```bash
python ml/recognition/enroll_with_images.py --name "Person1" --folder "ml/recognition/images" --prefix "Person1"
```

---

### `match.py` — Test matching against enrolled faces
Extracts embedding from an image or webcam snapshot and runs cosine similarity against all enrolled embeddings.

```bash
python ml/recognition/match.py --image path/to/photo.jpg
python ml/recognition/match.py   # webcam
```

Returns the best match name if similarity > 0.6, otherwise "Unknown".

---

### `pipeline.py` — Live recognition pipeline
Full real-time pipeline — the Week 1 demo deliverable.

```bash
python ml/recognition/pipeline.py
```

- **GREEN** box + name = enrolled person recognised
- **RED** box + "Unknown" = unrecognised face
- Press **Q** to quit

---

## How it works

1. **Detection** — `det_500m` (RetinaFace) finds face bounding boxes and 5 landmarks
2. **Alignment** — face is aligned and cropped to 112×112 px
3. **Embedding** — `w600k_mbf` (MobileFaceNet) outputs a 512-d float32 vector
4. **Normalisation** — embedding is L2-normalised to unit length
5. **Matching** — cosine similarity (dot product of unit vectors) against all enrolled embeddings; threshold = 0.6

## Database

Enrolled embeddings are stored in `embeddings.db` (SQLite):

| column | type | description |
|--------|------|-------------|
| id | INTEGER | auto-increment |
| name | TEXT | person's name |
| embedding | BLOB | 512 × float32 = 2048 bytes |

---

## Notes

- `embeddings.db` and the `images/` folder are gitignored — run enrollment locally after cloning
- Model runs on CPU by default; swap `CPUExecutionProvider` → `CUDAExecutionProvider` for GPU
- Threshold of 0.6 works well for frontal, well-lit faces — tune down to 0.5 for more tolerance
