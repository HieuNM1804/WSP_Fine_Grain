# WSP Fine-Grained ZS-SBIR

**Weight Space Programming (WSP) for fine-grained ZS-SBIR:** [`wsp_fg/`](wsp_fg/README.md) is a harness in which
Claude Opus 5.5 (effort `xhigh`) edits CLIP ViT-B/32's weights directly, with no training, to improve Acc@1/Acc@5 on
the unseen Sketchy categories. It runs on Kaggle through [`kaggle.ipynb`](kaggle.ipynb).

## Raw CLIP baseline

Training-free fine-grained zero-shot sketch-based image retrieval with the
original OpenAI CLIP weights (ViT-B/32 by default). No prompt learning, no
training: the image encoder is loaded with its official weights, frozen, and
evaluated once.

## Data

Sketchy **Basic** (not Sketchy-Extended), laid out as:

```
<root>/
  photo/<category>/<photo-id>.jpg               # 100 photos per category, no ext_ photos
  sketch/<category>/<photo-id>-<sketch-id>.png  # paired with photo/<category>/<photo-id>
```

Evaluation uses the 21 unseen categories in `src/data_config.py`.

## Run

```bash
pip install -r requirements.txt
python -m src.infer_raw_clip --root /path/to/Sketchy_basic
```

Options: `--backbone {ViT-B/32,ViT-B/16}`, `--validate_counts` (fail unless the
dataset matches the official Sketchy Basic counts), `--test_batch_size`,
`--workers`, `--output_dir`. Results go to
`raw_clip_results/raw_clip_vitb32_sketchy_2_fg.json`.

## Metric

Exact-instance **Acc@1 / Acc@5**: each sketch is ranked by cosine similarity
against the 100 photos of its own unseen category; a hit means its paired
photo is ranked first (Acc@1) or in the top 5 (Acc@5). Hits are
micro-averaged over all sketch queries.

## Tests

```bash
python -m pytest tests -q
```
