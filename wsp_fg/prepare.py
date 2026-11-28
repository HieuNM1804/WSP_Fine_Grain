"""Prepare the read-only material a WSP-FG run mounts in its sandbox.

  model/tensors/<name>.npy   every CLIP ViT-B/32 tensor, values exactly as stored in ViT-B-32.pt
  model/arch.json            names, shapes, stored dtype, dtype in the evaluated model, layout notes
  tasks/<task>/practice/     index.jsonl, categories.json, stats.json: the SEEN categories of Sketchy Basic
  tasks/<task>/task.json     dataset root, unseen split, weights

The practice set is the seen part of FineGrainedIndex (src/dataset_fg.py): every category of Sketchy Basic minus the
21 unseen categories of UNSEEN_CLASSES["sketchy_2"], with each sketch tied to its exact paired photo
(<photo-id>-<n>.png -> <photo-id>.jpg). The unseen categories are never listed, so they are never mounted.

  python wsp_fg/prepare.py --root /kaggle/input/datasets/b20dccn616nguynhutun/sketchy-fg
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402

from src.data_config import UNSEEN_CLASSES  # noqa: E402
from src.dataset_fg import FineGrainedIndex, photo_id_from_sketch  # noqa: E402

META_KEYS = {"input_resolution", "context_length", "vocab_size"}

LAYOUT = {
    "residual_stream": "the vision transformer works in [tokens, batch, 768] (LND); token 0 is the class token, tokens 1..49 are the 7x7 patches in row-major order",
    "visual.conv1.weight": "[768, 3, 32, 32] patch embedding (no bias), applied to the normalized 224x224 RGB image with stride 32",
    "visual.class_embedding": "[768] class token, added before positional embeddings",
    "visual.positional_embedding": "[50, 768]",
    "visual.ln_pre": "LayerNorm on all tokens before block 0",
    "visual.transformer.resblocks.<i>": "pre-LN block: x = x + out_proj(MHA(ln_1(x))); x = x + c_proj(QuickGELU(c_fc(ln_2(x)))), QuickGELU(z) = z * sigmoid(1.702 z)",
    "attn.in_proj_weight": "[2304, 768] = rows [q; k; v], 768 rows each, each split into 12 heads of 64 rows (head h = rows 64h..64h+63); in_proj_bias [2304] likewise",
    "attn.out_proj.weight": "[768, 768]; input columns 64h..64h+63 read head h's output",
    "mlp.c_fc.weight": "[3072, 768] (neuron j = row j), c_fc.bias [3072]",
    "mlp.c_proj.weight": "[768, 3072] (neuron j writes column j), c_proj.bias [768]",
    "visual.ln_post": "LayerNorm on the class token after block 11",
    "visual.proj": "[768, 512]: embedding = ln_post(x[0]) @ proj; retrieval uses the L2-normalized embedding",
    "text": "the text tower (transformer.*, token_embedding, positional_embedding, ln_final, text_projection) and logit_scale are not used by the image retrieval",
}


def export_model(weights, out_dir):
    import numpy as np

    from clip.model import build_model

    tensor_dir = os.path.join(out_dir, "tensors")
    os.makedirs(tensor_dir, exist_ok=True)
    state_dict = common.load_state_dict(weights)
    model = build_model(dict(state_dict))
    model_dtypes = {k: str(v.dtype).replace("torch.", "") for k, v in model.state_dict().items()}
    tensors = []
    for name, value in state_dict.items():
        if name in META_KEYS:
            continue
        array = value.cpu().numpy()
        np.save(os.path.join(tensor_dir, name + ".npy"), array)
        tensors.append({"name": name, "shape": list(array.shape), "stored_dtype": str(array.dtype),
                        "model_dtype": model_dtypes[name], "editable": True,
                        "affects_retrieval": name.startswith("visual.")})
    arch = {"model": "CLIP ViT-B/32 (OpenAI release, ViT-B-32.pt)", "image_size": 224, "patch_size": 32,
            "width": 768, "layers": 12, "heads": 12, "head_dim": 64, "mlp_width": 3072, "embed_dim": 512,
            "layout": LAYOUT, "tensors": tensors}
    with open(os.path.join(out_dir, "arch.json"), "w") as f:
        json.dump(arch, f, indent=1)
    print(f"model: {len(tensors)} tensors -> {out_dir}")


def image_size(path):
    from PIL import Image

    with Image.open(path) as image:
        return list(image.size)


def build_practice(index, out_dir):
    root = index.root
    os.makedirs(out_dir, exist_ok=True)
    categories = list(index.seen_categories)
    stats = {"dataset": "sketchy_2", "protocol": "fine-grained", "categories": len(categories), "sketches": 0,
             "photos": 0, "photos_with_sketches": 0}
    per_category_sketches, per_photo_sketches = [], []
    with open(os.path.join(out_dir, "index.jsonl"), "w") as f:
        for category in categories:
            photos = index.photos_by_category[category]
            sketches = index.sketches_by_category[category]
            counts = {Path(p).stem: 0 for p in photos}
            for path in photos:
                rel = Path(path).relative_to(root).as_posix()
                f.write(json.dumps({"id": rel, "modality": "photo", "category": category,
                                    "photo": Path(path).stem}) + "\n")
            for path in sketches:
                photo = photo_id_from_sketch(path)
                counts[photo] += 1
                rel = Path(path).relative_to(root).as_posix()
                f.write(json.dumps({"id": rel, "modality": "sketch", "category": category, "photo": photo}) + "\n")
            stats["photos"] += len(photos)
            stats["sketches"] += len(sketches)
            stats["photos_with_sketches"] += sum(1 for v in counts.values() if v)
            per_category_sketches.append(len(sketches))
            per_photo_sketches += list(counts.values())
    first = categories[0]
    stats.update(
        sketches_per_category=[min(per_category_sketches), max(per_category_sketches)],
        photos_per_category=sorted({len(index.photos_by_category[c]) for c in categories}),
        sketches_per_photo=[min(per_photo_sketches), max(per_photo_sketches)],
        image_size={"sketch": image_size(index.sketches_by_category[first][0]),
                    "photo": image_size(index.photos_by_category[first][0])},
    )
    with open(os.path.join(out_dir, "categories.json"), "w") as f:
        json.dump(categories, f, indent=0)
    with open(os.path.join(out_dir, "stats.json"), "w") as f:
        json.dump(stats, f, indent=1)
    print(f"practice: {stats['categories']} categories, {stats['sketches']:,} sketches, {stats['photos']:,} photos")
    return stats


def validation_split(categories, count=21):
    """A fixed held-out validation set of practice categories (the same on every machine): the `count` categories with
    the smallest SHA-256 of "wsp-fg-validation/<category>"."""
    ranked = sorted(categories, key=lambda c: hashlib.sha256(f"wsp-fg-validation/{c}".encode()).hexdigest())
    validation = sorted(ranked[:count])
    return {"validation": validation, "diagnosis": sorted(set(categories) - set(validation)),
            "rule": f"the {count} practice categories with the smallest sha256('wsp-fg-validation/<category>')"}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", required=True, help="Sketchy Basic root with sketch/ and photo/")
    parser.add_argument("--task", default="sketchy_fg", help="task folder name under wsp_fg/tasks/")
    parser.add_argument("--weights", default=common.DEFAULT_WEIGHTS)
    parser.add_argument("--no-validate-counts", dest="validate_counts", action="store_false",
                        help="skip the check against the official Sketchy Basic counts")
    args = parser.parse_args()
    root = os.path.abspath(args.root)
    index = FineGrainedIndex(root, "sketchy_2", validate_counts=args.validate_counts)
    unseen = sorted(UNSEEN_CLASSES["sketchy_2"])
    if set(index.seen_categories) & set(unseen):
        raise RuntimeError("seen and unseen categories overlap")

    if not os.path.exists(os.path.join(common.MODEL_DIR, "arch.json")):
        export_model(args.weights, common.MODEL_DIR)
    task_dir = os.path.join(common.TASKS_DIR, args.task)
    stats = build_practice(index, os.path.join(task_dir, "practice"))
    split = validation_split(index.seen_categories, 21)  # as many held-out seen classes as unseen test classes
    with open(os.path.join(task_dir, "practice", "split.json"), "w") as f:
        json.dump(split, f, indent=1)
    print(f"split: {len(split['diagnosis'])} diagnosis + {len(split['validation'])} validation categories")
    unseen_sketches = sum(len(index.sketches_by_category[c]) for c in unseen)
    task = {"name": args.task, "dataset": "sketchy_2", "protocol": "fine-grained", "root": str(index.root),
            "weights": os.path.abspath(args.weights), "unseen_categories": unseen,
            "unseen_sketches": unseen_sketches,
            "unseen_photos": sum(len(index.photos_by_category[c]) for c in unseen),
            "practice": {k: stats[k] for k in ("categories", "sketches", "photos")}}
    with open(os.path.join(task_dir, "task.json"), "w") as f:
        json.dump(task, f, indent=1)
    print(f"task -> {os.path.join(task_dir, 'task.json')}; unseen: {len(unseen)} categories, "
          f"{unseen_sketches:,} sketches, {task['unseen_photos']:,} photos")


if __name__ == "__main__":
    main()
