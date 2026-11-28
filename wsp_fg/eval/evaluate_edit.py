"""Evaluate an edit on the unseen fine-grained split (never shown to the editor).

  python wsp_fg/eval/evaluate_edit.py --original                     # the unedited baseline
  python wsp_fg/eval/evaluate_edit.py --run wsp_fg/runs/<run>        # a run's submitted edit
  python wsp_fg/eval/evaluate_edit.py --edit-dir <folder of .npy>    # any folder of edited tensors
  add --split val to score the 21 held-out validation categories of the practice set (tasks/<task>/practice/
  split.json) with the same protocol instead of the unseen test categories

The pipeline is src/infer_raw_clip.evaluate_fine_grained unchanged (FineGrainedIndex with the official Sketchy
Basic count check, Resize(224, 224) + CLIP mean/std, the fp16 image encoder, L2-normalized features, each sketch
ranked against the 100 photos of its own unseen category). The only addition is that the edited tensors are cast to
each parameter's dtype and copied into the model built by build_model.
"""
import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import json
import sys
import time
from types import SimpleNamespace

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import common  # noqa: E402
from src.infer_raw_clip import evaluate_fine_grained  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", help="run folder; its edit/tensors (or work/edited) is evaluated")
    p.add_argument("--edit-dir", help="evaluate this folder of <tensor>.npy files instead")
    p.add_argument("--original", action="store_true", help="evaluate the unedited model")
    p.add_argument("--task", default=os.path.join(common.TASKS_DIR, "sketchy_fg"))
    p.add_argument("--split", choices=("test", "val"), default="test",
                   help="test: the unseen categories; val: the held-out validation categories of the practice set")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--test_batch_size", type=int, default=256)
    p.add_argument("--name", default=None, help="label stored in the result")
    p.add_argument("--out", default=None)
    a = p.parse_args()
    task = json.load(open(os.path.join(a.task, "task.json")))
    suffix = "_val" if a.split == "val" else ""
    if a.original:
        edit_dir, name = None, f"unedited_{task['name']}{suffix}"
    elif a.edit_dir:
        edit_dir, name = os.path.abspath(a.edit_dir), os.path.basename(os.path.abspath(a.edit_dir))
    elif a.run:
        run = os.path.abspath(a.run)
        edit_dir = os.path.join(run, "edit", "tensors")
        if not os.path.isdir(edit_dir):
            edit_dir = os.path.join(run, "work", "edited")
            print(f"[warning] {run} has no submitted edit yet; evaluating its current work/edited")
        name = os.path.basename(run)
    else:
        raise SystemExit("give --run, --edit-dir or --original")

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(int(os.environ.get("WSP_TORCH_THREADS", "6")))
    device = torch.device("cuda")
    t0 = time.time()
    model, applied = common.build(task["weights"], common.edit_files(edit_dir) if edit_dir else None)
    model = model.to(device).eval()
    args = SimpleNamespace(root=task["root"], dataset=task["dataset"], validate_counts=True, max_size=224,
                           test_batch_size=a.test_batch_size, workers=a.workers)
    categories = None
    if a.split == "val":
        with open(os.path.join(a.task, "practice", "split.json")) as f:
            categories = json.load(f)["validation"]
    fg = evaluate_fine_grained(model, args, device, categories)
    result = {"run": a.name or name, "task": task["name"], "dataset": task["dataset"], "protocol": "fine-grained",
              "split": a.split, "categories": fg["unseen_classes"],
              "unseen_classes": len(fg["unseen_classes"]), "edited_tensors": applied,
              "num_sketches": fg["queries"], "num_photos": fg["gallery"], "gallery_per_query": fg["gallery_per_query"],
              "acc@1": fg["acc1"], "acc@5": fg["acc5"], "acc@10": fg["acc10"], "mrr": fg["mrr"],
              "mean_rank": fg["mean_rank"], "per_category": fg["per_category"], "seconds": round(time.time() - t0, 1)}
    print(json.dumps({k: v for k, v in result.items() if k != "per_category"}, indent=1))
    out = a.out or os.path.join(HERE, name, "result.json")
    os.makedirs(os.path.dirname(out), mode=0o700, exist_ok=True)
    os.chmod(os.path.dirname(out), 0o700)  # scores are never readable by the editor's (unprivileged) kernel
    with open(out, "w") as f:
        json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
