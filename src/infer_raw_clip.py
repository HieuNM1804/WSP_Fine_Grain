"""Training-free fine-grained ZS-SBIR inference with original CLIP weights.

No prompt learning, no teacher, no optimizer: the OpenAI CLIP image encoder is
loaded with its official weights, frozen, and evaluated once on the unseen
categories of Sketchy Basic.

Metric: exact-instance Acc@1/Acc@5. Each sketch is ranked against the 100
photos of its own unseen category, and the hit rate is micro-averaged over all
sketch queries.
"""

import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from clip import clip
from clip.model import build_model
from src.data_config import UNSEEN_CLASSES
from src.dataset_fg import FineGrainedIndex, FineGrainedValidDataset


SUPPORTED_BACKBONES = ("ViT-B/32", "ViT-B/16")


def fine_grained_ranks(
    query_features,
    gallery_features,
    query_groups,
    gallery_groups,
    query_targets,
    chunk=4096,
):
    """Rank of each query's exact paired photo inside its group's gallery.

    ``query_targets`` are row indices into ``gallery_features``; a query is
    ranked only against gallery rows of the same group (the category for the
    standard FG protocol, or a single group for a pass-wide gallery). Ranking
    is cosine similarity, descending, with a stable sort (ties keep gallery
    order). Returns ``(ranks, top1_rows, gallery_sizes)`` as long tensors;
    ranks are 1-based.
    """
    query_features = F.normalize(query_features.float().cpu(), dim=-1)
    gallery_features = F.normalize(gallery_features.float().cpu(), dim=-1)
    query_groups = torch.as_tensor(query_groups).long().cpu()
    gallery_groups = torch.as_tensor(gallery_groups).long().cpu()
    query_targets = torch.as_tensor(query_targets).long().cpu()
    if len(query_targets) and not gallery_groups[query_targets].eq(query_groups).all():
        raise RuntimeError("A query's paired photo is outside its own gallery group.")

    ranks = torch.zeros(len(query_features), dtype=torch.long)
    top1 = torch.zeros(len(query_features), dtype=torch.long)
    sizes = torch.zeros(len(query_features), dtype=torch.long)
    for group in torch.unique(query_groups, sorted=True):
        query_rows = torch.nonzero(query_groups.eq(group)).flatten()
        gallery_rows = torch.nonzero(gallery_groups.eq(group)).flatten()
        local = torch.full((len(gallery_features),), -1, dtype=torch.long)
        local[gallery_rows] = torch.arange(len(gallery_rows))
        current_gallery = gallery_features[gallery_rows]
        for start in range(0, len(query_rows), chunk):
            rows = query_rows[start:start + chunk]
            similarities = query_features[rows] @ current_gallery.t()
            ranking = torch.argsort(similarities, dim=-1, descending=True, stable=True)
            hit = ranking.eq(local[query_targets[rows]][:, None])
            ranks[rows] = hit.float().argmax(dim=-1) + 1
            top1[rows] = gallery_rows[ranking[:, 0]]
            sizes[rows] = len(gallery_rows)
    return ranks, top1, sizes


def _category_targets(query_categories, gallery_categories, query_instances, gallery_instances):
    """Gallery row of every query's paired photo, with the 100-photo FG checks."""
    position = {}
    for category in torch.unique(query_categories, sorted=True):
        gallery_mask = gallery_categories.eq(category)
        current_gallery_ids = gallery_instances[gallery_mask]
        if len(current_gallery_ids) != 100:
            raise RuntimeError(
                f"Category {int(category)} has {len(current_gallery_ids)} gallery "
                "photos; expected exactly 100."
            )
        if len(torch.unique(current_gallery_ids)) != len(current_gallery_ids):
            raise RuntimeError(f"Category {int(category)} has duplicate photo IDs.")
        for row in torch.nonzero(gallery_mask).flatten().tolist():
            position[(int(category), int(gallery_instances[row]))] = row
    try:
        return torch.tensor([
            position[(int(c), int(i))] for c, i in zip(query_categories, query_instances)
        ], dtype=torch.long)
    except KeyError as missing:
        raise RuntimeError(f"Sketch has no paired photo in the gallery: {missing}") from None


def fine_grained_rank_metrics(
    query_features,
    gallery_features,
    query_categories,
    gallery_categories,
    query_instances,
    gallery_instances,
):
    """Per-query ranks with a per-category exact-instance gallery of 100 photos."""
    query_categories = query_categories.long().cpu()
    gallery_categories = gallery_categories.long().cpu()
    query_instances = query_instances.long().cpu()
    gallery_instances = gallery_instances.long().cpu()
    if len(query_features) == 0:
        raise RuntimeError("Fine-grained validation contains no sketch queries.")
    targets = _category_targets(
        query_categories, gallery_categories, query_instances, gallery_instances
    )
    ranks, _, _ = fine_grained_ranks(
        query_features, gallery_features, query_categories, gallery_categories, targets
    )
    return ranks


def fine_grained_accuracy(
    query_features,
    gallery_features,
    query_categories,
    gallery_categories,
    query_instances,
    gallery_instances,
):
    """Micro Acc@1/Acc@5 with a per-category exact-instance gallery."""
    ranks = fine_grained_rank_metrics(
        query_features, gallery_features, query_categories,
        gallery_categories, query_instances, gallery_instances,
    )
    count = len(ranks)
    return (
        torch.tensor(int(ranks.eq(1).sum()) / count, dtype=torch.float32),
        torch.tensor(int(ranks.le(5).sum()) / count, dtype=torch.float32),
    )


def _load_clip_model(backbone):
    model_path = clip.download_model(backbone)
    try:
        model = torch.jit.load(model_path, map_location="cpu").eval()
        state_dict = model.state_dict()
    except RuntimeError:
        state_dict = torch.load(model_path, map_location="cpu")

    return build_model(state_dict)


def load_frozen_clip(backbone, device):
    """Official CLIP weights, fully frozen.

    ``build_model`` keeps the official fp16 weights; on CPU they are cast to
    fp32 because several fp16 CPU kernels are missing or very slow.
    """
    clip_model = _load_clip_model(backbone)
    if device.type != "cuda":
        clip_model = clip_model.float()
    clip_model.requires_grad_(False).eval().to(device)
    trainable = sum(p.numel() for p in clip_model.parameters() if p.requires_grad)
    if trainable:
        raise RuntimeError(f"Frozen CLIP still has {trainable} trainable parameters.")
    return clip_model


@torch.inference_mode()
def encode_images(clip_model, loader, device, description):
    """Prompt-free, L2-normalized visual features.

    Each batch is ``(images, *metadata)``; metadata tensors are concatenated and
    returned unchanged after the features.
    """
    features = []
    metadata = None
    for batch in tqdm(loader, desc=description, leave=False):
        images, *extra = batch
        images = images.to(device=device, dtype=clip_model.dtype, non_blocking=True)
        output = clip_model.visual(images)
        output = output / output.norm(dim=-1, keepdim=True)
        if not torch.isfinite(output).all():
            raise RuntimeError(f"{description} produced NaN or infinite features.")
        features.append(output.float().cpu())
        if metadata is None:
            metadata = [[] for _ in extra]
        for values, item in zip(metadata, extra):
            values.append(torch.as_tensor(item).cpu())
    if not features:
        raise RuntimeError(f"{description} is empty.")
    return (torch.cat(features), *[torch.cat(values) for values in metadata])


def _loader(dataset, args, device):
    return DataLoader(
        dataset,
        batch_size=args.test_batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.workers > 0,
    )


def evaluate_fine_grained(clip_model, args, device, categories=None):
    """FG evaluation on the unseen categories, or on an explicit list of categories of the dataset (for example a
    held-out validation set of seen categories) with the same protocol."""
    index = FineGrainedIndex(
        args.root, args.dataset, validate_counts=args.validate_counts
    )
    if categories is not None:
        unknown = sorted(set(categories) - set(index.categories))
        if unknown or not categories:
            raise RuntimeError(f"Unknown evaluation categories: {unknown}")
        index.unseen_categories = sorted(categories)
    sketch_set = FineGrainedValidDataset(args, index, modality="sketch")
    photo_set = FineGrainedValidDataset(args, index, modality="photo")
    print(
        f"[fine-grained] unseen classes={len(index.unseen_categories)} "
        f"sketches={len(sketch_set)} photos={len(photo_set)}"
    )
    sketch_features, sketch_categories, sketch_instances = encode_images(
        clip_model, _loader(sketch_set, args, device), device, "FG sketches"
    )
    photo_features, photo_categories, photo_instances = encode_images(
        clip_model, _loader(photo_set, args, device), device, "FG photos"
    )
    ranks = fine_grained_rank_metrics(
        sketch_features,
        photo_features,
        sketch_categories,
        photo_categories,
        sketch_instances,
        photo_instances,
    )
    count = len(ranks)
    acc1 = int(ranks.eq(1).sum()) / count
    acc5 = int(ranks.le(5).sum()) / count
    acc10 = int(ranks.le(10).sum()) / count
    mrr = float((1.0 / ranks.double()).mean())
    per_category = {}
    for category_id, category in enumerate(index.unseen_categories):
        mask = sketch_categories.eq(category_id)
        per_category[category] = {
            "queries": int(mask.sum()),
            "acc1": float(ranks[mask].eq(1).double().mean()),
            "acc5": float(ranks[mask].le(5).double().mean()),
        }
    print(f"[fine-grained] Acc@1: {acc1:.4f}, Acc@5: {acc5:.4f}, MRR: {mrr:.4f}")
    return {
        "root": str(Path(args.root).resolve()),
        "unseen_classes": index.unseen_categories,
        "queries": len(sketch_features),
        "gallery": len(photo_features),
        "gallery_per_query": 100,
        "acc1": acc1,
        "acc5": acc5,
        "acc10": acc10,
        "mrr": mrr,
        "mean_rank": float(ranks.double().mean()),
        "per_category": per_category,
    }


def build_parser():
    parser = argparse.ArgumentParser(
        description="Raw CLIP fine-grained ZS-SBIR inference (no prompts, no training)."
    )
    parser.add_argument(
        "--root", required=True,
        help="Sketchy Basic root with sketch/ and photo/ "
        "(100 paired photos per class, no ext_ photos).",
    )
    parser.add_argument(
        "--dataset", default="sketchy_2", choices=sorted(UNSEEN_CLASSES),
    )
    parser.add_argument(
        "--validate_counts", action="store_true",
        help="Fail unless the dataset matches the official Sketchy Basic counts.",
    )
    parser.add_argument("--backbone", default="ViT-B/32", choices=SUPPORTED_BACKBONES)
    parser.add_argument("--max_size", type=int, default=224)
    parser.add_argument("--test_batch_size", type=int, default=256)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output_dir", type=Path, default=Path("raw_clip_results"))
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.test_batch_size <= 0 or args.workers < 0:
        parser.error("--test_batch_size must be positive and --workers >= 0.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    clip_model = load_frozen_clip(args.backbone, device)
    print(
        f"[CLIP] {args.backbone} original weights, dtype={clip_model.dtype}, "
        f"device={device}; prompts=off, training=off"
    )

    payload = {
        "backbone": args.backbone,
        "weights": "OpenAI CLIP (no fine-tuning)",
        "prompts": False,
        "training": False,
        "dataset": args.dataset,
        "image_size": args.max_size,
        "preprocessing": "Resize(max_size, max_size) + CLIP mean/std",
        "dtype": str(clip_model.dtype),
        "device": str(device),
        "fine_grained": evaluate_fine_grained(clip_model, args, device),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / (
        f"raw_clip_{args.backbone.replace('/', '').replace('-', '').lower()}"
        f"_{args.dataset}_fg.json"
    )
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Results: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
