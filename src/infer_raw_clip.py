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


def fine_grained_accuracy(
    query_features,
    gallery_features,
    query_categories,
    gallery_categories,
    query_instances,
    gallery_instances,
):
    """Micro Acc@1/Acc@5 with a per-category exact-instance gallery."""
    query_features = F.normalize(query_features.float().cpu(), dim=-1)
    gallery_features = F.normalize(gallery_features.float().cpu(), dim=-1)
    query_categories = query_categories.long().cpu()
    gallery_categories = gallery_categories.long().cpu()
    query_instances = query_instances.long().cpu()
    gallery_instances = gallery_instances.long().cpu()

    top1 = 0
    top5 = 0
    query_count = 0
    for category in torch.unique(query_categories, sorted=True):
        query_mask = query_categories.eq(category)
        gallery_mask = gallery_categories.eq(category)
        current_queries = query_features[query_mask]
        current_gallery = gallery_features[gallery_mask]
        current_targets = query_instances[query_mask]
        current_gallery_ids = gallery_instances[gallery_mask]
        if len(current_gallery) != 100:
            raise RuntimeError(
                f"Category {int(category)} has {len(current_gallery)} gallery "
                "photos; expected exactly 100."
            )
        if len(torch.unique(current_gallery_ids)) != len(current_gallery_ids):
            raise RuntimeError(f"Category {int(category)} has duplicate photo IDs.")

        similarities = current_queries @ current_gallery.t()
        ranking = torch.argsort(
            similarities,
            dim=-1,
            descending=True,
            stable=True,
        )
        retrieved_ids = current_gallery_ids[ranking[:, :5]]
        matches = retrieved_ids.eq(current_targets[:, None])
        top1 += int(matches[:, 0].sum().item())
        top5 += int(matches.any(dim=-1).sum().item())
        query_count += len(current_queries)

    if query_count == 0:
        raise RuntimeError("Fine-grained validation contains no sketch queries.")
    return (
        torch.tensor(top1 / query_count, dtype=torch.float32),
        torch.tensor(top5 / query_count, dtype=torch.float32),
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


def evaluate_fine_grained(clip_model, args, device):
    index = FineGrainedIndex(
        args.root, args.dataset, validate_counts=args.validate_counts
    )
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
    acc1, acc5 = fine_grained_accuracy(
        sketch_features,
        photo_features,
        sketch_categories,
        photo_categories,
        sketch_instances,
        photo_instances,
    )
    print(f"[fine-grained] Acc@1: {acc1.item():.4f}, Acc@5: {acc5.item():.4f}")
    return {
        "root": str(Path(args.root).resolve()),
        "unseen_classes": index.unseen_categories,
        "queries": len(sketch_features),
        "gallery": len(photo_features),
        "gallery_per_query": 100,
        "acc1": acc1.item(),
        "acc5": acc5.item(),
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
