import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from PIL import Image
from torch.nn import functional as F

from src.data_config import UNSEEN_CLASSES
from src.dataset_fg import FineGrainedIndex, FineGrainedValidDataset
from src.infer_raw_clip import encode_images, fine_grained_accuracy


def _fg_fixture():
    """Two categories x 100 photos with orthogonal one-hot photo features."""
    gallery = torch.eye(200)
    gallery_categories = torch.arange(200) // 100
    gallery_instances = torch.arange(200) % 100
    return gallery, gallery_categories, gallery_instances


class FineGrainedAccuracyTests(unittest.TestCase):
    def test_exact_match_inside_category(self):
        gallery, categories, instances = _fg_fixture()
        queries = gallery[[3, 150]].clone()
        acc1, acc5 = fine_grained_accuracy(
            queries, gallery,
            torch.tensor([0, 1]), categories,
            torch.tensor([3, 50]), instances,
        )
        self.assertEqual(acc1.item(), 1.0)
        self.assertEqual(acc5.item(), 1.0)

    def test_rank_two_counts_for_acc5_only(self):
        gallery, categories, instances = _fg_fixture()
        query = 0.9 * gallery[0] + 0.5 * gallery[7]
        acc1, acc5 = fine_grained_accuracy(
            query[None], gallery,
            torch.tensor([0]), categories,
            torch.tensor([7]), instances,
        )
        self.assertEqual(acc1.item(), 0.0)
        self.assertEqual(acc5.item(), 1.0)

    def test_other_categories_are_not_in_the_gallery(self):
        gallery, categories, instances = _fg_fixture()
        # The query is identical to photo 105 (category 1, instance 5), but it
        # belongs to category 0, so only category-0 photos may be retrieved.
        query = gallery[105] + 0.1 * gallery[5]
        acc1, _ = fine_grained_accuracy(
            query[None], gallery,
            torch.tensor([0]), categories,
            torch.tensor([5]), instances,
        )
        self.assertEqual(acc1.item(), 1.0)

    def test_requires_full_100_photo_gallery(self):
        gallery, categories, instances = _fg_fixture()
        with self.assertRaises(RuntimeError):
            fine_grained_accuracy(
                gallery[:1], gallery[:99],
                torch.tensor([0]), categories[:99],
                torch.tensor([0]), instances[:99],
            )


def _write_image(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (4, 4), "white").save(path)


class FineGrainedIndexTests(unittest.TestCase):
    def _make_root(self, directory, extra_photo=None):
        root = Path(directory)
        for category in UNSEEN_CLASSES["sketchy_2"] + ["airplane"]:
            for photo_id in ("n01_1", "n01_2"):
                _write_image(root / "photo" / category / f"{photo_id}.jpg")
            _write_image(root / "sketch" / category / "n01_2-1.png")
            _write_image(root / "sketch" / category / "n01_2-2.png")
            _write_image(root / "sketch" / category / "n01_1-1.png")
        if extra_photo:
            _write_image(root / "photo" / "bat" / extra_photo)
        return root

    def test_unseen_split_and_exact_instance_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            index = FineGrainedIndex(self._make_root(directory))
            self.assertEqual(index.unseen_categories, sorted(UNSEEN_CLASSES["sketchy_2"]))
            self.assertEqual(index.seen_categories, ["airplane"])

            args = SimpleNamespace(max_size=8)
            sketches = FineGrainedValidDataset(args, index, "sketch")
            photos = FineGrainedValidDataset(args, index, "photo")
            self.assertEqual(len(sketches), 21 * 3)
            self.assertEqual(len(photos), 21 * 2)
            # Sorted sketches: n01_1-1, n01_2-1, n01_2-2 -> photos n01_1, n01_2.
            self.assertEqual(sketches.instance_ids[:3], [0, 1, 1])
            self.assertEqual(photos.instance_ids[:2], [0, 1])
            image, category, instance = sketches[0]
            self.assertEqual(tuple(image.shape), (3, 8, 8))
            self.assertEqual((category, instance), (0, 0))

    def test_extended_photos_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self._make_root(directory, extra_photo="ext_1.jpg")
            with self.assertRaises(RuntimeError):
                FineGrainedIndex(root)


class _FakeCLIP(torch.nn.Module):
    dtype = torch.float32

    def __init__(self):
        super().__init__()
        self.visual = torch.nn.Flatten()


class EncodeImagesTests(unittest.TestCase):
    def test_features_are_normalized_and_metadata_kept(self):
        images = torch.rand(5, 2, 2) + 0.1
        loader = [
            (images[:3], torch.tensor([0, 0, 1]), torch.tensor([4, 5, 6])),
            (images[3:], torch.tensor([1, 2]), torch.tensor([7, 8])),
        ]
        features, labels, instances = encode_images(
            _FakeCLIP(), loader, torch.device("cpu"), "fake"
        )
        self.assertEqual(features.shape, (5, 4))
        torch.testing.assert_close(features.norm(dim=-1), torch.ones(5))
        self.assertEqual(labels.tolist(), [0, 0, 1, 1, 2])
        self.assertEqual(instances.tolist(), [4, 5, 6, 7, 8])


CLIP_CACHE = os.path.expanduser("~/.cache/clip/ViT-B-32.pt")


@unittest.skipUnless(os.path.isfile(CLIP_CACHE), "ViT-B/32 weights not cached")
class OriginalWeightsTests(unittest.TestCase):
    def test_prompt_free_visual_matches_encode_image_and_is_frozen(self):
        from src.infer_raw_clip import load_frozen_clip

        model = load_frozen_clip("ViT-B/32", torch.device("cpu"))
        self.assertFalse(any(p.requires_grad for p in model.parameters()))
        images = torch.randn(2, 3, 224, 224)
        features, = encode_images(
            model, [(images,)], torch.device("cpu"), "clip"
        )
        reference = F.normalize(model.encode_image(images).float(), dim=-1)
        torch.testing.assert_close(features, reference)
        self.assertEqual(features.shape, (2, 512))


if __name__ == "__main__":
    unittest.main()
