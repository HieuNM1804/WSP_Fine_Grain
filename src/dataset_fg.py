"""Exact sketch-photo pairing and evaluation data for Sketchy Basic."""

from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from src.data_config import UNSEEN_CLASSES


CLIP_MEAN = [0.48145466, 0.4578275, 0.40821073]
CLIP_STD = [0.26862954, 0.26130258, 0.27577711]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
EXPECTED_COUNTS = {
    "categories": 125,
    "photos": 12_500,
    "sketches": 70_281,
    "seen_photos": 10_400,
    "seen_sketches": 57_587,
    "unseen_photos": 2_100,
    "unseen_sketches": 12_694,
}


def normal_transform(size=224):
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=CLIP_MEAN, std=CLIP_STD),
    ])


def load_image(path):
    with Image.open(path) as image:
        return image.convert("RGB")


def photo_id_from_sketch(path):
    """Return the paired photo ID from `<photo-id>-<sketch-id>` filenames."""
    stem = Path(path).stem
    if "-" not in stem:
        raise ValueError(f"Invalid fine-grained sketch filename: {path}")
    photo_id, sketch_id = stem.rsplit("-", 1)
    if not photo_id or not sketch_id:
        raise ValueError(f"Invalid fine-grained sketch filename: {path}")
    return photo_id


def _image_files(directory):
    return sorted(
        str(path)
        for path in Path(directory).iterdir()
        if path.is_file()
        and not path.name.startswith(".")
        and path.suffix.lower() in IMAGE_EXTENSIONS
    )


class FineGrainedIndex:
    """Validated exact sketch-photo associations for the Sketchy Basic set."""

    def __init__(self, root, dataset="sketchy_2", validate_counts=False):
        if dataset != "sketchy_2":
            raise ValueError(
                "Fine-grained ZS-SBIR currently supports only --dataset sketchy_2."
            )

        self.root = Path(root).resolve()
        self.sketch_root = self.root / "sketch"
        self.photo_root = self.root / "photo"
        if not self.sketch_root.is_dir() or not self.photo_root.is_dir():
            raise FileNotFoundError(
                f"{self.root} must directly contain sketch/ and photo/."
            )

        sketch_categories = {
            path.name
            for path in self.sketch_root.iterdir()
            if path.is_dir() and not path.name.startswith(".")
        }
        photo_categories = {
            path.name
            for path in self.photo_root.iterdir()
            if path.is_dir() and not path.name.startswith(".")
        }
        if sketch_categories != photo_categories:
            missing_sketch = sorted(photo_categories - sketch_categories)
            missing_photo = sorted(sketch_categories - photo_categories)
            raise RuntimeError(
                "Sketch/photo category mismatch: "
                f"missing_sketch={missing_sketch}, missing_photo={missing_photo}."
            )

        self.categories = sorted(sketch_categories)
        unseen = set(UNSEEN_CLASSES[dataset])
        if not unseen.issubset(sketch_categories):
            missing = sorted(unseen - sketch_categories)
            raise RuntimeError(f"Missing unseen categories: {missing}")
        self.unseen_categories = sorted(unseen)
        self.seen_categories = sorted(sketch_categories - unseen)

        self.photos_by_category = {}
        self.sketches_by_category = {}
        self.photo_by_key = {}
        self.sketch_to_photo = {}

        for category in self.categories:
            photo_paths = _image_files(self.photo_root / category)
            sketch_paths = _image_files(self.sketch_root / category)
            if any(Path(path).stem.startswith("ext_") for path in photo_paths):
                raise RuntimeError(
                    f"Extended photos are not valid for FG-SBIR: {category}."
                )

            photo_ids = [Path(path).stem for path in photo_paths]
            if len(photo_ids) != len(set(photo_ids)):
                raise RuntimeError(f"Duplicate photo IDs in category {category}.")
            by_id = dict(zip(photo_ids, photo_paths))
            self.photos_by_category[category] = photo_paths
            self.sketches_by_category[category] = sketch_paths
            for photo_id, path in by_id.items():
                self.photo_by_key[(category, photo_id)] = path

            for sketch_path in sketch_paths:
                photo_id = photo_id_from_sketch(sketch_path)
                key = (category, photo_id)
                if key not in self.photo_by_key:
                    raise RuntimeError(
                        f"Sketch has no exact paired photo: {sketch_path}"
                    )
                self.sketch_to_photo[sketch_path] = self.photo_by_key[key]

        if validate_counts:
            self._validate_official_counts()

    def _validate_official_counts(self):
        photo_count = sum(map(len, self.photos_by_category.values()))
        sketch_count = sum(map(len, self.sketches_by_category.values()))
        seen_photo_count = sum(
            len(self.photos_by_category[c]) for c in self.seen_categories
        )
        seen_sketch_count = sum(
            len(self.sketches_by_category[c]) for c in self.seen_categories
        )
        unseen_photo_count = photo_count - seen_photo_count
        unseen_sketch_count = sketch_count - seen_sketch_count
        actual = {
            "categories": len(self.categories),
            "photos": photo_count,
            "sketches": sketch_count,
            "seen_photos": seen_photo_count,
            "seen_sketches": seen_sketch_count,
            "unseen_photos": unseen_photo_count,
            "unseen_sketches": unseen_sketch_count,
        }
        mismatches = {
            key: (EXPECTED_COUNTS[key], value)
            for key, value in actual.items()
            if value != EXPECTED_COUNTS[key]
        }
        invalid_photo_categories = {
            category: len(paths)
            for category, paths in self.photos_by_category.items()
            if len(paths) != 100
        }
        if mismatches or invalid_photo_categories:
            raise RuntimeError(
                "Dataset is not the expected Sketchy Basic fine-grained set. "
                f"count_mismatches={mismatches}, "
                f"categories_without_100_photos={invalid_photo_categories}."
            )


class FineGrainedValidDataset(torch.utils.data.Dataset):
    """Unseen sketches or photos with (category id, exact photo instance id)."""

    def __init__(self, args, index, modality):
        if modality not in {"sketch", "photo"}:
            raise ValueError(f"Unsupported modality: {modality}")
        self.max_size = args.max_size
        self.transform = normal_transform(self.max_size)
        self.modality = modality
        self.paths = []
        self.category_ids = []
        self.instance_ids = []

        for category_id, category in enumerate(index.unseen_categories):
            photo_ids = {
                Path(path).stem: instance_id
                for instance_id, path in enumerate(
                    index.photos_by_category[category]
                )
            }
            paths = (
                index.sketches_by_category[category]
                if modality == "sketch"
                else index.photos_by_category[category]
            )
            for path in paths:
                photo_id = (
                    photo_id_from_sketch(path)
                    if modality == "sketch"
                    else Path(path).stem
                )
                self.paths.append(path)
                self.category_ids.append(category_id)
                self.instance_ids.append(photo_ids[photo_id])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        image = self.transform(load_image(self.paths[index]))
        return image, self.category_ids[index], self.instance_ids[index]
