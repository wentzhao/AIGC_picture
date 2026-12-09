import argparse
import csv
import hashlib
import random
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

from detection_data import MANIFEST_FIELDS, new_output_dir, write_csv, write_json


LABEL_DIRS = {"0_real": 0, "1_fake": 1}
IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}


def inspect_image(path):
    try:
        with Image.open(path) as image:
            pixels = image.convert("RGB")
            # Identify renamed or losslessly re-encoded copies before splitting.
            fingerprint = (pixels.size, hashlib.sha256(pixels.tobytes()).digest())
            return fingerprint, image.format, pixels.size, ""
    except (OSError, ValueError, Image.DecompressionBombError) as error:
        return None, None, None, str(error)


def candidates(data, root, source, domain):
    rows = []
    for category in sorted(path for path in data.iterdir() if path.is_dir()):
        for directory, label in LABEL_DIRS.items():
            class_dir = category / directory
            if not class_dir.is_dir():
                raise ValueError(f"Missing expected label directory: {class_dir}")
            for image in sorted(class_dir.iterdir()):
                if not image.is_file() or image.suffix.lower() not in IMAGE_EXTENSIONS:
                    continue
                relative_path = image.resolve().relative_to(root).as_posix()
                sample_id = f"{source}:{image.relative_to(data).as_posix()}"
                rows.append({
                    "sample_id": sample_id, "path": relative_path, "label": label, "category": category.name,
                    "source": source, "domain": domain, "group_id": sample_id,
                })
    if not rows:
        raise ValueError(f"No supported image files under {data}")
    return rows


def read_group_map(path, root, rows):
    known_paths = {(root / row["path"]).resolve(): row["path"] for row in rows}
    group_map = {}
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        fields = reader.fieldnames or []
        if not {"path", "group_id"}.issubset(fields) or len(fields) != len(set(fields)):
            raise ValueError(f"{path}: expected unique columns including path and group_id")
        for line, values in enumerate(reader, start=2):
            relative = Path((values["path"] or "").strip())
            group_id = (values["group_id"] or "").strip()
            candidate = known_paths.get((root / relative).resolve()) if not relative.anchor else None
            if candidate is None or not group_id or None in values:
                raise ValueError(f"{path}:{line}: expected a candidate path relative to {root} and a non-empty group_id")
            if candidate in group_map:
                raise ValueError(f"{path}:{line}: repeated group mapping for {candidate}")
            group_map[candidate] = group_id
    return group_map


def audit(rows, root, workers, group_map):
    groups = defaultdict(list)
    excluded = []
    distribution = Counter()
    with ThreadPoolExecutor(max_workers=workers) as executor:
        inspected = executor.map(inspect_image, (root / row["path"] for row in rows))
        for index, (row, (fingerprint, encoding, size, error)) in enumerate(zip(rows, inspected), start=1):
            if error:
                excluded.append({**row, "reason": "decode_error", "detail": error})
            else:
                groups[fingerprint].append(row)
                distribution[(row["category"], row["label"], encoding, *size)] += 1
            if index % 1000 == 0:
                print(f"Decoded or rejected {index}/{len(rows)} candidates", flush=True)

    available = []
    for copies in groups.values():
        if len({row["label"] for row in copies}) != 1:
            excluded.extend({**row, "reason": "conflicting_labels", "detail": "same decoded RGB pixels"}
                            for row in copies)
            continue
        canonical, *duplicates = copies
        verified_groups = {group_map[row["path"]] for row in copies if row["path"] in group_map}
        if len(verified_groups) > 1:
            raise ValueError(
                f"Conflicting verified groups for identical pixels at {canonical['path']}: {sorted(verified_groups)}"
            )
        if verified_groups:
            canonical = {**canonical, "group_id": verified_groups.pop()}
        available.append(canonical)
        excluded.extend({**row, "reason": "exact_duplicate", "detail": canonical["sample_id"]} for row in duplicates)
    dimensions = [
        {"category": category, "label": label, "format": encoding, "width": width, "height": height, "count": count}
        for (category, label, encoding, width, height), count in sorted(distribution.items())
    ]
    return available, excluded, dimensions


def split_images(available, fraction, cap, seed):
    strata = defaultdict(list)
    for row in available:
        strata[(row["category"], row["label"])].append(row)
    rng = random.Random(seed)
    train, validation = [], []
    for _, rows in sorted(strata.items()):
        rng.shuffle(rows)
        if cap is not None:
            rows = rows[:cap]
        n_validation = min(len(rows) - 1, max(1, round(len(rows) * fraction)))
        validation.extend({**row, "split": "validation"} for row in rows[:n_validation])
        train.extend({**row, "split": "train"} for row in rows[n_validation:])
    return train, validation


def validation_delta(strata, targets, assigned):
    remaining = {key: targets[key] - assigned[key] for key in strata}
    return sum(abs(remaining[key] - n) - abs(remaining[key]) for key, n in strata.items())


def validation_seeds(selected, targets):
    best = {}
    unassigned = Counter()
    for index, (_, strata, labels) in enumerate(selected):
        candidate = (validation_delta(strata, targets, unassigned), index)
        if labels not in best or candidate < best[labels]:
            best[labels] = candidate

    # One mixed group or a pair of single-label groups can cover both validation labels.
    options = []
    if (0, 1) in best:
        cost, index = best[(0, 1)]
        options.append((cost, (index,)))
    if (0,) in best and (1,) in best:
        real_cost, real = best[(0,)]
        fake_cost, fake = best[(1,)]
        options.append((real_cost + fake_cost, (real, fake)))
    return set(min(options)[1])


def split_groups(available, fraction, cap, seed):
    by_group = defaultdict(list)
    for row in available:
        by_group[row["group_id"]].append(row)
    if len(by_group) == len(available):
        return split_images(available, fraction, cap, seed)

    groups = list(by_group.values())
    random.Random(seed).shuffle(groups)
    groups.sort(key=len, reverse=True)
    selected = []
    counts = Counter()
    for rows in groups:
        strata = Counter((row["category"], row["label"]) for row in rows)
        if cap is not None and any(counts[key] + n > cap for key, n in strata.items()):
            continue
        counts.update(strata)
        labels = tuple(sorted({label for _, label in strata}))
        selected.append((rows, strata, labels))

    training_groups = Counter(label for _, _, labels in selected for label in labels)
    if any(training_groups[label] < 2 for label in (0, 1)):
        raise ValueError("Each label must occur in at least two selected groups to split it across training and validation")
    targets = {key: min(n - 1, max(1, round(n * fraction))) for key, n in counts.items()}
    validation_indices = validation_seeds(selected, targets)
    validation_counts = Counter()
    for index in validation_indices:
        _, strata, labels = selected[index]
        validation_counts.update(strata)
        training_groups.subtract(labels)

    for index, (_, strata, labels) in enumerate(selected):
        if index in validation_indices or any(training_groups[label] == 1 for label in labels):
            continue
        if validation_delta(strata, targets, validation_counts) <= 0:
            validation_indices.add(index)
            validation_counts.update(strata)
            training_groups.subtract(labels)

    partitions = {"train": [], "validation": []}
    for index, (rows, _, _) in enumerate(selected):
        name = "validation" if index in validation_indices else "train"
        partitions[name].extend({**row, "split": name} for row in rows)
    return partitions["train"], partitions["validation"]


def main():
    parser = argparse.ArgumentParser(description="Audit and split a read-only category/0_real,1_fake image tree.")
    for arg in ("input-dir", "data-root", "output-dir"):
        parser.add_argument(f"--{arg}", required=True, type=Path)
    parser.add_argument("--source", required=True, help="Researcher-supplied source identifier")
    parser.add_argument("--domain", required=True, help="Researcher-supplied generator domain")
    parser.add_argument("--validation-fraction", type=float, default=0.15)
    parser.add_argument("--max-per-stratum", type=int)
    parser.add_argument("--group-map", type=Path, help="Verified CSV with path and group_id columns")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if not 0 < args.validation_fraction < 1 or args.workers < 1:
        parser.error("Expected 0 < --validation-fraction < 1 and --workers >= 1")
    if args.max_per_stratum is not None and args.max_per_stratum < 2:
        parser.error("--max-per-stratum must be at least 2 for a train/validation split")
    if not args.source.strip() or not args.domain.strip():
        parser.error("--source and --domain cannot be blank")
    data = args.input_dir.resolve()
    root = args.data_root.resolve()
    output = args.output_dir.resolve()
    if not data.is_relative_to(root):
        parser.error("--input-dir must be inside --data-root")
    if output.is_relative_to(data):
        parser.error("--output-dir must be outside --input-dir")
    rows = candidates(data, root, args.source.strip(), args.domain.strip())
    group_map = read_group_map(args.group_map, root, rows) if args.group_map else {}
    for row in rows:
        row["group_id"] = group_map.get(row["path"], row["group_id"])
    available, excluded, dimensions = audit(rows, root, args.workers, group_map)
    train, validation = split_groups(available, args.validation_fraction, args.max_per_stratum, args.seed)
    if any({row["label"] for row in split} != {0, 1} for split in (train, validation)):
        raise ValueError("Both labels are required in each split; check the decoded candidates and sampling limit")
    output = new_output_dir(output)
    write_csv(output / "train.csv", MANIFEST_FIELDS, train)
    write_csv(output / "validation.csv", MANIFEST_FIELDS, validation)
    write_csv(output / "excluded.csv", (*MANIFEST_FIELDS[:-1], "reason", "detail"), excluded)
    counts = Counter((row["split"], row["category"], row["label"]) for row in train + validation)
    write_json(output / "audit.json", {
        "command": [sys.executable, *sys.argv], "input": str(data), "data_root": str(root),
        "source": args.source, "domain": args.domain, "seed": args.seed, "candidate_images": len(rows),
        "available_images": len(available), "selected_images": len(train) + len(validation),
        "group_map": str(args.group_map.resolve()) if args.group_map else None,
        "mapped_candidates": len(group_map),
        "excluded_by_reason": dict(Counter(row["reason"] for row in excluded)), "decoded_distribution": dimensions,
        "split_counts": [
            {"split": split, "category": category, "label": label, "count": count}
            for (split, category, label), count in sorted(counts.items())
        ],
        "group_basis": "Verified groups supplied for mapped images; remaining images have per-file group IDs"
        if group_map else "Decoded RGB exact duplicates; remaining images have per-file group IDs",
    })
    print(f"Audited {len(rows)} images; training {len(train)}, validation {len(validation)}, excluded {len(excluded)}.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        sys.exit(str(error))
