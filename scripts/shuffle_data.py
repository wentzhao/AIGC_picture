import argparse
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from sklearn.model_selection import StratifiedGroupKFold

from detection_data import MANIFEST_FIELDS, check_splits, new_output_dir, read_manifest, write_csv, write_json
from prepare_data import IMAGE_EXTENSIONS, inspect_image


def archived_rows(manifests, root, archive):
    rows = [row for manifest in manifests for row in read_manifest(manifest, root)]
    if len({row["sample_id"] for row in rows}) != len(rows):
        raise ValueError("Source manifests contain repeated sample IDs")
    public_ids = {row["sample_id"] for row in rows if not (root / row["path"]).resolve().is_relative_to(archive)}
    archived = {}
    for file in archive.rglob("*"):
        if file.stem in public_ids and file.suffix.lower() in IMAGE_EXTENSIONS and file.is_file():
            if file.stem in archived:
                raise ValueError(f"Multiple archive files for {file.stem}")
            archived[file.stem] = file

    seen = set()
    for row in rows:
        path = (root / row["path"]).resolve()
        if not path.is_relative_to(archive):
            if row["sample_id"] not in archived:
                raise ValueError(f"No archive file for {row['sample_id']}")
            path = archived[row["sample_id"]].resolve()
        if not path.is_relative_to(archive) or not path.is_file() or path in seen:
            raise ValueError(f"Invalid or repeated archive path: {path}")
        seen.add(path)
        row["path"] = path.relative_to(root).as_posix()
    return rows


def audit_images(rows, root, workers):
    fingerprints = defaultdict(list)
    exclusions = []
    parents = {row["group_id"]: row["group_id"] for row in rows}

    def representative(group):
        while parents[group] != group:
            parents[group] = parents[parents[group]]
            group = parents[group]
        return group

    with ThreadPoolExecutor(max_workers=workers) as executor:
        images = executor.map(inspect_image, (root / row["path"] for row in rows))
        for index, (row, (fingerprint, _, _, error)) in enumerate(zip(rows, images), start=1):
            if error:
                exclusions.append({**row, "reason": "decode_error", "detail": error})
            else:
                fingerprints[fingerprint].append(row)
            if index % 2000 == 0:
                print(f"Inspected {index}/{len(rows)} images", flush=True)

    kept = []
    for copies in fingerprints.values():
        canonical, *duplicates = copies
        group = representative(canonical["group_id"])
        for row in duplicates:
            parents[representative(row["group_id"])] = group
        if len({row["label"] for row in copies}) > 1:
            exclusions.extend({**row, "reason": "conflicting_labels", "detail": canonical["sample_id"]}
                              for row in copies)
        else:
            kept.append(canonical)
            exclusions.extend({**row, "reason": "exact_duplicate", "detail": canonical["sample_id"]}
                              for row in duplicates)
    return [{**row, "group_id": representative(row["group_id"])} for row in kept], exclusions


def shuffle_splits(rows, seed):
    strata = [(row["domain"], row["label"]) for row in rows]
    stratum_ids = {key: index for index, key in enumerate(sorted(set(strata)))}
    labels = [stratum_ids[key] for key in strata]
    groups = [row["group_id"] for row in rows]
    # One fold each for validation and test, eight for training. A source group stays in one fold.
    folds = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=seed)
    splits = {name: [] for name in ("train", "validation", "test")}
    for index, (_, held_out) in enumerate(folds.split(rows, labels, groups)):
        name = ("validation", "test")[index] if index < 2 else "train"
        splits[name].extend({**rows[row_index], "split": name} for row_index in held_out)
    return splits


def main():
    parser = argparse.ArgumentParser(description="Shuffle archived images by source group into an 80/10/10 split.")
    for name in ("data-root", "archive-dir", "output-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--manifests", type=Path, nargs="+", required=True)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    root, archive = args.data_root.resolve(), args.archive_dir.resolve()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if not archive.is_relative_to(root) or args.output_dir.resolve().is_relative_to(archive):
        parser.error("The archive must be inside --data-root and outputs must be outside the archive")

    rows = archived_rows(args.manifests, root, archive)
    kept, exclusions = audit_images(rows, root, args.workers)
    splits = shuffle_splits(kept, args.seed)
    check_splits(splits, root)
    if any({row["label"] for row in rows} != {0, 1} for rows in splits.values()):
        raise ValueError("Each split requires both image labels")
    output = new_output_dir(args.output_dir)
    for name, partition in splits.items():
        write_csv(output / f"{name}.csv", MANIFEST_FIELDS, partition)
        print(f"{name}: {len(partition)} images", flush=True)
    write_csv(output / "excluded.csv", (*MANIFEST_FIELDS, "reason", "detail"), exclusions)
    write_json(output / "split.json", {
        "command": [sys.executable, *sys.argv], "seed": args.seed, "candidates": len(rows),
        "exclusions": Counter(row["reason"] for row in exclusions),
        "splits": {name: {"images": len(partition), "groups": len({row["group_id"] for row in partition}),
                          "labels": Counter(row["label"] for row in partition),
                          "domains": Counter(row["domain"] for row in partition)}
                   for name, partition in splits.items()},
    })


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        sys.exit(str(error))
