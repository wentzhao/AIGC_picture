import csv
import json
from pathlib import Path


MANIFEST_FIELDS = ("sample_id", "path", "label", "category", "source", "domain", "group_id", "split")
PREDICTION_FIELDS = (*MANIFEST_FIELDS, "method", "score", "threshold", "prediction", "status", "seconds", "error")


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def validate_output_path(path):
    path = path.resolve()
    data_input = Path(__file__).resolve().parents[1] / "train"
    if path.is_relative_to(data_input.resolve()):
        raise ValueError(f"Outputs cannot be written inside the input directory: {path}")
    return path


def new_output_dir(path):
    path = validate_output_path(path)
    path.mkdir(parents=True, exist_ok=False)
    return path


def read_manifest(path, root, expected_split=None):
    rows = []
    seen_ids = set()
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        headings = reader.fieldnames or []
        if not set(MANIFEST_FIELDS).issubset(headings) or len(set(headings)) != len(headings):
            raise ValueError(f"Invalid manifest headings in {path}; expected {', '.join(MANIFEST_FIELDS)}")
        for line, values in enumerate(reader, start=2):
            row = {name: (values[name] or "").strip() for name in MANIFEST_FIELDS}
            if not all(row.values()) or None in values:
                raise ValueError(f"{path}:{line}: missing or extra field")
            if row["label"] not in ("0", "1"):
                raise ValueError(f"{path}:{line}: label must be 0 or 1")
            row["label"] = int(row["label"])
            if row["sample_id"] in seen_ids:
                raise ValueError(f"{path}:{line}: repeated sample_id {row['sample_id']}")
            if expected_split and row["split"] != expected_split:
                raise ValueError(f"{path}:{line}: expected split={expected_split}; got {row['split']}")
            relative = Path(row["path"])
            if relative.anchor or not (root / relative).resolve().is_relative_to(root):
                raise ValueError(f"{path}:{line}: image path must be relative to {root}")
            seen_ids.add(row["sample_id"])
            rows.append(row)
    if not rows:
        raise ValueError(f"Empty manifest: {path}")
    return rows


def check_splits(splits, root):
    for field in ("sample_id", "group_id", "path"):
        partitions = {}
        for split, rows in splits.items():
            for row in rows:
                value = row[field]
                if field == "path":
                    value = (root / value).resolve()
                previous = partitions.setdefault(value, split)
                if previous != split:
                    raise ValueError(f"{field} {value!s} overlaps between {previous} and {split}")


if __name__ == "__main__":
    import argparse
    import sys

    parser = argparse.ArgumentParser(description="Resolve an output path outside the project's input directory.")
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    try:
        print(validate_output_path(args.path))
    except (OSError, ValueError) as error:
        sys.exit(str(error))
