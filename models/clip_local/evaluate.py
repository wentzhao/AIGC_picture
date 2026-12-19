import argparse
import json
import math
import os
import sys
from datetime import datetime
from pathlib import Path
from time import perf_counter

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

from scripts.detection_data import PREDICTION_FIELDS, new_output_dir, read_manifest, write_csv, write_json
from scripts.detection_metrics import (
    compare_predictions, diagnostic_changes, prediction_row, read_predictions, select_threshold, summarize,
)
from models.clip_local.detection_model import (
    BACKBONE_PATH, MIXED_CHECKPOINT, feature_batches, head_scores, load_project_head,
    open_backbone, reencode_image, select_device,
)


def clip_batches(args, paths, device, transform):
    head, threshold, architecture = load_project_head(args.checkpoint)
    head.to(device)
    backbone = open_backbone(args.backbone, device)
    for offset, entries, features, seconds in feature_batches(
            backbone, paths, device, args.batch_size, image_transform=transform, local_patches=architecture == "clip-local",
            image_view=head.image_view):
        start = perf_counter()
        scores = head_scores(head, features) if features is not None else []
        score_seconds = (perf_counter() - start) / len(scores) if scores else 0.0
        yield offset, entries, scores, threshold, seconds + score_seconds


def collect_predictions(args, rows, paths, device):
    def transform(image, _path):
        if args.diagnostic_size:
            return reencode_image(image, args.diagnostic_size, args.diagnostic_jpeg_quality)
        return image

    checkpoint = args.checkpoint.resolve()
    method = f"project:{checkpoint.parent.name}/{checkpoint.name}"
    batches = clip_batches(args, paths, device, transform)
    predictions = []
    for offset, entries, scores, threshold, scoring_seconds in batches:
        next_score = iter(scores)
        for row, (_, seconds, error) in zip(rows[offset:offset + len(entries)], entries):
            if error:
                predictions.append(prediction_row(row, method, None, threshold, None, seconds, error))
                continue
            score = next(next_score)
            if not math.isfinite(score):
                predictions.append(prediction_row(row, method, None, threshold, None, seconds + scoring_seconds,
                                                  "Detector returned a non-finite score"))
                continue
            generated = score >= threshold
            predictions.append(prediction_row(row, method, score, threshold, int(generated), seconds + scoring_seconds))
    return predictions


def apply_working_threshold(predictions, threshold):
    updated = []
    for row in predictions:
        prediction = None
        if row["status"] == "ok":
            if row["score"] is None:
                raise ValueError(f"Working threshold requires a score for {row['sample_id']}")
            prediction = int(row["score"] >= threshold)
        updated.append({**row, "threshold": threshold, "prediction": prediction})
    return updated


def main(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate a detector on a CSV manifest or classify one image.")
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--manifest", type=Path)
    inputs.add_argument("--image", type=Path)
    inputs.add_argument("--compare-predictions", nargs="+", type=Path)
    parser.add_argument("--data-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--backbone", type=Path, default=BACKBONE_PATH)
    parser.add_argument("--checkpoint", type=Path, default=MIXED_CHECKPOINT)
    parser.add_argument("--device", choices=("cpu", "cuda"), help="Default: CUDA if available, otherwise CPU")
    parser.add_argument("--batch-size", default=4, type=int)
    parser.add_argument("--output-dir", type=Path, help="New output directory, default for scoring: runs/test-<timestamp>")
    parser.add_argument("--diagnostic-size", type=int)
    parser.add_argument("--diagnostic-jpeg-quality", type=int, default=90)
    parser.add_argument("--reference-predictions", type=Path, help="Original-image predictions for the diagnostic cohort")
    thresholds = parser.add_mutually_exclusive_group()
    thresholds.add_argument("--calibrate-fpr-limit", type=float, help="Fit a working threshold on a development manifest")
    thresholds.add_argument("--working-threshold", type=float, help="Report an already calibrated threshold alongside defaults")
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if args.manifest is None and any(value is not None for value in (
            args.calibrate_fpr_limit, args.working_threshold, args.reference_predictions)):
        parser.error("Threshold calibration, working thresholds and diagnostic comparisons require --manifest")
    if args.calibrate_fpr_limit is not None and (not 0 <= args.calibrate_fpr_limit <= 1 or args.diagnostic_size):
        parser.error("--calibrate-fpr-limit requires original images and a value between 0 and 1")
    if args.working_threshold is not None and not 0 <= args.working_threshold <= math.nextafter(1, math.inf):
        parser.error("--working-threshold must be a valid score threshold")
    if args.reference_predictions and not args.diagnostic_size:
        parser.error("--reference-predictions requires --diagnostic-size")
    if args.compare_predictions:
        if args.output_dir is None or args.bootstrap < 0 or args.seed < 0:
            parser.error("--compare-predictions requires --output-dir and non-negative --bootstrap and --seed")
        result = compare_predictions(args.compare_predictions, args.bootstrap, args.seed)
        output = new_output_dir(args.output_dir)
        write_json(output / "comparison.json", result)
        print(f"Comparison: {output / 'comparison.json'}")
        return
    if args.batch_size < 1 or (args.diagnostic_size is not None and args.diagnostic_size < 1):
        parser.error("Batch size and diagnostic image size must be positive")
    if not 1 <= args.diagnostic_jpeg_quality <= 95:
        parser.error("JPEG quality must be between 1 and 95")
    if not args.checkpoint.is_file():
        raise ValueError(f"Checkpoint file does not exist: {args.checkpoint}")

    device = select_device(args.device)
    if args.image:
        if not args.image.is_file():
            raise ValueError(f"Image file does not exist: {args.image}")
        prediction = collect_predictions(args, [{"path": str(args.image)}], [args.image], device)[0]
        if prediction["status"] != "ok":
            raise ValueError(prediction["error"])
        print(json.dumps(prediction, ensure_ascii=False, allow_nan=False))
        return

    root = args.data_root.resolve()
    split = "development" if args.calibrate_fpr_limit is not None else None
    rows = read_manifest(args.manifest, root, split)
    output = new_output_dir(args.output_dir or PROJECT_ROOT / "runs" / datetime.now().strftime("test-%Y%m%d-%H%M%S-%f"))
    start = perf_counter()
    predictions = collect_predictions(args, rows, [root / row["path"] for row in rows], device)
    elapsed = perf_counter() - start
    write_csv(output / "predictions.csv", PREDICTION_FIELDS, predictions)
    diagnostics = None
    if args.reference_predictions:
        reference = read_predictions(args.reference_predictions)
        diagnostics = {"default_threshold": diagnostic_changes(reference, predictions)}
    threshold = args.working_threshold
    if args.calibrate_fpr_limit is not None:
        valid = [row for row in predictions if row["status"] == "ok"]
        threshold = select_threshold(valid, [row["score"] for row in valid], args.calibrate_fpr_limit)
    working = None
    if threshold is not None:
        working_predictions = apply_working_threshold(predictions, threshold)
        write_csv(output / "working_predictions.csv", PREDICTION_FIELDS, working_predictions)
        working = {"threshold": threshold, **summarize(working_predictions)}
        if args.calibrate_fpr_limit is not None:
            write_json(output / "working_threshold.json", {
                "threshold": threshold, "fpr_limit": args.calibrate_fpr_limit,
                "fpr_unit": "real_group", "comparison": ">=", "method": predictions[0]["method"],
                "valid_images": len(valid), "manifest_images": len(rows),
                "real_groups_scored": working["unique_real_groups_with_predictions"],
                "real_groups_in_manifest": len({row["group_id"] for row in rows if row["label"] == 0}),
                "real_group_fpr": working["unique_real_group_fpr"],
            })
        if diagnostics is not None:
            original = {row["sample_id"]: row for row in apply_working_threshold(reference.values(), threshold)}
            diagnostics["working_threshold"] = diagnostic_changes(original, working_predictions)
    summary = summarize(predictions)
    write_json(output / "metrics.json", {
        "command": [sys.executable, *sys.argv], "cwd": str(Path.cwd()), "device": str(device),
        "manifest": str(args.manifest.resolve()), "checkpoint": str(args.checkpoint.resolve()),
        "method": predictions[0]["method"], "evaluation_seconds_including_load": elapsed,
        "diagnostic": {"size": args.diagnostic_size, "jpeg_quality": args.diagnostic_jpeg_quality}
        if args.diagnostic_size else None,
        "diagnostic_changes": diagnostics, "working_threshold": working,
        **summary,
    })
    errors = sum(row["status"] != "ok" for row in predictions)
    print(f"Scored {len(predictions) - errors}/{len(predictions)} images. Results: {output}")
    if errors == len(predictions):
        raise ValueError("All image predictions failed; see predictions.csv for error details")
    overall = summary["overall"]
    for label, value in (("Accuracy", overall["accuracy"]), ("Recall", overall["recall"]),
                         ("False positive rate", overall["false_positive_rate"]), ("Macro AP", summary["macro_ap"])):
        if value is not None:
            print(f"{label}: {value:.2%}")


if __name__ == "__main__":
    args = sys.argv[1:] or ["--manifest", str(PROJECT_ROOT / "manifests" / "test.csv")]
    try:
        main(args)
    except (OSError, RuntimeError, ValueError) as error:
        sys.exit(str(error))
