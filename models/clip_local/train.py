import argparse
import os
import platform
import subprocess
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from time import perf_counter

MODEL_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = MODEL_DIR.parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import numpy as np
import PIL
import sklearn
import torch
import torchvision
from PIL import Image

from scripts.detection_data import (
    MANIFEST_FIELDS, PREDICTION_FIELDS, check_splits, new_output_dir, read_manifest, write_csv, write_json,
)
from scripts.detection_images import AUGMENTATION, augment_image
from scripts.detection_metrics import prediction_row, select_threshold, summarize
from models.clip_local.detection_model import (
    BACKBONE_NAME, BACKBONE_PATH, CLIP_PREPROCESS, LABELS, LOCAL_PREPROCESS,
    feature_batches, head_scores, open_backbone, project_head, select_device,
)


def training_transform(seed, data_root):
    def transform(image, path):
        return augment_image(image, path.relative_to(data_root), seed)

    return transform


def extract(name, rows, root, backbone, device, args):
    paths = [root / row["path"] for row in rows]
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    inputs = None
    times = []
    transform = training_transform(args.seed, root) if name == "train" else None
    for offset, entries, batch, batch_seconds in feature_batches(
            backbone, paths, device, args.batch_size, image_transform=transform, local_patches=True,
            image_view=args.image_view):
        for _, seconds, error in entries:
            if error:
                raise ValueError(f"{name} image failed; correct the manifest before training: {error}")
            times.append(seconds + batch_seconds)
        if not torch.isfinite(batch[0]).all().item():
            raise ValueError(f"{name} contains non-finite CLIP features starting at row {offset + 1}")
        if inputs is None:
            inputs = tuple(torch.empty((len(rows), *tensor.shape[1:]), dtype=tensor.dtype) for tensor in batch)
        for storage, tensor in zip(inputs, batch):
            storage[offset:offset + len(tensor)] = tensor
        if offset == 0 or (offset // args.batch_size + 1) % 100 == 0:
            print(f"{name}: {offset + len(entries)}/{len(rows)} images in {perf_counter() - start:.2f} s", flush=True)
    elapsed = perf_counter() - start
    metrics = {
        "images": len(rows), "seconds": elapsed, "images_per_second": len(rows) / elapsed,
        "peak_allocated_mib": torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None,
        "feature_bytes": sum(tensor.numel() * tensor.element_size() for tensor in inputs),
    }
    print(f"{name}: {metrics}", flush=True)
    return inputs, times, metrics


def fit_head(inputs, rows, args, device):
    torch.manual_seed(args.seed)
    random_order = torch.Generator().manual_seed(args.seed)
    head = project_head(args.architecture, args.image_view).to(device)
    initial = {name: param.detach().clone() for name, param in head.named_parameters()}
    optimizer = torch.optim.Adam(head.parameters(), lr=0.001)
    target = torch.tensor([row["label"] for row in rows], dtype=torch.float32)
    uses = torch.zeros(len(rows), dtype=torch.long)
    losses = []
    steps = 0
    batches_per_epoch = (len(rows) + args.head_batch_size - 1) // args.head_batch_size
    step_limit = args.epochs * batches_per_epoch
    while steps < step_limit:
        total_loss = 0.0
        draws = 0
        for indices in torch.randperm(len(rows), generator=random_order).split(args.head_batch_size):
            optimizer.zero_grad()
            logits = head(*(tensor[indices].to(device) for tensor in inputs)).flatten()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, target[indices].to(device))
            if not torch.isfinite(loss).item():
                raise ValueError("Classifier loss became non-finite")
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(indices)
            uses[indices] += 1
            draws += len(indices)
            steps += 1
            if steps == step_limit:
                break
        losses.append(total_loss / draws)
        print(f"Classifier: step {steps}/{step_limit}; mean loss {losses[-1]:.6f}", flush=True)
    updated_weights = {
        name for name, param in head.named_parameters() if name.endswith("weight") and not torch.equal(initial[name], param)
    }
    if "classifier.weight" not in updated_weights or not any(name.startswith("local.") for name in updated_weights):
        raise ValueError("Optimizer did not update the classifier and local feature weights")
    if not all(torch.isfinite(param).all().item() for param in head.parameters()):
        raise ValueError("Classifier optimizer produced non-finite parameters")
    return head.eval(), losses, uses.tolist(), steps


def training_counts(rows, uses):
    totals = Counter()
    seen = Counter()
    draws = Counter()
    for row, count in zip(rows, uses):
        key = (row["source"], row["category"], row["label"])
        totals[key] += 1
        seen[key] += count > 0
        draws[key] += count
    counts = []
    for key in sorted(totals):
        source, category, label = key
        counts.append({
            "source": source, "category": category, "label": label, "manifest_images": totals[key],
            "unique_images_used": seen[key], "training_draws": draws[key],
        })
    return counts


def split_scores(head, inputs, batch_size):
    scores = []
    for start in range(0, len(inputs[0]), batch_size):
        scores.extend(head_scores(head, tuple(tensor[start:start + batch_size] for tensor in inputs)))
    return scores


def start_run(args, root, splits, device):
    check_splits(splits, root)
    for name, rows in splits.items():
        if {row["label"] for row in rows} != {0, 1}:
            raise ValueError(f"{name} requires both labels")

    run = new_output_dir(args.run_dir)
    for name, rows in splits.items():
        write_csv(run / f"{name}.csv", MANIFEST_FIELDS, rows)
    environment = {
        "python": platform.python_version(), "platform": platform.platform(), "processor": platform.processor(),
        "torch": torch.__version__, "torchvision": torchvision.__version__, "torch_cuda": torch.version.cuda,
        "numpy": np.__version__, "scikit_learn": sklearn.__version__, "pillow": PIL.__version__,
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
    }
    write_json(run / "run.json", {
        "cwd": str(Path.cwd()), "command": [sys.executable, *sys.argv], "environment": environment,
        "data_root": str(root),
        "backbone_path": str(args.backbone.resolve()), "seed": args.seed, "device": str(device),
        "feature_batch_size": args.batch_size, "head_batch_size": args.head_batch_size,
        "epochs": args.epochs, "architecture": args.architecture, "image_view": args.image_view,
        "augmentation": AUGMENTATION,
    })
    return run


def finish_run(args, splits, extracted, device, run):
    train_inputs = extracted["train"][0]
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    head, losses, uses, steps = fit_head(train_inputs, splits["train"], args, device)
    head_seconds = perf_counter() - start
    head_peak = torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None
    validation = splits["validation"]
    inputs, times, _ = extracted["validation"]
    scores = split_scores(head, inputs, args.batch_size)
    threshold = select_threshold(validation, scores, args.fpr_limit)
    predictions = [
        prediction_row(row, f"project-{args.architecture}", score, threshold, int(score >= threshold), seconds)
        for row, score, seconds in zip(validation, scores, times)
    ]
    write_csv(run / "validation_predictions.csv", PREDICTION_FIELDS, predictions)

    write_json(run / "training.json", {
        "threshold": threshold, "calibration_split": "validation", "fpr_limit": args.fpr_limit,
        "losses": losses, "head_seconds": head_seconds,
        "head_device": str(device), "head_peak_allocated_mib": head_peak, "optimizer_steps": steps,
        "training_counts": training_counts(splits["train"], uses),
        "extraction": {name: parts[2] for name, parts in extracted.items()}, "validation": summarize(predictions),
    })
    pending_checkpoint = run / "mixed.pt.tmp"
    torch.save({
        "backbone": BACKBONE_NAME, "preprocess": CLIP_PREPROCESS, "labels": LABELS,
        "head": head.cpu().state_dict(), "threshold": threshold, "architecture": args.architecture,
        "image_view": head.image_view,
        "local_preprocess": LOCAL_PREPROCESS,
    }, pending_checkpoint)
    pending_checkpoint.replace(run / "mixed.pt")
    print(f"Project weights: {run / 'mixed.pt'}; threshold: {threshold:.8f}")


def run_training(args, root, splits):
    device = select_device(args.device)
    run = start_run(args, root, splits, device)
    backbone = open_backbone(args.backbone, device)
    extracted = {name: extract(name, rows, root, backbone, device, args) for name, rows in splits.items()}
    del backbone
    finish_run(args, splits, extracted, device, run)


def main():
    parser = argparse.ArgumentParser(description="Train and test the mixed-source detector.")
    parser.add_argument("--split-dir", type=Path, default=PROJECT_ROOT / "manifests",
                        help="Directory with train, validation and test CSVs, default: project manifests")
    parser.add_argument("--run-dir", type=Path, help="New output directory, default: runs/mixed-<timestamp>")
    parser.add_argument("--device", choices=("cpu", "cuda"), help="Default: CUDA if available, otherwise CPU")
    parser.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")

    root = PROJECT_ROOT
    try:
        splits = {name: read_manifest(args.split_dir / f"{name}.csv", root, name)
                  for name in ("train", "validation", "test")}
        check_splits(splits, root)
        for name, rows in splits.items():
            if {row["label"] for row in rows} != {0, 1}:
                raise ValueError(f"{name} requires both labels")
            paths = [(root / row["path"]).resolve() for row in rows]
            if len(set(paths)) != len(paths):
                raise ValueError(f"{name} contains repeated image paths")
            for image in paths:
                if not image.is_file():
                    raise ValueError(f"Invalid {name} image: {image}")

        run = new_output_dir(args.run_dir or root / "runs" / datetime.now().strftime("mixed-%Y%m%d-%H%M%S-%f"))
        test_manifest = run / "test.csv"
        write_csv(test_manifest, MANIFEST_FIELDS, splits.pop("test"))
        args.run_dir = run / "trained"
        args.backbone = BACKBONE_PATH
        args.batch_size = 4
        args.head_batch_size = 64
        args.architecture = "clip-local"
        args.image_view = "native-and-fit224"
        args.seed = 17
        args.fpr_limit = 0.06
        run_training(args, root, splits)

        subprocess.run([
            sys.executable, "-B", "-s", str(MODEL_DIR / "evaluate.py"), "--manifest", str(test_manifest),
            "--checkpoint", str(args.run_dir / "mixed.pt"), "--output-dir", str(run / "test"),
            "--batch-size", str(args.batch_size),
            *(["--device", args.device] if args.device else []),
        ], check=True)
    except subprocess.CalledProcessError as error:
        sys.exit(f"Test scoring exited with code {error.returncode}. Training outputs are in {args.run_dir}")
    except (OSError, RuntimeError, ValueError) as error:
        sys.exit(str(error))


if __name__ == "__main__":
    main()
