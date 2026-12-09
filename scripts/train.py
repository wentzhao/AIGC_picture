import argparse
import platform
import sys
from collections import Counter
from pathlib import Path
from random import Random
from time import perf_counter

import numpy as np
import PIL
import sklearn
import torch
import torchvision
from PIL import Image

from detection_data import (
    MANIFEST_FIELDS, PREDICTION_FIELDS, check_splits, new_output_dir, read_manifest, write_csv, write_json,
)
from detection_metrics import prediction_row, select_threshold, summarize
from detection_model import (
    ARCHITECTURES, BACKBONE_NAME, CLIP_PREPROCESS, IMAGE_VIEWS, LABELS, LOCAL_PREPROCESS, encode_jpeg, feature_batches,
    head_scores, open_backbone, project_head, select_device,
)


AUGMENTATION = {"scale_factors": [0.65, 0.8, 1.0, 1.2], "jpeg_qualities": [None, 70, 85, 95],
                "resize_filter": "Lanczos", "jpeg_subsampling": "4:4:4", "applications_per_image": 1,
                "seed_scope": "relative_image_path"}


def training_transform(seed, data_root):
    def transform(image, path):
        rng = Random(f"{seed}:{path.relative_to(data_root).as_posix()}")
        scale = rng.choice(AUGMENTATION["scale_factors"])
        quality = rng.choice(AUGMENTATION["jpeg_qualities"])
        if scale != 1.0:
            size = tuple(max(1, round(length * scale)) for length in image.size)
            image = image.resize(size, Image.Resampling.LANCZOS)
        return encode_jpeg(image, quality) if quality is not None else image

    return transform


def extract(name, rows, root, backbone, device, args):
    paths = [root / row["path"] for row in rows]
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    inputs = None
    times = []
    transform = training_transform(args.seed, root) if name == "train" and args.augment else None
    local_patches = args.architecture == "clip-local"
    for offset, entries, batch, batch_seconds in feature_batches(
            backbone, paths, device, args.batch_size, image_transform=transform, local_patches=local_patches,
            image_view=getattr(args, "image_view", "native")):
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
    head = project_head(args.architecture, getattr(args, "image_view", "native")).to(device)
    initial = {name: param.detach().clone() for name, param in head.named_parameters()}
    optimizer = torch.optim.Adam(head.parameters(), lr=0.001)
    target = torch.tensor([row["label"] for row in rows], dtype=torch.float32)
    uses = torch.zeros(len(rows), dtype=torch.long)
    losses = []
    steps = 0
    batches_per_epoch = (len(rows) + args.head_batch_size - 1) // args.head_batch_size
    step_limit = args.steps or args.epochs * batches_per_epoch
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
    if args.architecture == "clip-local":
        if "classifier.weight" not in updated_weights or not any(name.startswith("local.") for name in updated_weights):
            raise ValueError("Optimizer did not update the classifier and local feature weights")
    elif "weight" not in updated_weights:
        raise ValueError("Optimizer did not update the classifier weights")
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
        "data_root": str(root), "clip_source": str(args.clip_source.resolve()),
        "backbone_path": str(args.backbone.resolve()), "seed": args.seed, "device": str(device),
        "feature_batch_size": args.batch_size, "head_batch_size": args.head_batch_size,
        "epochs": args.epochs if args.steps is None else None, "requested_optimizer_steps": args.steps,
        "architecture": args.architecture, "image_view": getattr(args, "image_view", "native"),
        "augmentation": AUGMENTATION if args.augment else None,
    })
    return run


def finish_run(args, splits, extracted, device, run):
    train_inputs = extracted["train"][0]
    head_device = device if args.architecture == "clip-local" else torch.device("cpu")
    if head_device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(head_device)
    start = perf_counter()
    head, losses, uses, steps = fit_head(train_inputs, splits["train"], args, head_device)
    head_seconds = perf_counter() - start
    head_peak = torch.cuda.max_memory_allocated(head_device) / 2**20 if head_device.type == "cuda" else None
    development_scores = split_scores(head, extracted["development"][0], args.batch_size)
    threshold = select_threshold(splits["development"], development_scores, args.fpr_limit)
    summaries = {}
    for name in ("validation", "development"):
        inputs, times, _ = extracted[name]
        scores = development_scores if name == "development" else split_scores(head, inputs, args.batch_size)
        rows = [
            prediction_row(row, f"project-{args.architecture}", score, threshold, int(score >= threshold), seconds)
            for row, score, seconds in zip(splits[name], scores, times)
        ]
        write_csv(run / f"{name}_predictions.csv", PREDICTION_FIELDS, rows)
        summaries[name] = summarize(rows)

    write_json(run / "training.json", {
        "threshold": threshold, "fpr_limit": args.fpr_limit, "losses": losses, "head_seconds": head_seconds,
        "head_device": str(head_device), "head_peak_allocated_mib": head_peak, "optimizer_steps": steps,
        "training_counts": training_counts(splits["train"], uses),
        "extraction": {name: parts[2] for name, parts in extracted.items()}, **summaries,
    })
    pending_checkpoint = run / "model.pt.tmp"
    torch.save({
        "backbone": BACKBONE_NAME, "preprocess": CLIP_PREPROCESS, "labels": LABELS,
        "head": head.cpu().state_dict(), "threshold": threshold, "architecture": args.architecture,
        "image_view": head.image_view,
        "local_preprocess": LOCAL_PREPROCESS if args.architecture == "clip-local" else None,
    }, pending_checkpoint)
    pending_checkpoint.replace(run / "model.pt")
    print(f"Project weights: {run / 'model.pt'}; threshold: {threshold:.8f}")


def main():
    parser = argparse.ArgumentParser(description="Train a project detector with frozen CLIP features.")
    for name in ("train", "validation", "development", "data-root", "clip-source", "backbone", "run-dir"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--head-batch-size", type=int, default=256)
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument("--epochs", type=int, default=30)
    budget.add_argument("--steps", type=int, help="Use the same optimizer-step budget across runs")
    parser.add_argument("--architecture", choices=ARCHITECTURES, default="clip-linear")
    parser.add_argument("--image-view", choices=IMAGE_VIEWS, default="native")
    parser.add_argument("--augment", action="store_true", help="Apply seeded JPEG and scale augmentation to training images")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fpr-limit", type=float, default=0.10)
    args = parser.parse_args()
    if min(args.batch_size, args.head_batch_size, args.epochs) < 1 or (args.steps is not None and args.steps < 1):
        parser.error("Batch sizes, --epochs and --steps must be positive")
    if not 0 <= args.fpr_limit <= 1:
        parser.error("--fpr-limit must be between 0 and 1")
    root = args.data_root.resolve()
    splits = {name: read_manifest(getattr(args, name), root, name) for name in ("train", "validation", "development")}
    device = select_device(args.device)
    run = start_run(args, root, splits, device)
    backbone = open_backbone(args.clip_source, args.backbone, device)
    extracted = {name: extract(name, rows, root, backbone, device, args) for name, rows in splits.items()}
    del backbone
    finish_run(args, splits, extracted, device, run)


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, ValueError) as error:
        sys.exit(str(error))
