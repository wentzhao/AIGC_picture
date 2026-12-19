import argparse
import os
from datetime import datetime
from pathlib import Path
from time import perf_counter

import torch
from PIL import Image, ImageOps
from sklearn.metrics import average_precision_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from scripts.detection_data import (
    PREDICTION_FIELDS, check_splits, new_output_dir, read_manifest, validate_output_path, write_csv, write_json,
)
from scripts.detection_images import AUGMENTATION, augment_image, fit_square
from scripts.detection_metrics import prediction_row, select_threshold, summarize


ROOT = Path(__file__).resolve().parents[1]
FPR_LIMIT = 0.06


class Images(Dataset):
    def __init__(self, rows, seed, augment):
        self.rows = rows
        self.seed = seed
        self.augment = augment
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        path = Path(row["path"])
        with Image.open(ROOT / path) as opened:
            image = ImageOps.exif_transpose(opened).convert("RGB")
        if self.augment:
            image = augment_image(image, path, self.seed)
        return self.transform(fit_square(image, 224)), float(row["label"])


def positive_int(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def parser_for(model):
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", choices=("progan", "all"), default="progan")
    parser.add_argument("--manifests", type=Path, default=ROOT / "manifests")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=positive_int, default=model.BATCH_SIZE)
    parser.add_argument("--workers", type=int, choices=range(0, 9), default=4, metavar="0-8")
    return parser


def load_splits(args, names, test_domain=None):
    splits = {}
    for name in names:
        rows = read_manifest(args.manifests / f"{name}.csv", ROOT, name)
        domain = (test_domain or args.domain) if name == "test" else args.domain
        if domain == "progan":
            rows = [row for row in rows if row["domain"] == "ProGAN"]
        if {row["label"] for row in rows} != {0, 1}:
            raise ValueError(f"{name} ({domain}) requires both classes")
        splits[name] = rows
    check_splits(splits, ROOT)
    return splits


def make_loader(rows, args, device, training=False):
    seed = args.seed if training else 0
    return DataLoader(
        Images(rows, seed, training and args.aug), batch_size=args.batch_size, shuffle=training,
        num_workers=args.workers, pin_memory=device.type == "cuda", persistent_workers=training and args.workers > 0,
        generator=torch.Generator().manual_seed(seed),
    )


def device_images(images, device):
    return images.to(device, non_blocking=True, memory_format=torch.channels_last)


def fit_epoch(network, loader, optimizer, scaler, loss_fn, device, accumulation):
    network.train()
    total_loss = torch.zeros((), device=device)
    optimizer.zero_grad(set_to_none=True)
    for step, (images, labels) in enumerate(loader):
        labels = labels.to(device, dtype=torch.float32, non_blocking=True)
        with torch.autocast(device.type, enabled=scaler.is_enabled()):
            loss = loss_fn(network(device_images(images, device)).flatten(), labels)
        first = step - step % accumulation
        end = min(first + accumulation, len(loader))
        group_size = min(end * loader.batch_size, len(loader.dataset)) - first * loader.batch_size
        scaler.scale(loss * (len(labels) / group_size)).backward()
        total_loss += loss.detach() * len(labels)
        if step + 1 == end:
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
    return total_loss.item() / len(loader.dataset)


@torch.inference_mode()
def score(network, loader, loss_fn, device):
    network.eval()
    scores, times = [], []
    total_loss = 0.0
    started = perf_counter()
    for images, labels in loader:
        batch_start = perf_counter()
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            logits = network(device_images(images, device)).flatten().float()
        probabilities = logits.sigmoid().cpu().tolist()
        times.extend([(perf_counter() - batch_start) / len(images)] * len(images))
        scores.extend(probabilities)
        total_loss += loss_fn(logits, labels.to(device, dtype=torch.float32)).item() * len(images)
    return scores, times, total_loss / len(loader.dataset), perf_counter() - started


def save_predictions(directory, rows, scores, seconds, method, threshold):
    predictions = [
        prediction_row(row, method, probability, threshold, int(probability >= threshold), duration)
        for row, probability, duration in zip(rows, scores, seconds, strict=True)
    ]
    write_csv(directory / "predictions.csv", PREDICTION_FIELDS, predictions)
    return summarize(predictions)


def output_dir(args, model, task):
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    return new_output_dir(args.output or ROOT / "models" / model.NAME / "results" / f"{args.domain}-{task}-{timestamp}")


def train(model):
    parser = parser_for(model)
    parser.add_argument("--epochs", type=positive_int, default=10)
    parser.add_argument("--accumulation", type=positive_int, default=model.ACCUMULATION)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--aug", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--weights-dir", type=Path, default=ROOT / "models" / model.NAME / "weights")
    args = parser.parse_args()

    splits = load_splits(args, ("train", "validation"))
    device = torch.device(args.device)
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.matmul.allow_tf32 = True
    torch.hub.set_dir(str(validate_output_path(ROOT / "runs" / "torch-cache" / "hub")))
    directory = output_dir(args, model, "train")
    weights_dir = validate_output_path(args.weights_dir) / directory.name
    weights_dir.mkdir(parents=True, exist_ok=False)
    weights = weights_dir / f"{args.domain}_best.pt"
    train_rows, val_rows = splits["train"], splits["validation"]
    training = make_loader(train_rows, args, device, training=True)
    validation = make_loader(val_rows, args, device)
    network = model.build_model(pretrained=True).to(device, memory_format=torch.channels_last)
    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(network.parameters(), lr=model.LEARNING_RATE, weight_decay=model.WEIGHT_DECAY,
                                  fused=device.type == "cuda")
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    method = f"{model.NAME}-{args.domain}"
    record = {
        "model": model.NAME, "domain": args.domain, "seed": args.seed, "device": str(device), "torch": torch.__version__,
        "pretrained": str(model.WEIGHTS), "params": sum(p.numel() for p in network.parameters() if p.requires_grad),
        "image_size": 224, "amp": "fp16" if scaler.is_enabled() else None,
        "manifests": str(args.manifests.resolve()), "train_samples": len(train_rows), "validation_samples": len(val_rows),
        "augmentation": AUGMENTATION if args.aug else None, "epochs": args.epochs, "workers": args.workers,
        "batch_size": args.batch_size, "accumulation": args.accumulation, "optimizer": "AdamW",
        "learning_rate": model.LEARNING_RATE, "weight_decay": model.WEIGHT_DECAY,
        "scheduler": "CosineAnnealingLR", "fpr_limit": FPR_LIMIT, "checkpoint": str(weights), "history": [],
    }
    history_path = directory / "training.json"
    write_json(history_path, record)
    print(f"{method}: {len(train_rows)} train, {len(val_rows)} validation, results: {directory}", flush=True)
    best = None
    for epoch in range(1, args.epochs + 1):
        started = perf_counter()
        learning_rate = optimizer.param_groups[0]["lr"]
        train_loss = fit_epoch(network, training, optimizer, scaler, loss_fn, device, args.accumulation)
        probabilities, times, val_loss, _ = score(network, validation, loss_fn, device)
        ap = float(average_precision_score([row["label"] for row in val_rows], probabilities))
        if best is None or (ap, -val_loss) > best:
            best = (ap, -val_loss)
            threshold = select_threshold(val_rows, probabilities, FPR_LIMIT)
            summary = save_predictions(directory, val_rows, probabilities, times, method, threshold)
            pending = weights.with_suffix(".tmp")
            torch.save({"model": model.NAME, "domain": args.domain, "state_dict": network.state_dict(),
                        "epoch": epoch, "threshold": threshold}, pending)
            os.replace(pending, weights)
            record.update(best_epoch=epoch, threshold=threshold, validation=summary)
        scheduler.step()
        entry = {"epoch": epoch, "learning_rate": learning_rate, "train_loss": train_loss,
                 "validation_loss": val_loss, "validation_ap": ap, "seconds": perf_counter() - started}
        record["history"].append(entry)
        if device.type == "cuda":
            record["peak_cuda_allocated_mib"] = torch.cuda.max_memory_allocated(device) / 2**20
            record["peak_cuda_reserved_mib"] = torch.cuda.max_memory_reserved(device) / 2**20
        write_json(history_path, record)
        print(f"epoch {epoch}/{args.epochs} loss={train_loss:.5f} val_loss={val_loss:.5f} "
              f"val_AP={ap:.6f} best={record['best_epoch']} {entry['seconds']:.1f}s", flush=True)
    print(f"Checkpoint: {weights}", flush=True)


def evaluate(model):
    parser = parser_for(model)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--test-domain", choices=("progan", "all"),
                        help="Test cohort. Defaults to the checkpoint's training domain (--domain).")
    args = parser.parse_args()

    test_domain = args.test_domain or args.domain
    splits = load_splits(args, ("train", "validation", "test"), test_domain=test_domain)
    rows = splits["test"]
    device = torch.device(args.device)
    torch.set_num_threads(4)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if (checkpoint["model"], checkpoint["domain"]) != (model.NAME, args.domain):
        parser.error("checkpoint model and training domain must match this evaluation")
    network = model.build_model(pretrained=False)
    network.load_state_dict(checkpoint["state_dict"])
    network.to(device, memory_format=torch.channels_last)
    directory = output_dir(args, model, "test")
    probabilities, times, loss, elapsed = score(network, make_loader(rows, args, device), nn.BCEWithLogitsLoss(), device)
    method = f"{model.NAME}-{args.domain}"
    threshold = checkpoint["threshold"]
    summary = save_predictions(directory, rows, probabilities, times, method, threshold)
    metrics = {"model": model.NAME, "domain": args.domain, "test_domain": test_domain,
               "checkpoint": str(args.checkpoint.resolve()), "manifest": str((args.manifests / "test.csv").resolve()),
               "epoch": checkpoint["epoch"], "threshold": threshold, "test_loss": loss,
               "seconds": elapsed, "mean_model_seconds_per_image": sum(times) / len(times), **summary}
    write_json(directory / "metrics.json", metrics)
    print(f"{method}: {len(rows)} test, {metrics['overall']}, results: {directory}", flush=True)
