"""给老师现场演示用的单图检测脚本（复用现有 ConvNeXt-Tiny 权重，不改动训练代码）。

用法：
  1. 一键运行 4 张预设代表样本对比：
     python scripts/demo_predict.py
  2. 检测老师现场指定的任意图片：
     python scripts/demo_predict.py --image "path/to/photo.jpg"
"""

import argparse
from pathlib import Path
from time import perf_counter

import torch
from PIL import Image, ImageOps
from torchvision import transforms

from models.convnext_tiny import model as convnext
from scripts.detection_images import fit_square

ROOT = Path(__file__).resolve().parents[1]

CHECKPOINTS = [
    ("仅 ProGAN（阶段一）", ROOT / "models/convnext_tiny/weights/progan-stage1-train/progan_best.pt"),
    ("混合 30 域（阶段三）", ROOT / "models/convnext_tiny/weights/progan-stage3-train/all_best.pt"),
    ("留出 27 域（阶段四）", ROOT / "runs/unseen-domain/weights/train-results/all_best.pt"),
]

DEMO_CASES = [
    ("真实照片 (ProGAN 同源)", "train/progan_train/airplane/0_real/01815.png"),
    ("ProGAN 生成图", "train/progan_train/airplane/1_fake/16007.png"),
    ("现代生成图 (FLUX.1-dev)", "train/synthclic/train/1_fake/next-clic-train-0025-1.png"),
    ("留出未见域 (imagen3)", "train/synthclic/train/1_fake/next-clic-imagen3-train-0096-1.png"),
]

TRANSFORM = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])


def load_models(device):
    loaded = []
    for label, path in CHECKPOINTS:
        if not path.exists():
            print(f"[跳过] 未找到权重: {path}")
            continue
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        net = convnext.build_model(pretrained=False)
        net.load_state_dict(ckpt["state_dict"])
        net.to(device).eval()
        loaded.append((label, net, float(ckpt["threshold"])))
    return loaded


def preprocess(image_path):
    with Image.open(image_path) as opened:
        image = ImageOps.exif_transpose(opened).convert("RGB")
    original_size = image.size
    cropped = fit_square(image, 224)
    tensor = TRANSFORM(cropped).unsqueeze(0)
    return tensor, original_size


@torch.inference_mode()
def predict_one(models, image_path, title, device):
    tensor, orig_size = preprocess(image_path)
    tensor = tensor.to(device)
    print(f"\n=== {title} ===")
    print(f"文件: {image_path}  (原图 {orig_size[0]}×{orig_size[1]} -> 居中裁剪缩放 224×224)")
    print(f"{'模型权重':<22s} {'分数':>8s} {'阈值':>8s} {'判定结果':<12s} {'耗时':>8s}")
    print("-" * 64)
    for label, net, threshold in models:
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = perf_counter()
        prob = torch.sigmoid(net(tensor).flatten()).item()
        if device.type == "cuda":
            torch.cuda.synchronize()
        ms = (perf_counter() - t0) * 1000
        verdict = "AI 生成图" if prob >= threshold else "真实照片"
        print(f"{label:<22s} {prob:8.4f} {threshold:8.4f} {verdict:<12s} {ms:6.1f} ms")


def main():
    parser = argparse.ArgumentParser(description="ConvNeXt-Tiny 单图现场演示脚本")
    parser.add_argument("--image", type=Path, help="要检测的单张图片路径；省略时运行 4 张预设对比图")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    print(f"加载 ConvNeXt-Tiny 权重中...（设备: {device}）")
    models = load_models(device)
    if not models:
        raise SystemExit("没有可用的模型权重，请检查路径。")

    if args.image:
        predict_one(models, args.image, "自定义图片检测", device)
    else:
        for title, rel in DEMO_CASES:
            predict_one(models, ROOT / rel, title, device)


if __name__ == "__main__":
    main()
