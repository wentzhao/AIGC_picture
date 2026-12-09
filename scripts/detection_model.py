import hashlib
import importlib
import sys
from io import BytesIO
from pathlib import Path
from pickle import UnpicklingError
from time import perf_counter

import torch
from PIL import Image, ImageOps
from torchvision import transforms
from torchvision.transforms.functional import pil_to_tensor


BACKBONE_NAME = "OpenAI CLIP ViT-L/14"
FEATURE_SIZE = 768
CLIP_PREPROCESS = {
    "color": "RGB",
    "center_crop": 224,
    "mean": [0.48145466, 0.4578275, 0.40821073],
    "std": [0.26862954, 0.26130258, 0.27577711],
}
LABELS = ["real", "generated"]
ARCHITECTURES = ("clip-linear", "clip-local")
IMAGE_VIEWS = ("native", "native-and-fit224")
LOCAL_PREPROCESS = {
    "patch_size": 48,
    "centers": [[0.25, 0.25], [0.75, 0.25], [0.25, 0.75], [0.75, 0.75]],
    "small_image_padding": "replicate",
    "residual": "rgb-minus-3x3-average",
    "residual_scale": 4,
}


class LocalDetector(torch.nn.Module):
    def __init__(self, feature_size):
        super().__init__()
        self.local = torch.nn.Sequential(
            torch.nn.Conv2d(3, 8, kernel_size=3, stride=2, padding=1),
            torch.nn.ReLU(),
            torch.nn.Conv2d(8, 16, kernel_size=3, stride=2, padding=1),
            torch.nn.ReLU(),
            torch.nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = torch.nn.Linear(feature_size + 16, 1)

    def forward(self, features, patches):
        # Keep patch storage in uint8 and convert only the current batch.
        pixels = patches.flatten(0, 1).float().div(255)
        low_pass = torch.nn.functional.avg_pool2d(pixels, 3, stride=1, padding=1, count_include_pad=False)
        residual = LOCAL_PREPROCESS["residual_scale"] * (pixels - low_pass)
        local = self.local(residual).reshape(*patches.shape[:2], -1).mean(dim=1)
        return self.classifier(torch.cat((features, local), dim=1))


def project_head(architecture, image_view="native"):
    if image_view not in IMAGE_VIEWS:
        raise ValueError(f"Unknown project image view: {image_view}")
    feature_size = FEATURE_SIZE * (2 if image_view == "native-and-fit224" else 1)
    if architecture == "clip-linear":
        head = torch.nn.Linear(feature_size, 1)
    elif architecture == "clip-local":
        head = LocalDetector(feature_size)
    else:
        raise ValueError(f"Unknown project architecture: {architecture}")
    head.image_view = image_view
    return head


def select_device(value):
    device = torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable in this PyTorch environment; select --device cpu or use torch_env")
    return device


def source_module(source, name):
    source = source.resolve()
    if not (source / Path(*name.split(".")).with_suffix(".py")).is_file():
        raise ValueError(f"Missing author source module {name} in {source}")
    sys.path.insert(0, str(source))
    try:
        module = importlib.import_module(name)
    finally:
        sys.path.pop(0)
    if not Path(module.__file__).resolve().is_relative_to(source):
        raise ValueError(f"Loaded {name} from {module.__file__}, expected source under {source}")
    return module


def open_backbone(clip_source, backbone_path, device, *, author_precision=False):
    if not backbone_path.is_file():
        raise ValueError(f"CLIP weight file does not exist: {backbone_path}")
    clip = source_module(clip_source, "models.clip.clip")
    expected_digest = clip._MODELS["ViT-L/14"].split("/")[-2]
    digest = hashlib.sha256()
    with backbone_path.open("rb") as file:
        for chunk in iter(lambda: file.read(8 * 2**20), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected_digest:
        raise ValueError(f"{backbone_path} does not match the author's published {BACKBONE_NAME} weights")
    load_device = torch.device("cpu") if author_precision else device
    model, _ = clip.load(str(backbone_path.resolve()), device=load_device)
    visual = model.visual
    if (getattr(visual, "input_resolution", None) != 224
            or getattr(visual, "output_dim", None) != FEATURE_SIZE
            or getattr(visual, "conv1", None) is None
            or visual.conv1.kernel_size != (14, 14)
            or visual.conv1.out_channels != 1024
            or len(visual.transformer.resblocks) != 24):
        raise ValueError(f"Expected {BACKBONE_NAME} architecture in {backbone_path}")
    model.requires_grad_(False).eval()
    return model.to(device)


def clip_transform():
    # Match UniFD's evaluation image transform, including its crop-only resize policy.
    return transforms.Compose([
        transforms.CenterCrop(CLIP_PREPROCESS["center_crop"]),
        transforms.ToTensor(),
        transforms.Normalize(CLIP_PREPROCESS["mean"], CLIP_PREPROCESS["std"]),
    ])


def fit_square(image, size):
    return ImageOps.fit(image, (size, size), method=Image.Resampling.LANCZOS)


def reencode_image(image, size, quality):
    # Apply the same aspect-preserving crop and JPEG settings to both classes.
    return encode_jpeg(fit_square(image, size), quality)


def encode_jpeg(image, quality):
    with BytesIO() as buffer:
        image.save(buffer, format="JPEG", quality=quality, subsampling=0)
        buffer.seek(0)
        with Image.open(buffer) as encoded:
            return encoded.convert("RGB")


def extract_patches(image):
    size = LOCAL_PREPROCESS["patch_size"]
    width, height = image.size
    patches = []
    for x, y in LOCAL_PREPROCESS["centers"]:
        left = min(max(round(x * width - size / 2), 0), max(width - size, 0))
        top = min(max(round(y * height - size / 2), 0), max(height - size, 0))
        patch = pil_to_tensor(image.crop((left, top, min(left + size, width), min(top + size, height))))
        if width < size or height < size:
            padding = (0, max(size - width, 0), 0, max(size - height, 0))
            patch = torch.nn.functional.pad(patch, padding, mode="replicate")
        patches.append(patch)
    return torch.stack(patches)


def image_batches(paths, transform, batch_size):
    for offset in range(0, len(paths), batch_size):
        entries = []
        for path in paths[offset:offset + batch_size]:
            start = perf_counter()
            try:
                with Image.open(path) as image:
                    pixels = transform(image.convert("RGB"), path)
                entries.append((pixels, perf_counter() - start, ""))
            except (OSError, ValueError, Image.DecompressionBombError) as error:
                entries.append((None, perf_counter() - start, f"{path}: {error}"))
        yield offset, entries


def feature_batches(backbone, paths, device, batch_size, *, image_transform=None, local_patches=False,
                    image_view="native"):
    to_clip = clip_transform()

    def transform(image, path):
        if image_transform is not None:
            image = image_transform(image, path)
        views = [image]
        if image_view == "native-and-fit224":
            views.append(fit_square(image, CLIP_PREPROCESS["center_crop"]))
        pixels = tuple(to_clip(view) for view in views)
        if local_patches:
            return pixels, torch.cat([extract_patches(view) for view in views])
        return (pixels,)

    for offset, entries in image_batches(paths, transform, batch_size):
        images = [pixels for pixels, _, error in entries if not error]
        start = perf_counter()
        features = None
        if images:
            with torch.no_grad():
                clip_pixels = torch.stack([view for batch in images for view in batch[0]]).to(device)
                encoded = backbone.encode_image(clip_pixels).float().cpu()
                features = (encoded.reshape(len(images), -1),)
            if local_patches:
                features += (torch.stack([batch[1] for batch in images]),)
        seconds = (perf_counter() - start) / len(images) if images else 0.0
        yield offset, entries, features, seconds


def head_scores(head, inputs):
    device = next(head.parameters()).device
    with torch.no_grad():
        return head(*(batch.to(device) for batch in inputs)).flatten().sigmoid().tolist()


def load_weights(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except (OSError, RuntimeError, EOFError, UnpicklingError) as error:
        raise ValueError(f"Could not read weights from {path}: {error}") from error


def load_project_head(path):
    checkpoint = load_weights(path)
    if not isinstance(checkpoint, dict) or checkpoint.get("backbone") != BACKBONE_NAME:
        raise ValueError(f"Expected a project checkpoint for {BACKBONE_NAME}: {path}")
    if checkpoint.get("preprocess") != CLIP_PREPROCESS or checkpoint.get("labels") != LABELS:
        raise ValueError(f"Project checkpoint has incompatible input preprocessing or labels: {path}")
    threshold = checkpoint.get("threshold")
    if not isinstance(threshold, (int, float)) or not 0 <= threshold <= 1.0000000000000002:
        raise ValueError(f"Project checkpoint has an invalid decision threshold: {path}")
    params = checkpoint.get("head")
    if not isinstance(params, dict):
        raise ValueError(f"Project checkpoint is missing classifier weights: {path}")
    architecture = checkpoint.get("architecture", "clip-linear")
    if architecture == "clip-local" and checkpoint.get("local_preprocess") != LOCAL_PREPROCESS:
        raise ValueError(f"Project checkpoint has incompatible local preprocessing: {path}")
    head = project_head(architecture, checkpoint.get("image_view", "native"))
    head.community_fusion = checkpoint.get("community_fusion")
    head.load_state_dict(params, strict=True)
    if not all(torch.isfinite(param).all().item() for param in head.parameters()):
        raise ValueError(f"Project checkpoint has non-finite classifier weights: {path}")
    return head.eval(), threshold, architecture
