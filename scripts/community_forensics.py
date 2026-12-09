from math import exp, log
from time import perf_counter

import torch
from torchvision import transforms

from detection_model import image_batches


MODEL_NAME = "CommunityForensics-384"
FUSION_NAME = "community-forensics-384-mean-logits"


def mean_logit_score(project, forensic):
    logits = []
    for score in (project, forensic):
        probability = min(max(score, 1e-6), 1 - 1e-6)
        logits.append(log(probability / (1 - probability)))
    return 1 / (1 + exp(-sum(logits) / 2))


def open_community(weights, device):
    if not weights.is_file():
        raise ValueError(f"Community Forensics weight file does not exist: {weights}")
    try:
        import timm
        from safetensors.torch import load_file
    except ImportError as error:
        raise ValueError("Community Forensics requires timm and safetensors in the local environment") from error
    model = timm.create_model("vit_small_patch16_384.augreg_in21k_ft_in1k", pretrained=False, num_classes=1)
    state = load_file(str(weights), device="cpu")
    if not all(key.startswith("vit.") for key in state):
        raise ValueError(f"Expected the Community Forensics 384 author checkpoint: {weights}")
    model.load_state_dict({key.removeprefix("vit."): value for key, value in state.items()}, strict=True)
    return model.to(device).eval()


def community_batches(weights, paths, device, transform, batch_size):
    model = open_community(weights, device)
    preprocess = transforms.Compose([
        transforms.Resize(440), transforms.CenterCrop(384), transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    for offset, entries in image_batches(paths, lambda image, path: preprocess(transform(image, path)), batch_size):
        pixels = [image for image, _, error in entries if not error]
        start = perf_counter()
        with torch.inference_mode():
            scores = model(torch.stack(pixels).to(device)).flatten().sigmoid().tolist() if pixels else []
        seconds = (perf_counter() - start) / len(pixels) if pixels else 0.0
        yield offset, entries, scores, 0.5, seconds
