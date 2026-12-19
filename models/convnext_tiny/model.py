from torch import nn
from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny


NAME = "convnext_tiny"
WEIGHTS = ConvNeXt_Tiny_Weights.IMAGENET1K_V1
LEARNING_RATE = 5e-5
WEIGHT_DECAY = 1e-2
BATCH_SIZE = 16
ACCUMULATION = 2


def build_model(pretrained):
    model = convnext_tiny(weights=WEIGHTS if pretrained else None)
    model.classifier[2] = nn.Linear(model.classifier[2].in_features, 1)
    return model
