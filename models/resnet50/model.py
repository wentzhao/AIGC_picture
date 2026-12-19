from torch import nn
from torchvision.models import ResNet50_Weights, resnet50


NAME = "resnet50"
WEIGHTS = ResNet50_Weights.IMAGENET1K_V2
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
BATCH_SIZE = 32
ACCUMULATION = 1


def build_model(pretrained):
    model = resnet50(weights=WEIGHTS if pretrained else None)
    model.fc = nn.Linear(model.fc.in_features, 1)
    return model
