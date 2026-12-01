# Build the model: nn.Module with __init__ and forward (course: "Build the Model")
import torch
from torch import nn
from torchvision import models

from config import MODEL_PATH


class CoffeeNeuralNetwork(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        backbone = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
        self.features = backbone.features      # pretrained convolution layers
        self.pool = backbone.avgpool           # pooling layer
        self.flatten = nn.Flatten()
        self.head = nn.Sequential(             # new classification head
            nn.Dropout(0.3),
            nn.Linear(1280, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        x = self.flatten(x)
        return self.head(x)


def load_model(device):
    checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=False)
    model = CoffeeNeuralNetwork(num_classes=len(checkpoint["classes"])).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint["classes"]
