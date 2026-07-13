import torch
import torch.nn as nn
from torchvision import models


class SkinDiseaseModel(nn.Module):

    def __init__(self, num_classes):

        super().__init__()

        # Load pretrained EfficientNet-B0
        self.model = models.efficientnet_b0(
            weights=models.EfficientNet_B0_Weights.DEFAULT
        )
        for param in self.model.features.parameters():
            param.requires_grad = False

        for param in self.model.features[-2:].parameters():
             param.requires_grad = True
        # Number of input features to the classifier
        in_features = self.model.classifier[1].in_features

        # Replace the last classification layer
        self.model.classifier[1] = nn.Linear(
            in_features,
            num_classes
        )

    def forward(self, x):

        return self.model(x)