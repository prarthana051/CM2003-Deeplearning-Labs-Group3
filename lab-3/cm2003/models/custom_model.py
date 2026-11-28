import torch
import torch.nn as nn


class CustomModel(nn.Module):
    """
    Your own model for the Model playground notebook (optional).

    Design any architecture you like, for example by combining ideas from AlexNet, VGG and ResNet
    (batch normalization, dropout, residual connections, ...). Use it in the notebook with:

        from cm2003.models.custom_model import CustomModel
        model = CustomModel(num_classes=7, in_channels=3)
    """

    def __init__(self, num_classes=7, in_channels=3, dropout=0.5):
        super().__init__()
        # ---CODE START HERE---
        self.features = nn.Sequential(
                    nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1),
                    nn.BatchNorm2d(32),
                    nn.ReLU(), 
                    nn.MaxPool2d(2, stride=2), 
                    nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
                    nn.BatchNorm2d(64),
                    nn.ReLU(), 
                    nn.MaxPool2d(2, stride=2), 
                    nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
                    nn.BatchNorm2d(128),
                    nn.ReLU() 
                )
        self.avgpool = nn.AdaptiveAvgPool2d(3)

        self.classifier = nn.Sequential(
                    nn.Linear(128 * 3 * 3, 256), # Linear (128 * 3 * 3, 256)
                    nn.ReLU(),
                    nn.Dropout(dropout),
                    nn.Linear(256, num_classes)           
                )
        # ---CODE END HERE---

    def forward(self, x):
        # ---CODE START HERE---
        out1 = self.features(x)
        out2 = self.avgpool(out1)
        out2 = torch.flatten(out2, start_dim=1)
        x = self.classifier(out2)
        # ---CODE END HERE---
        return x
