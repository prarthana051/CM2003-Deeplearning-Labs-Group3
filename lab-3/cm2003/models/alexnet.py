import torch
import torch.nn as nn

class AlexNet(nn.Module):
    """
    AlexNet implementation for the CM2003 course lab.
    
    This class implements the AlexNet architecture as described in the paper:
    "ImageNet Classification with Deep Convolutional Neural Networks" by Krizhevsky et al.

    Students should implement the network architecture following these steps:
    1. Create the features section with convolutional and pooling layers.
    2. Implement the adaptive average pooling layer.
    3. Create the classifier section with fully connected layers.
    4. Implement the forward method to define the data flow.

    Args:
        num_classes (int): Number of classes for the final classification layer. Default is 10.
        in_channels (int): Number of input channels. Default is 1.
    """

    def __init__(self, num_classes=10, in_channels=1):
        super(AlexNet, self).__init__()
    
        # ---CODE START HERE---
        # Step 1: Implement the features section for example in a sequential manner
        self.features = nn.Sequential(#TODO
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1), # Conv1: 3x3 kernel, 1 stride, 1 padding, 32 output channels
            nn.ReLU(), #  relu
            nn.MaxPool2d(2, stride=2), # MaxPool1: 2x2 kernel, 2 stride
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1), # Conv2: 3x3 kernel, 1 stride, 1 padding, 64 output channels
            nn.ReLU(), # relu
            nn.MaxPool2d(2, stride=2), # MaxPool2: 2x2 kernel, 2 stride
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1), # Conv3: 3x3 kernel, 1 stride, 1 padding, 128 output channels
            nn.ReLU() # relu
        )

        # Step 2: Implement the adaptive average pooling layer
        self.avgpool = nn.AdaptiveAvgPool2d(3)

        # Step 3: Implement the classifier section
        self.classifier = nn.Sequential(
            nn.Linear(128 * 3 * 3, 256), # Linear (128 * 3 * 3, 256)
            nn.ReLU(), # relu
            nn.Linear(256, num_classes) # Linear (256, num classes)          
        )
        # ---CODE END HERE---

    def forward(self, x):
        """
        Define the forward pass of the AlexNet model.

        Args:
            x (torch.Tensor): Input tensor of shape (batch_size, 1, height, width)

        Returns:
            torch.Tensor: Output tensor of shape (batch_size, num_classes)
        """
        # ---CODE START HERE---
        # Step 4: Implement the forward method
        out1 = self.features(x)
        if out1.device.type == "mps":
            out2 = self.avgpool(out1.cpu()).to(out1.device)
        else:
            out2 = self.avgpool(out1)
        out2 = torch.flatten(out2, start_dim=1)
        x = self.classifier(out2)
       
        # ---CODE END HERE---
        return x


