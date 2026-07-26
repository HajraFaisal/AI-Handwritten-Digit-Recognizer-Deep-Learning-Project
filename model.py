"""
CNN model architecture for handwritten digit recognition (MNIST).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DigitCNN(nn.Module):
    """
    A small but effective convolutional neural network for classifying
    28x28 grayscale handwritten digit images (0-9).

    Architecture:
        Conv(1->32) -> ReLU -> Conv(32->64) -> ReLU -> MaxPool -> Dropout
        -> Flatten -> FC(9216->128) -> ReLU -> Dropout -> FC(128->10)
    """

    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=3, stride=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1)

        self.dropout1 = nn.Dropout(0.25)
        self.dropout2 = nn.Dropout(0.5)

        # After two 3x3 convs (no padding) on a 28x28 input: 28->26->24
        # After max pool (2x2): 24 -> 12
        self.fc1 = nn.Linear(64 * 12 * 12, 128)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2)
        x = self.dropout1(x)
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = self.dropout2(x)
        x = self.fc2(x)
        return x  # raw logits (use CrossEntropyLoss, or F.log_softmax for NLLLoss)
