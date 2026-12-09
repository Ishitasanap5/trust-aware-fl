import torch.nn as nn
import torch.nn.functional as F

class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, 5)    # 28x28 -> 24x24
        self.conv2 = nn.Conv2d(16, 32, 5)   # 12x12 -> 8x8
        self.fc1 = nn.Linear(32 * 4 * 4, 64)
        self.fc2 = nn.Linear(64, 10)        # 10 digit classes

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)   # -> 12x12
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)   # -> 4x4
        x = x.flatten(1)
        return self.fc2(F.relu(self.fc1(x)))