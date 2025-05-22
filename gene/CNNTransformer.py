import torch
from torch import nn
from modules.transformer import TransformerBlock


class CNNTransformer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(4, 64, kernel_size=3, padding=1)
        self.maxpool1 = nn.MaxPool1d(kernel_size=2)
        self.conv2 = nn.Conv1d(64, 200, kernel_size=3, padding=1)
        self.maxpool2 = nn.MaxPool1d(kernel_size=2)
        self.drop1 = nn.Dropout(p=0.2)
        self.faltten1 = nn.Flatten()
        self.fc1 = nn.Linear(35000, 4096)
        self.trans = TransformerBlock(32, 32, 8, 1)
        self.faltten2 = nn.Flatten()
        self.fc2 = nn.Linear(4096, 128)
        self.drop2 = nn.Dropout(p=0.2)
        self.fc3 = nn.Linear(128, 1)
        self.act = nn.Sigmoid()


    def forward(self, x):
        # if len(x.shape) < 3:
        #     x = x.unsqueeze(0)
        b, l, c = x.shape
        x = x.permute(0, 2, 1)
        x = self.conv1(x)
        x = self.maxpool1(x)
        x = self.conv2(x)
        x = self.maxpool2(x)
        x = self.drop1(x)
        x = self.faltten1(x)
        x = self.fc1(x)
        x = x.reshape(b, -1, 128)
        x = self.trans(x)
        x = self.faltten2(x)
        x = self.fc2(x)
        x = self.drop2(x)
        x = self.fc3(x)
        x = self.act(x)
        return x
    
