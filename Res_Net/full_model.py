import torch,  torch.nn as nn
from fire import fire_module

class SqueezeNet(nn.Module):
    def __init__(self, in_channels:int, out_channels:int, kernel_size:int, stride:int, padding:int):
           
            super().__init__()

            self.conv1 = nn.Conv2d(in_channels = 3, out_channels = 96, kernel_size = 7, stride = 2, padding = 2)
            self.conv10 = nn.Conv2d(in_channels = 512, out_channels = 1000, kernel_size = 1, stride = 1)

            self.fire2 = fire_module(input_size = 96, squeeze_size = 16)
            self.fire3 = fire_module(input_size = 128, squeeze_size = 16)
            self.fire4 = fire_module(input_size = 128, squeeze_size = 32)
            self.fire5 = fire_module(input_size = 256, squeeze_size = 32)
            self.fire6 = fire_module(input_size = 256, squeeze_size = 48)
            self.fire7 = fire_module(input_size = 384, squeeze_size = 48)
            self.fire8 = fire_module(input_size = 384, squeeze_size = 64)
            self.fire9 = fire_module(input_size = 512, squeeze_size = 64)

            self.maxpool =  nn.MaxPool2d(kernel_size = 3, stride = 2)
            self.avgpool = nn.AvgPool2d(kernel_size = 13, stride = 1)

    def forward(self, x: torch.Tensor):
        x = self.conv1(x)
        x = self.maxpool(x)
        x = self.fire2(x)
        x = self.fire3(x)
        x = self.fire4(x)
        x = self.maxpool(x)
        x = self.fire5(x)
        x = self.fire6(x)
        x = self.fire7(x)
        x = self.fire8(x)
        x = self.maxpool(x)
        x = self.fire9(x)
        x = self.conv10(x)
        x = self.avgpool(x)
        return x
