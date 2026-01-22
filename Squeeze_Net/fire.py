import torch,  torch.nn as nn

class fire_module(nn.Module):

    def __init__(self, input_size:int, squeeze_size:int):
        
        super().__init__()

        self.relu = nn.ReLU(inplace=True)

        self.squeeze = nn.Conv2d(input_size, squeeze_size, kernel_size=1, padding=0)
        
        self.expand1 = nn.Conv2d(squeeze_size, squeeze_size*4, kernel_size=1, padding=0)

        self.expand3 = nn.Conv2d(squeeze_size, squeeze_size*4, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor):
        x = self.squeeze(x)
        x = self.relu(x)
        x = torch.cat([self.expand1(x), self.expand3(x)], dim=1)
        x = self.relu(x)
        
        return x