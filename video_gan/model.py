import torch
import torch.nn as nn

class Generator(nn.Module):
    def __init__(self, z_dim=100):
        super(Generator, self).__init__()
        self.z_dim = z_dim

        self.linear = nn.Linear(z_dim, 256 * 1 * 4 * 4)

        self.net = nn.Sequential(
            # Input: (256, 1, 4, 4)
            nn.ConvTranspose3d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm3d(128),
            nn.ReLU(True),
            # Output: (128, 2, 8, 8)

            nn.ConvTranspose3d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm3d(64),
            nn.ReLU(True),
            # Output: (64, 4, 16, 16)

            nn.ConvTranspose3d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm3d(32),
            nn.ReLU(True),
            # Output: (32, 8, 32, 32)

            nn.ConvTranspose3d(32, 3, kernel_size=4, stride=2, padding=1),
            # Output: (3, 16, 64, 64)
            nn.Tanh()
        )

    def forward(self, z):
        x = self.linear(z)
        x = x.view(-1, 256, 1, 4, 4)
        x = self.net(x)
        return x

class Discriminator(nn.Module):
    def __init__(self):
        super(Discriminator, self).__init__()

        self.net = nn.Sequential(
            # Input: (3, 16, 64, 64)
            nn.Conv3d(3, 32, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            # Output: (32, 8, 32, 32)

            nn.Conv3d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm3d(64),
            nn.LeakyReLU(0.2, inplace=True),
            # Output: (64, 4, 16, 16)

            nn.Conv3d(64, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm3d(128),
            nn.LeakyReLU(0.2, inplace=True),
            # Output: (128, 2, 8, 8)

            nn.Conv3d(128, 256, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm3d(256),
            nn.LeakyReLU(0.2, inplace=True),
            # Output: (256, 1, 4, 4)

            nn.Conv3d(256, 1, kernel_size=(1, 4, 4), stride=1, padding=0),
            # Output: (1, 1, 1, 1)
        )

    def forward(self, x):
        x = self.net(x)
        return x.view(-1, 1)

def weights_init(m):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif classname.find('BatchNorm') != -1:
        nn.init.normal_(m.weight.data, 1.0, 0.02)
        nn.init.constant_(m.bias.data, 0)
