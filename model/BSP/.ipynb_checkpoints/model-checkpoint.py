import torch
import torch.nn as nn
from torchvision import models
import numpy as np
import torch.nn.functional as F
from model.BN import Normalization
from model.CNN import Conv
import math
import torch.utils.model_zoo as model_zoo


class EmbeddingNetHyperX(nn.Module):
    def __init__(self, input_channels, patch_size,n_outputs=128,  n_classes=None):
        super(EmbeddingNetHyperX, self).__init__()
        self.dim = 200


        # 1st conv layer
        # input [input_channels x patch_size x patch_size]
        self.convnet = nn.Sequential(
            nn.Conv2d(input_channels, self.dim, kernel_size=1, padding=0),  # input channels
            # Conv.DYConv2d(in_planes=input_channels, out_planes=self.dim, kernel_size=1, padding=0, K=4,temperature=34),
            Normalization.GroupNorm2D(200),
            nn.ReLU(),
            nn.Conv2d(self.dim, self.dim, kernel_size=1, padding=0),
            # nn.BatchNorm2d(self.dim, momentum=1, affine=True,track_running_stats=True),
            Normalization.GroupNorm2D(200),
            nn.ReLU(),
            nn.Conv2d(self.dim, self.dim, kernel_size=1, padding=0),
            Normalization.GroupNorm2D(200),
            nn.ReLU(),
            nn.Conv2d(self.dim, self.dim, kernel_size=1, padding=0),
            Normalization.GroupNorm2D(200),
            nn.ReLU(),

            nn.AvgPool2d(patch_size, stride=1)

        )

        self.n_outputs = n_outputs
        self.fc = nn.Linear(self.dim, self.n_outputs)

    def extract_features(self, x):

        output = self.convnet(x)
        output = output.view(output.size()[0], -1)
        output = self.fc[0](output)


        return output

    def forward(self, x):
        output = self.convnet(x)
        output = output.view(output.size()[0], -1)
        output = self.fc(output)

        return output

    def get_embedding(self, x):
        return self.forward(x)
    def output_num(self):
        return self.n_outputs


class ConvBN(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, padding, is_bn=True, is_dropout=True):
        super(ConvBN, self).__init__()
        layers = []
        layers.append(nn.Conv3d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding))
        if is_bn:
            layers.append(nn.BatchNorm3d(out_channels))
        layers.append(nn.ReLU(inplace=True))
        if is_dropout:
            layers.append(nn.Dropout(0.5))
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)

class ResClassifier(nn.Module):
    def __init__(self, num_classes,  num_unit=128, middle=64):
        super(ResClassifier, self).__init__()
        layers = []

        layers.append(nn.Linear(num_unit, middle))
        layers.append(nn.BatchNorm1d(middle, affine=True))
        layers.append(nn.ReLU(inplace=True))

        layers.append(nn.Linear(middle, middle))
        layers.append(nn.BatchNorm1d(middle, affine=True))
        layers.append(nn.ReLU(inplace=True))

        layers.append(nn.Linear(middle, num_classes))

        self.classifier = nn.Sequential(*layers)

    def forward(self, x):
        # x = torch.transpose(x, 1, 2)
        # x =  x[:, :, 0]
        x = self.classifier(x)
        return x













