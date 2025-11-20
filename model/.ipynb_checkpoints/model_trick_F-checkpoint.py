import cleanlab
import torch
from sklearn import svm
from torch import nn
import torch.nn.functional as F
import numpy as np
from model.BSP import model
import model.utils
# from TransNorm_master.src.trans_norm import TransNorm1d, TransNorm2d
from model.BN import Normalization

def Entropy(input_):
    bs = input_.size(0)
    epsilon = 1e-5
    entropy = -input_ * torch.log(input_ + epsilon)
    entropy = torch.sum(entropy, dim=1)
    return entropy


def calc_coeff(iter_num, high=1.0, low=0.0, alpha=10.0, max_iter=10000.0):
    return float(2.0 * (high - low) / (1.0 + np.exp(-alpha * iter_num / max_iter)) - (high - low) + low)

def init_weights(m):
    classname = m.__class__.__name__
    if classname.find('Conv2d') != -1 or classname.find('ConvTranspose2d') != -1:
        nn.init.kaiming_uniform_(m.weight)
        nn.init.zeros_(m.bias)
    elif classname.find('BatchNorm') != -1:
        nn.init.normal_(m.weight, 1.0, 0.02)
        nn.init.zeros_(m.bias)
    elif classname.find('Linear') != -1:
        nn.init.xavier_normal_(m.weight)
        nn.init.zeros_(m.bias)

class SADM(nn.Module):
    def __init__(self, in_channels, patch_size, reduction=0.5):
        super(SADM, self).__init__()
        self.in_channels = in_channels
        self.reduced_channels = int(in_channels * reduction)

        # 使用1x1卷积进行光谱维度降维
        self.spectral_reduction = nn.Conv2d(in_channels, self.reduced_channels, kernel_size=1, stride=1, bias=False)

        # 深度可分离卷积
        self.depthwise_conv = nn.Conv2d(self.reduced_channels, self.reduced_channels, kernel_size=3, stride=1,
                                        padding=1, groups=self.reduced_channels, bias=False)

        # 光谱归一化
        self.spectral_norm = nn.BatchNorm2d(self.reduced_channels)
        self.silu = nn.SiLU()

        # 形变卷积
        self.deformable_conv = nn.Conv2d(self.reduced_channels, in_channels, kernel_size=3, stride=1, padding=1,
                                         bias=False)

        # 层归一化
        self.layer_norm = nn.LayerNorm([in_channels, patch_size, patch_size])
        self.sigmoid = nn.Sigmoid()

        # 额外的卷积层用于残差连接
        self.residual_conv = nn.Conv2d(self.reduced_channels, self.reduced_channels, kernel_size=1, stride=1, bias=False)

    def forward(self, x):
        # 光谱维度降维
        x_spectral = self.spectral_reduction(x)
        # 深度可分离卷积 + 归一化 + 激活
        x_c = self.silu(self.spectral_norm(self.depthwise_conv(x_spectral)))
        # 残差连接
        residual = self.residual_conv(x_c)

        # 形变卷积 + 层归一化 + SiLU 激活
        deformable_attention = self.silu(self.layer_norm(self.deformable_conv(x_c + residual)))

        return x * deformable_attention

class DAS(nn.Module):
    def __init__(self, in_channels,pacth_size, reduction=0.5):
        super(DAS, self).__init__()
        self.in_channels = in_channels
        self.reduced_channels = int(in_channels * reduction)

        self.depthwise_conv = nn.Conv2d(in_channels, self.reduced_channels, kernel_size=1, stride=1, bias=False,
                                        groups=self.reduced_channels)

        self.instance_norm = nn.InstanceNorm2d(self.reduced_channels)
        self.gelu = nn.SiLU()

        self.deformable_conv = nn.Conv2d(self.reduced_channels, in_channels, kernel_size=3, stride=1, padding=1,
                                         bias=False)
        self.layer_norm = nn.LayerNorm([in_channels, pacth_size, pacth_size])
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x_c = self.gelu(self.instance_norm(self.depthwise_conv(x)))
        deformable_attention = self.sigmoid(self.layer_norm(self.deformable_conv(x_c)))
        return x * deformable_attention



class EmbeddingNetHyperX(nn.Module):
    def __init__(self, input_channels, patch_size,n_outputs=128,  n_classes=None):
        super(EmbeddingNetHyperX, self).__init__()
        self.dim = 200

        # 1st conv layer
        # input [input_channels x patch_size x patch_size]
        self.conv_layers = nn.Sequential(
            nn.Conv2d(input_channels, self.dim, kernel_size=1, padding=0),  # input channels
            # Conv.DYConv2d(in_planes=input_channels, out_planes=self.dim, kernel_size=1, padding=0, K=4,temperature=34),
            Normalization.GroupNorm2D(self.dim),
            nn.ReLU(),


            nn.Conv2d(self.dim, self.dim, kernel_size=1, padding=0),
            # nn.BatchNorm2d(self.dim, momentum=1, affine=True,track_running_stats=True),
            Normalization.GroupNorm2D(self.dim),
            nn.ReLU(),
            DAS(self.dim, patch_size),

            nn.Conv2d(self.dim, self.dim, kernel_size=1, padding=0),
            Normalization.GroupNorm2D(self.dim),
            nn.ReLU(),

            DAS (self.dim, patch_size),

            nn.Conv2d(self.dim, self.dim, kernel_size=1, padding=0),
            Normalization.GroupNorm2D(self.dim),
            nn.ReLU(),

            # nn.AvgPool2d(patch_size, stride=1)

        )

        self.avgpool=nn.AvgPool2d(patch_size, stride=1)

        self.n_outputs = n_outputs
        self.fc = nn.Linear(self.dim, self.n_outputs)

    def extract_features(self, x):
        output = self.convnet(x)
        output = output.view(output.size()[0], -1)
        output = self.fc[0](output)
        return output


    def forward(self, x,return_feature_map=False):
        features = self.conv_layers(x)
        if return_feature_map:
            return features  # 直接返回特征图（用于可视化/后续处理）

        else:
            # 训练模式：池化 + 全连接
            pooled = self.avgpool(features).view(features.size(0), -1)  # [B, C]
            output = self.fc(pooled)  # [B, n_outputs]
            return output


class ClassifierModel(nn.Module):
    def __init__(self, feature_dim, num_classes):
        super(ClassifierModel, self).__init__()
        self.bottleneck_layer1 = nn.Linear(feature_dim, 128)
        self.bottleneck_layer1.apply(init_weights)
        self.bottleneck_layer = nn.Sequential(
            self.bottleneck_layer1,
            nn.ReLU(),
            nn.Dropout(0.5)
        )

        self.classifier_layer = nn.Linear(128, num_classes)
        self.classifier_layer.apply(init_weights)

    def forward(self, x):
        x = self.bottleneck_layer(x)
        x = self.classifier_layer(x)
        return x

class BSP_CDAN(nn.Module):
    def __init__(self, num_features, CLASS_NUM, nBand, patches):
        super(BSP_CDAN, self).__init__()
        self.model_fc = EmbeddingNetHyperX(input_channels=nBand, patch_size=patches)
        self.classifier = ClassifierModel(128, CLASS_NUM)  # 假设特征维度为128
        self.gradients = None  # 新增：存储梯度
        self.activations = None  # 新增：存储激活图

    def activations_hook(self, grad):
        self.gradients = grad

    def forward(self, x, return_feature_map=False):
        if return_feature_map:
            return self.model_fc(x, return_feature_map=True)

        features = self.model_fc(x)
        output = self.classifier(features)

        # 关键修改：仅在eval模式且需要梯度时注册hook
        if not self.training and features.requires_grad:
            features.register_hook(self.activations_hook)
            self.activations = features.detach()  # 分离特征图避免影响梯度

        return features, output

    def predict(self,x):
        features = self.model_fc(x)
        output = self.classifier(features)
        return output






def inv_lr_scheduler(param_lr, optimizer, iter_num, gamma, power, init_lr=0.001, weight_decay=0.0005):
    """Decay learning rate by a factor of 0.1 every lr_decay_epoch epochs."""
    lr = init_lr * (1 + gamma * iter_num) ** (-power)
    i = 0
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr * param_lr[i]
        param_group['weight_decay'] = weight_decay * 2
        i += 1
    return optimizer
