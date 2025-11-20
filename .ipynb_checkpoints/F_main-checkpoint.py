from __future__ import print_function
import argparse
from ast import arg
import os
import random
from sklearn.metrics import classification_report,confusion_matrix,cohen_kappa_score
import torch
import torch.optim as optim
import torch.nn.functional as F
from torch import nn
from torch.autograd import Variable
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
import warnings
import matplotlib.pyplot as plt
import scipy.io as io
import pandas as pd
from datetime import datetime

from model.CDAN import network,loss,lr_schedule
from model.BSP import model
import model.utils
from datapre import load_data, all_data, train_test_preclass,get_dataset
from utils_HSI import sample_gt, metrics, get_device, seed_worker
from model.model_trick_F import BSP_CDAN,inv_lr_scheduler,Entropy,calc_coeff,ClassifierModel
from sam import SAM

import sys
sys.path.append('/autodl-fs/data/ASAL/main')


parser = argparse.ArgumentParser(description='PyTorch DSAN')

parser.add_argument('--save_path', type=str, default="./results/Pavia/",  #Houston,HyRANK,Pavia,Shanghai-Hangzhou,C2Seg_AB
                    help='the path to save the models')
parser.add_argument('--data_path', type=str, default='/autodl-fs/data/ASAL/data/Pavia/' , # Houston,HyRANK,Pavia,Shanghai-Hangzhou,C2Seg_AB
                    help='the path to load the data')
# parser.add_argument('--data_path', type=str, default='/public/home/liur01/ljy/Data/Pavia/',  # Houston,HyRANK,Pavia,Shanghai-Hangzhou,crosscity_data/data/data1
#                     help='the path to load the data')

parser.add_argument('--log_path', type=str, default='./logs',
                    help='the path to load the data')
parser.add_argument('--source_name', type=str, default='PaviaU',  # Houston13,Dioni,PaviaU,Shanghai,augsburg_multimodal,Indian,a7
                    help='the name of the source dir')
parser.add_argument('--target_name', type=str, default='PaviaC',  # Houston18,Loukia,PaviaC,Hangzhou,berlin_multimodal,Salinas,b7
                    help='the name of the test dir')
parser.add_argument('--dataset_id', type=int, default=1,  # remember to choose the correspondent ID
                    help='the id of data')
parser.add_argument('--figure_title', type=str, default='prediction',
                    help='the title of the classification map')
parser.add_argument('--cuda', type=int, default=0,
                    help="Specify CUDA device (defaults to -1, which learns on CPU)")

# Training options
group_train = parser.add_argument_group('Training')
group_train.add_argument('--patch_size', type=int, default=5,
                         help="Size of the spatial neighbourhood (optional, if "
                              "absent will be set by the models)")  # 12
group_train.add_argument('--lr', type=float, default=1e-5,
                         help="Learning rate, set by the models if not specified.")
group_train.add_argument('--lambda1', type=float, default=0.5,
                         help="Regularization parameter, controlling the contribution of lmmd loss.")
parser.add_argument('--momentum', type=float, default=0.9, metavar='M',
                    help='SGD momentum (default: 0.5)')
group_train.add_argument('--test_stride', type=int, default=1,
                         help="Sliding window step stride during inference (default = 1)")
parser.add_argument('--seed', type=int, default=1330, metavar='S',
                    help='random seed ')  # 1233
parser.add_argument('--log_interval', type=int, default=10, metavar='N',
                    help='how many batches to wait before logging training status')
parser.add_argument('--l2_decay', type=float, default=1e-4,
                    help='the L2  weight decay')
parser.add_argument('--num_epoch', type=int, default=100,
                    help='the number of epoch')
parser.add_argument('--temperature', type=float, default=1.0,help='MCC temperature')
parser.add_argument('--rho', type=float, default=0.10, help="GPU ID")
parser.add_argument('--wd', '--weight-decay', default=1e-4, type=float, metavar='W', help='weight decay (default: 1e-3)',dest='weight_decay')


group_train.add_argument('--batch_size', type=int, default=64,
                         help="Batch size (optional, if absent will be set by the models")  # 100
parser.add_argument('--num_trials', type=int, default=1,
                    help='the number of trials')
parser.add_argument('--training_sample_number_per_class', type=float, default=180, help='training sample number')  # 200



args = parser.parse_args()
DEVICE = get_device(args.cuda)


def train( ep,model,ad_model,data_loader_s, data_loader_t):

    base_optimizer = torch.optim.SGD
    criterion = {"classifier": nn.CrossEntropyLoss(), "adversarial": nn.BCELoss()}
    optimizer_dict = [{"params": filter(lambda p: p.requires_grad, model.model_fc.parameters()), "lr": 0.1},
                      # {"params": filter(lambda p: p.requires_grad, model.bottleneck_layer.parameters()), "lr": 1},
                      # {"params": filter(lambda p: p.requires_grad, model.classifier.parameters()), "lr": 1},
                      {"params": filter(lambda p: p.requires_grad, ad_model.parameters()), "lr": 1}]
    optimizer = optim.SGD(optimizer_dict, lr=0.001, momentum=0.9, weight_decay=0.0005, nesterov=True)
    optimizer_C = SAM(model.classifier.parameters(), base_optimizer, rho=args.rho, adaptive=False,
                    lr=args.lr, momentum=args.momentum, weight_decay=args.weight_decay, nesterov=True)



    param_lr = []
    classifier = model.classifier

    for param_group in optimizer.param_groups:
        param_lr.append(param_group["lr"])
    for batch_idx, data in enumerate(zip(data_loader_s, data_loader_t)):

        model.train(True)
        ad_model.train(True)

        # compute output
        (data_s, label_s), (data_t, _) = data
        data_s, label_s = data_s.cuda(), label_s.cuda()
        data_t = data_t.cuda()
        optimizer = inv_lr_scheduler(param_lr, optimizer, ep, init_lr=0.003, gamma=0.0001, power=0.75,
                                     weight_decay=0.0005)
        optimizer.zero_grad()
        optimizer_C.zero_grad()
        input = torch.cat((data_s, data_t), dim=0).cuda()
        domain_label_s = torch.zeros(64, ).long().cuda()
        domain_label_t = torch.ones(64, ).long().cuda()
        st_domain_lable = Variable(torch.cat((domain_label_s, domain_label_t), 0)).cuda()
        feature, outC = model(input)
        feature_s = feature.narrow(0, 0, int(feature.size(0) / 2))
        feature_t = feature.narrow(0, int(feature.size(0) / 2), int(feature.size(0) / 2))
        out_s = outC.narrow(0, 0, int(outC.size(0) / 2))
        out_t = outC.narrow(0, int(outC.size(0) / 2), int(outC.size(0) / 2))


        # #MCC
        # outputs_target_temp = out_t / args.temperature
        # target_softmax_out_temp = nn.Softmax(dim=1)(outputs_target_temp)
        # target_entropy_weight = loss.Entropy(target_softmax_out_temp).detach()
        # target_entropy_weight = 1 + torch.exp(-target_entropy_weight)
        # target_entropy_weight = args.batch_size * target_entropy_weight / torch.sum(target_entropy_weight)
        # cov_matrix_t = target_softmax_out_temp.mul(target_entropy_weight.view(-1,1)).transpose(1,0).mm(target_softmax_out_temp)
        # cov_matrix_t = cov_matrix_t / torch.sum(cov_matrix_t, dim=1)
        # mcc_loss = (torch.sum(cov_matrix_t) - torch.trace(cov_matrix_t)) / num_classes

        # 改进计算多尺度协方差矩阵的函数
        def compute_multiscale_covariance(target_softmax_out_temp, target_entropy_weight, scales=[1, 2, 4]):
            cov_matrices = []
            batch_size, num_classes = target_softmax_out_temp.shape

            for scale in scales:
                # 创建权重并引入熵权重
                weights = torch.linspace(1.0, scale, num_classes).to(target_softmax_out_temp.device)
                weighted_features = target_softmax_out_temp * weights * target_entropy_weight.view(-1, 1)

                # 计算协方差矩阵
                centered_features = weighted_features - weighted_features.mean(dim=0, keepdim=True)
                cov_matrix = torch.mm(centered_features.T, centered_features) / batch_size

                # 增加一个微小的正则项，防止数值不稳定
                cov_matrix = cov_matrix + 1e-5 * torch.eye(num_classes).to(cov_matrix.device)

                cov_matrices.append(cov_matrix)

            # 合并不同尺度的协方差矩阵
            combined_cov_matrix = sum(cov_matrices) / len(cov_matrices)
            return combined_cov_matrix

        def label_smoothing_loss(predictions, targets, smoothing=0.1):
            n_classes = predictions.size(1)
            smooth_target = torch.full_like(predictions, smoothing / (n_classes - 1))
            smooth_target.scatter_(1, targets.unsqueeze(1), 1 - smoothing)
            return F.kl_div(F.log_softmax(predictions, dim=1), smooth_target, reduction="batchmean")

        # 主代码块
        outputs_target_temp = out_t / args.temperature
        target_softmax_out_temp = nn.Softmax(dim=1)(outputs_target_temp)

        # 计算目标熵权重
        target_entropy_weight = loss.Entropy(target_softmax_out_temp).detach()
        target_entropy_weight = 1 + torch.exp(-target_entropy_weight)
        target_entropy_weight = args.batch_size * target_entropy_weight / torch.sum(target_entropy_weight)

        # 计算多尺度协方差矩阵，加入熵权重
        cov_matrix_t = compute_multiscale_covariance(target_softmax_out_temp, target_entropy_weight, scales=[1, 2, 4])

        # 计算EMC损失
        num_classes = target_softmax_out_temp.size(1)
        mcc_loss = (torch.sum(cov_matrix_t) - torch.trace(cov_matrix_t)) / num_classes



        ###分类损失
        classifier_loss = criterion["classifier"](out_s, label_s)
        # classifier_loss = label_smoothing_loss(out_s, label_s, smoothing=0.1)  
        ##SDAT
        loss_sdat = 0.8*classifier_loss  + 0.2*mcc_loss
        loss_sdat.backward()

        # Calculate ϵ̂ (w) and add it to the weights
        optimizer_C.first_step(zero_grad=True)
        # Calculate task loss and domain loss
        feature, outC = model(input)
        y_s, y_t = outC.chunk(2, dim=0)
        classifier_loss = criterion["classifier"](y_s, label_s)
        softmax_out = nn.Softmax(dim=1)(outC)
        entropy = Entropy(softmax_out)
        coeff = calc_coeff(ep)
        transfer_loss = loss.CDAN_loss([feature, softmax_out], ad_model, entropy, coeff, random_layer=None)

        loss_sdat = classifier_loss + transfer_loss
        loss_sdat.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)


        optimizer.step()
        optimizer_C.second_step(zero_grad=True)

    print('Train Ep: {} \ttrian_target_dataset:{}\ttransfer_loss: {:.6f}\t classifier_loss: {:.6f} '.format(
    ep, len(data_loader_t.dataset), transfer_loss.item(), classifier_loss))


    return model

def test(data_loader,model):
    correct = 0
    test_pred_all = []
    test_all = []
    predict = np.array([], dtype=np.int64)
    test_loss = 0
    correct_add = 0
    size = 0
    pred_list, label_list = [], []

    model.eval()

    for batch_idx, data in enumerate(data_loader):
        img, label = data
        img, label = img.cuda(), label.cuda()
        with torch.no_grad():
            img, label = Variable(img), Variable(label)

        label_list.append(label.cpu().numpy())
        _,output = model(img)
        pred = output.data.max(1)[1]
        test_loss += nn.CrossEntropyLoss()(output, label).item()
        correct += pred.eq(label.data.cuda().view_as(pred)).sum().item()
        correct_add += pred.eq(label.data).cpu().sum()  # correct
        size += label.data.size()[0]  # total
        test_all = np.concatenate([test_all, label.data.cpu().numpy()])
        test_pred_all = np.concatenate([test_pred_all, pred.cpu().numpy()])
        pred= np.append(predict, pred.cpu().numpy())
        pred_list.append(pred)

    test_accuracy = 100. * float(correct) / size

    print('\nTest set: Average loss: {:.4f}, Accuracy: {}/{} ({:.1f}%)\n'.format(
        test_loss, correct, len(data_loader.dataset),
        100. * correct / len(data_loader.dataset)))

    # acc[flag] = 100. * float(correct_add) / size
    C = confusion_matrix(test_all, test_pred_all)
    A[flag, :] = np.diag(C) / np.sum(C, 1, dtype=float)
    k[flag] = cohen_kappa_score(test_all, test_pred_all)

    return correct,test_accuracy,pred,pred_list,label_list


def extract_full_feature_map(model, big_img, HalfWidth, stride=1, batch_size=32, device='cuda'):
    """
    提取整张大图的特征图（适用于无下采样模型）
    Args:
        model: BSP_CDAN模型
        big_img: [H, W, C] numpy数组
        HalfWidth: 训练时使用的HalfWidth
        stride: 滑动步长（建议1-4）
    Returns:
        full_feature: [H_feat, W_feat, C_feat] 特征图
    """
    H, W, C = big_img.shape
    patch_size = 2 * HalfWidth + 1
    model.eval()

    # 计算输出尺寸（输入输出同尺寸）
    feat_H = (H - patch_size) // stride + 1
    feat_W = (W - patch_size) // stride + 1
    full_feature = np.zeros((feat_H, feat_W, model.model_fc.dim))  # dim=200

    # 生成所有Patch坐标
    patches = []
    coords = []
    for i in range(0, H - patch_size + 1, stride):
        for j in range(0, W - patch_size + 1, stride):
            patch = big_img[i:i + patch_size, j:j + patch_size, :]
            patches.append(patch)
            coords.append((i, j))

    # 分批处理
    # 修改特征提取函数中的这一行：
    patches_tensor = torch.from_numpy(np.stack(patches).astype(np.float32)).permute(0, 3, 1, 2).to(device)

    with torch.no_grad():
        for k in range(0, len(patches_tensor), batch_size):
            batch = patches_tensor[k:k + batch_size]
            features = model(batch, return_feature_map=True)  # [B, 200, PH, PW]

            # 取中心点特征（或全局平均）
            center = features[:, :, HalfWidth, HalfWidth]  # [B, 200]
            # 或者：center = features.mean(dim=(2,3))

            # 填充特征图
            for idx in range(center.shape[0]):
                i, j = coords[k + idx]
                full_feature[i // stride, j // stride] = center[idx].cpu().numpy()

    return full_feature

# class GradCAM:
#     def __init__(self, model, target_layer):
#         self.model = model
#         self.target_layer = target_layer
#         self.gradients = None
#         self.activations = None
#
#         # 注册钩子
#         target_layer.register_forward_hook(self.save_activations)
#         target_layer.register_backward_hook(self.save_gradients)
#
#     def save_activations(self, module, input, output):
#         self.activations = output.detach()
#
#     def save_gradients(self, module, grad_input, grad_output):
#         self.gradients = grad_output[0].detach()
#
#     def __call__(self, x, class_idx=None):
#         # 前向传播
#         _, output = self.model(x)  # 明确解包元组
#         if class_idx is None:
#             class_idx = torch.argmax(output)
#
#         # 反向传播
#         self.model.zero_grad()
#         one_hot = torch.zeros_like(output)
#         one_hot[0][class_idx] = 1
#         output.backward(gradient=one_hot)
#
#         # 计算权重
#         weights = torch.mean(self.gradients, dim=(2, 3), keepdim=True)
#         cam = torch.sum(weights * self.activations, dim=1, keepdim=True)
#         cam = F.relu(cam)  # 只保留正向影响
#         cam = F.interpolate(cam, x.shape[2:], mode='bilinear', align_corners=False)
#         return cam.squeeze().cpu().numpy()

class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None

        # 注册钩子
        target_layer.register_forward_hook(self.save_activations)
        target_layer.register_backward_hook(self.save_gradients)

    def save_activations(self, module, input, output):
        self.activations = output.detach()

    def save_gradients(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def __call__(self, x, class_idx=None):
        # 前向传播
        _, output = self.model(x)  # 明确解包元组

        if class_idx is None:
            # 如果没有传入class_idx，则默认选择最大概率的类别
            class_idx = torch.argmax(output, dim=1)  # [B, H, W] 选择每个像素的最大类别

        # 如果 class_idx 是整数，我们需要将它转换为张量
        if isinstance(class_idx, int):
            class_idx = torch.tensor([class_idx], device=x.device)  # 将其转换为[batch_size]的张量

        # 反向传播
        self.model.zero_grad()

        # 如果传入了class_idx，则直接用它作为类别索引进行反向传播
        one_hot = torch.zeros_like(output)
        one_hot.scatter_(1, class_idx.view(-1, 1), 1)  # 将class_idx散布到正确位置
        output.backward(gradient=one_hot)

        # 计算权重
        weights = torch.mean(self.gradients, dim=(2, 3), keepdim=True)  # [B, C, 1, 1]
        cam = torch.sum(weights * self.activations, dim=1, keepdim=True)  # [B, 1, H, W]
        cam = F.relu(cam)  # 只保留正向影响
        cam = F.interpolate(cam, x.shape[2:], mode='bilinear', align_corners=False)
        return cam.squeeze().cpu().numpy()

def extract_full_attention_map(model: nn.Module,big_img: np.ndarray, HalfWidth: int,stride: int = 1,batch_size: int = 64,device: str = 'cuda', class_idx=None) -> np.ndarray:
    """
    生成整张遥感图像的视觉注意力图（兼容Grad-CAM等注意力机制）

    Args:
        model (nn.Module): 已加载的BSP_CDAN模型（需实现特征图返回功能）
        big_img (np.ndarray): 输入图像数组[H,W,C]，值域建议[0,1]
        HalfWidth (int): 训练时使用的半窗大小（实际patch_size=2*HalfWidth+1）
        stride (int): 滑动步长（建议设为patch_size//2以获得50%重叠）
        batch_size (int): 批处理大小（根据GPU内存调整）
        device (str): 计算设备
        class_idx (Optional[int]): 指定关注的类别索引（None表示自动选择最高概率类别）

    Returns:
        np.ndarray: 与输入同尺寸的注意力热力图[H,W]，值域[0,1]
    """
    # 参数校验
    assert len(big_img.shape) == 3, "输入图像格式应为[H,W,C]"
    H, W, C = big_img.shape
    patch_size = 2 * HalfWidth + 1


    ####################################更换目标卷积层   要注意层数不是简单的0123，有一个堆叠的关系， 最后一个层直接-1就行了
    # 初始化Grad-CAM
    target_layer = model.model_fc.conv_layers[5]  # 0,3,7,-1
    gradcam = GradCAM(model, target_layer)

    # 边缘填充（确保所有patch尺寸一致）
    pad_h = (patch_size - H % stride) % stride
    pad_w = (patch_size - W % stride) % stride
    padded_img = np.pad(big_img,
                        ((0, pad_h), (0, pad_w), (0, 0)),
                        mode='reflect')

    # 生成patch坐标（考虑填充后尺寸）
    new_H, new_W = padded_img.shape[:2]
    patches = []
    coords = []
    for i in range(0, new_H - patch_size + 1, stride):
        for j in range(0, new_W - patch_size + 1, stride):
            patch = padded_img[i:i + patch_size, j:j + patch_size]
            patches.append(patch)
            coords.append((i, j))

    # 分批处理（确保stack形状一致）
    full_attention = np.zeros((new_H, new_W), dtype=np.float32)
    count_map = np.zeros((new_H, new_W), dtype=np.float32)

    model.eval()
    with torch.set_grad_enabled(True):
        for k in range(0, len(patches), batch_size):
            batch_patches = patches[k:k + batch_size]
            batch_coords = coords[k:k + batch_size]

            # 转换为固定形状的张量
            batch_tensor = torch.stack([
                torch.from_numpy(p.astype(np.float32)).permute(2, 0, 1)
                for p in batch_patches
            ]).float().to(device)
            batch_tensor = (batch_tensor - 0.5) / 0.5  # 归一化

            # 计算注意力
            attention_maps = []
            for tensor in batch_tensor:
                cam = gradcam(tensor.unsqueeze(0), class_idx)
                attention_maps.append(cam)

            # 填充到整图
            for idx, (i, j) in enumerate(batch_coords):
                full_attention[i:i + patch_size, j:j + patch_size] += attention_maps[idx]
                count_map[i:i + patch_size, j:j + patch_size] += 1

    # 裁剪并归一化
    full_attention = full_attention[:H, :W]
    count_map = count_map[:H, :W]
    return full_attention / (count_map + 1e-10)

if __name__ == '__main__':

    seed_worker(args.seed)

    acc_test_list = np.zeros([args.num_trials, 1])
    metric_matrix = []
    HalfWidth = args.patch_size//2

    #######################################################################################
    img_tar, gt_tar_, LABEL_VALUES_tar, RGB_BANDS, palette = get_dataset(args.target_name, args.data_path)
    num_classes = int(gt_tar_.max())
    #######################################################################################

    acc = np.zeros([args.num_trials, 1])
    A = np.zeros([args.num_trials, num_classes])
    k = np.zeros([args.num_trials, 1])

    print("HalfWidth:",HalfWidth)

    for flag in range(args.num_trials):
        print('#######################idataset######################## ', flag)

        img_src, gt_src_, LABEL_VALUES_src, RGB_BANDS, palette = get_dataset(args.source_name, args.data_path)
        img_tar, gt_tar_, LABEL_VALUES_tar, RGB_BANDS, palette = get_dataset(args.target_name, args.data_path)


        sample_num_src = len(np.nonzero(gt_src_)[0])
        sample_num_tar = len(np.nonzero(gt_tar_)[0])

        num_classes = int(gt_tar_.max())
        N_BANDS = img_src.shape[-1]
        img_tar = img_tar[:, :, 0:N_BANDS]
        N_ROWS = img_tar.shape[0]
        N_COLS = img_tar.shape[1]

        hyperparams = vars(args)
        hyperparams.update(
            {'n_classes': num_classes, 'n_bands': N_BANDS, 'device': DEVICE, 'center_pixel': False,
             'supervision': 'full'})
        hyperparams = dict((k, v) for k, v in hyperparams.items() if v is not None)

        train_xs, train_ys = train_test_preclass(img_src, gt_src_, HalfWidth, args.training_sample_number_per_class)
        testX, testY, G_test, RandPerm, Row, Column = all_data(img_tar, gt_tar_, HalfWidth)  # (7826,5,5,72)

        train_dataset = TensorDataset(torch.tensor(train_xs), torch.tensor(train_ys))
        train_t_dataset = TensorDataset(torch.tensor(testX), torch.tensor(testY))

        train_loader_s = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, drop_last=True)
        train_loader_t = DataLoader(train_t_dataset, batch_size=args.batch_size, shuffle=True, drop_last=True)
        test_loader = DataLoader(train_t_dataset, batch_size=args.batch_size, shuffle=False)

        len_src_loader = len(train_loader_s)
        len_tar_train_loader = len(train_loader_t)
        len_src_dataset = len(train_loader_s.dataset)
        len_tar_train_dataset = len(train_loader_t.dataset)
        len_tar_dataset = len(test_loader.dataset)
        len_tar_loader = len(test_loader)

        print(hyperparams)
        print("train samples :", len_src_dataset)
        print("train tar samples :", len_tar_train_dataset)
        print("test samples:")
        print("Class No.      Numbers of samples")

        r = int(hyperparams['patch_size'] / 2) + 1
        img_src = np.pad(img_src, ((r, r), (r, r), (0, 0)), 'symmetric')
        img_tar = np.pad(img_tar, ((r, r), (r, r), (0, 0)), 'symmetric')
        gt_src = np.pad(gt_src_, ((r, r), (r, r)), 'constant', constant_values=(0, 0))
        gt_tar = np.pad(gt_tar_, ((r, r), (r, r)), 'constant', constant_values=(0, 0))

        for ClassNo in range(0, num_classes):
            print("%-16s%-16d" % (ClassNo, sum(sum(gt_tar == ClassNo))))
        print("total          ", sample_num_tar)

        num_features = 128
        net = BSP_CDAN(num_features,num_classes,N_BANDS,args.patch_size).cuda()
        ad_net = network.AdversarialNetwork(128 * num_classes, 1024).cuda()

        correct = 0
        for ep in range(args.num_epoch):
            model_net = train(ep, net,ad_net, train_loader_s, train_loader_t)
            t_correct, CCN_test_acc, predict,pred, label = test(test_loader,model_net)
            for class_idx in range(0, num_classes):  # Loop through each class
                if ep == 99:  # Save attention map at epoch 99 for all classes
                    attention_map = extract_full_attention_map(
                        model=model_net,
                        big_img=img_tar,
                        HalfWidth=HalfWidth,  # Keep consistent with training
                        stride=2,  # 50% overlap
                        class_idx=class_idx  # Focus on each class
                    )
                    np.save(
                        f'/autodl-fs/data/ASAL/results/map/Pavia/{args.target_name}_class{class_idx}_layer5_full_attention_map_epoch{ep}.npy',
                        attention_map)
                if t_correct > correct:
                    correct = t_correct
                    acc_temp = CCN_test_acc
                    if acc_temp > 0.5:
                        acc[flag] = acc_temp
                        best_predict_all = predict
                        best_G, best_RandPerm, best_Row, best_Column = G_test, RandPerm, Row, Column
                        results = metrics(np.concatenate(pred), np.concatenate(label), n_classes=gt_src.max())
                        # print(classification_report(np.concatenate(pred), np.concatenate(label),
                        #                             target_names=LABEL_VALUES_tar))
                    if (ep==0 or ep>72):
                        attention_map = extract_full_attention_map(
                            model=model_net,
                            big_img=img_tar,
                            HalfWidth=HalfWidth,  # 与训练时一致
                            stride=2,  # 50%重叠
                            class_idx=class_idx  # 关注第3类
                        )
                        np.save(f'/autodl-fs/data/ASAL/results/map/Pavia/{args.target_name}_class{class_idx}_layer5_full_attention_map_epoch{ep}.npy',
                                attention_map)
####################特征图的代码
                # feature_map = extract_full_feature_map(
                #     model=model_net,
                #     big_img=img_tar,  # [H, W, C]
                #     HalfWidth=HalfWidth,  # 必须与训练时一致
                #     stride=2  # 控制特征图密度
                # )
                # # 保存为.npy格式（保留所有维度信息）
                # np.save(f'/public/home/liur01/zmq/test/code/ours_main/map/F_map/full_feature_map_epoch{ep}.npy', feature_map)
##############################################

            print('source: {} to target: {} max correct: {} max accuracy{: .2f}%\n'.format(
                args.source_name, args.target_name, correct, 100. * correct / len_tar_dataset))



        io.savemat(os.path.join(args.save_path, 'results_' + str(int(flag + 1)) + 'times_' + args.source_name + '.mat'),
                   {'results': results})
        io.savemat(os.path.join(args.save_path, 'train_times_' + args.source_name + '.mat'),
                   {'acc_test_list': acc_test_list, 'lr': args.lr, 'lambda1': args.lambda1})

AA = np.mean(A, 1)
AAMean = np.mean(AA, 0)
AAStd = np.std(AA)
AMean = np.mean(A, 0)
AStd = np.std(A, 0)
OAMean = np.mean(acc)
OAStd = np.std(acc)
kMean = np.mean(k)
kStd = np.std(k)
print(acc)
print("average OA: " + "{:.2f}".format(OAMean) + " +- " + "{:.2f}".format(OAStd))
print("average AA: " + "{:.2f}".format(100 * AAMean) + " +- " + "{:.2f}".format(100 * AAStd))
print("average kappa: " + "{:.4f}".format(100 * kMean) + " +- " + "{:.4f}".format(100 * kStd))
print("accuracy for each class: ")


for i in range(len(best_predict_all)):
    best_G[best_Row[best_RandPerm[i]]][best_Column[best_RandPerm[i]]] = best_predict_all[i] + 1

io.savemat(os.path.join(args.save_path,
                        'ClassificationMap_0.5' + args.target_name + '_OA=' + str(
                            acc.max()) + '%.mat'),
           {'ClassificationMap': best_G})

results_all = []
for i in range(num_classes):
    print("Class " + str(i) + ": " + "{:.2f}".format(100 * AMean[i]) + " +- " + "{:.2f}".format(100 * AStd[i]))
    result_str = "Class " + str(i) + ": " + "{:.2f}".format(100 * AMean[i]) + " +- " + "{:.2f}".format(100 * AStd[i])
    results_all.append([f"Class {i}", "{:.2f}".format(100 * AMean[i]), "{:.2f}".format(100 * AStd[i])])

df = pd.DataFrame(results_all, columns=["Class", "Mean Accuracy (%)", "Std Deviation (%)"])
now_time = datetime.now()
time_str = datetime.strftime(now_time, '%m-%d_%H-%M-%S')
df.to_excel(os.path.join(args.save_path, args.target_name + '_metric' + time_str + '.xlsx'))



# import matplotlib.pyplot as plt
# def classification_map(map, groundTruth, dpi, savePath):
#
#     fig = plt.figure(frameon=False)
#     fig.set_size_inches(groundTruth.shape[1]*2.0/dpi, groundTruth.shape[0]*2.0/dpi)
#
#     ax = plt.Axes(fig, [0., 0., 1., 1.])
#     ax.set_axis_off()
#     ax.xaxis.set_visible(False)
#     ax.yaxis.set_visible(False)
#     fig.add_axes(ax)
#
#     ax.imshow(map)
#     fig.savefig(savePath, dpi = dpi)
#
#     return 0
#
#
# ###################################################
# hsi_pic = np.zeros((best_G.shape[0], best_G.shape[1], 3))
# for i in range(best_G.shape[0]):
#     for j in range(best_G.shape[1]):
#         if best_G[i][j] == 0:
#             hsi_pic[i, j, :] = [0, 0, 0]
#         if best_G[i][j] == 1:
#             hsi_pic[i, j, :] = [1, 0, 0]
#         if best_G[i][j] == 2:
#             hsi_pic[i, j, :] = [0, 1, 0]
#         if best_G[i][j] == 3:
#             hsi_pic[i, j, :] = [0, 0, 1]
#         if best_G[i][j] == 4:
#             hsi_pic[i, j, :] = [1, 1, 0]
#         if best_G[i][j] == 5:
#             hsi_pic[i, j, :] = [0, 1, 1]
#         if best_G[i][j] == 6:
#             hsi_pic[i, j, :] = [1, 0, 1]
#         if best_G[i][j] == 7:
#             hsi_pic[i, j, :] = [176/255, 48/255, 96/255]
#         if best_G[i][j] == 8:
#             hsi_pic[i, j, :] = [46/255, 139/255, 87/255]
#         if best_G[i][j] == 9:
#             hsi_pic[i, j, :] = [160/255, 32/255, 240/255]
#         if best_G[i][j] == 10:
#             hsi_pic[i, j, :] = [255/255, 127/255, 80/255]
#         if best_G[i][j] == 11:
#             hsi_pic[i, j, :] = [127/255, 255/255, 212/255]
#         if best_G[i][j] == 12:
#             hsi_pic[i, j, :] = [218/255, 112/255, 214/255]
#
#
# classification_map(hsi_pic[2:-2, 2:-2, :], best_G[2:-2, 2:-2], 24, "./results/hyrank_new/hyrank.png")


