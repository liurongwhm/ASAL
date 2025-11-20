import numpy as np
import torch
import scipy.io as sio
from sklearn.decomposition import PCA
from sklearn import preprocessing
import h5py
import torch.nn as nn
import torch.utils.data
from tqdm import tqdm
import os
import sys
# BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# MAIN_DIR = os.path.join(BASE_DIR, 'main')
# sys.path.append(MAIN_DIR)
sys.path.append('./main')
from utils_HSI import open_file2, open_file1

DATASETS_CONFIG = {
    'Houston13': {
        'img': 'Houston13.mat',
        'gt': 'Houston13_7gt.mat',
    },
    'Houston18': {
        'img': 'Houston18.mat',
        'gt': 'Houston18_7gt.mat',
    },
    'Shanghai': {
        'img': 'Shanghai.mat',
        'gt': 'Shanghai_gt.mat',
    },
    'Hangzhou': {
        'img': 'Hangzhou.mat',
        'gt': 'Hangzhou_gt.mat',
    },
    'Dioni': {
        'img': 'Dioni.mat',
        'gt': 'Dioni_gt_out68.mat',
    },
    'Loukia': {
        'img': 'Loukia.mat',
        'gt': 'Loukia_gt_out68.mat',
    },
    'PaviaU': {
        'img': 'PaviaU.mat',
        'gt': 'paviaU_gt_7.mat'
    },
    'PaviaC': {
        'img': 'Pavia.mat',
        'gt': 'pavia_gt_7.mat'
    },
    'augsburg_multimodal': {
        'img': 'augsburg_multimodal.mat',
        'gt': 'augsburg_multimodal.mat'
    },
    'berlin_multimodal': {
        'img': 'berlin_multimodal.mat',
        'gt': 'berlin_multimodal.mat'
    },
    'Indian': {
        'img': 'Indian.mat',
        'gt': 'Indian_gt.mat'
    },
    'Salinas': {
        'img': 'Salinas.mat',
        'gt': 'Salinas_gt.mat'
    },
    'augsburg': {
        'img': 'augsburg.mat',
        'gt': 'augsburg_gt.mat'
    },
    'berlin': {
        'img': 'berlin.mat',
        'gt': 'berlin_gt.mat'
    },
    'a7': {
        'img': 'Augsburg.mat',
        'gt': 'Augsburg_7gt.mat'
    },
    'b7': {
        'img': 'Berlin.mat',
        'gt': 'Berlin_7gt.mat'
    }


}

class TqdmUpTo(tqdm):
    """Provides `update_to(n)` which uses `tqdm.update(delta_n)`."""

    def update_to(self, b=1, bsize=1, tsize=None):
        """
        b  : int, optional
            Number of blocks transferred so far [default: 1].
        bsize  : int, optional
            Size of each block (in tqdm units) [default: 1].
        tsize  : int, optional
            Total size (in tqdm units). If [default: None] remains unchanged.
        """
        if tsize is not None:
            self.total = tsize
        self.update(b * bsize - self.n)  # will also set self.n = b * bsize

def get_dataset(dataset_name, target_folder="./", datasets=DATASETS_CONFIG):
    """ Gets the dataset specified by name and return the related components.
    Args:
        dataset_name: string with the name of the dataset
        target_folder (optional): folder to store the datasets, defaults to ./
        datasets (optional): dataset configuration dictionary, defaults to prebuilt one
    Returns:
        img: 3D hyperspectral image (WxHxB)
        gt: 2D int array of labels
        label_values: list of class names
        ignored_labels: list of int classes to ignore
        rgb_bands: int tuple that correspond to red, green and blue bands
    """
    palette = None

    if dataset_name not in datasets.keys():
        raise ValueError("{} dataset is unknown.".format(dataset_name))

    dataset = datasets[dataset_name]

    folder = target_folder  # + datasets[dataset_name].get('folder', dataset_name + '/')
    if dataset.get('download', False):
        # Download the dataset if is not present
        if not os.path.isdir(folder):
            os.mkdir(folder)
        for url in datasets[dataset_name]['urls']:
            # download the files
            filename = url.split('/')[-1]
            if not os.path.exists(folder + filename):
                with TqdmUpTo(unit='B', unit_scale=True, miniters=1,
                              desc="Downloading {}".format(filename)) as t:
                    urlretrieve(url, filename=folder + filename,
                                reporthook=t.update_to)
    elif not os.path.isdir(folder):
        print("WARNING: {} is not downloadable.".format(dataset_name))

    if dataset_name == 'Houston13':
        # Load the image
        img = open_file2(folder + 'Houston13.mat')['ori_data']
        img = torch.from_numpy(img).permute(1, 2, 0)

        rgb_bands = (43, 21, 11)

        gt = open_file2(folder + 'Houston13_7gt.mat')['map']

        label_values = ["1", "2", "3",
                        "4", "5",
                        "6", "7"]
        ignored_labels = [0]

    elif dataset_name == 'Houston18':
        # Load the image
        img = open_file2(folder + 'Houston18.mat')['ori_data']
        img = torch.from_numpy(img).permute(1, 2, 0)

        rgb_bands = (43, 21, 11)

        gt = open_file2(folder + 'Houston18_7gt.mat')['map']

        label_values = ["1", "2", "3",
                        "4", "5",
                        "6", "7"]
        ignored_labels = [0]

    elif dataset_name == 'Dioni':
        # Load the image
        img = open_file1(folder + 'Dioni.mat')['ori_data']
        img = torch.from_numpy(img.astype(np.float32))

        rgb_bands = (43, 21, 11)

        gt = open_file1(folder + 'Dioni_gt_out68.mat')['map']

        label_values = ["1", "2", "3",
                        "4", "5",
                        "6", "7",
                        "8", "9", "10",
                        "11", "12"]

        ignored_labels = [0]
    elif dataset_name == 'Loukia':
        # Load the image
        img = open_file1(folder + 'Loukia.mat')['ori_data']
        img = torch.from_numpy(img.astype(np.float32))
        rgb_bands = (43, 21, 11)

        gt = open_file1(folder + 'Loukia_gt_out68.mat')['map']

        label_values = ["1", "2", "3",
                        "4", "5",
                        "6", "7",
                        "8", "9", "10",
                        "11", "12"]

        ignored_labels = [0]

    elif dataset_name == 'PaviaU':
        # Load the image
        img = open_file1(folder + 'paviaU.mat')['ori_data']
        # img = torch.from_numpy(img).permute(1, 2, 0)

        rgb_bands = (43, 21, 11)

        gt = open_file1(folder + 'paviaU_7gt.mat')['map']

        label_values = ["1", "2", "3", "4", "5", "6", "7"]

        ignored_labels = [0]
    elif dataset_name == 'PaviaC':
        # Load the image
        img = open_file1(folder + 'paviaC.mat')['ori_data']
        # img = torch.from_numpy(img).permute(1, 2, 0)

        rgb_bands = (43, 21, 11)

        gt = open_file1(folder + 'paviaC_7gt.mat')['map']

        label_values = ["1", "2", "3", "4", "5", "6", "7"]

        ignored_labels = [0]
    elif dataset_name == 'Shanghai':
        # Load the image
        img = open_file1(folder + 'shanghai.mat')['ori_data']
        # img = torch.from_numpy(img).permute(1, 2, 0)

        rgb_bands = (43, 21, 11)

        gt = open_file1(folder + 'shanghai_gt.mat')['map']

        label_values = ["1", "2", "3"]

        ignored_labels = [0]
    elif dataset_name == 'Hangzhou':
        # Load the image
        img = open_file1(folder + 'hangzhou.mat')['ori_data']
        # img = torch.from_numpy(img).permute(1, 2, 0)

        rgb_bands = (43, 21, 11)

        gt = open_file1(folder + 'hangzhou_gt.mat')['map']

        label_values = ["1", "2", "3"]

        ignored_labels = [0]
    elif dataset_name == 'augsburg_multimodal':
        # Load the image
        img = sio.loadmat(folder + 'augsburg_multimodal.mat')['HSI']
        # img = torch.from_numpy(img).permute(1, 2, 0)

        rgb_bands = (43, 21, 11)

        gt = sio.loadmat(folder + 'augsburg_multimodal.mat')['label']

        label_values = ["1", "2", "3", "4", "5", "6", "7","8", "9", "10", "11", "12", "13"]

        ignored_labels = [0]
    elif dataset_name == 'berlin_multimodal':
        # Load the image
        img = sio.loadmat(folder + 'berlin_multimodal.mat')['HSI']
        # img = torch.from_numpy(img).permute(1, 2, 0)

        rgb_bands = (43, 21, 11)

        gt = sio.loadmat(folder + 'berlin_multimodal.mat')['label']

        label_values = ["1", "2", "3", "4", "5", "6", "7","8", "9", "10", "11", "12", "13"]

        ignored_labels = [0]
    elif dataset_name == 'Indian':
        # Load the image
        img = sio.loadmat(folder + 'Indian.mat')['indian_pines_corrected']
        # img = torch.from_numpy(img).permute(1, 2, 0)

        rgb_bands = (43, 21, 11)

        gt = sio.loadmat(folder + 'Indian_gt.mat')['indian_pines_gt']

        label_values = ["1", "2", "3", "4", "5", "6", "7","8", "9", "10", "11", "12", "13", "14", "15", "16"]

        ignored_labels = [0]
    elif dataset_name == 'Salinas':
        # Load the image
        img = sio.loadmat(folder + 'Salinas.mat')['salinas_corrected']
        # img = torch.from_numpy(img).permute(1, 2, 0)

        rgb_bands = (43, 21, 11)

        gt = sio.loadmat(folder + 'Salinas_gt.mat')['salinas_gt']

        label_values = ["1", "2", "3", "4", "5", "6", "7","8", "9", "10", "11", "12", "13", "14", "15", "16"]

        ignored_labels = [0]

    elif dataset_name == 'augsburg':
        # Load the image
        img = sio.loadmat(folder + 'augsburg.mat')['HSI']
        # img = torch.from_numpy(img).permute(1, 2, 0)

        rgb_bands = (43, 21, 11)

        gt = sio.loadmat(folder + 'augsburg_gt.mat')['label']

        label_values = ["1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12", "13", "14"]

        ignored_labels = [0]
    elif dataset_name == 'berlin':
        # Load the image
        img = sio.loadmat(folder + 'berlin.mat')['HSI']
        # img = torch.from_numpy(img).permute(1, 2, 0)

        rgb_bands = (43, 21, 11)

        gt = sio.loadmat(folder + 'berlin_gt.mat')['label']

        label_values = ["1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12", "13", "14"]

        ignored_labels = [0]


    elif dataset_name == 'a7':
        # Load the image
        with h5py.File(folder + 'Augsburg.mat', 'r') as f:
            img = np.array(f['ori_data'])  # 读取数据
            if img.shape[0] < img.shape[2]:  # 检查是否需要转置
                img = img.transpose(2, 1, 0)  # 调整为 (H, W, C) 格式

        rgb_bands = (43, 21, 11)

        # Load the ground truth
        with h5py.File(folder + 'Augsburg_7gt.mat', 'r') as f:
            gt = np.array(f['map'])
            if gt.shape[0] > gt.shape[1]:  # 检查是否需要转置
                gt = gt.T  # 转置成 (H, W) 格式

        label_values = ["1", "2", "3", "4", "5", "6", "7"]
        ignored_labels = [0]

    elif dataset_name == 'b7':
        # Load the image
        with h5py.File(folder + 'Berlin.mat', 'r') as f:
            img = np.array(f['ori_data'])
            if img.shape[0] < img.shape[2]:  # 检查是否需要转置
                img = img.transpose(2, 1, 0)  # 调整为 (H, W, C) 格式

        rgb_bands = (43, 21, 11)

        # Load the ground truth
        with h5py.File(folder + 'Berlin_7gt.mat', 'r') as f:
            gt = np.array(f['map'])
            if gt.shape[0] < gt.shape[1]:  # 检查是否需要转置
                gt = gt.T  # 转置成 (H, W) 格式

        label_values = ["1", "2", "3", "4", "5", "6", "7"]
        ignored_labels = [0]


    else:
        # Custom dataset
        img, gt, rgb_bands, ignored_labels, label_values, palette = CUSTOM_DATASETS_CONFIG[dataset_name]['loader'](
            folder)

    # Filter NaN out
    nan_mask = np.isnan(img.sum(axis=-1))  # Pavia
    # nan_mask = np.isnan(img.sum(axis=-1)).bool()
    if np.count_nonzero(nan_mask) > 0:
        print(
            "Warning: NaN have been found in the data. It is preferable to remove them beforehand. Learning on NaN data is disabled.")
    # img[nan_mask] = 0
    # # 修改后的代码片段
    # # img[nan_mask.bool()] = 0
    # gt[nan_mask] = 0
    # ignored_labels.append(0)
    #
    # ignored_labels = list(set(ignored_labels))
    # # Normalization
    # img = np.asarray(img, dtype='float32')
    #
    # m, n, d = img.shape[0], img.shape[1], img.shape[2]
    # img = img.reshape((m * n, -1))
    # img = img / img.max()
    # img_temp = np.sqrt(np.asarray((img ** 2).sum(1)))
    # img_temp = np.expand_dims(img_temp, axis=1)
    # img_temp = img_temp.repeat(d, axis=1)
    # img_temp[img_temp == 0] = 1
    # img = img / img_temp
    # img = np.reshape(img, (m, n, -1))

    return img, gt, label_values, rgb_bands, palette


def flip(data):
    y_4 = np.zeros_like(data)
    y_1 = y_4
    y_2 = y_4
    first = np.concatenate((y_1, y_2, y_1), axis=1)
    second = np.concatenate((y_4, data, y_4), axis=1)
    third = first
    Data = np.concatenate((first, second, third), axis=0)
    return Data

def load_data(image_file, label_file):
    image_data = sio.loadmat(image_file)
    label_data = sio.loadmat(label_file)
    # print(image_data.keys()) #mine

    data_key = image_file.split('/')[-1].split('.')[0]
    label_key = label_file.split('/')[-1].split('.')[0]
    data_all = image_data[data_key]  # dic-> narray , KSC:ndarray(512,217,204)
    GroundTruth = label_data[label_key]

    Data_Band_Scaler = data_all

    # data = data_all.reshape(np.prod(data_all.shape[:2]), np.prod(data_all.shape[2:]))  # (111104,204)
    # data_scaler = preprocessing.scale(data)  #标准化 (X-X_mean)/X_std,
    # Data_Band_Scaler = data_scaler.reshape(data_all.shape[0], data_all.shape[1],data_all.shape[2])

    return Data_Band_Scaler, GroundTruth  # image:(512,217,3),label:(512,217)

def normalization(data):
    _range = np.max(data) - np.min(data)
    return (data - np.min(data)) / _range

def load_data_AB(image_file):

    # with h5py.File(image_file, 'r') as f:
    #     Data_Band_Scaler = f['HSI'][()]
    #     GroundTruth = f['HSI'][()]
    image_data = sio.loadmat(image_file)
    Data_Band_Scaler = image_data['HSI']
    Data_Band_Scaler = Data_Band_Scaler.astype(np.float32)
    GroundTruth = image_data['label']

    norm = normalization
    Data_Band_Scaler = norm(Data_Band_Scaler)

    return Data_Band_Scaler, GroundTruth

def load_data_Wuhan(image_file):
    with h5py.File(image_file, 'r') as f:
        image_data= h5py.File(image_file, 'r')
    hsi = np.array(image_data['HSI'])
    with h5py.File(image_file, 'r') as f:
        label_data = h5py.File(image_file, 'r')
    GroundTruth = np.transpose(label_data['label'])
    col = GroundTruth.shape[0]
    row = GroundTruth.shape[1]

    hsi_matrix = np.reshape(np.transpose(hsi), (hsi.shape[1] * hsi.shape[2], hsi.shape[0]))  # 2903*4492 116
    pca = PCA(n_components=10)
    pca.fit_transform(hsi_matrix)
    newspace = pca.components_
    newspace = newspace.transpose()  # 116*10
    hsi_matrix = np.matmul(hsi_matrix, newspace)  # 2903*4492 10
    hsi_cube = np.transpose(np.reshape(hsi_matrix, (hsi.shape[2], hsi.shape[1], pca.n_components_)))
    del hsi

    mm = nn.Upsample(scale_factor=3, mode='nearest', align_corners=None)
    hsi1 = mm(torch.from_numpy(hsi_cube).unsqueeze(0)).squeeze().numpy()
    hsi1 = np.transpose(hsi1)
    Data_Band_Scaler = hsi1[:col, :row, :]
    del hsi1



    return Data_Band_Scaler, GroundTruth  # image:(512,217,3),label:(512,217)

def cubeData(file_path):
    total = sio.loadmat(file_path)

    data1 = total['DataCube1']
    data2 = total['DataCube2']
    gt1 = total['gt1']
    gt2 = total['gt2']

    print(total.keys())

    data_s = data1.reshape(np.prod(data1.shape[:2]), np.prod(data1.shape[2:]))  # (111104,204)
    data_scaler_s = preprocessing.scale(data_s)  #标准化 (X-X_mean)/X_std,
    Data_Band_Scaler_s = data_scaler_s.reshape(data1.shape[0], data1.shape[1],data1.shape[2])
    data_t = data2.reshape(np.prod(data2.shape[:2]), np.prod(data2.shape[2:]))  # (111104,204)
    data_scaler_t = preprocessing.scale(data_t)  #标准化 (X-X_mean)/X_std,
    Data_Band_Scaler_t = data_scaler_t.reshape(data2.shape[0], data2.shape[1],data2.shape[2])

    return Data_Band_Scaler_s,Data_Band_Scaler_t, gt1,gt2

def load_data03(image_file, label_file):
    image_data = sio.loadmat(image_file)
    label_data = sio.loadmat(label_file)

    # print(image_data.keys())
    # print(label_data.keys())
    data_all = image_data['ori_data']

    GroundTruth = label_data['map']

    data = data_all.reshape(np.prod(data_all.shape[:2]), np.prod(data_all.shape[2:]))  # (111104,204)
    data_scaler = preprocessing.scale(data)
    Data_Band_Scaler = data_scaler.reshape(data_all.shape[0], data_all.shape[1], data_all.shape[2])

    # Data_Band_Scaler = data_all
    return Data_Band_Scaler, GroundTruth

def all_data(Data_Band_Scaler, GroundTruth,HalfWidth):

    [nRow, nColumn, nBand] = Data_Band_Scaler.shape

    '''label start'''
    data_band_scaler = flip(Data_Band_Scaler)  # (1830, 1020, 103)
    groundtruth = flip(GroundTruth)  # (1830, 1020)

    HalfWidth = HalfWidth
    G = groundtruth[nRow - HalfWidth:2 * nRow + HalfWidth, nColumn - HalfWidth:2 * nColumn + HalfWidth]  # (642, 372)
    data = data_band_scaler[nRow - HalfWidth:2 * nRow + HalfWidth, nColumn - HalfWidth:2 * nColumn + HalfWidth, :]  # (642, 372, 103)

    [Row, Column] = np.nonzero(G)
    train = {}
    m = int(np.max(G))
    #取样
    for i in range(m):
        indices = [j for j, x in enumerate(Row.ravel().tolist()) if G[Row[j], Column[j]] == i + 1]  # G ndarray Row中的索引
        np.random.shuffle(indices)  #
        train[i] = indices

    train_indices = []

    for i in range(m):
        train_indices += train[i]
    np.random.shuffle(train_indices)

    nTrain = len(train_indices)  # 520

    trainX = np.zeros([nTrain,  nBand, 2 * HalfWidth + 1, 2 * HalfWidth + 1], dtype=np.float32)
    trainY = np.zeros([nTrain], dtype=np.int64)

    RandPerm = train_indices
    RandPerm = np.array(RandPerm)
    for i in range(nTrain):
        trainX[i, :, :, :] = np.transpose(data[Row[RandPerm[i]] - HalfWidth: Row[RandPerm[i]] + HalfWidth + 1, \
                             Column[RandPerm[i]] - HalfWidth: Column[RandPerm[i]] + HalfWidth + 1, :], (2,0,1))
        trainY[i] = G[Row[RandPerm[i]], Column[RandPerm[i]]].astype(np.int64)
    trainY = trainY - 1

    return trainX,trainY,G,RandPerm,Row, Column

# def all_data(Data_Band_Scaler, GroundTruth, HalfWidth):
#     print(Data_Band_Scaler.shape)
#     [nRow, nColumn, nBand] = Data_Band_Scaler.shape
#
#     '''label start'''
#     data_band_scaler = flip(Data_Band_Scaler)  # (1830, 1020, 103)
#     groundtruth = flip(GroundTruth)  # (1830, 1020)
#
#     HalfWidth = HalfWidth
#     G = groundtruth[nRow - HalfWidth:2 * nRow + HalfWidth, nColumn - HalfWidth:2 * nColumn + HalfWidth]  # (642, 372)
#     data = data_band_scaler[nRow - HalfWidth:2 * nRow + HalfWidth, nColumn - HalfWidth:2 * nColumn + HalfWidth, :]  # (642, 372, 103)
#
#     [Row, Column] = np.nonzero(G)
#     train = {}
#     m = int(np.max(G))
#     # 取样
#     for i in range(m):
#         indices = [j for j, x in enumerate(Row.ravel().tolist()) if G[Row[j], Column[j]] == i + 1]  # G ndarray Row中的索引
#         np.random.shuffle(indices)
#         train[i] = indices
#
#     train_indices = []
#
#     for i in range(m):
#         train_indices += train[i]
#     np.random.shuffle(train_indices)
#
#     print('the number of target:', len(train_indices))  # 520
#     nTrain = len(train_indices)  # 520
#
#     num_samples_per_patch = 64
#     num_patches = nTrain // num_samples_per_patch
#     num_extra_samples = num_samples_per_patch - (nTrain % num_samples_per_patch)
#
#     trainX = np.zeros([nTrain + num_extra_samples, nBand, 2 * HalfWidth + 1, 2 * HalfWidth + 1], dtype=np.float32)
#     trainY = np.zeros([nTrain + num_extra_samples], dtype=np.int64)
#
#     RandPerm = train_indices
#     RandPerm = np.array(RandPerm)
#
#     for i in range(nTrain):
#         trainX[i, :, :, :] = np.transpose(data[Row[RandPerm[i]] - HalfWidth: Row[RandPerm[i]] + HalfWidth + 1,
#                                                  Column[RandPerm[i]] - HalfWidth: Column[RandPerm[i]] + HalfWidth + 1, :], (2, 0, 1))
#         trainY[i] = G[Row[RandPerm[i]], Column[RandPerm[i]]].astype(np.int64)
#
#     # 在最后一个 patch 中添加额外的样本
#     extra_indices = np.random.choice(nTrain, num_extra_samples, replace=False)
#     for i in range(num_extra_samples):
#         trainX[nTrain + i, :, :, :] = trainX[extra_indices[i]]
#         trainY[nTrain + i] = trainY[extra_indices[i]]
#
#     trainY = trainY - 1
#
#     print('all data shape', trainX.shape)
#     print('all label shape', trainY.shape)
#
#     return trainX, trainY, G, RandPerm, Row, Column
#

def train_test_preclass(Data_Band_Scaler, GroundTruth,HalfWidth,labeled_number):
    [nRow, nColumn, nBand] = Data_Band_Scaler.shape
    data_band_scaler = flip(Data_Band_Scaler)  # (1830, 1020, 103)
    groundtruth = flip(GroundTruth)  # (1830, 1020)

    HalfWidth = HalfWidth
    G = groundtruth[nRow - HalfWidth:2 * nRow + HalfWidth, nColumn - HalfWidth:2 * nColumn + HalfWidth]  # (642, 372)
    data = data_band_scaler[nRow - HalfWidth:2 * nRow + HalfWidth, nColumn - HalfWidth:2 * nColumn + HalfWidth, :]  # (642, 372, 103)
    [Row, Column] = np.nonzero(G)  # (42776,) (42776,) 根据G确定样本所在的行和列

    labels_loc = {}
    train = {}
    test = {}
    m = int(np.max(G))  # 7
    
    #标样本的个数
    nlabeled = labeled_number

    #取样
    for i in range(m):
        indices = [j for j, x in enumerate(Row.ravel().tolist()) if G[Row[j], Column[j]] == i + 1]  # G ndarray Row中的索引
        np.random.shuffle(indices)  #
        nb_val = nlabeled  # 200

        labels_loc[i] = indices

        train[i] = indices[:nb_val]  #
        test[i] = indices[nb_val:]

    train_indices = []
    test_indices = []
    
    for i in range(m):
        train_indices += train[i]
        test_indices += test[i]
    np.random.shuffle(train_indices) # let the same class has different index
    np.random.shuffle(test_indices)
   
    print('the number of the train samples:', len(train_indices))  # 520
    print('the number of the test samples:', len(test_indices))  # 520

    nTrain = len(train_indices)
    nTest = len(test_indices) 
    
    trainX = np.zeros([nTrain,  nBand, 2 * HalfWidth + 1, 2 * HalfWidth + 1], dtype=np.float32)
    trainY = np.zeros([nTrain], dtype=np.int64)
    testX = np.zeros([nTest,  nBand, 2 * HalfWidth + 1, 2 * HalfWidth + 1], dtype=np.float32)
    testY = np.zeros([nTest], dtype=np.int64)

    RandPerm = train_indices + test_indices
    RandPerm = np.array(RandPerm)
    for i in range(nTrain):
        trainX[i, :, :, :] = np.transpose(data[Row[RandPerm[i]] - HalfWidth: Row[RandPerm[i]] + HalfWidth + 1, \
                             Column[RandPerm[i]] - HalfWidth: Column[RandPerm[i]] + HalfWidth + 1, :], (2,0,1))
        trainY[i] = G[Row[RandPerm[i]], Column[RandPerm[i]]].astype(np.int64)
    trainY = trainY - 1

    for i in range(nTest):
        testX[i, :, :, :] = np.transpose(data[Row[RandPerm[i+nTrain]] - HalfWidth: Row[RandPerm[i+nTrain]] + HalfWidth + 1, \
                             Column[RandPerm[i+nTrain]] - HalfWidth: Column[RandPerm[i+nTrain]] + HalfWidth + 1, :], (2,0,1))
        testY[i] = G[Row[RandPerm[i+nTrain]], Column[RandPerm[i+nTrain]]].astype(np.int64)
    testY = testY - 1

    return trainX,trainY


