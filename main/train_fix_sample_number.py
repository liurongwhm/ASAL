from __future__ import print_function
import argparse
import torch
from torch.utils.data import DataLoader
import os
import scipy.io as io
from sklearn.metrics import classification_report
import numpy as np
import pandas as pd
import sys

sys.path.append('/public/home/liur01/ljy/PycharmProject/compare_experiments/main')
from metric import process_list, calculate_metrics
from data_loader import get_sample_index, ListDataset, data_prefetcher
from utils_HSI import sample_gt, metrics, get_device, seed_worker
from datasets_origin import get_dataset
from drawResult import DrawResult
from datetime import datetime

parser = argparse.ArgumentParser(description='PyTorch compare experiments')
parser.add_argument('--method', type=str, default=, help='method')
parser.add_argument('--save_path', type=str, default="./results/",
                    help='the path to save the models')
parser.add_argument('--data_path', type=str, default='/public/home/liur01/ljy/Data/Pavia/',  # Houston,HyRANK,Pavia
                    help='the path to load the data')
parser.add_argument('--source_name', type=str, default='PaviaU',  # Houston13,Dioni,PaviaU
                    help='the name of the source dir')
parser.add_argument('--target_name', type=str, default='PaviaC',  # Houston18,Loukia,PaviaC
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
group_train.add_argument('--batch_size', type=int, default=100,
                         help="Batch size (optional, if absent will be set by the models")  # 100
parser.add_argument('--seed', type=int, default=2024, metavar='S',
                    help='random seed ')
parser.add_argument('--num_trials', type=int, default=5,
                    help='the number of trials')
parser.add_argument('--training_sample_number_per_class', type=float, default=200, help='training sample number')  # 200

args = parser.parse_args()
DEVICE = get_device(args.cuda)

if __name__ == '__main__':

    seed_worker(args.seed)

    num_classes = 0
    acc_test_list = np.zeros([args.num_trials, 1])
    metric_matrix = []

    for flag in range(args.num_trials):

        img_src, gt_src_, LABEL_VALUES_src, IGNORED_LABELS, RGB_BANDS, palette = get_dataset(args.source_name,
                                                                                             args.data_path)
        img_tar, gt_tar_, LABEL_VALUES_tar, IGNORED_LABELS, RGB_BANDS, palette = get_dataset(args.target_name,
                                                                                             args.data_path)
        if flag == 0:
            DrawResult(gt_src_, args.dataset_id, "train gt")
            DrawResult(gt_tar_, args.dataset_id, "test gt")

        sample_num_src = len(np.nonzero(gt_src_)[0])
        sample_num_tar = len(np.nonzero(gt_tar_)[0])

        num_classes = int(gt_tar_.max())
        N_BANDS = img_src.shape[-1]
        N_ROWS = img_tar.shape[0]
        N_COLS = img_tar.shape[1]

        hyperparams = vars(args)
        hyperparams.update({'n_classes': num_classes, 'n_bands': N_BANDS, 'ignored_labels': IGNORED_LABELS,
                            'device': DEVICE, 'center_pixel': False, 'supervision': 'full'})
        hyperparams = dict((k, v) for k, v in hyperparams.items() if v is not None)

        r = int(hyperparams['patch_size'] / 2) + 1
        img_src = np.pad(img_src, ((r, r), (r, r), (0, 0)), 'symmetric')
        img_tar = np.pad(img_tar, ((r, r), (r, r), (0, 0)), 'symmetric')
        gt_src = np.pad(gt_src_, ((r, r), (r, r)), 'constant', constant_values=(0, 0))
        gt_tar = np.pad(gt_tar_, ((r, r), (r, r)), 'constant', constant_values=(0, 0))

        # Generate the dataset
        train_src_index = get_sample_index(gt_src, args.training_sample_number_per_class)
        train_tar_index = get_sample_index(gt_tar, args.training_sample_number_per_class)
        test_gt_tar, _, testing_set, _ = sample_gt(gt_tar, 1, mode='random')

        g = torch.Generator()
        g.manual_seed(args.seed)

        train_dataset = ListDataset(img_src, gt_src, train_src_index, args.patch_size)
        train_loader = DataLoader(train_dataset, shuffle=True, batch_size=args.batch_size)
        train_tar_dataset = ListDataset(img_tar, gt_tar, train_tar_index, args.patch_size)
        train_tar_loader = DataLoader(train_tar_dataset, shuffle=True, batch_size=args.batch_size)
        test_dataset = ListDataset(img_tar, test_gt_tar, np.argwhere(test_gt_tar != 0), args.patch_size)
        test_loader = DataLoader(test_dataset, shuffle=False, batch_size=args.batch_size)

        len_src_loader = len(train_loader)
        len_tar_train_loader = len(train_tar_loader)
        len_src_dataset = len(train_loader.dataset)
        len_tar_train_dataset = len(train_tar_loader.dataset)
        len_tar_dataset = len(test_loader.dataset)
        len_tar_loader = len(test_loader)

        print(hyperparams)
        print("train samples :", len_src_dataset)
        print("train tar samples :", len_tar_train_dataset)
        print("test samples:")
        print("Class No.      Numbers of source domain samples")

        for ClassNo in range(1, num_classes + 1):
            print("%-16s%-16d" % (ClassNo, (gt_src == ClassNo).sum()))
        print("total          ", sample_num_tar)

        model =

        correct = 0

        for epoch in range(args.num_epoch):
            model = train(epoch,
                          model,
                          train_loader,
                          train_tar_loader,
                          args.num_epoch)

            if epoch % args.log_interval == 0:
                t_correct, CCN_test_acc, pred, label = test(model)
                if t_correct > correct:
                    correct = t_correct
                    acc = CCN_test_acc
                    if acc > 0.5:
                        acc_test_list[flag] = acc
                        results = metrics(np.concatenate(pred), np.concatenate(label),
                                          ignored_labels=hyperparams['ignored_labels'], n_classes=gt_src.max())
                        print(classification_report(np.concatenate(pred), np.concatenate(label),
                                                    target_names=LABEL_VALUES_tar))

            print('source: {} to target: {} max correct: {} max accuracy{: .2f}%\n'.format(
                args.source_name, args.target_name, correct, 100. * correct / len_tar_dataset))

        # output classification map
        prediction_matrix = np.zeros((N_ROWS, N_COLS), dtype=int)
        for index in range(sample_num_tar):
            prediction_matrix[int(test_dataset.indices[index][0] - r)][int(test_dataset.indices[index][1] - r)] = \
                results['prediction'][index] + 1

        out = calculate_metrics(prediction_matrix, gt_tar_)
        print("result:")
        for ClassNo in range(num_classes):
            print("%-16s%.2f%%" % (ClassNo + 1, out[ClassNo] * 100))
        print("%-16s%.2f%%" % ("OA(%)", out[num_classes] * 100))
        print("%-16s%.2f%%" % ("AA(%)", out[num_classes + 1] * 100))
        print("%-16s%.2f" % ("KAPPA×100", out[num_classes + 2] * 100))
        metric_matrix.append(out)

        io.savemat(os.path.join(args.save_path,
                                'ClassificationMap_' + str(int(flag + 1)) + 'times_' + args.target_name + '.mat'),
                   {'ClassificationMap': prediction_matrix})
        DrawResult(prediction_matrix, args.dataset_id, args.figure_title)

    metric_matrix = np.array(process_list(metric_matrix)) * 100
    # output to excel
    row_labels = [f'第{i}类' for i in range(1, num_classes + 1)] + ['OA(%)', 'AA(%)', 'KAPPA×100']
    col_labels = [f'实验{j}' for j in range(1, args.num_trials + 1)] + ['平均值', '标准差']
    df = pd.DataFrame(metric_matrix.T, columns=col_labels, index=row_labels)
    now_time = datetime.now()
    time_str = datetime.strftime(now_time, '%m-%d_%H-%M-%S')
    df.to_excel(
        os.path.join(args.save_path, args.method + '_' + args.target_name + '_lr=' + str(args.lr) + '_sampleNum=' + str(
            args.training_sample_number_per_class) + '_patchsize=' + str(
            args.patch_size) + '_' + time_str + '.xlsx'))
