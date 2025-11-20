import numpy as np
from sklearn.metrics import cohen_kappa_score


def calculate_metrics(prediction_matrix, gt):
    if prediction_matrix.shape != gt.shape:
        raise ValueError('The shapes of prediction_matrix and gt are not the same.')
    N = int(np.max([prediction_matrix.max(), gt.max()]))
    Acc_list = []
    for i in range(1, N + 1):
        Acc_i = ((prediction_matrix == i) & (gt == i)).sum() / (gt == i).sum()
        Acc_list.append(Acc_i)

    OA = ((prediction_matrix == gt) & (gt != 0)).sum() / (gt != 0).sum()
    AA = np.mean(Acc_list)
    KAPPA = cohen_kappa_score((gt[gt != 0]).flatten(), prediction_matrix[gt != 0].flatten())

    result = np.array(Acc_list + [OA, AA, KAPPA])
    return result


def process_list(l):
    l_np = np.array(l)
    mean_list = l_np.mean(axis=0).tolist()
    std_list = l_np.std(axis=0).tolist()
    l.extend([mean_list, std_list])
    return l


class recorder:
    def __init__(self):
        self.CNN_acc_values = []
        self.CNN_tar_acc_values = []
        self.CNN_cls_loss_values = []
        self.lmmd_loss_values = []
        self.selftraining_loss_values = []
        self.epoch_loss_values = []

    def record(self, CNN_acc_values, CNN_tar_acc_values, CNN_cls_loss_values, lmmd_loss_values,
               selftraining_loss_values, epoch_loss_values):
        self.CNN_acc_values.append(CNN_acc_values)
        self.CNN_tar_acc_values.append(CNN_tar_acc_values)
        self.CNN_cls_loss_values.append(CNN_cls_loss_values)
        self.lmmd_loss_values.append(lmmd_loss_values)
        self.selftraining_loss_values.append(selftraining_loss_values)
        self.epoch_loss_values.append(epoch_loss_values)

    def output(self):
        return self.CNN_acc_values, self.CNN_tar_acc_values, self.CNN_cls_loss_values, self.lmmd_loss_values, self.selftraining_loss_values, self.epoch_loss_values
