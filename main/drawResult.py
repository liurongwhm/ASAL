import numpy as np
import matplotlib.pyplot as plt
import torch


def DrawResult(labels, imageID, title):
    # label:[h,w]
    # ID=1:Pavia University
    # ID=2:Indian Pines
    # ID=3:Houston
    # ID=4:HyRANK
    # ID=6:KSC

    # num_class = int(labels.max()) + 1
    row = labels.shape[0]
    col = labels.shape[1]
    labels = labels.flatten()

    if imageID == 1:
        num_class = 7
        # row = 610
        # col = 340
        palette = np.array([[216, 191, 216],
                            [0, 255, 0],
                            [0, 255, 255],
                            [45, 138, 86],
                            [255, 0, 255],
                            [255, 165, 0],
                            [159, 31, 239],
                            [255, 0, 0],
                            [255, 255, 0]])
        palette = palette * 1.0 / 255
    elif imageID == 2:
        # row = 145
        # col = 145
        palette = np.array([[255, 0, 0],
                            [0, 255, 0],
                            [0, 0, 255],
                            [255, 255, 0],
                            [0, 255, 255],
                            [255, 0, 255],
                            [176, 48, 96],
                            [46, 139, 87],
                            [160, 32, 240],
                            [255, 127, 80],
                            [127, 255, 212],
                            [218, 112, 214],
                            [160, 82, 45],
                            [127, 255, 0],
                            [216, 191, 216],
                            [238, 0, 0]])
        palette = palette * 1.0 / 255
    elif imageID == 3:
        # row = 210
        # col = 954
        num_class = 7
        palette = np.array([[255, 0, 0],
                            [0, 255, 0],
                            [0, 0, 255],
                            [255, 255, 0],
                            [0, 255, 255],
                            [255, 0, 255],
                            [176, 48, 96]])
        palette = palette * 1.0 / 255
    elif imageID == 4:
        num_class = 12
        palette = np.array([[255, 0, 0],
                            [0, 255, 0],
                            [0, 0, 255],
                            [255, 255, 0],
                            [0, 255, 255],
                            [255, 0, 255],
                            [176, 48, 96],
                            [46, 139, 87],
                            [160, 32, 240],
                            [255, 127, 80],
                            [127, 255, 212],
                            [218, 112, 214]])
        palette = palette * 1.0 / 255
    elif imageID == 6:
        # row = 512
        # col = 614
        palette = np.array([[94, 203, 55],
                            [255, 0, 255],
                            [217, 115, 0],
                            [179, 30, 0],
                            [0, 52, 0],
                            [72, 0, 0],
                            [255, 255, 255],
                            [145, 132, 135],
                            [255, 255, 172],
                            [255, 197, 80],
                            [60, 201, 255],
                            [11, 63, 124],
                            [0, 0, 255]])
        palette = palette * 1.0 / 255

    X_result = np.zeros((row * col, 3))
    for i in range(0, num_class):
        X_result[np.where(labels == i + 1), 0] = palette[i, 0]
        X_result[np.where(labels == i + 1), 1] = palette[i, 1]
        X_result[np.where(labels == i + 1), 2] = palette[i, 2]

    X_result = np.reshape(X_result, (row, col, 3))
    plt.axis("off")
    plt.imshow(X_result, interpolation='none')
    plt.title('%s' % title)
    plt.show()
    return X_result
