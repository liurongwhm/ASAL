# Adaptive Smooth Adversarial Learning for Cross-domain Hyperspectral Image Classification
<p align="center"><strong>IEEE Transactions on Geoscience and Remote Sensing, 2025</strong></p>

**Authors:** [Rong Liu](https://scholar.google.cz/citations?hl=zh-CN&user=R7SPwqEAAAAJ),  [Mengqing Zhou](https://scholar.google.com/citations?user=WqkvcNsAAAAJ&hl=zh-CN&oi=sra), [Jiaqi Yang](https://scholar.google.com/citations?user=cQAAdBYAAAAJ&hl) and Junjue Wang

**Paper Link:** https://ieeexplore.ieee.org/document/11201280

---

## 🌞 Model

![Model Architecture](./images/architecture.png)
<p align="center"><b>Figure 1.</b> Flowchart of the proposed framework.</p>

## 🛠 Installation

- CUDA Version 11.8
- python 3.8
- torch  2.0.0+cu118

## 🧱 Package preparation
- sklearn
- pandas
- h5py
- spectral
- imageio
- cleanlab
- openpyxl

## 📦 Data preparation
The dataset needs to be downloaded and placed in the project's `data` folder. The example is as follows:

| Dataset name | File name                                              | Remark                    |
|------------|------------------------------------------------------|-------------------------|
| Houston        | `Houston13.mat`,`Houston13_gt.mat`, `Houston18.mat`,`Houston18_gt.mat`                             | Kennedy Space Center   |
| Pavia         | `PaviaU.mat`, `PaviaU_gt.mat`,`PaviaC.mat`, `PaviaC_gt.mat`                        | Pavia University       |
| HyRANK         | `Dinoi.mat`,`Dinoi_gt.mat`, `Loukia.mat`, `Loukia_gt.mat` | Indian Pines           |
| C2Seg-AB         | `Augsburg.mat`, `Augsburg_gt.mat`,`Berlin.mat`, `Berlin_gt.mat`        | WHU_Hi_LongKou     |

Please make sure the data files are located in the `data` folder in the project root directory.

## 🔧 Usage
1. Install the dependent libraries required by the project
2. Clone this repo
```bash
git clone https://github.com/liurongwhm/ASAL.git
```
 3.Prepare the data set and other parameter settings

 4.Training and Testing
```bash
python main.py 
```
 5.Drawing feature maps
```bash
python F_main.py 
```
## 📝 Citation
If you find our paper helpful, please give a ⭐ and cite it as follows:
```bash
@ARTICLE{11007459,
  author={Liu, Rong and Zhou, Mengqing and Yang, Jiaqi and Sun, Jian and Wang, Junjue},
  journal={IEEE Transactions on Geoscience and Remote Sensing}, 
  title={Adaptive Smooth Adversarial Learning for Cross-domain Hyperspectral Image Classification}, 
  year={2025},
  volume={},
  number={},
  pages={1-17},
  keywords={Hyperspectral image classification; Deep learning; Adversarial learning; Cross-domain classification; Unsupervised domain adaptation},
  doi={10.1109/TGRS.2025.3620393}}
```
# 📖 Relevant Projects

[1] <strong>Dual Classification Head Self-training Network for Cross-scene Hyperspectral Image Classification, arxiv, 2025</strong> | [Paper](http://arxiv.org/abs/2502.17879)
<br><em>&ensp; &ensp; &ensp; Rong Liu, Junye Liang, Jiaqi Yang, Jiang He, Peng Zhu</em>

[2] <strong>Hyper-LKCNet: Exploring the Utilization of Large Kernel Convolution for Hyperspectral Image Classification, JSTARS, 2025</strong> | [Paper](https://ieeexplore.ieee.org/document/11007459) | [Code](https://github.com/liurongwhm/Hyper-LKNet)
<br><em>&ensp; &ensp; &ensp; Rong Liu, Zhilin Li, Jiaqi Yang, Jian Sun, Quanwei Liu</em>