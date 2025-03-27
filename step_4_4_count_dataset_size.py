import os, sys
import time
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import random
from torch.autograd import Variable
from torchvision import transforms, datasets
import torchvision
from torch.utils.data import Dataset, DataLoader, Subset
from PIL import Image
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import matplotlib
import numpy as np
import pandas as pd
from collections import Counter
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
# from skimage import io
# import torchvision.datasets.mnist as mnist

matplotlib.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size'] = 12

def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False  # 禁用自动选择最佳方法

# 设置随机种子
random_seed = 7
setup_seed(random_seed)

fileFolder = os.path.abspath(os.path.dirname(__file__))
datasetFolder = os.path.join(fileFolder, "bailiRes", "wholeDataset3s_new_56px_framerate", "dataset3s")
os.chdir(datasetFolder)
print(f"current workspace: {os.getcwd()}")
modelFolder = os.path.join(fileFolder, "bailiRes", "wholeDataset3s_new_56px_framerate", "modelRes3s", "CNN_no5x5_cbam_gray") # os.getcwd() + '\\bailiRes\\CNNFigs\\'
os.makedirs(modelFolder, exist_ok=True)
# imageTypes = ["gray", "RGB"]
imageTypes = ["gray"]
datasetNames = ['trajLen_3', 'trajLen_5', 'trajLen_10', 'trajLen_15', 'trajLen_20']
figureNames = {'trajLen_3': "3s trajectory duration", 'trajLen_5': "5s trajectory duration",
                  'trajLen_10': "10s trajectory duration", 'trajLen_15': "15s trajectory duration",
                  'trajLen_20': "20s trajectory duration"}
durationDict = {'trajLen_3': 3, 'trajLen_5': 5,
                  'trajLen_10': 10, 'trajLen_15': 15,
                  'trajLen_20': 20}

# ---------------------------
# CBAM 注意力模块（通道 + 空间）
# ---------------------------
class CBAM(nn.Module):
    def __init__(self, in_channel, reduction=4, kernel_size=3):
        super(CBAM, self).__init__()
        # 通道注意力部分
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(
            nn.Linear(in_channel, in_channel // reduction, bias=False),
            nn.ReLU(),
            nn.Linear(in_channel // reduction, in_channel, bias=False)
        )
        self.sigmoid = nn.Sigmoid()
        # 空间注意力部分
        self.spatial_conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size//2, bias=False)

    def forward(self, x):
        b, c, h, w = x.size()
        # 通道注意力
        avg_out = self.mlp(self.avg_pool(x).view(b, c))
        max_out = self.mlp(self.max_pool(x).view(b, c))
        channel_attn = self.sigmoid(avg_out + max_out).view(b, c, 1, 1)
        x_out = x * channel_attn
        # 空间注意力
        avg_pool_spatial = torch.mean(x_out, dim=1, keepdim=True)
        max_pool_spatial, _ = torch.max(x_out, dim=1, keepdim=True)
        spatial_attn = self.sigmoid(self.spatial_conv(torch.cat([avg_pool_spatial, max_pool_spatial], dim=1)))
        out = x_out * spatial_attn
        return out

# ---------------------------
# 多尺度多方向卷积模块
# ---------------------------
class MultiScaleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(MultiScaleConv, self).__init__()
        # 4个分支，确保 out_channels 能被4整除
        assert out_channels % 4 == 0, "out_channels must be divisible by 4"
        branch_channels = out_channels // 4

        # 分支1：1×1 卷积
        self.branch_1x1 = nn.Sequential(
            nn.Conv2d(in_channels, branch_channels, kernel_size=1, padding=0),
            nn.ReLU(inplace=True)
        )
        # 分支2：水平 1×3 卷积
        self.branch_h3 = nn.Sequential(
            nn.Conv2d(in_channels, branch_channels, kernel_size=(1,3), padding=(0,1)),
            nn.ReLU(inplace=True)
        )
        # # 分支3：垂直 3×1 卷积
        # self.branch_v3 = nn.Sequential(
        #     nn.Conv2d(in_channels, branch_channels, kernel_size=(3,1), padding=(1,0)),
        #     nn.ReLU(inplace=True)
        # )
        # 分支4：水平 1×5 卷积
        self.branch_h5 = nn.Sequential(
            nn.Conv2d(in_channels, branch_channels, kernel_size=(1,5), padding=(0,2)),
            nn.ReLU(inplace=True)
        )
        # # 分支5：垂直 5×1 卷积
        # self.branch_v5 = nn.Sequential(
        #     nn.Conv2d(in_channels, branch_channels, kernel_size=(5,1), padding=(2,0)),
        #     nn.ReLU(inplace=True)
        # )
        # 分支6：标准 3×3 卷积（综合/斜向特征）
        self.branch_3x3 = nn.Sequential(
            nn.Conv2d(in_channels, branch_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )
        # # 分支7：标准 5×5 卷积
        # self.branch_5x5 = nn.Sequential(
        #     nn.Conv2d(in_channels, branch_channels, kernel_size=5, padding=2),
        #     nn.ReLU(inplace=True)
        # )

    def forward(self, x):
        out1 = self.branch_1x1(x)
        out2 = self.branch_h3(x)
        # out3 = self.branch_v3(x)
        out4 = self.branch_h5(x)
        # out5 = self.branch_v5(x)
        out6 = self.branch_3x3(x)
        # out7 = self.branch_5x5(x)
        # return torch.cat([out1, out2, out3, out4, out5, out6, out7], dim=1)  # [B, out_channels, H, W]
        return torch.cat([out1, out2, out4, out6], dim=1)  # [B, out_channels, H, W]

# ----------------------------
# 空间金字塔池化模块
# ----------------------------
class SpatialPyramidPooling(nn.Module):
    def __init__(self, levels=[1, 2, 4]):
        super(SpatialPyramidPooling, self).__init__()
        self.levels = levels

    def forward(self, x):
        b, c, h, w = x.size()
        pooled_outputs = []
        for level in self.levels:
            pool = F.adaptive_max_pool2d(x, output_size=(level, level))
            pooled_outputs.append(pool.view(b, -1))
        return torch.cat(pooled_outputs, dim=1)

# ---------------------------
# 主网络
# ---------------------------
class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        # 第一层：使用 MultiScaleConv 输出 35 通道（7分支×5通道），不下采样以保留细节
        self.conv1 = nn.Sequential(
            MultiScaleConv(1, 32),
            CBAM(in_channel=32, reduction=4, kernel_size=3)
        )
        # 第二层：使用 MultiScaleConv 输出 70 通道，然后下采样
        self.conv2 = nn.Sequential(
            MultiScaleConv(32, 64),
            CBAM(in_channel=64, reduction=4, kernel_size=3)
        )
        # self.down2 = nn.Conv2d(70, 70, kernel_size=3, stride=2, padding=1)  # 224→112
        
        # 第三层：使用 MultiScaleConv 输出 120 通道，然后下采样
        self.conv3 = nn.Sequential(
            MultiScaleConv(64, 128),
            CBAM(in_channel=128, reduction=4, kernel_size=3)
        )
        # self.down3 = nn.Conv2d(140, 140, kernel_size=3, stride=2, padding=1)  # 112→56
        
        # 对 conv3 的输出加入 CBAM 注意力模块（包含空间和通道注意力）
        self.cbam = CBAM(in_channel=128, reduction=4, kernel_size=3)

        self.spp = SpatialPyramidPooling(levels=[1, 2, 4])
        self.fc = nn.Sequential(
            nn.Linear(128 * (1 + 4 + 16), 1024),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(1024, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Linear(64, 3)
        )

    def forward(self, x):
        # 假设输入 x: [B,3,56,56]
        x = self.conv1(x)      # 输出尺寸保持 56×56, 通道 35
        x = self.conv2(x)      # 输出 70 通道, 56×56
        # x = self.pool2(x)      # 下采样到 28×28, 通道 70
        x = self.conv3(x)      # 输出 140 通道, 28×28
        # x = self.pool3(x)      # 下采样到 14×14, 通道 140
        
        # 加入 CBAM 注意力模块
        # x = self.cbam(x)       # [B,140,14,14]
        
        # 使用空间金字塔池化代替全局池化
        x = self.spp(x)              # [B, 140*(1+4+16)] = [B, 2940]
        x = self.fc(x)                   # [B,3]
        return x

# ---------------------------
# 关于层数的讨论
# ---------------------------
# 对于56×56像素的输入图片，上述网络使用了三层多尺度卷积模块（其中第二、第三层后都有下采样），
# 最终特征图尺寸为14×14，理论上这对于提取局部线段特征已经足够，
# 因为多尺度模块能够捕捉到不同方向和不同长度的线段信息，
# 同时加入了 CBAM 注意力机制以强化关键特征。
#
# 如果实验中发现性能不够好，可以尝试增加层数或调整下采样比例，但要注意
# 输入分辨率较低时，过多的下采样可能导致细节丢失。

def convert_to_rgb(image):
    print(f"Image mode: {image.mode}")
    return image.convert('L') # if image.mode == 'RGBA' else image
transform = transforms.Compose([
    transforms.Lambda(convert_to_rgb),
    transforms.ToTensor()
])

# 定义函数统计并打印每个数据集中各类别的分布情况
def print_distribution(subset, subset_name):
    # 利用 subset.indices 获取对应的标签
    labels = [subset.dataset.imgs[i][1] for i in subset.indices]
    count = Counter(labels)
    total = len(labels)
    print(f"\n{subset_name} dataset distribution with length: {len(subset)}")
    for label, cnt in count.items():
        # 利用 dataset.classes 获取类别名称
        class_name = subset.dataset.classes[label]
        print(f"    {class_name}: {cnt} images, proportion: {cnt/total:.2%}")

test_df = pd.DataFrame(columns=["Image_Type", "Trajectory_Duration", "Loss", "Accuracy", "Precision", "Recall", "F1-score", "AUC-ROC"])
test_df_idx = 0
for imageType in imageTypes:
    print(f"============= Image Type: {imageType} =================")
    for datasetName in datasetNames:
        print(f"############# Dataset: {datasetName} ################")
        train_df = pd.DataFrame(columns=["Epoch", "Train_Loss", "Train_Accuracy", "Validation_Loss", "Validation_Accuracy"])
        # print('Processing dataset: %s\n' % myPath)
        datasetPath = os.path.join(datasetFolder, imageType, datasetName)
        print('Training dataset: %s' % datasetPath)

        # 加载数据集
        dataset = datasets.ImageFolder(root=datasetPath, transform=transform)
        # 获取标签
        targets = [label for _, label in dataset.imgs]
        # 分层划分数据集
        train_indices, temp_indices = train_test_split(
            np.arange(len(targets)), test_size=0.4, stratify=targets, random_state=random_seed)
        val_indices, test_indices = train_test_split(
            temp_indices, test_size=0.5, stratify=np.array(targets)[temp_indices], random_state=random_seed)
        # 创建分割后的子集
        train_dataset = Subset(dataset, train_indices)
        val_dataset = Subset(dataset, val_indices)
        test_dataset = Subset(dataset, test_indices)
        # 创建 DataLoader
        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
        test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
        # # 检查数据集的大小
        # print(f"Train dataset size: {len(train_dataset)}")
        # print(f"Val dataset size: {len(val_dataset)}")
        # print(f"Test dataset size: {len(test_dataset)}")
        # 输出三个数据集中的类别分布
        print_distribution(train_dataset, "Train")
        print_distribution(val_dataset, "Val")
        print_distribution(test_dataset, "Test")

print("Done Dataset Counting.")