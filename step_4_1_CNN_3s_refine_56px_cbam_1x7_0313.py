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
datasetFolder = os.path.join(fileFolder, "bailiRes", "wholeDataset3s_new_56px_framerate_fixy", "dataset3s")
os.chdir(datasetFolder)
print(f"current workspace: {os.getcwd()}")
modelFolder = os.path.join(fileFolder, "bailiRes", "wholeDataset3s_new_56px_framerate_fixy", "modelRes3s", "CNN_add1x7_cbam") # os.getcwd() + '\\bailiRes\\CNNFigs\\'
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
    def __init__(self, in_channel, reduction=8, kernel_size=7):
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
        # 分支5：水平 1×7 卷积
        self.branch_h7 = nn.Sequential(
            nn.Conv2d(in_channels, branch_channels, kernel_size=(1,7), padding=(0,3)),
            nn.ReLU(inplace=True)
        )
        # # 分支5：垂直 5×1 卷积
        # self.branch_v5 = nn.Sequential(
        #     nn.Conv2d(in_channels, branch_channels, kernel_size=(5,1), padding=(2,0)),
        #     nn.ReLU(inplace=True)
        # )
        # # 分支6：标准 3×3 卷积（综合/斜向特征）
        # self.branch_3x3 = nn.Sequential(
        #     nn.Conv2d(in_channels, branch_channels, kernel_size=3, padding=1),
        #     nn.ReLU(inplace=True)
        # )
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
        out5 = self.branch_h7(x)
        # out5 = self.branch_v5(x)
        # out6 = self.branch_3x3(x)
        # out7 = self.branch_5x5(x)
        # return torch.cat([out1, out2, out3, out4, out5, out6, out7], dim=1)  # [B, out_channels, H, W]
        return torch.cat([out1, out2, out4, out5], dim=1)  # [B, out_channels, H, W]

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
            MultiScaleConv(3, 32),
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
        self.cbam = CBAM(in_channel=120, reduction=4, kernel_size=3)

        self.spp = SpatialPyramidPooling(levels=[1, 2, 4])
        self.fc = nn.Sequential(
            # nn.Linear(128 * (1 + 4 + 16 + 64), 3072),
            # nn.ReLU(),
            # nn.Dropout(0.5),
            # nn.Linear(3072, 1024),
            # nn.ReLU(),
            # nn.Dropout(0.3),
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
    return image.convert('RGB') if image.mode == 'RGBA' else image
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
        # 检查数据集的大小
        # print(f"Train dataset size: {len(train_dataset)}")
        # print(f"Val dataset size: {len(val_dataset)}")
        # print(f"Test dataset size: {len(test_dataset)}")
        # 输出三个数据集中的类别分布
        print_distribution(train_dataset, "Train")
        print_distribution(val_dataset, "Val")
        print_distribution(test_dataset, "Test")

        model = Net().to(device)
        best_model_weights = None
        # print(model)
        
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        loss_func = torch.nn.CrossEntropyLoss()
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
        epochNum = 300
        patience=20
        n_patience = 0

        train_loss_list = []
        train_acc_list = []
        validation_loss_list = []
        validation_acc_list = []

        for epoch in range(epochNum):
            print('epoch {}'.format(epoch + 1))
            # training-----------------------------
            model.train()
            train_loss = 0.
            train_acc = 0.
            for batch_x, batch_y in train_loader:
                # print(batch_x.shape, batch_y.shape)
                batch_x, batch_y = Variable(batch_x).to(device), Variable(batch_y).to(device)
                out = model(batch_x)
                loss = loss_func(out, batch_y)
                train_loss += loss.data.item()
                pred = torch.max(out, 1)[1]
                train_correct = (pred == batch_y).sum()
                train_acc += train_correct.data.item()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            train_df.loc[epoch, 'Epoch'] = epoch
            train_df.loc[epoch, 'Train_Loss'] = train_loss / (len(train_dataset))
            train_df.loc[epoch, 'Train_Accuracy'] = train_acc / (len(train_dataset))
            train_loss_list.append(train_loss / (len(train_dataset)))
            train_acc_list.append(train_acc / (len(train_dataset)))
            print('Train Loss: {:.6f}, Acc: {:.6f}'.format(train_loss / (len(
                train_dataset)), train_acc / (len(train_dataset))))
            
            # Validation evaluation--------------------------------
            model.eval()
            vali_loss = 0.
            vali_acc = 0.
            for batch_x, batch_y in val_loader:
                with torch.no_grad():
                    batch_x, batch_y = Variable(batch_x).to(device), Variable(batch_y).to(device)
                    out = model(batch_x)
                    loss = loss_func(out, batch_y)
                    vali_loss += loss.data.item()
                    pred = torch.max(out, 1)[1]
                    num_correct = (pred == batch_y).sum()
                    vali_acc += num_correct.data.item()
            train_df.loc[epoch, 'Validation_Loss'] = vali_loss / (len(val_dataset))
            train_df.loc[epoch, 'Validation_Accuracy'] = vali_acc / (len(val_dataset))
            validation_loss_list.append(vali_loss / (len(val_dataset)))
            validation_acc_list.append(vali_acc / (len(val_dataset)))
            print('Validation Loss: {:.6f}, Acc: {:.6f}'.format(vali_loss / (len(
                val_dataset)), vali_acc / (len(val_dataset))))
            
            # 更新学习率
            scheduler.step(vali_loss / (len(val_dataset)))
            print(f"The latest learning rate is: {scheduler.get_last_lr()}")
            
            # Early stop!
            ## te_loss数据类型为list，存储每个epoch后的testset loss
            if (vali_loss / (len(val_dataset))) > np.min(validation_loss_list):
                n_patience += 1
            else:
                n_patience = 0
                best_model_weights = model.state_dict()  # 保存最佳模型权重
                model_scripted = torch.jit.script(model) # Export to TorchScript
                model_scripted.save(os.path.join(modelFolder, imageType + "_" + datasetName + '_model.pth')) # Save
                # torch.save(model, os.path.join(modelFolder, imageType + datasetName + '.pth'))
            
            if n_patience >= patience:
                print("The model didn't improve for %i rounds, break it!" % patience)
                break
        
        # Test evaluation--------------------------------
        # 初始化存储列表
        y_true = []
        y_pred = []
        y_probs = []  # 存储 softmax 概率，用于计算 AUC-ROC

        model.load_state_dict(best_model_weights)
        model.eval()
        eval_loss = 0.
        eval_acc = 0.

        for batch_x, batch_y in test_loader:
            with torch.no_grad():
                batch_x, batch_y = Variable(batch_x).to(device), Variable(batch_y).to(device)
                out = model(batch_x)
                loss = loss_func(out, batch_y)
                eval_loss += loss.data.item()

                # 获取预测类别
                pred = torch.max(out, 1)[1]  # argmax 获取预测类别
                num_correct = (pred == batch_y).sum()
                eval_acc += num_correct.data.item()

                # **存储真实标签 & 预测标签**
                y_true.extend(batch_y.cpu().numpy())  # 真实标签
                y_pred.extend(pred.cpu().numpy())  # 预测标签
                y_probs.extend(torch.softmax(out, dim=1).cpu().numpy())  # Softmax 概率，用于 AUC

        # **计算 Precision, Recall, F1-score**
        precision = precision_score(y_true, y_pred, average='macro')  # 或 'weighted'
        recall = recall_score(y_true, y_pred, average='macro')
        f1 = f1_score(y_true, y_pred, average='macro')

        # **计算 AUC-ROC**
        auc_roc = roc_auc_score(y_true, y_probs, multi_class='ovr')  # One-vs-Rest 方式

        # **存入 DataFrame**
        test_df.loc[test_df_idx, "Image_Type"] = imageType
        test_df.loc[test_df_idx, "Trajectory_Duration"] = durationDict[datasetName]
        test_df.loc[test_df_idx, "Loss"] = eval_loss / len(test_dataset)
        test_df.loc[test_df_idx, "Accuracy"] = eval_acc / len(test_dataset)
        test_df.loc[test_df_idx, "Precision"] = precision
        test_df.loc[test_df_idx, "Recall"] = recall
        test_df.loc[test_df_idx, "F1-score"] = f1
        test_df.loc[test_df_idx, "AUC-ROC"] = auc_roc
        test_df_idx += 1

        # **打印最终测试结果**
        print("Test Loss: {:.6f}, Acc: {:.6f}".format(eval_loss / len(test_dataset), eval_acc / len(test_dataset)))
        print("Precision: {:.4f}, Recall: {:.4f}, F1-score: {:.4f}, AUC-ROC: {:.4f}".format(precision, recall, f1, auc_roc))

        train_df.to_csv(os.path.join(modelFolder, imageType + "_" + datasetName + '_train_dataframe.csv'), index=False)

        # model_scripted = torch.jit.script(model) # Export to TorchScript
        # model_scripted.save(root+myPath+'.pt') # Save
        # torch.save(model, root+myPath+'.pth')
        # Begin to plot figures
        plt.figure(figsize=(6, 4))
        plt.plot(train_loss_list, 'o-', color='steelblue', label='Train')
        plt.plot(validation_loss_list, 'o-', color='orange', label='Validation')
        # plt.plot(validation_loss_list, 'o-', color='red', label='validation')
        epochMax = math.ceil(epoch*1.3)
        # plt.xticks(np.linspace(0, epochNum, math.ceil((epochNum+1)/2)))
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.xlim([-0.5, epochMax])
        plt.ylim([0, max(train_loss_list + validation_loss_list)*1.2])
        plt.legend()
        plt.title('Loss of ' + figureNames[datasetName])
        plt.savefig(os.path.join(modelFolder, imageType + "_" + datasetName + '_loss.png'), dpi=300, bbox_inches="tight")
        # plt.show()

        plt.figure(figsize=(6, 4))
        plt.plot(train_acc_list, 'o-', color='steelblue', label='Train')
        plt.plot(validation_acc_list, 'o-', color='orange', label='Validation')
        # plt.plot(validation_acc_list, 'o-', color='red', label='validation')
        # plt.xticks(np.linspace(0, epochNum, math.ceil((epochNum+1)/2)))
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.xlim([-0.5, epochMax])
        plt.ylim([0.3, 1.0])
        plt.yticks(np.linspace(0.3, 1.0, 8))
        plt.legend()
        plt.title('Accuracy of ' + figureNames[datasetName])
        plt.savefig(os.path.join(modelFolder, imageType + "_" + datasetName + '_acc.png'), dpi=300, bbox_inches="tight")
        # plt.show()
        
        print('============= Trained dataset: %s ===================' % datasetName)
        time.sleep(2)

test_df.to_csv(os.path.join(modelFolder, "test_dataframe_CNN.csv"), index=False)
print("Done CNN.")