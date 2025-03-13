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
datasetFolder = os.path.join(fileFolder, "bailiRes", "wholeDataset3s_new", "dataset3s")
os.chdir(datasetFolder)
print(f"current workspace: {os.getcwd()}")
modelFolder = os.path.join(fileFolder, "bailiRes", "wholeDataset3s_new", "modelRes3s", "CNN_multiple") # os.getcwd() + '\\bailiRes\\CNNFigs\\'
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
# 1. 前2-3层：标准卷积层（3×3）+ 池化
# ---------------------------
class BasicConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(BasicConvBlock, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2)  # 下采样因子为2
        )
    def forward(self, x):
        return self.conv(x)

# ---------------------------
# 2. 多尺度非对称卷积模块（专注水平方向）
# ---------------------------
class HorizontalMultiScaleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        """
        out_channels 必须能被4整除
        分支1：水平1x3卷积
        分支2：水平1x5卷积
        分支3：水平1x7卷积
        分支4：水平方向最大池化 + 1x1卷积
        """
        super(HorizontalMultiScaleConv, self).__init__()
        assert out_channels % 4 == 0, "out_channels must be divisible by 4"
        
        self.branch_h3 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels//4, kernel_size=(1,3), padding=(0,1)),
            nn.ReLU(inplace=True)
        )
        self.branch_h5 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels//4, kernel_size=(1,5), padding=(0,2)),
            nn.ReLU(inplace=True)
        )
        self.branch_h7 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels//4, kernel_size=(1,7), padding=(0,3)),
            nn.ReLU(inplace=True)
        )
        self.branch_pool = nn.Sequential(
            nn.MaxPool2d(kernel_size=(1,5), stride=1, padding=(0,2)),
            nn.Conv2d(in_channels, out_channels//4, kernel_size=1),
            nn.ReLU(inplace=True)
        )
        
    def forward(self, x):
        out1 = self.branch_h3(x)
        out2 = self.branch_h5(x)
        out3 = self.branch_h7(x)
        out4 = self.branch_pool(x)
        # 沿通道维度拼接
        return torch.cat([out1, out2, out3, out4], dim=1)

# ---------------------------
# 3. 残差模块（用于整合多尺度特征）
# ---------------------------
class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super(ResidualBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1   = nn.BatchNorm2d(out_channels)
        self.relu  = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2   = nn.BatchNorm2d(out_channels)
        
        self.downsample = None
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
            
    def forward(self, x):
        identity = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        
        if self.downsample is not None:
            identity = self.downsample(x)
        out += identity
        out = self.relu(out)
        return out

# ---------------------------
# 4. 整体网络结构
# ---------------------------
class Net(nn.Module):
    def __init__(self, num_classes=3):
        super(Net, self).__init__()
        # 前2层标准卷积：输入 224x224 -> 112x112 -> 56x56
        self.block1 = BasicConvBlock(3, 32)    # 输出：32通道, 尺寸 112x112
        self.block2 = BasicConvBlock(32, 64)   # 输出：64通道, 尺寸 56x56
        
        # 接下来一层多尺度非对称卷积模块，专注水平方向特征
        self.hor_multi = HorizontalMultiScaleConv(64, 64)  # 输出 64 通道（每个分支 16 通道）
        
        # 整合多尺度特征：使用残差块，下采样至 28x28, 输出通道提升至128
        self.res_block = ResidualBlock(64, 128, stride=2)  # 56x56 -> 28x28
        
        # 全局池化和全连接层
        self.gap = nn.AdaptiveAvgPool2d(1)  # 输出 [B, 128, 1, 1]
        self.fc = nn.Linear(128, num_classes)
        
    def forward(self, x):
        x = self.block1(x)      # [B,32,112,112]
        x = self.block2(x)      # [B,64,56,56]
        x = self.hor_multi(x)   # [B,64,56,56]
        x = self.res_block(x)   # [B,128,28,28]
        x = self.gap(x)         # [B,128,1,1]
        x = x.view(x.size(0), -1)  # [B,128]
        x = self.fc(x)          # [B, num_classes]
        return x

# -----------------ready the dataset--------------------------
# 定义图像转换
def convert_to_rgb(image):
    return image.convert('RGB') if image.mode == 'RGBA' else image
transform = transforms.Compose([
    transforms.Lambda(convert_to_rgb),
    transforms.ToTensor()
])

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
        print(f"Train dataset size: {len(train_dataset)}")
        print(f"Val dataset size: {len(val_dataset)}")
        print(f"Test dataset size: {len(test_dataset)}")

        model = Net().to(device)
        best_model_weights = None
        # print(model)
        
        optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)
        loss_func = torch.nn.CrossEntropyLoss()
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=10)
        epochNum = 100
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