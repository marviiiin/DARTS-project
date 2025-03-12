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
modelFolder = os.path.join(fileFolder, "bailiRes", "wholeDataset3s_new", "modelRes3s", "CNN_horizontal") # os.getcwd() + '\\bailiRes\\CNNFigs\\'
os.makedirs(modelFolder, exist_ok=True)
imageTypes = ["gray", "RGB"]
datasetNames = ['trajLen_3', 'trajLen_5', 'trajLen_10', 'trajLen_15', 'trajLen_20']
figureNames = {'trajLen_3': "3s trajectory duration", 'trajLen_5': "5s trajectory duration",
                  'trajLen_10': "10s trajectory duration", 'trajLen_15': "15s trajectory duration",
                  'trajLen_20': "20s trajectory duration"}
durationDict = {'trajLen_3': 3, 'trajLen_5': 5,
                  'trajLen_10': 10, 'trajLen_15': 15,
                  'trajLen_20': 20}

horizontal_only_flag = True

if not horizontal_only_flag:
    # 非对称多尺度卷积模块（水平方向敏感）
    class MultiScaleConv(nn.Module):
        def __init__(self, in_channels, out_channels):
            super().__init__()
            # 分支数从4增加到5，需确保 out_channels 能被5整除
            assert out_channels % 5 == 0, "out_channels must be divisible by 5"
            
            # ----------------------------
            # 分支1：1x1卷积（通道调整）
            # ----------------------------
            self.branch1 = nn.Sequential(
                nn.Conv2d(in_channels, out_channels//5, kernel_size=1),
                nn.ReLU(inplace=True)
            )
            
            # ----------------------------
            # 分支2：水平1x3卷积（短线段）
            # ----------------------------
            self.branch_h3 = nn.Sequential(
                nn.Conv2d(in_channels, out_channels//5, kernel_size=(1,3), padding=(0,1)),  # 保持宽度不变
                nn.ReLU(inplace=True)
            )
            
            # ----------------------------
            # 分支3：水平1x5卷积（中长线段）
            # ----------------------------
            self.branch_h5 = nn.Sequential(
                nn.Conv2d(in_channels, out_channels//5, kernel_size=(1,5), padding=(0,2)),  # padding=(0,2)
                nn.ReLU(inplace=True)
            )
            
            # ----------------------------
            # 分支4：水平1x7卷积（长线段）
            # ----------------------------
            self.branch_h7 = nn.Sequential(
                nn.Conv2d(in_channels, out_channels//5, kernel_size=(1,7), padding=(0,3)),  # 修正为 (0,3)
                nn.ReLU(inplace=True)
            )
            
            # ----------------------------
            # 分支5：池化 + 1x1卷积
            # ----------------------------
            self.branch_pool = nn.Sequential(
                nn.MaxPool2d(kernel_size=3, stride=1, padding=1),
                nn.Conv2d(in_channels, out_channels//5, kernel_size=1),
                nn.ReLU(inplace=True)
            )

        def forward(self, x):
            b1 = self.branch1(x)          # [batch, out//5, H, W]
            bh3 = self.branch_h3(x)       # [batch, out//5, H, W]
            bh5 = self.branch_h5(x)       # [batch, out//5, H, W]
            bh7 = self.branch_h7(x)       # [batch, out//5, H, W]
            bpool = self.branch_pool(x)   # [batch, out//5, H, W]
            return torch.cat([b1, bh3, bh5, bh7, bpool], dim=1)  # 总通道数: out

    class Net(torch.nn.Module):
        def __init__(self):
            super(Net, self).__init__()
            # ----------------------------------------
            # 修改点1：调整 MultiScaleConv 输出通道数为5的倍数
            # ----------------------------------------
            self.conv1 = torch.nn.Sequential(
                MultiScaleConv(3, 30),  # 30 = 5*6 → 每个分支输出6通道
                torch.nn.MaxPool2d(2)   # 输出尺寸: 224→112
            )
            self.conv2 = torch.nn.Sequential(
                MultiScaleConv(30, 60),  # 60 = 5*12 → 输入通道30，输出60
                torch.nn.MaxPool2d(2)    # 输出尺寸: 112→56
            )
            # ----------------------------------------
            # 修改点2：调整 conv3 的输入通道数为60（与conv2输出一致）
            # ----------------------------------------
            self.conv3 = torch.nn.Sequential(
                torch.nn.Conv2d(60, 60, kernel_size=3, padding=1),  # 输入输出均为60
                torch.nn.ReLU()
            )
            # ----------------------------------------
            # 修改点3：调整跳跃连接的通道适配层（输入30→输出60）
            # ----------------------------------------
            self.skip_conv = nn.Conv2d(30, 60, kernel_size=1)  # 原为32→64
            # ----------------------------------------
            # 修改点4：调整全连接层输入维度为60*2=120
            # ----------------------------------------
            self.gap = nn.AdaptiveAvgPool2d(1)
            self.gmp = nn.AdaptiveMaxPool2d(1)
            self.dense = nn.Sequential(
                nn.Linear(60*2, 256),  # 原为64*2=128 → 现为60*2=120
                nn.ReLU(),
                nn.Dropout(0.5),
                nn.Linear(256, 3)
            )
            self.channel_att = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(60, 60//4, kernel_size=1),
                nn.ReLU(),
                nn.Conv2d(60//4, 60, kernel_size=1),
                nn.Sigmoid()
            )

        def forward(self, x):
            # 前向传播逻辑保持不变，自动适配新通道数
            conv1_out = self.conv1(x)          # [batch,30,112,112]
            conv2_out = self.conv2(conv1_out)  # [batch,60,56,56]
            conv3_out = self.conv3(conv2_out)  # [batch,60,56,56]
            
            # 跳跃连接（通道适配 + 下采样）
            conv1_adapted = self.skip_conv(F.interpolate(conv1_out, scale_factor=0.5))  # [batch,60,56,56]
            # fused = conv1_adapted + conv3_out  # [batch,60,56,56]
            fused = conv1_adapted * self.channel_att(conv3_out) + conv3_out  # [batch,60,56,56]
            
            # 混合池化
            gap = self.gap(fused)  # [batch,60,1,1]
            gmp = self.gmp(fused)  # [batch,60,1,1]
            pooled = torch.cat([gap, gmp], dim=1)  # [batch,120,1,1]
            flattened = pooled.view(pooled.size(0), -1)  # [batch,120]
            out = self.dense(flattened)  # [batch,3]
            return out

    def convert_to_rgb(image):
        return image.convert('RGB') if image.mode == 'RGBA' else image
    transform = transforms.Compose([
        transforms.Lambda(convert_to_rgb),
        transforms.ToTensor()
    ])

else:
###############################################################################  Only Horizontal #####################################################################
    class HorizontalMultiScaleConv(nn.Module):
        def __init__(self, in_channels, out_channels):
            super().__init__()
            assert out_channels % 4 == 0, "out_channels must be divisible by 4"
            
            # 分支1：水平1x3卷积（短线段）
            self.branch_h3 = nn.Sequential(
                nn.Conv2d(in_channels, out_channels//4, kernel_size=(1,3), padding=(0,1)),
                nn.ReLU(inplace=True)
            )
            
            # 分支2：水平1x5卷积（中长线段）
            self.branch_h5 = nn.Sequential(
                nn.Conv2d(in_channels, out_channels//4, kernel_size=(1,5), padding=(0,2)),
                nn.ReLU(inplace=True)
            )
            
            # 分支3：水平1x7卷积（长线段）
            self.branch_h7 = nn.Sequential(
                nn.Conv2d(in_channels, out_channels//4, kernel_size=(1,7), padding=(0,3)),
                nn.ReLU(inplace=True)
            )
            
            # 分支4：水平方向最大池化
            self.branch_pool = nn.Sequential(
                nn.MaxPool2d(kernel_size=(1,5), stride=1, padding=(0,2)),
                nn.Conv2d(in_channels, out_channels//4, kernel_size=1),
                nn.ReLU(inplace=True)
            )

        def forward(self, x):
            bh3 = self.branch_h3(x)
            bh5 = self.branch_h5(x)
            bh7 = self.branch_h7(x)
            bpool = self.branch_pool(x)
            return torch.cat([bh3, bh5, bh7, bpool], dim=1)

    class Net(torch.nn.Module):
        def __init__(self):
            super(Net, self).__init__()
            # ----------------------------
            # 1. 输入层适配单通道
            # ----------------------------
            self.conv1 = torch.nn.Sequential(
                HorizontalMultiScaleConv(1, 32),  # 输入通道从3改为1
                torch.nn.MaxPool2d(2)             # 224 → 112
            )
            # ----------------------------
            # 2. 中间层通道匹配
            # ----------------------------
            self.conv2 = torch.nn.Sequential(
                HorizontalMultiScaleConv(32, 64),  # 输入32 → 输出64
                torch.nn.MaxPool2d(2)              # 112 → 56
            )
            self.conv3 = torch.nn.Sequential(
                torch.nn.Conv2d(64, 64, kernel_size=3, padding=1),  # 输入输出64
                torch.nn.ReLU()
            )
            # ----------------------------
            # 3. 跳跃连接适配
            # ----------------------------
            self.skip_conv = nn.Conv2d(32, 64, kernel_size=1)  # 输入32 → 输出64
            
            # ----------------------------
            # 4. 注意力机制修正
            # ----------------------------
            self.channel_att = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(64, 64//4, kernel_size=1),  # 输入64 → 输出16
                nn.ReLU(),
                nn.Conv2d(16, 64, kernel_size=1),     # 输入16 → 输出64
                nn.Sigmoid()
            )
            
            # ----------------------------
            # 5. 分类层（无需修改）
            # ----------------------------
            self.gap = nn.AdaptiveAvgPool2d(1)
            self.gmp = nn.AdaptiveMaxPool2d(1)
            self.dense = nn.Sequential(
                nn.Linear(64*2, 256),  # 输入128 → 输出256
                nn.ReLU(),
                nn.Dropout(0.5),
                nn.Linear(256, 3)       # 最终分类
            )

        def forward(self, x):
            conv1_out = self.conv1(x)          # [batch,32,112,112]
            conv2_out = self.conv2(conv1_out)  # [batch,64,56,56]
            conv3_out = self.conv3(conv2_out)  # [batch,64,56,56]
            
            # 跳跃连接 + 通道注意力
            conv1_adapted = self.skip_conv(F.interpolate(conv1_out, scale_factor=0.5))  # [batch,64,56,56]
            attention = self.channel_att(conv3_out)  # [batch,64,1,1]
            fused = conv1_adapted * attention + conv3_out  # [batch,64,56,56]
            
            # 混合池化
            gap = self.gap(fused)        # [batch,64,1,1]
            gmp = self.gmp(fused)        # [batch,64,1,1]
            pooled = torch.cat([gap, gmp], dim=1)  # [batch,128,1,1]
            flattened = pooled.view(pooled.size(0), -1)  # [batch,128]
            out = self.dense(flattened)  # [batch,3]
            return out

    # ----------------------------
    # 1. 竖直干扰抑制滤波器 (预处理)
    # ----------------------------
    class GrayscaleVerticalSuppress:
        def __init__(self, suppress_strength=5.0):
            """
            抑制竖直方向线段的预处理滤波器
            :param suppress_strength: 抑制强度 (3~10)
            """
            self.suppress = suppress_strength
            self.sobel_v_kernel = torch.tensor([
                [[[-1, 0, 1], 
                [-2, 0, 2], 
                [-1, 0, 1]]]  # 竖直Sobel核
            ], dtype=torch.float32)  # [1,1,3,3]

        def __call__(self, img_tensor):
            """
            :param img_tensor: 输入单通道灰度图 [1, H, W], 值域 [0,1]
            :return: 抑制竖直干扰后的图像 [1, H, W]
            """
            # 检测竖直线段
            vertical_edges = F.conv2d(img_tensor.unsqueeze(0), 
                                    self.sobel_v_kernel, 
                                    padding=1).squeeze(0)
            edge_magnitude = torch.abs(vertical_edges)
            
            # 生成抑制掩码
            mask = 1.0 - torch.sigmoid(edge_magnitude * self.suppress)
            
            # 应用掩码并保持值域
            filtered = img_tensor * mask
            return filtered

    # -----------------ready the dataset--------------------------
    # 定义图像转换
    def convert_to_grayscale(image):
        """ 统一转为单通道灰度图 """
        if image.mode == 'RGBA':
            # 处理带透明通道的图像：移除 Alpha 通道
            image = image.convert('RGB')
        return image.convert('L')  # 转为单通道
    transform = transforms.Compose([
        transforms.Lambda(convert_to_grayscale),  # 单通道
        transforms.Resize((224, 224)),
        transforms.ToTensor(),                    # 输出形状 [1, 224, 224]
        GrayscaleVerticalSuppress(suppress_strength=5.0),  # 自定义滤波（单通道输入）
        transforms.Normalize([0.5], [0.5])        # 单通道归一化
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

test_df.to_csv(os.path.join(modelFolder, "test_dataframe_CNN_horizontal.csv"), index=False)
print("Done CNN_horizontal.")