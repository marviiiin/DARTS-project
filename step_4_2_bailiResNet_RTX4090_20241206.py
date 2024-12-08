import os, sys
import time
import math
import torch
import random
from torch.autograd import Variable
from torchvision import transforms, datasets, models
import torchvision
from torch.utils.data import Dataset, DataLoader, Subset
from PIL import Image
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import matplotlib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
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

# fileFolder = os.path.abspath(os.path.dirname(__file__))
fileFolder = "D:\CloudFiles\MEGA_Sync\IncidentDetectionProject\ProjectFiles"
datasetFolder = os.path.join(fileFolder, "newDataset")
os.chdir(datasetFolder)
print(f"current workspace: {os.getcwd()}")
modelFolder = os.path.join(fileFolder, "newModelRes", "ResNet18_augmentation")
os.makedirs(modelFolder, exist_ok=True)
imageTypes = ["gray", "RGB"]
datasetNames = ['slidingWin_25_trajectoryLen_75', 'slidingWin_25_trajectoryLen_125', 'slidingWin_25_trajectoryLen_250',
                 'slidingWin_25_trajectoryLen_375', 'slidingWin_25_trajectoryLen_500']
figureNames = {'slidingWin_25_trajectoryLen_75': "3s trajectory duration", 'slidingWin_25_trajectoryLen_125': "5s trajectory duration",
                  'slidingWin_25_trajectoryLen_250': "10s trajectory duration", 'slidingWin_25_trajectoryLen_375': "15s trajectory duration",
                  'slidingWin_25_trajectoryLen_500': "20s trajectory duration"}
durationDict = {'slidingWin_25_trajectoryLen_75': 3, 'slidingWin_25_trajectoryLen_125': 5,
                  'slidingWin_25_trajectoryLen_250': 10, 'slidingWin_25_trajectoryLen_375': 15,
                  'slidingWin_25_trajectoryLen_500': 20}

# -----------------ready the dataset--------------------------
# 定义图像转换
def convert_to_rgb(image):
    return image.convert('RGB') if image.mode == 'RGBA' else image
# transform = transforms.Compose([
#     transforms.Lambda(convert_to_rgb),
#     transforms.ToTensor()
# ])
# 数据增强的 transform（用于训练集）
train_transform = transforms.Compose([
    transforms.Lambda(convert_to_rgb),  # 转换为 RGB
    transforms.RandomHorizontalFlip(),  # 随机水平翻转
    transforms.RandomRotation(15),     # 随机旋转
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.2),  # 色彩增强
    transforms.ToTensor()
])

# 验证集和测试集的 transform（不进行数据增强）
test_val_transform = transforms.Compose([
    transforms.Lambda(convert_to_rgb),  # 转换为 RGB
    transforms.ToTensor()
])

# 定义自定义的 Subset 来动态设置 transform
class TransformSubset(Subset):
    def __init__(self, dataset, indices, transform=None):
        super().__init__(dataset, indices)
        self.transform = transform

    def __getitem__(self, idx):
        img, target = super().__getitem__(idx)  # 获取原始数据
        if self.transform:
            img = self.transform(img)  # 确保 transform 被应用到 img 上
        return img, target


test_df = pd.DataFrame(columns=["Image_Type", "Trajectory_Duration", "Loss", "Accuracy"])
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
        dataset = datasets.ImageFolder(root=datasetPath)
        # 获取标签
        targets = [label for _, label in dataset.imgs]
        # 分层划分数据集
        train_indices, temp_indices = train_test_split(
            np.arange(len(targets)), test_size=0.4, stratify=targets, random_state=random_seed)
        val_indices, test_indices = train_test_split(
            temp_indices, test_size=0.5, stratify=np.array(targets)[temp_indices], random_state=random_seed)
        
        # 创建分割后的子集
        train_dataset = Subset(datasets.ImageFolder(root=datasetPath, transform=train_transform), train_indices)
        val_dataset = Subset(datasets.ImageFolder(root=datasetPath, transform=test_val_transform), val_indices)
        test_dataset = Subset(datasets.ImageFolder(root=datasetPath, transform=test_val_transform), test_indices)

        # 创建 DataLoader
        train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
        test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
        # 检查数据集的大小
        print(f"Train dataset size: {len(train_dataset)}")
        print(f"Val dataset size: {len(val_dataset)}")
        print(f"Test dataset size: {len(test_dataset)}")
        print("Training Dataset Transform:", train_dataset.dataset.transform)
        print("Validation Dataset Transform:", val_dataset.dataset.transform)
        print("Test Dataset Transform:", test_dataset.dataset.transform)

        # sys.exit(0)

        # 使用non预训练的ResNet18模型
        model = models.resnet18(weights=None)
        num_ftrs = model.fc.in_features
        model.fc = torch.nn.Linear(num_ftrs, 2)  # 根据分类数量修改最后一层
        model = model.to(device)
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
                # model_scripted = torch.jit.script(model) # Export to TorchScript
                # model_scripted.save(os.path.join(modelFolder, imageType + "_" + datasetName + '_model.pth')) # Save
                # torch.save(model, os.path.join(modelFolder, imageType + datasetName + '.pth'))
            
            if n_patience >= patience:
                print("The model didn't improve for %i rounds, break it!" % patience)
                break
        
        # Test evaluation--------------------------------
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
                pred = torch.max(out, 1)[1]
                num_correct = (pred == batch_y).sum()
                eval_acc += num_correct.data.item()
        test_df.loc[test_df_idx, "Image_Type"] = imageType
        test_df.loc[test_df_idx, "Trajectory_Duration"] = durationDict[datasetName]
        test_df.loc[test_df_idx, "Loss"] = eval_loss / (len(test_dataset))
        test_df.loc[test_df_idx, "Accuracy"] = eval_acc / (len(test_dataset))
        test_df_idx += 1
        print('Test Loss: {:.6f}, Acc: {:.6f}'.format(eval_loss / (len(
            test_dataset)), eval_acc / (len(test_dataset))))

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
        plt.ylim([0.1, 1.2])
        plt.yticks(np.linspace(0.3, 1.0, 8))
        plt.legend()
        plt.title('Accuracy of ' + figureNames[datasetName])
        plt.savefig(os.path.join(modelFolder, imageType + "_" + datasetName + '_acc.png'), dpi=300, bbox_inches="tight")
        # plt.show()
        
        print('============= Trained dataset: %s ===================' % datasetName)
        time.sleep(2)

test_df.to_csv(os.path.join(modelFolder, "test_dataframe.csv"), index=False)
print("Done ResNet.")