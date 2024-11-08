import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms, models
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
import os
import random
import numpy as np

# Setting seeds
seed = 1117
random.seed(seed)  # 配置Python random库的随机种子
np.random.seed(seed)  # 配置Numpy库的随机种子
torch.manual_seed(seed)  # 配置torch的随机种子
torch.cuda.manual_seed(seed)  # 配置单个GPU上的种子
torch.cuda.manual_seed_all(seed)  # 配置所有GPU上的种子
torch.backends.cudnn.benchmark = False  # 禁用自动选择最佳方法
torch.backends.cudnn.deterministic = True  # 只使用决定性的算法

root = os.getcwd() + '/bailiRes/dataset/'
middleName = 'rgb56'
dataFolder = os.path.join(root, middleName)
dataSubFolders = ['slidingWin_25_trajectoryLen_75', 'slidingWin_25_trajectoryLen_125', 'slidingWin_25_trajectoryLen_250', 'slidingWin_25_trajectoryLen_375', 'slidingWin_25_trajectoryLen_500']
# os.chdir(dataFolder)

# -----------------ready the dataset--------------------------
def default_loader(path):
    return Image.open(path).convert('RGB')
class MyDataset(Dataset):
    def __init__(self, txt, transform=None, target_transform=None, loader=default_loader):
        fh = open(txt, 'r', encoding='utf-8-sig')
        imgs = []
        for line in fh:
            line = line.strip('\n')
            line = line.rstrip()
            words = line.split(',')
#             print(txt.split('.')[0]+'/'+words[0],int(words[1]))
            # imgs.append((txt.split('.')[0]+'/'+words[0],int(words[1])))
            imgs.append((words[0],int(words[1])))
        self.imgs = imgs
        self.transform = transform
        self.target_transform = target_transform
        self.loader = loader

    def __getitem__(self, index):
        fn, label = self.imgs[index]
        img = self.loader(fn)
        if self.transform is not None:
            img = self.transform(img)
        return img,label

    def __len__(self):
        return len(self.imgs)

# 定义训练和测试函数
def train_model(model, criterion, optimizer, dataloaders, num_epochs=25, device='cpu'):
    # 初始化history记录
    history = {'train_loss': [], 'train_acc': [], 'validation_loss': [], 'validation_acc': [], 'test_loss': [], 'test_acc': []}
    best_val_loss = float('inf')
    epochs_no_improve = 0
    early_stop_patience = 10  # early stop的条件，当验证集loss连续5次没有改善时停止

    for epoch in range(num_epochs):
        print(f'Epoch {epoch}/{num_epochs - 1}')
        print('-' * 10)

        for phase in ['train', 'test', 'validation']:
            if phase == 'train':
                model.train()
            else:
                model.eval()

            running_loss = 0.0
            running_corrects = 0

            for inputs, labels in dataloaders[phase]:
                inputs = inputs.to(device)
                labels = labels.to(device)

                optimizer.zero_grad()

                # 在训练阶段启用梯度计算
                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)

                    if phase == 'train':
                        loss.backward()
                        optimizer.step()

                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)

            epoch_loss = running_loss / len(dataloaders[phase].dataset)
            epoch_acc = running_corrects.double() / len(dataloaders[phase].dataset)

            history[f'{phase}_loss'].append(epoch_loss)
            history[f'{phase}_acc'].append(epoch_acc.item())

            print(f'{phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}')

            # 处理early stopping逻辑
            if phase == 'validation':
                if epoch_loss < best_val_loss:
                    best_val_loss = epoch_loss
                    epochs_no_improve = 0
                else:
                    epochs_no_improve += 1
                if epochs_no_improve >= early_stop_patience:
                    print("Early stopping triggered")
                    # # 转换history为DataFrame并返回
                    # train_df = pd.DataFrame({'epoch': range(epoch + 1), 'loss': history['train_loss'], 'acc': history['train_acc']})
                    # validation_df = pd.DataFrame({'epoch': range(epoch + 1), 'loss': history['validation_loss'], 'acc': history['validation_acc']})
                    # test_df = pd.DataFrame({'epoch': range(epoch + 1), 'loss': history['test_loss'], 'acc': history['test_acc']})
                    return model, history

    # # 如果在最后一轮epoch没有触发early stopping，直接返回结果
    # train_df = pd.DataFrame({'epoch': range(num_epochs), 'loss': history['train_loss'], 'acc': history['train_acc']})
    # validation_df = pd.DataFrame({'epoch': range(num_epochs), 'loss': history['validation_loss'], 'acc': history['validation_acc']})
    # test_df = pd.DataFrame({'epoch': range(num_epochs), 'loss': history['test_loss'], 'acc': history['test_acc']})
    
    return model, history

# def train_model(model, criterion, optimizer, dataloaders, num_epochs=25, device='cpu'):
#     history = {'train_loss': [], 'train_acc': [], 'test_loss': [], 'test_acc': []}
    
#     for epoch in range(num_epochs):
#         print(f'Epoch {epoch}/{num_epochs - 1}')
#         print('-' * 10)

#         for phase in ['train', 'test']:
#             if phase == 'train':
#                 model.train()
#             else:
#                 model.eval()

#             running_loss = 0.0
#             running_corrects = 0

#             for inputs, labels in dataloaders[phase]:
#                 inputs = inputs.to(device)
#                 labels = labels.to(device)

#                 optimizer.zero_grad()

#                 with torch.set_grad_enabled(phase == 'train'):
#                     outputs = model(inputs)
#                     _, preds = torch.max(outputs, 1)
#                     loss = criterion(outputs, labels)

#                     if phase == 'train':
#                         loss.backward()
#                         optimizer.step()

#                 running_loss += loss.item() * inputs.size(0)
#                 running_corrects += torch.sum(preds == labels.data)

#             epoch_loss = running_loss / len(dataloaders[phase].dataset)
#             epoch_acc = running_corrects.double() / len(dataloaders[phase].dataset)

#             history[f'{phase}_loss'].append(epoch_loss)
#             history[f'{phase}_acc'].append(epoch_acc.item())

#             print(f'{phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}')

#     return model, history

# 保存历史记录到CSV文件
def save_history_to_csv(history, filename='training_history.csv'):
    df = pd.DataFrame(history)
    df.to_csv(filename, index=False)

# 主程序
def main():
    # 数据转换和增强
    data_transforms = {
        'train': transforms.Compose([
            transforms.Resize((224, 224)),
            # transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
        ]),
        'test': transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
        ]),
        'validation': transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
        ]),
    }

    # 创建数据集
    # train_dataset = CustomImageDataset(annotations_file='train.csv', img_dir='train', transform=data_transforms['train'])
    # test_dataset = CustomImageDataset(annotations_file='test.csv', img_dir='test', transform=data_transforms['test'])

    # train_dataset = MyDataset(txt=dataFolder+'train.csv', transform=transforms.ToTensor())
    # test_dataset = MyDataset(txt=dataFolder+'test.csv', transform=transforms.ToTensor())
    for subfolder in dataSubFolders:
        print("\n\n")
        print(f"=======================Processing subfolder: {subfolder}=================================")
        myData = os.path.join(dataFolder, subfolder)
        train_dataset = MyDataset(txt=os.path.join(myData, 'train.csv'), transform=data_transforms['train'])
        test_dataset = MyDataset(txt=os.path.join(myData, 'test.csv'), transform=data_transforms['test'])
        validation_dataset = MyDataset(txt=os.path.join(myData, 'validation.csv'), transform=data_transforms['validation'])

        # 创建数据加载器
        dataloaders = {
            'train': DataLoader(train_dataset, batch_size=32, shuffle=True),
            'test': DataLoader(test_dataset, batch_size=32, shuffle=False),
            'validation': DataLoader(validation_dataset, batch_size=32, shuffle=False)
        }

        # 使用non预训练的ResNet18模型
        model = models.resnet34(weights=None)
        num_ftrs = model.fc.in_features
        model.fc = nn.Linear(num_ftrs, 2)  # 根据分类数量修改最后一层

        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print('device: ' + str(device))
        model = model.to(device)

        criterion = nn.CrossEntropyLoss()
        # optimizer = optim.SGD(model.parameters(), lr=0.001, momentum=0.9)
        optimizer = optim.Adam(model.parameters(), lr=0.001)

        # 训练模型
        model, history = train_model(model, criterion, optimizer, dataloaders, num_epochs=30, device=device)

        # 保存训练历史记录到CSV文件
        save_history_to_csv(history, './runs/resnet34_'+middleName+"_"+subfolder+'_history.csv')

        # # 保存训练历史记录
        # torch.save(history, 'training_history.pth')

        # 绘制结果
        plt.figure(figsize=(12, 4))
        
        plt.subplot(1, 2, 1)
        plt.plot(history['train_loss'], label='Train Loss')
        plt.plot(history['test_loss'], label='Test Loss')
        plt.xlabel('Epochs')
        plt.ylabel('Loss')
        plt.legend()
        plt.title('Loss over Epochs')

        plt.subplot(1, 2, 2)
        plt.plot(history['train_acc'], label='Train Accuracy')
        plt.plot(history['test_acc'], label='Test Accuracy')
        plt.xlabel('Epochs')
        plt.ylabel('Accuracy')
        plt.legend()
        plt.title('Accuracy over Epochs')

        plt.show()

if __name__ == '__main__':
    main()
