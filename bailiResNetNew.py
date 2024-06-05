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
dataFolder = root + middleName + '/slidingWin_25_trajectoryLen_125/'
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
    history = {'train_loss': [], 'train_acc': [], 'test_loss': [], 'test_acc': []}
    
    for epoch in range(num_epochs):
        print(f'Epoch {epoch}/{num_epochs - 1}')
        print('-' * 10)

        for phase in ['train', 'test']:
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

    return model, history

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
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
        ]),
        'test': transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
        ]),
    }

    # 创建数据集
    # train_dataset = CustomImageDataset(annotations_file='train.csv', img_dir='train', transform=data_transforms['train'])
    # test_dataset = CustomImageDataset(annotations_file='test.csv', img_dir='test', transform=data_transforms['test'])

    # train_dataset = MyDataset(txt=dataFolder+'train.csv', transform=transforms.ToTensor())
    # test_dataset = MyDataset(txt=dataFolder+'test.csv', transform=transforms.ToTensor())
    train_dataset = MyDataset(txt=dataFolder+'train.csv', transform=data_transforms['train'])
    test_dataset = MyDataset(txt=dataFolder+'test.csv', transform=data_transforms['test'])

    # 创建数据加载器
    dataloaders = {
        'train': DataLoader(train_dataset, batch_size=64, shuffle=True),
        'test': DataLoader(test_dataset, batch_size=64, shuffle=False)
    }

    # 使用预训练的ResNet18模型
    model = models.resnet50(pretrained=False)
    num_ftrs = model.fc.in_features
    model.fc = nn.Linear(num_ftrs, 2)  # 根据分类数量修改最后一层

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('device: ' + str(device))
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=0.001, momentum=0.9)

    # 训练模型
    model, history = train_model(model, criterion, optimizer, dataloaders, num_epochs=30, device=device)

    # 保存训练历史记录到CSV文件
    save_history_to_csv(history, './runs/resnet50_'+middleName+'_batchsize64_training_history.csv')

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
