import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

# Inception-like 模块：使用不同长方形卷积核捕捉不同长度的水平线段
class InceptionRectModule(nn.Module):
    def __init__(self, in_channels, out_channels):
        """
        将 out_channels 均分到 3 个分支中，
        分支分别采用 (3,5)、(3,7) 和 (3,11) 的卷积核
        """
        super(InceptionRectModule, self).__init__()
        branch_channels = out_channels // 3
        self.branch_short = nn.Conv2d(in_channels, branch_channels, kernel_size=(3,5), padding=(1,2))
        self.branch_medium = nn.Conv2d(in_channels, branch_channels, kernel_size=(3,7), padding=(1,3))
        self.branch_long = nn.Conv2d(in_channels, branch_channels, kernel_size=(3,11), padding=(1,5))
    
    def forward(self, x):
        out_short = F.relu(self.branch_short(x))
        out_medium = F.relu(self.branch_medium(x))
        out_long = F.relu(self.branch_long(x))
        # 按通道拼接
        out = torch.cat([out_short, out_medium, out_long], dim=1)
        return out

# 整个网络结构
class TrafficStatusCNN(nn.Module):
    def __init__(self, num_classes=3):
        super(TrafficStatusCNN, self).__init__()
        # 初始卷积和池化，将 224×224 降到 56×56
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)  # 输出：224×224
        self.pool1 = nn.MaxPool2d(2, 2)                          # -> 112×112
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1) # -> 112×112
        self.pool2 = nn.MaxPool2d(2, 2)                          # -> 56×56
        
        # Inception-like 模块使用长方形卷积核（捕捉不同长度的水平线段）
        self.inception_rect = InceptionRectModule(64, 96)  # 输出通道数 96
        
        # 后续卷积层与池化
        self.conv3 = nn.Conv2d(96, 128, kernel_size=3, padding=1)  # 56×56
        self.pool3 = nn.MaxPool2d(2, 2)                              # -> 28×28
        
        # 全连接层
        self.fc1 = nn.Linear(128 * 28 * 28, 256)
        self.fc2 = nn.Linear(256, num_classes)
    
    def forward(self, x):
        # x: [B, 3, 224, 224]
        x = F.relu(self.conv1(x))  # -> [B, 32, 224, 224]
        x = self.pool1(x)          # -> [B, 32, 112, 112]
        x = F.relu(self.conv2(x))  # -> [B, 64, 112, 112]
        x = self.pool2(x)          # -> [B, 64, 56, 56]
        x = self.inception_rect(x) # -> [B, 96, 56, 56]
        x = F.relu(self.conv3(x))  # -> [B, 128, 56, 56]
        x = self.pool3(x)          # -> [B, 128, 28, 28]
        x = x.view(x.size(0), -1)  # flatten
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

# 训练代码及 Dummy 数据集（请替换为你的数据加载代码）
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader
import numpy as np
from PIL import Image

class DummyTrafficDataset(Dataset):
    def __init__(self, num_samples=2500, num_classes=3, image_size=224):
        self.num_samples = num_samples
        self.num_classes = num_classes
        self.image_size = image_size
        self.transform = transforms.Compose([
            transforms.ToTensor(),
        ])
    
    def __len__(self):
        return self.num_samples
    
    def __getitem__(self, idx):
        # 生成随机图像（模拟车辆轨迹图）
        img = np.uint8(np.random.rand(self.image_size, self.image_size, 3) * 255)
        img = Image.fromarray(img)
        img = self.transform(img)
        label = np.random.randint(0, self.num_classes)
        return img, label

def train_model(model, dataloader, criterion, optimizer, device, num_epochs=20):
    model.train()
    for epoch in range(num_epochs):
        running_loss = 0.0
        correct = 0
        total = 0
        for inputs, labels in dataloader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * inputs.size(0)
            _, preds = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (preds == labels).sum().item()
        epoch_loss = running_loss / total
        epoch_acc = correct / total
        print(f"Epoch {epoch+1}/{num_epochs} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}")
    return model

def inference(model, dataloader, device):
    model.eval()
    predictions = []
    with torch.no_grad():
        for inputs, _ in dataloader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            preds = torch.argmax(outputs, dim=1)
            predictions.extend(preds.cpu().numpy().tolist())
    return predictions

if __name__ == '__main__':
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 创建数据加载器
    dataset = DummyTrafficDataset(num_samples=2500)
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True)
    
    # 构建模型（3 类交通状态）
    model = TrafficStatusCNN(num_classes=3).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    # 训练模型
    print("Training model...")
    model = train_model(model, dataloader, criterion, optimizer, device, num_epochs=20)
    
    # 推理
    print("Running inference...")
    preds = inference(model, dataloader, device)
    print("Sample predictions:", preds[:10])
