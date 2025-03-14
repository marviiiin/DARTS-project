import os, sys
import time
import math
import torch
import torch.nn as nn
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
datasetFolder = os.path.join(fileFolder, "bailiRes", "wholeDataset3s_new_56px", "dataset3s")
os.chdir(datasetFolder)
print(f"current workspace: {os.getcwd()}")
modelFolder = os.path.join(fileFolder, "bailiRes", "wholeDataset3s_new_56px", "modelRes3s", "ViT") # os.getcwd() + '\\bailiRes\\CNNFigs\\'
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

class PatchEmbedding(nn.Module):
    def __init__(self, img_size=56, patch_size=7, in_chans=3, embed_dim=128, dropout=0.1):
        super(PatchEmbedding, self).__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2  # 56/7 = 8 -> 8*8 = 64 patches
        # 使用卷积实现 patch 分割
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        # class token
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        # 位置编码
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches + 1, embed_dim))
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        B = x.size(0)
        # x: [B, 3, 56, 56] -> [B, embed_dim, 8, 8]
        x = self.proj(x)
        # Flatten: [B, embed_dim, 8,8] -> [B, embed_dim, 64], then transpose -> [B, 64, embed_dim]
        x = x.flatten(2).transpose(1, 2)
        # 拼接 class token
        cls_tokens = self.cls_token.expand(B, -1, -1)  # [B, 1, embed_dim]
        x = torch.cat((cls_tokens, x), dim=1)           # [B, 65, embed_dim]
        x = x + self.pos_embed
        x = self.dropout(x)
        return x

class TransformerEncoderBlock(nn.Module):
    def __init__(self, embed_dim, num_heads, mlp_ratio=4.0, dropout=0.1):
        super(TransformerEncoderBlock, self).__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, int(embed_dim * mlp_ratio)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(int(embed_dim * mlp_ratio), embed_dim),
            nn.Dropout(dropout)
        )
        
    def forward(self, x):
        # x: [B, seq_len, embed_dim]，但 nn.MultiheadAttention 需要 [seq_len, B, embed_dim]
        x = x.transpose(0, 1)  # [seq_len, B, embed_dim]
        x_norm = self.norm1(x)
        attn_output, _ = self.attn(x_norm, x_norm, x_norm)
        x = x + attn_output
        x = x + self.mlp(self.norm2(x))
        x = x.transpose(0, 1)  # 恢复为 [B, seq_len, embed_dim]
        return x

class VisionTransformer(nn.Module):
    def __init__(self, img_size=56, patch_size=7, in_chans=3, num_classes=3,
                 embed_dim=128, depth=6, num_heads=4, mlp_ratio=4.0, dropout=0.1):
        super(VisionTransformer, self).__init__()
        self.patch_embed = PatchEmbedding(img_size, patch_size, in_chans, embed_dim, dropout)
        self.blocks = nn.ModuleList([
            TransformerEncoderBlock(embed_dim, num_heads, mlp_ratio, dropout)
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)
        
    def forward(self, x):
        # x: [B, 3, 56, 56]
        x = self.patch_embed(x)  # [B, 65, embed_dim]
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        # 取出 class token（序列第一位置）
        x = self.head(x[:, 0])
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

        model = VisionTransformer().to(device)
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

test_df.to_csv(os.path.join(modelFolder, "test_dataframe_ViTransformer.csv"), index=False)
print("Done ViTransformer.")