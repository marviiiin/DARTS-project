import pandas as pd
import numpy as np
import os, sys
import csv
import cv2
import matplotlib.pyplot as plt
import matplotlib
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms, datasets
from torch.autograd import Variable
import random
matplotlib.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size'] = 12
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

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

full_path = os.path.dirname(os.path.realpath(__file__))
root_path = "C:/yoloV4/thermal_90_degrees_phase1/darknet/test_videos/Test/videos/ExperimentProcess/"
os.chdir(root_path)
trajLenList = ["trajLen_3", "trajLen_5", "trajLen_10", "trajLen_15", "trajLen_20"]
middleFilePath = os.path.join(root_path, "middleFiles")
model_path = "C:/Users/baili/Documents/GitHub/Drone_project/bailiRes/wholeDataset3s_new/modelRes3s"
model_list = ["CNN_horizontal"]
# model_list = ["CNN"]
model_res_path = os.path.join(root_path, "modelRes3s")
os.makedirs(model_res_path, exist_ok=True)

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

class DotEnhance:
    """ 通过形态学操作强化点状特征 """
    def __init__(self, kernel_size=3):
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    
    def __call__(self, img_tensor):
        # 转为 numpy 处理
        img_np = img_tensor.squeeze().numpy() * 255  # [H,W], 值域 [0,255]
        img_np = img_np.astype(np.uint8)
        
        # 开运算：先腐蚀后膨胀，去除细小线段，保留点状结构
        opened = cv2.morphologyEx(img_np, cv2.MORPH_OPEN, self.kernel)
        
        # 高斯模糊增强点状对比度
        blurred = cv2.GaussianBlur(opened, (5,5), 0)
        
        # 转回 tensor
        enhanced = torch.from_numpy(blurred / 255.0).float().unsqueeze(0)  # [1,H,W]
        return enhanced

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
    DotEnhance(kernel_size=3),  # 形态学操作增强点状特征
    transforms.Normalize([0.5], [0.5])        # 单通道归一化
])

class MyDataset(Dataset):
    def __init__(self, txt, transform=None, target_transform=None):
        imgs = os.listdir(txt)
        if('.DS_Store' in imgs):
            imgs.remove('.DS_Store')
        detailedImgs = [(os.path.join(txt, x), int(x.split('.')[-2][-1])) for x in imgs]
        self.imgs = detailedImgs
        self.transform = transform
        self.target_transform = target_transform

    def __getitem__(self, index):
        fn, label = self.imgs[index]
        img = Image.open(fn)
        if self.transform is not None:
            img = self.transform(img)
        return img,label

    def __len__(self):
        return len(self.imgs)



#%%
for model_type in model_list:
    print(f"model type: {model_type}")
    res_df = pd.DataFrame(columns=['traj_len', 'videoName', 'num_0', 'ratio_0', 'num_1', 'ratio_1', 'num_2', 'ratio_2'])
    for trajLen in trajLenList:
        print(f"++ trajLen: {trajLen}")
        pre_model = torch.load(os.path.join(model_path, model_type, 'gray_'+trajLen+'_model.pth'), map_location=device)
        pre_model.eval()
        middleFilePathTraj = os.path.join(middleFilePath, trajLen)
        folders = os.listdir(middleFilePathTraj)
        print(f"**** Found {len(folders)} folders:")
        for folder in folders:
            print("###### Predicting for folder: ", folder)
            gray_img_folder = os.path.join(middleFilePathTraj, folder, "gray")

            # 加载数据集
            testset = MyDataset(txt=gray_img_folder, transform=transform)
            testloader = DataLoader(dataset=testset, batch_size=32, shuffle=False)

            # model.eval()                                # set model to evalutation mode
            preds = []
            # ground_truths = []  # New list to store ground truth values

            for x, y in testloader:                            # iterate through the dataloader
                # print(y)
                x = Variable(x).to(device)                        # move data to device (cpu/cuda)
                with torch.no_grad():                   # disable gradient calculation
                    out = pre_model(x)                     # forward pass (compute output)
                    out = out.detach().cpu()
                    pred = torch.max(out, 1)[1]
                    preds.append(pred)   # collect prediction
                    # ground_truths.extend(y.numpy())  # Store ground truth values
            preds = torch.cat(preds, dim=0).numpy()     # concatenate all predictions and convert to a numpy array
            ''' Save predictions to specified file '''
            model_res_folder = os.path.join(model_res_path, model_type, trajLen)
            os.makedirs(model_res_folder, exist_ok=True)
            modelPredFile = os.path.join(model_res_folder, folder+'_pred.csv')
            print('Saving results to {}'.format(modelPredFile))
            with open(modelPredFile, 'w', newline='', encoding='utf-8') as fp:
                writer = csv.writer(fp)
                writer.writerow(['second of video', 'incidentType'])
                for i, p in enumerate(preds):
                    writer.writerow([i+15, p])
            # Calculate counts and ratios for each class
            num_0 = sum(preds == 0)
            num_1 = sum(preds == 1) 
            num_2 = sum(preds == 2)
            total = len(preds)
            # Calculate ratios
            ratio_0 = num_0/total if total > 0 else 0
            ratio_1 = num_1/total if total > 0 else 0  
            ratio_2 = num_2/total if total > 0 else 0
            # Add row to results dataframe
            res_df.loc[len(res_df)] = [
                trajLen,
                folder, 
                num_0,
                ratio_0,
                num_1, 
                ratio_1,
                num_2,
                ratio_2
            ]
            # print(f"Ratios for {original_filename_split}: 0: {ratio_0}, 1: {ratio_1}, 2: {ratio_2}\n")
    res_df.to_csv(os.path.join(model_res_path, model_type+'_'+'results.csv'), index=True)












