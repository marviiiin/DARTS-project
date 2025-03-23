import pandas as pd
import numpy as np
import os, sys
import csv
import matplotlib.pyplot as plt
import matplotlib
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import torch
import torch.nn as nn
from torchvision import transforms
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
root_path = "C:/yoloV4/thermal_90_degrees_phase1/darknet/test_videos/Test/videos/ExperimentProcess_56px_framerate_fixy/"
os.chdir(root_path)
trajLenList = ["trajLen_3", "trajLen_5", "trajLen_10", "trajLen_15", "trajLen_20"]
middleFilePath = os.path.join(root_path, "middleFiles")
model_path = "C:/Users/baili/Documents/GitHub/Drone_project/bailiRes/wholeDataset3s_new_56px_framerate_fixy/modelRes3s"
# model_list = ["CNN_previous", "ResNet", "CNN_simple", "CNN_multiple", "CNN_CBAM", "CNN_best", "CNN_refined", "ViT", "CNN_matrix_cbam", "CNN_no5x5_kern5", "CNN_kern2"]
# CNN_add1x7_cbam, CNN_matrix_cbam, CNN_no5x5, CNN_no5x5_cbam, CNN_no3x3, CNN_no3x3_cbam
model_list = ["CNN_no3x3_cbam"]
model_res_path = os.path.join(root_path, "modelRes3s")
os.makedirs(model_res_path, exist_ok=True)

# ResNet_model = torch.load(ResNetPath, map_location=device)
# ResNet_model.eval()

def default_loader(path):
    return Image.open(path).convert('RGB')
class MyDataset(Dataset):
    def __init__(self, txt, transform=None, target_transform=None, loader=default_loader):
        imgs = os.listdir(txt)
        if('.DS_Store' in imgs):
            imgs.remove('.DS_Store')
        detailedImgs = [(os.path.join(txt, x), int(x.split('.')[-2][-1])) for x in imgs]
        self.imgs = detailedImgs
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




#%%
for model_type in model_list:
    print(f"model type: {model_type}")
    res_df = pd.DataFrame(columns=['traj_len', 'videoName', 'num_0', 'ratio_0', 'num_1', 'ratio_1', 'num_2', 'ratio_2'])
    for trajLen in trajLenList:
        print(f"++ trajLen: {trajLen}")
        trajLenNum = int(trajLen.split('_')[1])
        pre_model = torch.load(os.path.join(model_path, model_type, 'gray_'+trajLen+'_model.pth'), map_location=device)
        pre_model.eval()
        middleFilePathTraj = os.path.join(middleFilePath, trajLen)
        folders = os.listdir(middleFilePathTraj)
        print(f"**** Found {len(folders)} folders:")
        for folder in folders:
            print("###### Predicting for folder: ", folder)
            gray_img_folder = os.path.join(middleFilePathTraj, folder, "gray")

            testset = MyDataset(txt=gray_img_folder, transform=transforms.ToTensor())
            testloader = DataLoader(dataset=testset, batch_size=64, shuffle=False)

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
                    writer.writerow([i+trajLenNum, p])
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












