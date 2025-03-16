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
matplotlib.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size'] = 12
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

full_path = os.path.dirname(os.path.realpath(__file__))
current_path = os.path.join(full_path, "bailiRes", "wholeDataset3s_new_56px_framerate")
os.chdir(current_path)
middleFilePath = os.path.join(current_path, "middleFiles")
modelPath = os.path.join(current_path, "ModelRes3s")
modelPrePath = os.path.join(current_path, "ModelPre3s")
os.makedirs(modelPrePath, exist_ok=True)

traj_list = ["trajLen_3", "trajLen_5", "trajLen_10", "trajLen_15", "trajLen_20"]
model_list = ["CNN_add1x7_cbam", "CNN_matrix_cbam", "CNN_no5x5", "CNN_no5x5_cbam", "CNN_no3x3", "CNN_no3x3_cbam"]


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
for selectedModel in model_list:
    print(f"Model: {selectedModel}")
    for traj_len in traj_list:
        print(f"  trajLen: {traj_len}")
        # load model first
        modelSubPath = os.path.join(modelPath, selectedModel, "gray_" + traj_len + "_model.pth")
        loaded_model = torch.load(modelSubPath, map_location=device)
        loaded_model.eval()
        middleFileSubPath = os.path.join(middleFilePath, traj_len)
        folders = os.listdir(middleFileSubPath)
        print(f"    Found {len(folders)} folders:")
        for folder in folders:
            print("    Predicting for folder: ", folder)
            gray_img_folder = os.path.join(middleFileSubPath, folder, "gray")

            testset = MyDataset(txt=gray_img_folder, transform=transforms.ToTensor())
            testloader = DataLoader(dataset=testset, batch_size=32, shuffle=False)

            # model.eval()                                # set model to evalutation mode
            preds = []
            ground_truths = []  # New list to store ground truth values

            for x, y in testloader:                            # iterate through the dataloader
                # print(y)
                x = Variable(x).to(device)                        # move data to device (cpu/cuda)
                with torch.no_grad():                   # disable gradient calculation
                    out = loaded_model(x)                     # forward pass (compute output)
                    out = out.detach().cpu()
                    pred = torch.max(out, 1)[1]
                    preds.append(pred)   # collect prediction
                    ground_truths.extend(y.numpy())  # Store ground truth values
            preds = torch.cat(preds, dim=0).numpy()     # concatenate all predictions and convert to a numpy array
            ''' Save predictions to specified file '''
            modelPredPath = os.path.join(modelPrePath, selectedModel, traj_len)
            os.makedirs(modelPredPath, exist_ok=True)
            modelPredFile = os.path.join(modelPredPath, folder+'_pred.csv')
            print('Saving results to {}'.format(modelPredFile))
            with open(modelPredFile, 'w', newline='', encoding='utf-8') as fp:
                writer = csv.writer(fp)
                writer.writerow(['second of video', 'incidentType', 'groundtruth'])
                for i, (p, gt) in enumerate(zip(preds, ground_truths)):
                    writer.writerow([i+15, p, gt])













