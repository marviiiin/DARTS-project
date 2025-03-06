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
current_path = os.path.join(full_path, "bailiRes", "wholeDataset3s")
os.chdir(current_path)
middleFilePath = os.path.join(current_path, "middleFiles", "slidingWin_25_trajectoryLen_250")
CNNPath = os.path.join(current_path, "ModelRes3s", "CNN", "gray_slidingWin_25_trajectoryLen_250_model.pth")
modelPrePath = os.path.join(current_path, "ModelPre3s", "CNN")
os.makedirs(modelPrePath, exist_ok=True)

CNN_model = torch.load(CNNPath, map_location=device)
CNN_model.eval()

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
folders = os.listdir(middleFilePath)
print(f"Found {len(folders)} folders:")
for folder in folders:
    print("Predicting for folder: ", folder)
    gray_img_folder = os.path.join(middleFilePath, folder, "detectInterval_3-trajLen_250", "gray")

    testset = MyDataset(txt=gray_img_folder, transform=transforms.ToTensor())
    testloader = DataLoader(dataset=testset, batch_size=64, shuffle=False)

    # model.eval()                                # set model to evalutation mode
    preds = []
    ground_truths = []  # New list to store ground truth values

    for x, y in testloader:                            # iterate through the dataloader
        # print(y)
        x = Variable(x).to(device)                        # move data to device (cpu/cuda)
        with torch.no_grad():                   # disable gradient calculation
            out = CNN_model(x)                     # forward pass (compute output)
            out = out.detach().cpu()
            pred = torch.max(out, 1)[1]
            preds.append(pred)   # collect prediction
            ground_truths.extend(y.numpy())  # Store ground truth values
    preds = torch.cat(preds, dim=0).numpy()     # concatenate all predictions and convert to a numpy array
    ''' Save predictions to specified file '''
    modelPredFile = os.path.join(modelPrePath, folder+'_pred.csv')
    print('Saving results to {}'.format(modelPredFile))
    with open(modelPredFile, 'w', newline='', encoding='utf-8') as fp:
        writer = csv.writer(fp)
        writer.writerow(['second of video', 'incidentType', 'groundtruth'])
        for i, (p, gt) in enumerate(zip(preds, ground_truths)):
            writer.writerow([i+15, p, gt])













