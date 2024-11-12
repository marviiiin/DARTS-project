import os, sys
import time
import math
import torch
import random
from torch.autograd import Variable
from torchvision import transforms
import torchvision
from torch.utils.data import Dataset, DataLoader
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
    
setup_seed(313)

fileFolder = os.path.abspath(os.path.dirname(__file__))
datasetFolder = os.path.join(fileFolder, "bailiRes", "wholeDataset", "dataset")
os.chdir(datasetFolder)
print(f"current workspace: {os.getcwd()}")
modelFolder = os.path.join(os.getcwd(), "..", "modelResults", "CNN") # os.getcwd() + '\\bailiRes\\CNNFigs\\'
os.makedirs(modelFolder, exist_ok=True)
imageTypes = ["gray", "RGB"]
datasetNames = ['trajectory_duration_75'] # , 'trajectory_duration_125', 'trajectory_duration_250', 'trajectory_duration_375', 'trajectory_duration_500']
figureNames = {'trajectory_duration_75': "3s trajectory duration", 'trajectory_duration_125': "5s trajectory duration",
                  'trajectory_duration_250': "10s trajectory duration", 'trajectory_duration_375': "15s trajectory duration",
                  'trajectory_duration_500': "20s trajectory duration"}
durationDict = {'trajectory_duration_75': 3, 'trajectory_duration_125': 5,
                  'trajectory_duration_250': 10, 'trajectory_duration_375': 15,
                  'trajectory_duration_500': 20}

# 设置随机种子
random_seed = 42

# 读取 CSV 文件并进行分割
data = pd.read_csv('path/to/your/file.csv')  # 替换为你的 CSV 文件路径
train_data, temp_data = train_test_split(data, test_size=0.4, random_state=random_seed)
val_data, test_data = train_test_split(temp_data, test_size=0.5, random_state=random_seed)

# validationFlag = False

# if not validationFlag:
#     root = root + 'confidence70\\'
# else:
#     root = root + 'validation\\'

# print('The root path is: %s' % root)

# datasetPaths = ['slidingWin_25_trajectoryLen_75']

# # 数据预处理和扩充
# simple_tf = transforms.Compose([
#     transforms.PILToTensor(),
#     transforms.ConvertImageDtype(torch.float),
#     transforms.Resize((224, 224), interpolation=torchvision.transforms.InterpolationMode.BICUBIC),
#     transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
# ])

# train_tf = transforms.Compose([
#     transforms.PILToTensor(),
#     transforms.ConvertImageDtype(torch.float),
#     transforms.RandomHorizontalFlip(),
#     transforms.Resize((224, 224), interpolation=torchvision.transforms.InterpolationMode.BICUBIC),
#     transforms.RandomErasing(),
#     transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
# ])

class Net(torch.nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        self.conv1 = torch.nn.Sequential(
            torch.nn.Conv2d(3, 32, 3, 1, 1),
            torch.nn.ReLU(),
            torch.nn.MaxPool2d(2))
        self.conv2 = torch.nn.Sequential(
            torch.nn.Conv2d(32, 64, 3, 1, 1),
            torch.nn.ReLU(),
            torch.nn.MaxPool2d(2)
        )
        self.conv3 = torch.nn.Sequential(
            torch.nn.Conv2d(64, 64, 3, 1, 1),
            torch.nn.ReLU(),
            torch.nn.MaxPool2d(2)
        )
        self.dense = torch.nn.Sequential(
            # torch.nn.Linear(64 * 28 * 28, 1024),
            torch.nn.Linear(64 * 7 * 7, 1024),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.5),
            torch.nn.Linear(1024, 128),
            torch.nn.ReLU(),
            torch.nn.Dropout(0.5),
            torch.nn.Linear(128, 2)
        )

    def forward(self, x):
        conv1_out = self.conv1(x)
        conv2_out = self.conv2(conv1_out)
        # res = conv2_out.view(conv2_out.size(0), -1)
        conv3_out = self.conv3(conv2_out)
        res = conv3_out.view(conv3_out.size(0), -1)
        out = self.dense(res)
        return out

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

test_df = pd.DataFrame(columns=["Image_Type", "Trajectory_Duration", "Loss", "Accuracy"])
test_df_idx = 0
for imageType in imageTypes:
    print(f"============= Image Type: {imageType} =================")
    for datasetName in datasetNames:
        print(f"############# Dataset: {datasetName} ################")
        train_df = pd.DataFrame(columns=["Epoch", "Train_Loss", "Train_Accuracy", "Validation_Loss", "Validation_Accuray"])
        # print('Processing dataset: %s\n' % myPath)
        datasetPath = os.path.join(datasetFolder, imageType, datasetName)
        print('Training dataset: %s\n' % datasetPath)
        
        train_data=MyDataset(txt=os.path.join(datasetPath, 'train.csv'), transform=transforms.ToTensor())
        test_data=MyDataset(txt=os.path.join(datasetPath, 'test.csv'), transform=transforms.ToTensor())
        validation_data=MyDataset(txt=os.path.join(datasetPath, 'validation.csv'), transform=transforms.ToTensor())
        # train_data=MyDataset(txt=datasetPath+'train.csv', transform=simple_tf)
        # test_data=MyDataset(txt=datasetPath+'test.csv', transform=simple_tf)
        train_loader = DataLoader(dataset=train_data, batch_size=64, shuffle=True)
        test_loader = DataLoader(dataset=test_data, batch_size=64)
        validation_loader = DataLoader(dataset=validation_data, batch_size=64)

        model = Net().to(device)
        # print(model)
        
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        loss_func = torch.nn.CrossEntropyLoss()
        epochNum = 30
        patience=10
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
            train_df.loc[epoch, 'Train_Loss'] = train_loss / (len(train_data))
            train_df.loc[epoch, 'Train_Accuracy'] = train_acc / (len(train_data))
            train_loss_list.append(train_loss / (len(train_data)))
            train_acc_list.append(train_acc / (len(train_data)))
            print('Train Loss: {:.6f}, Acc: {:.6f}'.format(train_loss / (len(
                train_data)), train_acc / (len(train_data))))
            
            # Validation evaluation--------------------------------
            model.eval()
            vali_loss = 0.
            vali_acc = 0.
            for batch_x, batch_y in validation_loader:
                with torch.no_grad():
                    batch_x, batch_y = Variable(batch_x).to(device), Variable(batch_y).to(device)
                    out = model(batch_x)
                    loss = loss_func(out, batch_y)
                    vali_loss += loss.data.item()
                    pred = torch.max(out, 1)[1]
                    num_correct = (pred == batch_y).sum()
                    vali_acc += num_correct.data.item()
            train_df.loc[epoch, 'Validation_Loss'] = vali_loss / (len(validation_data))
            train_df.loc[epoch, 'Validation_Accuracy'] = vali_acc / (len(validation_data))
            validation_loss_list.append(vali_loss / (len(validation_data)))
            validation_acc_list.append(vali_acc / (len(validation_data)))
            print('Validation Loss: {:.6f}, Acc: {:.6f}'.format(vali_loss / (len(
                validation_data)), vali_acc / (len(validation_data))))
            
            # Early stop!
            ## te_loss数据类型为list，存储每个epoch后的testset loss
            if (vali_loss / (len(validation_data))) > np.min(validation_loss_list):
                n_patience += 1
            else:
                n_patience = 0
                model_scripted = torch.jit.script(model) # Export to TorchScript
                model_scripted.save(os.path.join(modelFolder, imageType + "_" + datasetName + '_model.pth')) # Save
                # torch.save(model, os.path.join(modelFolder, imageType + datasetName + '.pth'))
            
            if n_patience >= patience:
                print("The model didn't improve for %i rounds, break it!" % patience)
                break
        
        # Test evaluation--------------------------------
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
        test_df.loc[test_df_idx, "Loss"] = eval_loss / (len(test_data))
        test_df.loc[test_df_idx, "Accuracy"] = eval_acc / (len(test_data))
        test_df_idx += 1
        print('Test Loss: {:.6f}, Acc: {:.6f}'.format(eval_loss / (len(
            test_data)), eval_acc / (len(test_data))))

        train_df.to_csv(os.path.join(modelFolder, imageType + "_" + datasetName + '_train_dataframe.png'), index=False)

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
        plt.ylim([0, 0.014])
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

test_df.to_csv(os.path.join(modelFolder, "test_dataframe.csv"), index=False)
print("Done CNN.")