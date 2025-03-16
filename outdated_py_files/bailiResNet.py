import torch
import torch.nn as nn
import torchvision
from torchinfo import summary          # 这个库可以展示PyTorch模型的基本信息
import numpy as np
import torchvision.transforms as tf
import transformers                    # 这个库包含了很多Transformer，但这里我们只使用它提供的学习率调节功能
from tensorboardX import SummaryWriter # 这个库提供Tensorboard的日志功能
from pkg_resources import packaging    # 这个库用来检测版本
# 这几个库用来绘图
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import ImageGrid
# from openTSNE import TSNE              # 用于降维可视化分类结果
import pandas as pd
# import seaborn as sns
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import os, sys
from torchvision import transforms

from tqdm import tqdm
import random
import re
import time
import math

# Used to set the name of tensorboard files.
from datetime import datetime
TIMESTAMP = "{0:%Y-%m-%dT%H-%M-%S/}".format(datetime.now())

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


# Preparing dataset and dataloader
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

# 数据预处理和扩充
simple_tf = tf.Compose([
    tf.PILToTensor(),
    tf.ConvertImageDtype(torch.float),
    tf.Resize((224, 224), interpolation=torchvision.transforms.InterpolationMode.BICUBIC),
    tf.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])

train_tf = tf.Compose([
    tf.PILToTensor(),
    tf.ConvertImageDtype(torch.float),
    tf.RandomHorizontalFlip(),
    tf.Resize((224, 224), interpolation=torchvision.transforms.InterpolationMode.BICUBIC),
    tf.RandomErasing(),
    tf.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])



myRoot = root + '/slidingWin_25_trajectoryLen_125/'
# 重新初始化数据集
train_set = MyDataset(txt=myRoot+'train.csv', transform=train_tf)
test_set = MyDataset(txt=myRoot+'validation.csv', transform=simple_tf)



# Construct ResNet model
# Check torchvision's version
if packaging.version.parse(torchvision.__version__) < packaging.version.parse("0.13"):
    new_version = False
else:
    new_version = True
# new_version = False
print(f"torchvision version: {torchvision.__version__}")

def build_model():
    # 新版本torchvision提供了新的API来
    if new_version:
        model = torchvision.models.resnet50(weights="IMAGENET1K_V2")
    else:
        model = torchvision.models.resnet50(pretrained=True)
    # 替换模型全连接层
    in_features = model.fc.in_features  #取出全连接层的输入特征维度
    model.fc = nn.Linear(in_features, 2)
    nn.init.xavier_uniform_(model.fc.weight)
    return model
model = build_model()
# 展示模型信息
summary(model)
# for k,v in model.named_parameters():
#     print(f"{k}:{v.shape}:{v.requires_grad}")

# Freeze the parameters in the model except parameters of the fully connected layer.
def freeze_backbone(pt_model):
    """冻结除了全连以外的所有参数"""
    for k,v in model.named_parameters():
        if not k.startswith('fc.'):
            v.requires_grad = False

def _get_resnet_name_to_layer(pt_model):
    """获取resnet中参数的分层，从0开始，层数越高表示越顶层，全连是最顶层（5），返回name: layer的字典"""
    name_to_layer = {}
    for k,v in model.named_parameters():
        if k.startswith('conv1.') or k.startswith('bn1.'):
            name_to_layer[k] = 0
        elif k.startswith('layer1.'):
            name_to_layer[k] = 1
        elif k.startswith('layer2.'):
            name_to_layer[k] = 2
        elif k.startswith('layer3.'):
            name_to_layer[k] = 3
        elif k.startswith('layer4.'):
            name_to_layer[k] = 4
        elif k.startswith('fc.'):
            name_to_layer[k] = 5
        else:
            print("ERROR")
    return name_to_layer, 5

def _get_resnet_no_decay_param_names(pt_model):
    """获取resnet中不需要weight_decay的层的名字"""
    no_decay_param_names = []
    for k,v in model.named_parameters():
        if re.search("\.?bn[0-9][\.]", k) is not None:  # 如果正则表达式匹配到了batchnorm
            no_decay_param_names.append(k)
            #print(k)
        elif k.endswith('.bias'):
            no_decay_param_names.append(k)
            #print(k)
    return set(no_decay_param_names)


def get_optim(pt_model, optim_name="adam", lr=1e-5, weight_decay=0.01,
              filter_bias_and_bn=True, lr_decay_factor=None):
    """获取优化器"""
    param_groups = []
    if lr_decay_factor is not None:
        name_to_layer, num_layers = _get_resnet_name_to_layer(pt_model)
        layer_scales = list(lr_decay_factor ** (num_layers - i) for i in range(num_layers + 1))
    if filter_bias_and_bn is True and weight_decay != 0.0:
        no_decay_param_names = _get_resnet_no_decay_param_names(pt_model)
        for k, v in pt_model.named_parameters():
            if k in no_decay_param_names:
                param_groups.append({'params': v, 'lr': lr * layer_scales[name_to_layer[k]]})
            else:
                param_groups.append({'params': v, 'lr': lr * layer_scales[name_to_layer[k]], 'weight_decay': weight_decay})
    else:
        for k, v in pt_model.named_parameters():
            param_groups.append({'params': v, 'lr': lr * layer_scales[name_to_layer[k]], 'weight_decay': weight_decay})

    if optim_name.lower() == 'adam':
        optimizer = torch.optim.AdamW(param_groups, lr=lr)
    elif optim_name.lower() == 'sgd':
        optimizer = torch.optim.SGD(param_groups, lr=lr)
        
    return optimizer

def get_scheduler(optim, num_warmup_steps, num_training_steps):
    return transformers.get_linear_schedule_with_warmup(optim, num_warmup_steps, num_training_steps)



def _cal_accuracy(y_hat, y):
    """计算Acc"""
    #print(y_hat.shape, y.shape)
    y_hat = torch.argmax(y_hat, dim=1)
    accuracy = (y == y_hat).float().sum() / y.shape[0]
    return accuracy

def _log_lr(writer, optimizer, step):
    """记录不同的学习率的变化情况于Tensorboard"""
    unique_lr_list = list(set([i['lr'] for i in optimizer.state_dict()['param_groups']]))
    unique_lr_list.sort()
    writer.add_scalars('Learning_Rates', {str(i): lr for i, lr in enumerate(unique_lr_list)}, step)
    

def train(model, dataloaders, optimizer, scheduler, **kwargs):
    """训练的主函数"""
    train_loader, test_loader = dataloaders
    device = kwargs['device']
    writer = SummaryWriter(kwargs['logger_name'])
    loss = nn.CrossEntropyLoss().to(device)
    model = model.to(device)
    
    for epoch in range(kwargs['max_epochs']):
        ########  Train  ########
        loss_list, acc_list = [], []
        model.train()
        last_time = time.time()
        for local_step, (x, y) in enumerate(train_loader):
            step = epoch * len(train_loader) + local_step
            x, y = x.to(device), y.to(device)
            
            optimizer.zero_grad()
            logits = model(x)
            l = loss(logits, y)
            acc = _cal_accuracy(logits, y)
            l.backward()
            optimizer.step()
            scheduler.step()
            
            # log
            loss_list.append(l.detach().cpu().item())
            acc_list.append(acc.detach().cpu().item())
            if (local_step % 10 == 0 and local_step != 0) or local_step == len(train_loader) - 1:
                print("Epoch {}/{} | Step {}/{} | loss:{:.5f} accuracy: {:.4f} time: {:.1f}s".format(
                    epoch, kwargs['max_epochs'], local_step, len(train_loader),
                    sum(loss_list)/len(loss_list), sum(acc_list)/len(acc_list),
                    time.time() - last_time
                ))
                last_time = time.time()
            writer.add_scalar('Train/Loss', l, step)
            writer.add_scalar('Train/Acc', acc, step)
            writer.add_scalar('Epoch', epoch, step)
            if kwargs['log_lr'] is True and local_step % 200 == 0:
                _log_lr(writer, optimizer, step)
        ########  Test  ########
        loss_list, acc_list = [], []
        print("-"*20 + "   Testing   " + "-"*20)
        model.eval()
        with torch.no_grad():
            for local_step, (x, y) in enumerate(test_loader):
                x, y = x.to(device), y.to(device)
                logits = model(x)
                l = loss(logits, y)
                acc = _cal_accuracy(logits, y)
                loss_list.append(l.cpu().item())
                acc_list.append(acc.cpu().item())
            # log
            print("Epoch {}/{} | loss:{:.5f} accuracy: {:.4f}".format(
                epoch, kwargs['max_epochs'],
                sum(loss_list)/len(loss_list), sum(acc_list)/len(acc_list),
            ))
            writer.add_scalar('Test/Loss', sum(loss_list)/len(loss_list), epoch * len(train_loader))
            writer.add_scalar('Test/Acc', sum(acc_list)/len(acc_list), epoch * len(train_loader))
        print("=" * 53)
        

## Set up hyperparameters
batch_size = 32
device = torch.device('cuda')
max_epochs = 50
lr = 5e-6
weight_decay = 0.05
num_warmup_steps = 3 * math.ceil(len(train_set) / batch_size)
num_training_steps = max_epochs * math.ceil(len(train_set) / batch_size)
lr_decay_factor = .75
filter_bias_and_bn = True
optim_name = 'adam'
log_lr = True
only_train_fc = False
resnetLayer = 50
logger_name = "tensorboardRecord/ResNet_" + str(resnetLayer) + '-batchSize_' + str(batch_size) + TIMESTAMP


## tensorboard visualization
# %load_ext tensorboard
# %tensorboard --logdir logs

## Begin to train
train_dataloader = torch.utils.data.DataLoader(train_set, batch_size=batch_size, shuffle=True)
test_dataloader = torch.utils.data.DataLoader(test_set, batch_size=batch_size, shuffle=False)
optimizer = get_optim(model, lr_decay_factor=lr_decay_factor)
scheduler = get_scheduler(optimizer, num_warmup_steps, num_training_steps)
if only_train_fc is True:
    freeze_backbone(model)

train(model, (train_dataloader, test_dataloader), optimizer, scheduler,
      device=device, max_epochs=max_epochs, log_lr=log_lr, logger_name=logger_name)




# ## Visualization of the classified results
# # 先设置模型
# model.fc = nn.Identity()
# model.eval()

# # 然后构建输入数据
# test_dataloader = torch.utils.data.DataLoader(test_set, batch_size=batch_size, shuffle=False)

# features, labels = [], []
# with torch.no_grad():
#     for x, y in tqdm(test_dataloader):
#         x = x.to(torch.device('cuda'))
#         labels.append(y)  # N
#         feature = model(x)  # N, 2048
#         features.append(feature)
# features = torch.cat(features, dim=0).squeeze().cpu().numpy()  # 10000, 2048
# labels = torch.cat(labels, dim=0).numpy()  # 100000
# # 可能比较耗时
# embed = TSNE(n_jobs=4).fit(features)  # N, 2
# pd_embed = pd.DataFrame(embed)
# pd_embed.insert(loc=2, column='label', value=labels)
# pd_embed['label'] = pd_embed['label'].apply(lambda x: idx_to_class[int(x)])

# sns.set_context({'figure.figsize':[15, 10]})
# sns.scatterplot(x=0, y=1, hue="label", data=pd_embed, palette=sns.color_palette("tab10"))



