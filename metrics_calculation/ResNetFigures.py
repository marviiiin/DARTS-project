import pandas as pd
import os, sys
import matplotlib
import matplotlib.pyplot as plt
matplotlib.rcParams['font.family'] = 'Times New Roman'
matplotlib.rcParams['font.size'] = 12

fig_dir = os.path.dirname(os.path.realpath(__file__))
file_dir = os.path.join(fig_dir, '../')

resnet50_gray = pd.read_csv(os.path.join(file_dir, "runs/resnet50_gray_batchsize64_training_history.csv"))
resnet50_rgb = pd.read_csv(os.path.join(file_dir, "runs/resnet50_rgb56_batchsize64_training_history.csv"))
resnet34_gray = pd.read_csv(os.path.join(file_dir, "runs/resnet34_gray_batchsize64_training_history.csv"))
resnet34_gray_augmentation = pd.read_csv(os.path.join(file_dir, "runs/resnet34_gray_batchsize64_dataAugmentation_training_history.csv"))
resnet34_gray_bs32 = pd.read_csv(os.path.join(file_dir, "runs/resnet34_gray_batchsize32_training_history.csv"))


# Gray V.S. RGB
plt.figure(figsize=(6,4))
plt.plot(resnet50_gray["test_acc"], 'o-', label="Gray Images")
plt.plot(resnet50_rgb["test_acc"], '^-', label="RGB Images")
plt.ylim([0.4,1.0])
plt.legend(loc='best')
plt.title("Impact of different image formats on model accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.savefig(os.path.join(fig_dir, "GrayANDRGB.png"), dpi=200)
plt.show(block=False)
plt.pause(1)
plt.close()

# 50 Layers VS 34 Layers
plt.figure(figsize=(6,4))
plt.plot(resnet34_gray["test_acc"], 'o-', label="34 Layers")
plt.plot(resnet50_gray["test_acc"], '^-', label="50 Layers")
plt.ylim([0.4,1.0])
plt.legend(loc='best')
plt.title("Impact of different model layers on model accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.savefig(os.path.join(fig_dir, "34vs50.png"), dpi=200)
plt.show(block=False)
plt.pause(1)
plt.close()

# Augmentation
plt.figure(figsize=(6,4))
plt.plot(resnet34_gray["test_acc"], 'o-', label="Without Augmentation")
plt.plot(resnet34_gray_augmentation["test_acc"], '^-', label="With Augmentation")
plt.ylim([0.4,1.0])
plt.legend(loc='best')
plt.title("Impact of data augmentation on model accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.savefig(os.path.join(fig_dir, "augmentation.png"), dpi=200)
plt.show(block=False)
plt.pause(1)
plt.close()

# Batch size
plt.figure(figsize=(6,4))
plt.plot(resnet34_gray_bs32["test_acc"], 'o-', label="Batch Size 32")
plt.plot(resnet34_gray["test_acc"], '^-', label="Batch Size 64")
plt.ylim([0.4,1.0])
plt.legend(loc='best')
plt.title("Impact of different batch sizes on model accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.savefig(os.path.join(fig_dir, "batchsize.png"), dpi=200)
plt.show(block=False)
plt.pause(1)
plt.close()

# Final
plt.figure(figsize=(6,4))
plt.plot(resnet34_gray_bs32["train_acc"], 'o-', label="Train")
plt.plot(resnet34_gray_bs32["test_acc"], '^-', label="Test")
plt.ylim([0.4,1.05])
plt.legend(loc='best')
plt.title("Best performance of the ResNet-based model")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.savefig(os.path.join(fig_dir, "final.png"), dpi=200)
plt.show(block=False)
plt.pause(1)
plt.close()



