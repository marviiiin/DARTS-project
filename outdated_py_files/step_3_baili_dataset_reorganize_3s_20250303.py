import os, sys
import pandas as pd
import numpy as np
import shutil

py_path = os.path.abspath(os.path.dirname(__file__))
dataset_path = os.path.join(py_path, "bailiRes", "wholeDataset3s", "dataset")
new_dataset_path = os.path.join(py_path, "bailiRes", "wholeDataset3s", "Dataset3s")
os.makedirs(new_dataset_path, exist_ok=True)
dataset_names = ["slidingWin_25_trajectoryLen_75", "slidingWin_25_trajectoryLen_125", "slidingWin_25_trajectoryLen_250",
                 "slidingWin_25_trajectoryLen_375", "slidingWin_25_trajectoryLen_500"]
image_types = ["gray", "RGB"]

for image_type in image_types:
    print(f"Processing image type: {image_type}")
    for dataset_name in dataset_names:
        print(f"processing dataset name: {dataset_name}")
        dataset_file = os.path.join(dataset_path, dataset_name, "dataset.csv")
        destination_root = os.path.join(new_dataset_path, image_type, dataset_name)
        dataset_df = pd.read_csv(dataset_file, header=None, names=['image_path', 'label'])
        for index, row in dataset_df.iterrows():
            img_path = row['image_path']
            directory, filename = os.path.split(img_path)
            image_path = os.path.join(directory, image_type, filename)
            label = str(row['label'])  # 将标签转换为字符串，方便作为文件夹名称
            # 确保目标文件夹存在
            target_folder = os.path.join(destination_root, label)
            os.makedirs(target_folder, exist_ok=True)
            # 构造目标路径
            target_path = os.path.join(target_folder, filename)
            # 移动图片到对应的目标文件夹
            try:
                shutil.copy(image_path, target_path)
                print(f"Copied {filename} to {target_folder}")
            except Exception as e:
                print(f"Error copying {filename}: {e}")
        print(f"============ Done with {dataset_name} =============")
    print(f"+++++++++++++++++++ Finished image type: {image_type} ++++++++++++++++++++++")













