# from shutil import copy
import shutil
import os, sys

filePath = os.path.abspath(os.path.dirname(__file__))
wholedataPath = os.path.join(filePath, "bailiRes", "wholeDataset3s")
middleFilePath = middleFilePath = os.path.join(wholedataPath, "middleFiles")
datasetPath = os.path.join(wholedataPath, "Dataset3s")
slidingNames = ["slidingWin_25_trajectoryLen_75", "slidingWin_25_trajectoryLen_125", "slidingWin_25_trajectoryLen_250", 
                "slidingWin_25_trajectoryLen_375", "slidingWin_25_trajectoryLen_500"]
intervalNames = ["detectInterval_5-trajLen_75", "detectInterval_5-trajLen_125", "detectInterval_5-trajLen_250", 
                "detectInterval_5-trajLen_375", "detectInterval_5-trajLen_500"]
image_mode_folders = ["gray", "RGB"]

#%% Update labeling results of IRX upstream videos
# modify_videos = ['left-upstream_300_West_10_IRX(1).MP4', 'left-upstream_300_West_10_IRX(2).MP4', 
#     'left-upstream_300_West_10_IRX(3).MP4', 'left-upstream_300_West_10_IRX.MP4', 
#     'right-upstream_300_East_10_(3).MP4', 'right-upstream_300_East_10_IRX(1).MP4', 
#     'right-upstream_300_East_10_IRX(2).MP4', 'right-upstream_300_East_10_IRX.MP4']
# image_mode_folders = ["black", "gray", "RGB"]

# for i in range(5):
#     periodFolder = slidingNames[i]
#     print(f"periodFolder: {periodFolder}")
#     for video in modify_videos:
#         print(f"--video: {video}")
#         for image_mode_folder in image_mode_folders:
#             print(f"----image_mode_folder: {image_mode_folder}")
#             imageFolder = os.path.join(middleFilePath, periodFolder, video.split('.')[0], intervalNames[i], image_mode_folder)
#             # print(f"------imageFolder: {imageFolder}")
#             if os.path.exists(imageFolder):
#                 for filename in os.listdir(imageFolder):
#                     print(f"------filename: {filename}")
#                     if filename.endswith('.png'):
#                         old_name = os.path.join(imageFolder, filename)
#                         new_name = os.path.join(imageFolder, filename[:-5] + '0.png')
#                         os.rename(old_name, new_name)

#%% Create Dataset
for image_mode in image_mode_folders:
    dataset_image_mode_folder = os.path.join(datasetPath, image_mode)
    os.makedirs(dataset_image_mode_folder, exist_ok=True)
    for i in range(5):
        idx = 0
        PeriodName = slidingNames[i]
        print(f"periodFolder: {PeriodName}")
        datasetPeriodFolder = os.path.join(dataset_image_mode_folder, PeriodName)
        os.makedirs(datasetPeriodFolder, exist_ok=True)
        middleFileVideoPath = os.path.join(middleFilePath, PeriodName)
        for videoName in os.listdir(middleFileVideoPath):
            print(f"--video: {videoName}")
            middleFileImgePath = os.path.join(middleFileVideoPath, videoName, intervalNames[i], image_mode)
            for img in os.listdir(middleFileImgePath):
                # print(f"----img: {img}")
                if(img.endswith('.png')):
                    label = img.split('.')[0][-1]
                    datasetLabelFolder = os.path.join(datasetPeriodFolder, label)
                    os.makedirs(datasetLabelFolder, exist_ok=True)
                    image_path = os.path.join(middleFileImgePath, img)
                    target_path = os.path.join(datasetLabelFolder, str(idx)+'_'+label+'.png')
                    # 移动图片到对应的目标文件夹
                    try:
                        shutil.copy(image_path, target_path), 
                        # print(f"Copied {image_path} to {target_path}")
                        idx+=1
                    except Exception as e:
                        print(f"Error copying {image_path}: {e}")
        print(f"Done with {PeriodName}")
    print(f"Done with {image_mode}")
print("All Done!")
    




