import shutil
import os, sys
from datetime import datetime
import re
import cv2 as cv
import struct
import time
import numpy as np
import math
import statistics
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Use 'Agg' backend for non-interactive plotting
import matplotlib.pyplot as plt
import pylab as p
import matplotlib.image as mpimg
import matplotlib.cm as cm
import csv
from PIL import Image, ImageOps
import torch
import random
from torch.autograd import Variable
from torchvision import transforms
import torchvision
from torch.utils.data import Dataset, DataLoader
from matplotlib.ticker import MaxNLocator
import concurrent.futures
from io import BytesIO
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True

setup_seed(7)

# Get the video duration time
def get_video_duration(filename):
  cap = cv.VideoCapture(filename)
  if cap.isOpened():
    rate = cap.get(5)
    frame_num =cap.get(7)
    duration = frame_num/rate
    return duration
  return -1

def default_loader(path):
    return Image.open(path).convert('RGB')
class MyDataset(Dataset):
    def __init__(self, txt, transform=None, target_transform=None, loader=default_loader):
        imgs = os.listdir(txt)
        if('.DS_Store' in imgs):
            imgs.remove('.DS_Store')
        detailedImgs = [(os.path.join(txt, x), 0) for x in imgs]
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

def async_save_trajectory(selected_lists, trajectory_len, frame_idx, video_frame, videoFigIdx,
                            middleFilePathCSV, middleFilePathRGB, middleFilePathBLACK, middleFilePathGRAY,
                            datasetFolderVideo, background_direction, speed_background):
    print(f"selected_lists length: {len(selected_lists)}")
    with open(middleFilePathCSV + "/second_%d_figNum_%d.csv" % ((frame_idx)/video_frame, videoFigIdx), 'w', newline='') as f:
        writer = csv.writer(f)
        for row in selected_lists:
            writer.writerow(row)
    # Begin to draw the figure
    # plt.figure(figsize=((640+speed_background*detect_interval)/100, 5.12))
    selectedTrajectories = []
    # 遍历 DataFrame 的每一行，每一行代表一个 track_id 的轨迹记录
    for sublist in selected_lists:
        # 过滤掉 np.nan 元素（pd.isna 用于检测 NaN）
        filtered = [elem for elem in sublist if not pd.isna(elem)]
        # 如果过滤后的列表不为空，则保存下来或进行后续处理
        if filtered:
            # 将 filtered 转为 NumPy 数组
            points = np.array(filtered)  
            counts = np.arange(len(points))  
            if background_direction == "right":
                compensated_x = points[:, 0] - speed_background * counts
            else:
                compensated_x = points[:, 0] + speed_background * counts
            y_coords = points[:, 1]
            # 构造轨迹并筛选有效轨迹：
            if len(compensated_x) >= 1 and (len(compensated_x) == 1 or compensated_x[-1] - compensated_x[0] >= 0):
                selectedTrajectories.append([compensated_x.tolist(), y_coords.tolist()])
    frame_second = int(frame_idx/video_frame)
    saveFigNameRGB = middleFilePathRGB + "/second_%d_figNum_%d_incident.png" % (frame_second, videoFigIdx)
    saveFigNameBLACK = middleFilePathBLACK + "/second_%d_figNum_%d_black_incident.png" % (frame_second, videoFigIdx)
    saveFigNameGray = middleFilePathGRAY + "/second_%d_figNum_%d_grayed_incident.png" % (frame_second, videoFigIdx)
    saveDatasetName = os.path.join(datasetFolderVideo, str(videoFigIdx) + '.png')
    if(len(selectedTrajectories)>0):
        # draw RGB figure
        # fig = plt.figure(figsize=(4, 4))
        buffer = BytesIO()
        fig, ax = plt.subplots(figsize=(4, 4))
        # Scale the generated figure
        if background_direction == "left":
            ax.set_xlim([0, 640+speed_background*trajectory_len])
        else:
            ax.set_xlim([-speed_background*trajectory_len, 640])
        ax.set_ylim([0, 512])
        # invert y axis
        ax.invert_yaxis()
        ax.axis('off')
        for drawTrajectory in selectedTrajectories:
            ax.plot(drawTrajectory[0], drawTrajectory[1], linewidth=2)
        fig.savefig(saveFigNameRGB, dpi=14)
        plt.close(fig)
        # plt.show()
        # draw black lines figure
        fig, ax = plt.subplots(figsize=(4, 4))
        # Scale the generated figure
        if background_direction == "left":
            ax.set_xlim([0, 640+speed_background*trajectory_len])
        else:
            ax.set_xlim([-speed_background*trajectory_len, 640])
        ax.set_ylim([0, 512])
        # invert y axis
        ax.invert_yaxis()
        ax.axis('off')
        for drawTrajectory in selectedTrajectories:
            ax.plot(drawTrajectory[0], drawTrajectory[1], color='black', linewidth=2)
        fig.savefig(buffer, format="png", dpi=14)
        buffer.seek(0)  # 回到缓冲区开头
        # 转换为灰度并保存到目标路径
        img = Image.open(buffer).convert("L")
        inverted_img = ImageOps.invert(img)
        saveDatasetName = os.path.join(datasetFolderVideo, f"{videoFigIdx}.png")
        inverted_img.save(saveDatasetName, format="PNG")
        img.close()
        inverted_img.close()
        fig.savefig(saveFigNameBLACK, dpi=14)
        plt.close(fig)
    else:
        # plot empty figure to show no cars detected
        buffer = BytesIO()
        fig, ax = plt.subplots(figsize=(4, 4))
        # Scale the generated figure
        if background_direction == "left":
            ax.set_xlim([0, 640+speed_background*trajectory_len])
        else:
            ax.set_xlim([-speed_background*trajectory_len, 640])
        ax.set_ylim([0, 512])
        # invert y axis
        ax.invert_yaxis()
        ax.axis('off')
        fig.savefig(saveFigNameRGB, dpi=14)
        # plt.close(fig)
        # plt.show()
        # draw black lines figure
        fig.savefig(buffer, format="png", dpi=14)
        buffer.seek(0)  # 回到缓冲区开头
        # 转换为灰度并保存到目标路径
        img = Image.open(buffer).convert("L")
        inverted_img = ImageOps.invert(img)
        saveDatasetName = os.path.join(datasetFolderVideo, f"{videoFigIdx}.png")
        inverted_img.save(saveDatasetName, format="PNG")
        img.close()
        inverted_img.close()
        fig.savefig(saveFigNameBLACK, dpi=14)
        plt.close(fig)

current_path = os.path.dirname(os.path.realpath(__file__))
os.chdir(current_path)
rootPath = "C:/yoloV4/thermal_90_degrees_phase1/darknet/test_videos/Test/videos/realtimeProcessingTest/AutomaticProcessing/"
# video_folders = ["20240417_141518", "20240417_142531", "20240418_164843", "20240418_165933", "20240418_171154"]
video_folders = ["20240418_164843"]
# change current path to the path of the yolo model being used to detect coordinates
# os.chdir("C:/yoloV4/RGB_model_phase3_higher_resolution/darknet/")
darknetFileFolder = "C:/yoloV4/thermal_90_degrees_phase1/darknet/"
# # Lucas-Kanade Optical Tracker
# lk_params = dict(winSize  = (15, 15),
#                 maxLevel = 2,
#                 criteria = (cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 10, 0.03))
# Set up detection parameters
video_frame = 30
detect_interval = 3
trajectory_len = video_frame * 15
slidingWindow_frame = video_frame
# Used to prevent unnecessary part of the beginning of the video
videoStartSkip = {}
video_width = 640
video_height = 512
speed_background = 2 # pixels/frame at 10mph
# Load Machine Learning Model
CNNmodelFile = current_path + "/bailiRes/wholeDataset3s_strictOpticalFlow/ModelRes3s/CNN/gray_slidingWin_25_trajectoryLen_375_model.pth"
# Load model
model = torch.jit.load(CNNmodelFile)
# model = Net()
# model = torch.load(CNNmodelFile)
model = model.to(device)
model.eval()
print(model)
res_df = pd.DataFrame(columns=['videoFolder', 'videoName', 'num_0', 'ratio_0', 'num_1', 'ratio_1', 'num_2', 'ratio_2'])

for video_folder in video_folders:
    if('.DS_Store' in video_folders):
        video_folders.remove('.DS_Store')
    videoFolder = os.path.join(rootPath, video_folder, "watchFolder")
    processedVideoFolder = os.path.join(rootPath, video_folder, "processedFolder")
    darknetResFolder = os.path.join(rootPath, video_folder, "cacheFolder", "darknetRes")
    middleFileFolder = os.path.join(rootPath, video_folder, "cacheFolder", "middleFiles")
    datasetFolder = os.path.join(rootPath, video_folder, "cacheFolder", "dataset")
    modelResFolder = os.path.join(rootPath, video_folder, "cacheFolder", "modelRes")
    os.makedirs(processedVideoFolder, exist_ok=True)
    os.makedirs(darknetResFolder, exist_ok=True)
    os.makedirs(middleFileFolder, exist_ok=True)
    os.makedirs(datasetFolder, exist_ok=True)
    os.makedirs(modelResFolder, exist_ok=True)

    videoFiles = os.listdir(videoFolder)
    if('.DS_Store' in videoFiles):
        videoFiles.remove('.DS_Store')
    # Judge whether any video been uploaded or not
    if len(videoFiles) > 0:
        print("Detected %d video(s)...Processing..." % len(videoFiles))
        # Process video in the folder one by one
        for original_filename in videoFiles:
            TIMESTAMP = "{0:%Y-%m-%dT%H-%M-%S/}".format(datetime.now())
            startTime = time.perf_counter()
            # darknet processing
            print('#'*20 + original_filename + '#'*20)
            background_direction = original_filename.split('-')[1]
            original_filename_split = original_filename.split('.')[0]
            print("Filename: %s with background direction of: %s\n\n" % (original_filename_split, background_direction))
            # original_filename = '2_14_23_I_75_exit_265_3_C'
            original_coordinates_filename = original_filename_split + '_original'
            formatted_coordinates_filename = original_filename_split + '_formatted'
            # speed_background = 2.40 # pixels/frame at 10mph
            
            video_path = os.path.join(videoFolder, original_filename)
            videoDuration = get_video_duration(video_path)
            # print('video time is: '+ str(videoDuration))
            # sys.exit(0)
            
            # 1. get coordinates using yolov4 algorithm
            os.chdir(darknetFileFolder)
            print('Now the folder direction is: %s' % os.getcwd())
            # command = darknetFileFolder + "darknet.exe detector demo data/obj.data cfg/yolov4-custom.cfg backup/yolov4-custom_final.weights "+ video_path + " -ext_output > " + os.path.join(darknetResFolder, original_coordinates_filename + '.txt')
            # final_command = 'cmd /c ' + command
            # 1. 确保 darknet.exe 路径正确
            darknet_exe = os.path.join(darknetFileFolder, "darknet.exe")
            # 2. 确保所有路径拼接使用 os.path.join()
            data_file = os.path.join("data", "obj.data")
            cfg_file = os.path.join("cfg", "yolov4-custom.cfg")
            weights_file = os.path.join("backup", "yolov4-custom_final.weights")
            output_file = os.path.join(darknetResFolder, original_coordinates_filename + ".txt")
            # 3. **使用 f-string，并确保路径加上引号**，避免 Windows 解析问题
            command = f'{darknet_exe} detector demo {data_file} {cfg_file} {weights_file} {video_path} -ext_output > {output_file}'
            # 4. **cmd /c 运行命令**
            final_command = f'cmd /c {command}'
            print(final_command)
            # os.system(str(final_command))
            # Give the command some time to finish
            time.sleep(3)
            print('Darknet processing finished!')
            
            # 2. convert those original coordinates to the format we want
            # print('Convert darknet file format...')
            # inFile  = open(os.path.join(darknetResFolder, original_coordinates_filename + '.txt'), 'r')
            # outFile = open(os.path.join(darknetResFolder, formatted_coordinates_filename + '.txt'), 'w')
            
            # frame = 0
            # # counter = 0
            # nextLineFlag = False
            # outFile.write('frame,x,y,width,height' + "\n")
            # for line in inFile:
            #     if line[0] == 'F':
            #         frame += 1
                
            #     if line[0:8] == "vehicle:" or nextLineFlag:
            #         if not nextLineFlag:
            #             # print(line)
            #             # print('\n')
            #             tempStr = line.split('%')[0]
            #             tempNum = int(tempStr.split(' ')[1])
            #             # print("tempNum is: %d" % tempNum)
            #             # sys.exit(0)
                    
            #         if "Stream" in line:
            #             nextLineFlag = True
            #             continue
                    
            #         if(tempNum>=70):
            #             result1 = re.search('left_x:(.*?)top_y:', line)
            #             result2 = re.search('top_y:(.*?)width:', line)
            #             result3 = re.search('width:(.*?)height:', line)
            #             result4 = line[(line.index("height:")+7):len(line)-2]
                    
            #             newLine =str(frame) + ", " + str(int(result1.group(1))) + ", " + str(int(result2.group(1))) + ", " + str(int(result3.group(1))) + ", " + str(int(result4)) + "\n"
            #             outFile.write(newLine)
            #             # counter += 1
                        
            #             if nextLineFlag:
            #                 nextLineFlag = False
            
            # #close file
            # outFile.close()
            # inFile.close()
            # print('Converted file format with vechile records')
            darknetTime = time.perf_counter()
            
            ######################################################################## Generate trajectories Figure ##############################################################################
            # print('Making middle files folder...\n')
            print('*'*10 + '   Trajectories generating   ' + '*'*10)
            middleFileFolderVideo = os.path.join(middleFileFolder, original_filename_split)
            os.makedirs(middleFileFolderVideo, exist_ok=True)
            datasetFolderVideo = os.path.join(datasetFolder, original_filename_split)
            os.makedirs(datasetFolderVideo, exist_ok=True)
            # print('Generate trajectory figures...')
            df = pd.read_csv(os.path.join(darknetResFolder, formatted_coordinates_filename + '.txt'))
            
            df.isnull().sum()
            df = df[df['frame'].notnull()]
            df = df.astype(int)
            df = df.set_index('frame', drop=True)
            
            df.head()
            
            
            # parameters setting 
            
            # Lucas-Kanade Optical Tracker
            lk_params = dict(winSize  = (30, 30),
                            maxLevel = 3,
                            criteria = (cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 10, 0.03))
            
            
            
            # read video
            
            cap = cv.VideoCapture(video_path)
            
            # trajectories = []
            
            # data_east_count = []
            # data_east_v_median = []
            # data_east_v_max = []
            # data_east_v_sd = []
            
            # data_west_count = []
            # data_west_v_median = []
            # data_west_v_max = []
            # data_west_v_sd = []
            
            # v_east, v_west = [], []
            
            # # added by Keerthana
            # avg_median_speed = []
            
            middleFilePathCSV = os.path.join(middleFileFolderVideo, 'csv')
            middleFilePathRGB = os.path.join(middleFileFolderVideo, 'RGB')
            middleFilePathBLACK = os.path.join(middleFileFolderVideo, 'black')
            middleFilePathGRAY = os.path.join(middleFileFolderVideo, 'gray')
            os.makedirs(middleFilePathCSV, exist_ok=True)
            os.makedirs(middleFilePathRGB, exist_ok=True)
            os.makedirs(middleFilePathBLACK, exist_ok=True)
            os.makedirs(middleFilePathGRAY, exist_ok=True)
            videoFigIdx = 0
            print("going to process the video...")
            if(original_filename in videoStartSkip):
                delaySeconds = videoStartSkip[original_filename]
            else:
                delaySeconds = 0
            
            trajectory_lists = []
            # 在主代码中初始化线程池
            executor = concurrent.futures.ThreadPoolExecutor(max_workers=5)
            while(1):
                
                suc, frame = cap.read()
                if frame is not None:
                    frame_gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
                    img = frame.copy()
            
                    # index of frame 
                    frame_idx = cap.get(cv.CAP_PROP_POS_FRAMES)
            
                    # put the frame index on the frame
                    cv.putText(img,str(round(frame_idx)),
                                (50,50),
                                cv.FONT_HERSHEY_SIMPLEX, 1,
                                (255,0,255),2)

                    if(frame_idx >= (delaySeconds*video_frame)):
                        # Calculate optical flow for a sparse feature set using the iterative Lucas-Kanade Method
                        if len(trajectory_lists) > 0:
                            img0, img1 = prev_gray, frame_gray
                            # 第一步：选出最后一个元素不为缺失的 sublist，记录其索引和最后一个元素
                            selected_idx = []
                            selected_last_points = []
                            new_trajectory_lists = []
                            for idx, sublist in enumerate(trajectory_lists):
                                if sublist and (sublist[-1] is not None) and (not pd.isna(sublist[-1])):
                                    selected_idx.append(idx)
                                    selected_last_points.append(sublist[-1])
                            if selected_last_points:
                                p0 = np.float32(selected_last_points).reshape(-1, 1, 2)
                                p1, _st, _err = cv.calcOpticalFlowPyrLK(img0, img1, p0, None, **lk_params)
                                p0r, _st, _err = cv.calcOpticalFlowPyrLK(img1, img0, p1, None, **lk_params)
                                d = abs(p0-p0r).reshape(-1, 2).max(-1)
                                good = d < 2
                                # Get all the trajectories
                                fill_map = {}
                                for idx, (x, y), good_flag in zip(selected_idx, p1.reshape(-1, 2), good):
                                    if good_flag:
                                        fill_map[idx] = (x, y)
                                        cv.circle(img, (int(x), int(y)), 8, (0, 0, 255), -1)
                                    else:
                                        fill_map[idx] = np.nan
                                # 更新总表
                                for idx in range(len(trajectory_lists)):
                                    sublist = trajectory_lists[idx]
                                    new_val = fill_map.get(idx, np.nan)
                                    sublist.append(new_val)
                                    if not (pd.isna(new_val) and len(sublist) >= trajectory_len and all(pd.isna(x) for x in sublist[-trajectory_len:])):
                                        new_trajectory_lists.append(sublist)
                            else:
                                for idx in range(len(trajectory_lists)):
                                    sublist = trajectory_lists[idx]
                                    sublist.append(new_val)
                                    if not (len(sublist) >= trajectory_len and all(pd.isna(x) for x in sublist[-trajectory_len:])):
                                        new_trajectory_lists.append(sublist)
                            trajectory_lists = new_trajectory_lists
                
                        # Update interval - When to update and detect new features - from the very first frame to every detect_interval frame
                        if (((frame_idx-delaySeconds*video_frame) == 0) or ((frame_idx-delaySeconds*video_frame) % detect_interval == 0)):
                            if frame_idx in df.index: # if there are objects detected
                
                                bb_potential = df.loc[frame_idx].to_numpy()
                                bb_potential = np.atleast_2d(bb_potential)  # 保证是二维数组
                                #print(len(bb_potential))
                                #print(bb_potential)
                                
                                for x,y,w,h in bb_potential:
                                    if x+y+w+h >= 1:
                                        cv.rectangle(img,(x,y),(x+w,y+h),(0,255,0),2)
                                if len(trajectory_lists) == 0:
                                    for x,y,w,h in bb_potential:
                                        trajectory_lists.append([(x+w/2, y+h/2)])
                                        # trajectory_df.at[len(trajectory_df), f"frame_{frame_idx}"] = (x+w/2, y+h/2)
            
                                else:
                                    # 第一步：选出最后一个元素不为缺失的 sublist，记录其索引和最后一个元素
                                    selected_last_points = []
                                    for sublist in trajectory_lists:
                                        if sublist and (sublist[-1] is not None) and (not pd.isna(sublist[-1])):
                                            selected_last_points.append(sublist[-1])
                                    if selected_last_points:
                                        for x,y,w,h in bb_potential:
                                            new_traj_flag = True
                                            for x_center,y_center in selected_last_points:
                                                if x_center<=x+w+30 and x_center>=x-30 and y_center<=y+h and y_center>=y:
                                                    # print('break')
                                                    new_traj_flag = False
                                                    break
                                            if new_traj_flag:
                                                trajectory_lists.append([(x+w/2, y+h/2)])
                                    else:
                                        for x,y,w,h in bb_potential:
                                            trajectory_lists.append([(x+w/2, y+h/2)])
            
                        # This part begins to create the trajectories and corresponding trajectory figures.
                        if ((frame_idx-delaySeconds*video_frame) % slidingWindow_frame == 0) and ((frame_idx-delaySeconds*video_frame) >= trajectory_len):
                            # If no cars in this time period, no need to draw
                            # # 过滤符合条件的子列表
                            # filtered_trajectory = [
                            #     sublist 
                            #     for sublist in trajectory_lists
                            #     if not (len(sublist) >= trajectory_len and all(pd.isna(x) for x in sublist[-trajectory_len:]))
                            # ]
                            # trajectory_lists = filtered_trajectory
                            # 选择帧号之间的列
                            # print(f"trajectory_lists length: {len(trajectory_lists)}")
                            selected_lists = [x[-trajectory_len:] for x in trajectory_lists]
                            # # 当满足条件需要保存时，将任务提交给线程池
                            # executor.submit(async_save_trajectory,
                            #                 selected_lists, trajectory_len, frame_idx, video_frame, videoFigIdx,
                            #                 middleFilePathCSV, middleFilePathRGB, middleFilePathBLACK,  middleFilePathGRAY,
                            #                 datasetFolderVideo, background_direction, speed_background, detect_interval)
                            print(f"selected_lists length: {len(selected_lists)}")
                            with open(middleFilePathCSV + "/second_%d_figNum_%d.csv" % ((frame_idx)/video_frame, videoFigIdx), 'w', newline='') as f:
                                writer = csv.writer(f)
                                for row in selected_lists:
                                    writer.writerow(row)
                            # Begin to draw the figure
                            # plt.figure(figsize=((640+speed_background*detect_interval)/100, 5.12))
                            selectedTrajectories = []
                            # 遍历 DataFrame 的每一行，每一行代表一个 track_id 的轨迹记录
                            for sublist in selected_lists:
                                # 过滤掉 np.nan 元素（pd.isna 用于检测 NaN）
                                filtered = [elem for elem in sublist if not pd.isna(elem)]
                                # 如果过滤后的列表不为空，则保存下来或进行后续处理
                                if filtered:
                                    # 将 filtered 转为 NumPy 数组
                                    points = np.array(filtered)  
                                    counts = np.arange(len(points))  
                                    if background_direction == "right":
                                        compensated_x = points[:, 0] - speed_background * counts
                                    else:
                                        compensated_x = points[:, 0] + speed_background * counts
                                    y_coords = points[:, 1]
                                    # 构造轨迹并筛选有效轨迹：
                                    if len(compensated_x) >= 1 and (len(compensated_x) == 1 or compensated_x[-1] - compensated_x[0] >= 0):
                                        selectedTrajectories.append([compensated_x.tolist(), y_coords.tolist()])
                            frame_second = int(frame_idx/video_frame)
                            saveFigNameRGB = middleFilePathRGB + "/second_%d_figNum_%d_incident.png" % (frame_second, videoFigIdx)
                            saveFigNameBLACK = middleFilePathBLACK + "/second_%d_figNum_%d_black_incident.png" % (frame_second, videoFigIdx)
                            saveFigNameGray = middleFilePathGRAY + "/second_%d_figNum_%d_grayed_incident.png" % (frame_second, videoFigIdx)
                            saveDatasetName = os.path.join(datasetFolderVideo, str(videoFigIdx) + '.png')
                            if(len(selectedTrajectories)>0):
                                # draw RGB figure
                                # fig = plt.figure(figsize=(4, 4))
                                buffer = BytesIO()
                                fig, ax = plt.subplots(figsize=(4, 4))
                                # Scale the generated figure
                                if background_direction == "left":
                                    ax.set_xlim([0, 640+speed_background*trajectory_len])
                                else:
                                    ax.set_xlim([-speed_background*trajectory_len, 640])
                                ax.set_ylim([0, 512])
                                # invert y axis
                                ax.invert_yaxis()
                                ax.axis('off')
                                for drawTrajectory in selectedTrajectories:
                                    ax.plot(drawTrajectory[0], drawTrajectory[1], linewidth=2)
                                fig.savefig(saveFigNameRGB, dpi=14)
                                plt.close(fig)
                                # plt.show()
                                # draw black lines figure
                                fig, ax = plt.subplots(figsize=(4, 4))
                                # Scale the generated figure
                                if background_direction == "left":
                                    ax.set_xlim([0, 640+speed_background*trajectory_len])
                                else:
                                    ax.set_xlim([-speed_background*trajectory_len, 640])
                                ax.set_ylim([0, 512])
                                # invert y axis
                                ax.invert_yaxis()
                                ax.axis('off')
                                for drawTrajectory in selectedTrajectories:
                                    ax.plot(drawTrajectory[0], drawTrajectory[1], color='black', linewidth=2)
                                fig.savefig(buffer, format="png", dpi=14)
                                buffer.seek(0)  # 回到缓冲区开头
                                # 转换为灰度并保存到目标路径
                                plot_img = Image.open(buffer).convert("L")
                                inverted_img = ImageOps.invert(plot_img)
                                saveDatasetName = os.path.join(datasetFolderVideo, f"{videoFigIdx}.png")
                                inverted_img.save(saveDatasetName, format="PNG")
                                plot_img.close()
                                inverted_img.close()
                                fig.savefig(saveFigNameBLACK, dpi=14)
                                plt.close(fig)
                            else:
                                # plot empty figure to show no cars detected
                                buffer = BytesIO()
                                fig, ax = plt.subplots(figsize=(4, 4))
                                # Scale the generated figure
                                if background_direction == "right":
                                    ax.set_xlim([-speed_background*trajectory_len, 640])
                                    
                                else:
                                    ax.set_xlim([0, 640+speed_background*trajectory_len])
                                ax.set_ylim([0, 512])
                                # invert y axis
                                ax.invert_yaxis()
                                ax.axis('off')
                                fig.savefig(saveFigNameRGB, dpi=14)
                                # plt.close(fig)
                                # plt.show()
                                # draw black lines figure
                                fig.savefig(buffer, format="png", dpi=14)
                                buffer.seek(0)  # 回到缓冲区开头
                                # 转换为灰度并保存到目标路径
                                plot_img = Image.open(buffer).convert("L")
                                inverted_img = ImageOps.invert(plot_img)
                                saveDatasetName = os.path.join(datasetFolderVideo, f"{videoFigIdx}.png")
                                inverted_img.save(saveDatasetName, format="PNG")
                                plot_img.close()
                                inverted_img.close()
                                fig.savefig(saveFigNameBLACK, dpi=14)
                                plt.close(fig)
                            # Increase the count of whole figures
                            videoFigIdx += 1
                        
                    # frame_idx += 1
                    prev_gray = frame_gray
            
            
            
                    # Show Results
                    img = cv.resize(img, None, fx=0.5, fy=0.5)
                    ## This is used to show the processed video
                    cv.imshow('Optical Flow', img) #comment it if dont want to see the frame o/p
                    ## cv2.imshow('Mask', mask)
            
                    if cv.waitKey(1) & 0xFF == ord('q'): #change 0 to 1
                        break
                
                
                else:
                    print("end of video of %s" % (original_filename))
                    break
            
            cap.release()
            cv.destroyAllWindows()
            # end of trajectory detection
            executor.shutdown(wait=True)
            # time.sleep(1)

            # print("Done with the video: %s" % original_filename)
            # time.sleep(2)
            # Move video to the processed folder
            shutil.move(os.path.join(videoFolder, original_filename), os.path.join(processedVideoFolder, original_filename))
            # shutil.move(darknetResPath + original_coordinates_filename + '.txt', darknetResPathProcessed + original_coordinates_filename + '.txt')
            # shutil.move(darknetResPath + formatted_coordinates_filename + '.txt', darknetResPathProcessed + formatted_coordinates_filename + '.txt')
            # shutil.move(middleFilePathPre + original_filename_split, middleFilePathPreProcessed + original_filename_split)
            trajectoryTime = time.perf_counter()

            ##########################################################  CNN Model Processing  ####################################################
            print('*'*10 + '   ML model processing   ' + '*'*10)
            # original_filename_split = "left-4_26_23_I_4_at_MLK10"
            # datasetFilePath = "C:\\Users\\baili\\Documents\\GitHub\\Drone_project\\bailiRes\\dataset\\processedFolder\\left-4_26_23_I_4_at_MLK10\\"
            # Load dataset
            # testset = torchvision.datasets.ImageFolder(middleFilePathGRAY, transform=transforms.ToTensor(), loader=default_loader)
            testset = MyDataset(txt=datasetFolderVideo, transform=transforms.ToTensor())
            # img, label = testset.__getitem__(0)
            # print(img, label)
            # print(testset.__len__())
            testloader = DataLoader(dataset=testset, batch_size=64, shuffle=False)

            # model.eval()                                # set model to evalutation mode
            preds = []
            for x, y in testloader:                            # iterate through the dataloader
                # print(y)
                x = Variable(x).to(device)                        # move data to device (cpu/cuda)
                with torch.no_grad():                   # disable gradient calculation
                    out = model(x)                     # forward pass (compute output)
                    out = out.detach().cpu()
                    pred = torch.max(out, 1)[1]
                    preds.append(pred)   # collect prediction
            preds = torch.cat(preds, dim=0).numpy()     # concatenate all predictions and convert to a numpy array
            ''' Save predictions to specified file '''
            modelPredFile = os.path.join(modelResFolder, original_filename_split+'_pred.csv')
            print('Saving results to {}'.format(modelPredFile))
            with open(modelPredFile, 'w', newline='', encoding='utf-8') as fp:
                writer = csv.writer(fp)
                writer.writerow(['second of video', 'incidentDetected'])
                for i, p in enumerate(preds):
                    writer.writerow([i+trajectory_len/video_frame, p])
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
                video_folder,
                original_filename_split, 
                num_0,
                ratio_0,
                num_1, 
                ratio_1,
                num_2,
                ratio_2
            ]
            print(f"Ratios for {original_filename_split}: 0: {ratio_0}, 1: {ratio_1}, 2: {ratio_2}\n")
            # shutil.move(datasetFilePathPre + original_filename_split, datasetFilePathPreProcessed + original_filename_split)
            modelTime = time.perf_counter()

            print('*'*10 + '   Time elasped   ' + '*'*10)
            darknetDuration = round((darknetTime - startTime), 2)
            trajectoriesDuration = round((trajectoryTime - darknetTime), 2)
            machineLearningDuration = round((modelTime - trajectoryTime), 2)
            totalProcessingDuration = darknetDuration+trajectoriesDuration+machineLearningDuration
            print('darknet: %.2f seconds' % (darknetDuration))
            print('trajectoriesGenerating: %.2f seconds' % (trajectoriesDuration))
            print('machineLearningModel: %.2f seconds' % (machineLearningDuration))
            print('#'*20 + '   Done   ' + '#'*20)

            ################################################ Save processing time ################################################
            processTimePath = modelResFolder + 'processTimeRecord.csv'
            if(not os.path.isfile(processTimePath)):
                with open(processTimePath, 'w', newline='', encoding='utf-8') as fp:
                    writer = csv.writer(fp)
                    writer.writerow(['ProcessingDatetime', 'videoName', 'darknetTime (s)', 'trajectoriesTime (s)', 'machineLearningTime (s)', 'TotalProcessingTime (s)', 'videoDuration (s)', 'processingDuration/videoDuration', 'darknetPercentage', 'trajectoriesPercentage', 'machingLearningPercentage'])
            with open(processTimePath, 'a', newline='', encoding='utf-8') as fp:
                writer = csv.writer(fp)
                writer.writerow([TIMESTAMP, original_filename_split, darknetDuration, trajectoriesDuration, machineLearningDuration, totalProcessingDuration, videoDuration, round((totalProcessingDuration/videoDuration), 2), round(darknetDuration/videoDuration*100, 2), round(trajectoriesDuration/videoDuration*100, 2), round(machineLearningDuration/videoDuration*100, 2)])
            print('#'*20 + '   Writing Duration to File Done   ' + '#'*20)

            # sys.exit(0)


    else:
        print('Next...')
        # time.sleep(5)

res_df.to_csv(os.path.join(rootPath, 'res_records.csv'), index=False)

