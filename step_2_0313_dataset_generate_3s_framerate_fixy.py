# STEPS:
# 1. get original coordinates using yolov4 algorithm
# 2. convert those original coordinates to the format we want
# 3. retrieve spatial temporal fatures of the trajectories
# 4. train model 
# 5. see the predictions of the model

# check current path
from shutil import copy
import os, sys
from datetime import datetime
import re
import cv2 as cv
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
from PIL import Image, ImageOps
import concurrent.futures
from io import BytesIO
import random
import csv

def setup_seed(seed):
    np.random.seed(seed)
    random.seed(seed)

setup_seed(7)

def video_folder_processing(videoFolder, rootPath, frame_rate_25, traj_len_rate, darknetResFolder, speed_background_dict, detect_interval, video_width, video_height, 
                            incidentTimePeriodWITHDirection, congestionTimePeriodWITHDirection, videoStartSkip):
    # darknetResFolder = os.path.join(rootPath, "darknetRes")
    middleFileFolder = os.path.join(rootPath, "middleFiles", f"trajLen_{traj_len_rate}")
    datasetFolder = os.path.join(rootPath, "dataset3s")
    datasetFolderDict = {"gray_0": os.path.join(datasetFolder, "gray", 'trajLen_' + str(traj_len_rate), "0"), "gray_1": os.path.join(datasetFolder, "gray", 'trajLen_' + str(traj_len_rate), "1"),
                         "gray_2": os.path.join(datasetFolder, "gray", 'trajLen_' + str(traj_len_rate), "2"), "RGB_0": os.path.join(datasetFolder, "RGB", 'trajLen_' + str(traj_len_rate), "0"),
                         "RGB_1": os.path.join(datasetFolder, "RGB", 'trajLen_' + str(traj_len_rate), "1"),"RGB_2": os.path.join(datasetFolder, "RGB", 'trajLen_' + str(traj_len_rate), "2"),}
    for key, value in datasetFolderDict.items():
        os.makedirs(value, exist_ok=True)
    os.makedirs(darknetResFolder, exist_ok=True)
    os.makedirs(middleFileFolder, exist_ok=True)
    videoFiles = os.listdir(videoFolder)
    if('.DS_Store' in videoFiles):
        videoFiles.remove('.DS_Store')
    # record the total number of figures
    figIdx = 0
    # Judge whether any video been uploaded or not
    if len(videoFiles) > 0:
        print("Detected %d video(s)...Processing..." % len(videoFiles))
        # Process video in the folder one by one
        for original_filename in videoFiles:
            if original_filename in frame_rate_25:
                video_frame = 25
            else:
                video_frame = 30
            slidingWindow_frame = video_frame    # 25 /25 = 1 second
            traj_len = traj_len_rate * video_frame
            print('#'*20 + original_filename + '#'*20)
            video_date = original_filename.split('-')[0]
            background_direction = original_filename.split('-')[1]
            original_filename_split = original_filename.split('.')[0]
            print("Filename: %s with background direction of: %s\n\n" % (original_filename_split, background_direction))
            formatted_coordinates_filename = original_filename_split + '_formatted'
            if (video_date in speed_background_dict):
                speed_background = speed_background_dict[video_date]
            else:
                speed_background = 3.03
            speed_background_left = speed_background - 0.2
            video_path = os.path.join(videoFolder, original_filename)

            print('*'*10 + '   Trajectories generating   ' + '*'*10)
            middleFileFolderVideo = os.path.join(middleFileFolder, original_filename_split)
            os.makedirs(middleFileFolderVideo, exist_ok=True)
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
            
            middleFilePathCSV = os.path.join(middleFileFolderVideo, 'csv')
            middleFilePathRGB = os.path.join(middleFileFolderVideo, 'RGB')
            middleFilePathBLACK = os.path.join(middleFileFolderVideo, 'black')
            middleFilePathGRAY = os.path.join(middleFileFolderVideo, 'gray')
            os.makedirs(middleFilePathCSV, exist_ok=True)
            os.makedirs(middleFilePathRGB, exist_ok=True)
            os.makedirs(middleFilePathBLACK, exist_ok=True)
            os.makedirs(middleFilePathGRAY, exist_ok=True)
            print("going to process the video...")
            if(original_filename_split in videoStartSkip):
                delaySeconds = videoStartSkip[original_filename_split]
            else:
                delaySeconds = 0
            
            trajectory_lists = []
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
                                # boundary check
                                height, width = img1.shape[:2]
                                valid = (p1[:, 0, 0] >= 0) & (p1[:, 0, 0] < width) & (p1[:, 0, 1] >= 0) & (p1[:, 0, 1] < height)
                                good = good & valid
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
                                    if not (pd.isna(new_val) and len(sublist) >= traj_len and all(pd.isna(x) for x in sublist[-traj_len:])):
                                        new_trajectory_lists.append(sublist)
                            else:
                                for idx in range(len(trajectory_lists)):
                                    sublist = trajectory_lists[idx]
                                    sublist.append(np.nan)
                                    if not (len(sublist) >= traj_len and all(pd.isna(x) for x in sublist[-traj_len:])):
                                        new_trajectory_lists.append(sublist)
                            trajectory_lists = new_trajectory_lists
                
                        # Update interval - When to update and detect new features - from the very first frame to every detect_interval frame
                        if (((frame_idx-delaySeconds*video_frame) == 0) or ((frame_idx-delaySeconds*video_frame) % detect_interval == 0)):
                            if frame_idx in df.index: # if there are objects detected
                                bb_potential = df.loc[frame_idx].to_numpy()
                                bb_potential = np.atleast_2d(bb_potential)  # 保证是二维数组
                                for x,y,w,h in bb_potential:
                                    if x+y+w+h >= 1:
                                        cv.rectangle(img,(x,y),(x+w,y+h),(0,255,0),2)
                                if len(trajectory_lists) == 0:
                                    for x,y,w,h in bb_potential:
                                        trajectory_lists.append([np.nan]*int(frame_idx) + [(x+w/2, y+h/2)])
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
                                                trajectory_lists.append([np.nan]*int(frame_idx) + [(x+w/2, y+h/2)])
                                    else:
                                        for x,y,w,h in bb_potential:
                                            trajectory_lists.append([np.nan]*int(frame_idx) + [(x+w/2, y+h/2)])
            
                        # This part begins to create the trajectories and corresponding trajectory figures.
                        if ((frame_idx-delaySeconds*video_frame) % slidingWindow_frame == 0) and ((frame_idx-delaySeconds*video_frame) >= traj_len):
                            # 选择帧号之间的列
                            selected_lists = [x[-traj_len:] for x in trajectory_lists]
                            # # exclude the sublist with all None values and nan values in the sublist
                            # selected_lists = [
                            #     sublist 
                            #     for x in trajectory_lists 
                            #     if (sublist := [elem for elem in x[-traj_len:] if isinstance(elem, tuple)])
                            # ]
                            # Determine whether this time step locates in the incident happending period.
                            if (original_filename_split in incidentTimePeriodWITHDirection):
                                incidentStartTime = incidentTimePeriodWITHDirection[original_filename_split][0]
                                incidentEndTime = incidentTimePeriodWITHDirection[original_filename_split][1]
                                if (math.floor((frame_idx-traj_len) / video_frame) >= incidentEndTime) or \
                                (math.ceil((frame_idx) / video_frame) <= incidentStartTime):
                                    incidentFlag = 0
                                else:
                                    incidentFlag = 2
                            elif(original_filename_split in congestionTimePeriodWITHDirection):
                                timePerids = congestionTimePeriodWITHDirection[original_filename_split]
                                if (isinstance(timePerids, list)):
                                    for timePeriod in timePerids:
                                        if (math.floor((frame_idx-traj_len) / video_frame) >= timePeriod[1]) or \
                                        (math.ceil((frame_idx) / video_frame) <= timePeriod[0]):
                                            incidentFlag = 0
                                        else:
                                            incidentFlag = 1
                                            break
                                else:
                                    incidentStartTime = congestionTimePeriodWITHDirection[original_filename_split][0]
                                    incidentEndTime = congestionTimePeriodWITHDirection[original_filename_split][1]
                                    if (math.floor((frame_idx-traj_len) / video_frame) >= incidentEndTime) or \
                                    (math.ceil((frame_idx) / video_frame) <= incidentStartTime):
                                        incidentFlag = 0
                                    else:
                                        incidentFlag = 1
                            else:
                                incidentFlag = 0
                            with open(middleFilePathCSV + "/second_%d-figNum_%d-incident_%d.csv" % ((frame_idx)/video_frame, figIdx, incidentFlag), 'w', newline='') as f:
                                writer = csv.writer(f)
                                for row in selected_lists:
                                    writer.writerow(row)
                            frame_second = int(frame_idx/video_frame)
                            saveFigNameRGB = middleFilePathRGB + "/second_%d-figNum_%d-RGB-incident_%d.png" % (frame_second, figIdx, incidentFlag)
                            saveFigNameBLACK = middleFilePathBLACK + "/second-%d_figNum_%d-black-incident_%d.png" % (frame_second, figIdx, incidentFlag)
                            saveFigNameGray = middleFilePathGRAY + "/second_%d-figNum_%d-grayed-incident_%d.png" % (frame_second, figIdx, incidentFlag)
                            saveDatasetRGBName = os.path.join(datasetFolderDict[f"RGB_{incidentFlag}"], str(figIdx) + '_' + str(incidentFlag) + '.png')
                            saveDatasetGrayName = os.path.join(datasetFolderDict[f"gray_{incidentFlag}"], str(figIdx) + '_' + str(incidentFlag) + '.png')
                            # Begin to draw the figure
                            selectedTrajectories = []
                            # 遍历 DataFrame 的每一行，每一行代表一个 track_id 的轨迹记录
                            for sublist in selected_lists:
                                x_list, y_list = [], []
                                first_tuple_flag = True
                                y_value = np.nan
                                for idx, ele in enumerate(sublist):
                                    if isinstance(ele, tuple):
                                        if first_tuple_flag:
                                            y_value = ele[1]
                                            first_tuple_flag = False
                                        if background_direction == "left":
                                            temp_x = ele[0] - speed_background_left * idx
                                            if temp_x < -traj_len*speed_background_left:
                                                print(f"temp_x: {temp_x} < -{traj_len}*{speed_background_left} in {frame_idx/video_frame}s of {original_filename_split}")
                                            x_list.append(temp_x)
                                            # x_list.append(ele[0] - speed_background_left * (idx-offset_idx) - offset_idx)
                                        else:
                                            temp_x = ele[0] + speed_background * idx
                                            if temp_x > video_width + traj_len*speed_background:
                                                print(f"temp_x: {temp_x} > video_width + {traj_len}*{speed_background} in {frame_idx/video_frame}s of {original_filename_split}")
                                            x_list.append(temp_x)
                                            # x_list.append(ele[0] + speed_background * (idx-offset_idx) + offset_idx)
                                        y_list.append(y_value)
                                # 构造轨迹并筛选有效轨迹：
                                if len(x_list) >= 1 and (len(x_list) == 1 or (x_list[-1] - x_list[0]) >= 0):
                                    selectedTrajectories.append([x_list, y_list])
                            if(len(selectedTrajectories)>0):
                                # draw RGB figure
                                buffer = BytesIO()
                                fig, ax = plt.subplots(figsize=(2, 2))
                                # Scale the generated figure
                                # ax.set_xlim([0, video_width])
                                if(background_direction == "left"):
                                    ax.set_xlim([-traj_len*speed_background_left, video_width])
                                else:
                                    ax.set_xlim([0, video_width + traj_len*speed_background])
                                ax.set_ylim([0, video_height])
                                # invert y axis
                                ax.invert_yaxis()
                                ax.axis('off')
                                for drawTrajectory in selectedTrajectories:
                                    ax.plot(drawTrajectory[0], drawTrajectory[1], linewidth=2)
                                fig.savefig(saveDatasetRGBName, dpi=28)
                                fig.savefig(saveFigNameRGB, dpi=28)
                                plt.close(fig)
                                # draw BLACK lines figure
                                fig, ax = plt.subplots(figsize=(2, 2))
                                # Scale the generated figure
                                # ax.set_xlim([0, video_width])
                                if(background_direction == "left"):
                                    ax.set_xlim([-traj_len*speed_background_left, video_width])
                                else:
                                    ax.set_xlim([0, video_width + traj_len*speed_background])
                                ax.set_ylim([0, video_height])
                                # invert y axis
                                ax.invert_yaxis()
                                ax.axis('off')
                                for drawTrajectory in selectedTrajectories:
                                    ax.plot(drawTrajectory[0], drawTrajectory[1], color='black', linewidth=2)
                                fig.savefig(saveFigNameBLACK, dpi=28)
                                fig.savefig(buffer, format="png", dpi=28)
                                buffer.seek(0)  # 回到缓冲区开头
                                # 转换为灰度并保存到目标路径
                                plot_img = Image.open(buffer).convert("L")
                                inverted_img = ImageOps.invert(plot_img)
                                inverted_img.save(saveDatasetGrayName, format="PNG")
                                inverted_img.save(saveFigNameGray, format="PNG")
                                plot_img.close()
                                inverted_img.close()
                                plt.close(fig)
                            else:
                                # plot empty figure to show no cars detected
                                buffer = BytesIO()
                                fig, ax = plt.subplots(figsize=(2, 2))
                                # Scale the generated figure
                                # ax.set_xlim([0, video_width])
                                if(background_direction == "left"):
                                    ax.set_xlim([-traj_len*speed_background_left, video_width])
                                else:
                                    ax.set_xlim([0, video_width + traj_len*speed_background])
                                ax.set_ylim([0, video_height])
                                # invert y axis
                                ax.invert_yaxis()
                                ax.axis('off')
                                fig.savefig(saveDatasetRGBName, dpi=28)
                                fig.savefig(saveFigNameRGB, dpi=28)
                                fig.savefig(saveFigNameBLACK, dpi=28)
                                # draw black lines figure
                                fig.savefig(buffer, format="png", dpi=28)
                                buffer.seek(0)  # 回到缓冲区开头
                                # 转换为灰度并保存到目标路径
                                plot_img = Image.open(buffer).convert("L")
                                inverted_img = ImageOps.invert(plot_img)
                                inverted_img.save(saveDatasetGrayName, format="PNG")
                                inverted_img.save(saveFigNameGray, format="PNG")
                                plot_img.close()
                                inverted_img.close()
                                plt.close(fig)
                            # Increase the count of whole figures
                            figIdx += 1
                    prev_gray = frame_gray
                    # Show Results
                    img = cv.resize(img, None, fx=0.5, fy=0.5)
                    ## This is used to show the processed video
                    # cv.imshow('Optical Flow', img) #comment it if dont want to see the frame o/p
                    ## cv2.imshow('Mask', mask)
                    # if cv.waitKey(1) & 0xFF == ord('q'): #change 0 to 1
                    #     break
                else:
                    print("end of video of %s" % (original_filename))
                    break
            cap.release()
            cv.destroyAllWindows()
            # end of trajectory detection
            # time.sleep(1)

filePath = os.path.abspath(os.path.dirname(__file__)) + "/"
rootPath = os.path.join(filePath, "bailiRes", "wholeDataset3s_new_56px_framerate_fixy")
os.makedirs(rootPath, exist_ok=True)
# videoPath = 'C:/yoloV4/thermal_90_degrees_phase1/darknet/test_videos/Test/videos/baili_new_dataset/'
videoPath = 'C:/yoloV4/thermal_90_degrees_phase1/darknet/test_videos/Test/videos/baili_new_dataset_new_added/'

# video_frame = 25
# slidingWindow_frame = video_frame    # 25 /25 = 1 second
# trajectory_len_list = [video_frame*3, video_frame*5, video_frame*10, video_frame*15, video_frame*20] # 25 Frames / second in the video
trajectory_len_rate_list = [3, 5, 10, 15, 20]
video_width = 640
video_height = 512
detect_interval = 3
speed_background_dict = {"10_27_22": 3.03, "09_19_22": 1.56, "09_10_21": 2.78, "05_31_22": 3.66} # pixels/frame


frame_rate_25 = set(['05_31_22-left-200ft_AA_Congested_IRX-I275-Hillsborough.MP4', '05_31_22-left-200ft_AA_Free_IRX3-I275-Hillsborough.MP4', 
                 '05_31_22-right-200ft_TA_Congested_IRX2-I275-Hillsborough.MP4', '05_31_22-right-200ft_TA_Free_IRX-I275-Hillsborough.MP4',
                '05_31_22-right-200ft_TA_Free_IRX-I75_SR56.MP4', '05_31_22-right-200ft_TA_Free_IRX2-I75_SR56.MP4', 
                '09_10_21-left-200_90_IRX.MP4', '10_27_22-left-200ft_North_IRX(1).MP4', '10_27_22-left-200ft_North_IRX(3).MP4', 
                '10_27_22-left-200ft_North_IRX(4).MP4', '10_27_22-left-200ft_North_IRX(5).MP4', '10_27_22-left-200ft_North_IRX(6).MP4', 
                '10_27_22-left-200ft_North_IRX.MP4', '10_27_22-right-200ft_South_IRX(2).MP4', '10_27_22-right-200ft_South_IRX(3).MP4', 
                '10_27_22-right-200ft_South_IRX(4).MP4', '10_27_22-right-200ft_South_IRX(5).MP4', '10_27_22-right-200ft_South_IRX(6).MP4'])

frame_rate_30 = ['20240417_141527-Omission.mp4', '20240417_141607-Omission.mp4', '20240417_141648-Omission.mp4', 
                 '20240417_141728-Omission.mp4', '20240417_141810-Omission.mp4', '20240417_142540-Omission.mp4', 
                 '20240417_142620-Omission.mp4', '20240417_142701-Omission.mp4', '20240417_142741-Omission.mp4', 
                 '20240417_142822-Omission.mp4', '20240417_142905-Omission.mp4', '20240417_142943-Omission.mp4', 
                 '20240417_143024-Omission.mp4']

# The detailed information of each video. Pointing out the time period representing the incident in the each video. The unit in the tunple is Second.
incidentTimePeriodWITHDirection = {'10_27_22-right-200ft_South_IRX(6)': (0, 999), '10_27_22-right-200ft_South_IRX(5)': (0, 999), 
                       '10_27_22-right-200ft_South_IRX(4)': (0, 999), '10_27_22-right-200ft_South_IRX(3)': (0, 999),
                       '10_27_22-right-200ft_South_IRX(2)': (0, 999),  '10_27_22-left-200ft_North_IRX': (0, 999), 
                       '10_27_22-left-200ft_North_IRX(6)': (0, 999), '10_27_22-left-200ft_North_IRX(5)': (0, 999), 
                       '10_27_22-left-200ft_North_IRX(4)': (0, 999), '10_27_22-left-200ft_North_IRX(3)': (0, 999),
                        '10_27_22-left-200ft_North_IRX(1)': (0, 999), '09_19_22-left-200ft_AA_IRX': (0, 52)}

congestionTimePeriodWITHDirection = {'05_31_22-left-200ft_AA_Congested_IRX-I275-Hillsborough': (0, 999),
                                     '05_31_22-right-200ft_TA_Free_IRX-I275-Hillsborough': (0, 16),
                       '05_31_22-right-200ft_TA_Congested_IRX2-I275-Hillsborough': [(0, 18), (36, 62)]}

videoStartSkip = {}

if __name__ == '__main__':
    # # main process verification
    # videoFolder = os.path.join(videoPath, "trajLen_3")
    # traj_len = video_frame*3
    # darknetResFolder = os.path.join(rootPath, "darknetRes", "trajLen_3")
    # video_folder_processing(videoFolder, rootPath, traj_len, darknetResFolder, speed_background_dict, detect_interval, video_frame, video_width, video_height, 
    #                                             incidentTimePeriodWITHDirection, congestionTimePeriodWITHDirection, videoStartSkip)

    # 在这里创建并启动进程
    process_futures = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=5) as executor_process:
        for traj_len_rate in trajectory_len_rate_list:
            videoFolder = os.path.join(videoPath, f"trajLen_{traj_len_rate}")
            darknetResFolder = os.path.join(rootPath, "darknetRes", f"trajLen_{traj_len_rate}")
            print("Processing trajectory length with: %d" % traj_len_rate)
            process_future = executor_process.submit(video_folder_processing, videoFolder, rootPath, frame_rate_25, traj_len_rate, darknetResFolder, speed_background_dict, detect_interval, video_width, video_height, 
                                                incidentTimePeriodWITHDirection, congestionTimePeriodWITHDirection, videoStartSkip)
            process_futures.append(process_future)
            # for future in process_futures:
            #     print(future.result())
            
            








