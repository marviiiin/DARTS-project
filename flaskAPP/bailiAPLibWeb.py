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
import portalocker
import pandas as pd
import matplotlib.pyplot as plt
import pylab as p
import matplotlib.image as mpimg
import matplotlib.cm as cm
import csv
from PIL import Image
import torch
import random
from torch.autograd import Variable
from torchvision import transforms
import torchvision
from torch.utils.data import Dataset, DataLoader
from matplotlib.ticker import MaxNLocator
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
# device = "cpu"


def default_loader(path):
    return Image.open(path).convert('RGB')

class MyDataset(Dataset):
    def __init__(self, txt, transform=None, target_transform=None, loader=default_loader):
        imgs = os.listdir(txt)
        if('.DS_Store' in imgs):
            imgs.remove('.DS_Store')
        detailedImgs = [(txt + x, 0) for x in imgs]
        # print(detailedImgs[0])
#         fh = open(txt, 'r', encoding='utf-8-sig')
#         imgs = []
#         for line in fh:
#             line = line.strip('\n')
#             line = line.rstrip()
#             words = line.split(',')
# #             print(txt.split('.')[0]+'/'+words[0],int(words[1]))
#             # imgs.append((txt.split('.')[0]+'/'+words[0],int(words[1])))
#             imgs.append((words[0],int(words[1])))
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


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True

# Get the video duration time
def get_video_duration(filename):
    cap = cv.VideoCapture(filename)
    if cap.isOpened():
        rate = cap.get(5)
        frame_num =cap.get(7)
        duration = frame_num/rate
        return duration
    return -1

# def get_video_duration(video_file):
#     with open(video_file,'rb') as fp:
#         data = fp.read()
    
#     index = data.find(b'mvhd') + 4
#     time_scale = struct.unpack('>I', data[index+13:index+13+4])
#     durations  = struct.unpack('>I', data[index+13+4:index+13+4+4])
#     duration = durations[0] / time_scale[0]
#     return duration


def autoProcessing(rootFolder, watchFolder, shutdown_event, outputFile, resFileName):

    # Set seed to ensure reproductivity
    setup_seed(199)

    folderKeyWord = watchFolder.split('/')[-2] + ": "

    # make sure every folder exists
    filePath = rootFolder + ".cacheFiles/"
    # watchFolder = rootFolder + '/watchFolder/'
    # print("Current file path is: %s" % rootFolder)
    with open(outputFile, 'a') as file:
        portalocker.lock(file, portalocker.LOCK_EX)
        file.write(folderKeyWord + "Video Processing %s starts! Current file path is: %s\n" % (folderKeyWord, rootFolder))
        portalocker.unlock(file)
    # Prevent to run the darknet executable file for multiple times and save time.
    # darknetResPath = filePath + "darknetRes/uploadFolder/"
    darknetResPathProcessed = filePath + "darknetRes/"
    # os.makedirs(darknetResPath, exist_ok=True)
    os.makedirs(darknetResPathProcessed, exist_ok=True)
    # middleFilePathPre = filePath + "middleFiles/uploadFolder/"
    middleFilePathPreProcessed = filePath + "middleFiles/"
    # os.makedirs(middleFilePathPre, exist_ok=True)
    os.makedirs(middleFilePathPreProcessed, exist_ok=True)
    # datasetFilePathPre = filePath + "dataset/uploadFolder/"
    datasetFilePathPreProcessed = filePath + "dataset/"
    # os.makedirs(datasetFilePathPre, exist_ok=True)
    os.makedirs(datasetFilePathPreProcessed, exist_ok=True)
    modelResFolder = filePath + "/MLresultsFolder/"
    modelResFolderPerVideo = modelResFolder # + "perVideo/"
    # modelResFolderPerRunning = modelResFolder + "/detailedRes/perRunning/"
    os.makedirs(modelResFolder, exist_ok=True)
    os.makedirs(modelResFolderPerVideo, exist_ok=True)
    # os.makedirs(modelResFolderPerRunning, exist_ok=True)

    darknetResPath = darknetResPathProcessed
    middleFilePathPre = middleFilePathPreProcessed
    datasetFilePathPre = datasetFilePathPreProcessed

    # YOLOv4 model files for OpenCV DNN detection (replaces darknet.exe)
    darknetFileFolder = "C:/yoloV4/thermal_90_degrees_phase1/darknet/"
    yolo_cfg = darknetFileFolder + "cfg/yolov4-custom.cfg"
    yolo_weights = darknetFileFolder + "backup/yolov4-custom_final.weights"
    yolo_net = cv.dnn.readNetFromDarknet(yolo_cfg, yolo_weights)
    yolo_net.setPreferableBackend(cv.dnn.DNN_BACKEND_OPENCV)
    yolo_net.setPreferableTarget(cv.dnn.DNN_TARGET_CPU)
    yolo_output_layers = yolo_net.getUnconnectedOutLayersNames()


    # background_direction = 'left' #set as right or left
    # parameters
    # path = 'C:/Users/keerthana/Desktop/yoloV4/RGB_model_phase3_higher_resolution/darknet/test_videos/SVM/'
    # path = 'C:/yoloV4/thermal_90_degrees_phase1/darknet/test_videos/Test/videos/baili/'

    # videoFolder = 'C:/yoloV4/thermal_90_degrees_phase1/darknet/test_videos/Test/videos/baili/uploadFolder/'
    # videoFolderProcessed = 'C:/yoloV4/thermal_90_degrees_phase1/darknet/test_videos/Test/videos/baili/processedFolder/'
    videoFolder = watchFolder
    videoFolderProcessed = rootFolder + 'ProcessedFolder/'
    os.makedirs(videoFolderProcessed, exist_ok=True)

    # Lucas-Kanade Optical Tracker
    lk_params = dict(winSize  = (15, 15),
                    maxLevel = 2,
                    criteria = (cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 10, 0.03))

    detect_interval = 5

    # # Recording Files
    # video_frame = 25
    # video_width = 640
    # video_height = 512
    # speed_background = 2.40 # pixels/frame at 10mph

    # # YouTube Live
    # video_frame = 30
    # video_width = 600
    # video_height = 480
    # speed_background = 2  # 2.40*<recording_frame>/<live_frame>

    # RTMP Live
    video_frame = 30
    video_width = 640
    video_height = 512
    speed_background = 2  # 2.40*<recording_frame>/<live_frame>

    trajectory_len = video_frame * 3
    slidingWindow_frame = video_frame
    # Used to prevent unnecessary part of the beginning of the video
    videoStartSkip = {}

    grayfigFlag = False

    # CNNmodelFile = filePath + "bailiRes/dataset/slidingWin_" + str(slidingWindow_frame) + '_trajectoryLen_' + str(trajectory_len) + '.pt'
    # CNNmodelFile = "C:/Users/baili/Documents/GitHub/Drone_project/bailiRes/dataset/slidingWin_" + str(slidingWindow_frame) + '_trajectoryLen_' + str(trajectory_len) + '.pt'
    CNNmodelFile = "C:/Users/moseikuffour/Downloads/Drone_project/bailiRes/wholeDataset3s_new_56px_fixy/modelRes3s/CNN_simple/gray_trajLen_3_model.pth"
    # Load model
    model = torch.jit.load(CNNmodelFile)
    # model = Net()
    # model = torch.load(CNNmodelFile)
    model = model.to(device)
    model.eval()
    # print(model)

    # Begin to process
    while (not shutdown_event.is_set()):

        videoFiles = os.listdir(videoFolder)
        if('.DS_Store' in videoFiles):
            videoFiles.remove('.DS_Store')
        videoFiles = [x for x in videoFiles if(('.mp4' in x) or ('.MP4' in x))]

        # Judge whether any video been uploaded or not
        if len(videoFiles) > 0:
            print(folderKeyWord + "Detected %d video(s)...Processing..." % len(videoFiles))
            with open(outputFile, 'a') as file:
                portalocker.lock(file, portalocker.LOCK_EX)
                file.write(folderKeyWord + "Detected %d video(s)...Processing...\n" % len(videoFiles))
                portalocker.unlock(file)
            # Process video in the folder one by one
            for original_filename in videoFiles:
                if (shutdown_event.is_set()):
                    break

                video_path = videoFolder + original_filename
                
                videoDuration = get_video_duration(video_path)
                if(videoDuration<((trajectory_len/video_frame)+1.0)):
                    print(folderKeyWord + f'video with name: {original_filename} is too short (less than {trajectory_len/video_frame} seconds) for analyzing')
                    with open(outputFile, 'a') as file:
                        portalocker.lock(file, portalocker.LOCK_EX)
                        file.write(folderKeyWord + f'video with name: {original_filename} is too short (less than {trajectory_len/video_frame} seconds) to analyze\n')
                        portalocker.unlock(file)
                    shutil.move(videoFolder + original_filename, videoFolderProcessed + original_filename)
                    continue
                # print('video time is: '+ str(videoDuration))
                # sys.exit(0)
                # TIMESTAMP = "{0:%Y-%m-%dT%H-%M-%S/}".format(datetime.now())
                # startTime = time.perf_counter()
                # darknet processing
                print('#'*20 + original_filename + '#'*20)
                # Direction is the first part for original videos (right-xxx) or last part for stream segments (timestamp-right)
                name_parts = original_filename.split('.')[0].split('-')
                if name_parts[0] in ('left', 'right', 'Omission'):
                    background_direction = name_parts[0]
                else:
                    background_direction = name_parts[-1]
                # background_direction = "left"
                original_filename_split = original_filename.split('.')[0]
                print(folderKeyWord + "Filename: %s with background direction of: %s\n\n" % (original_filename_split, background_direction))
                with open(outputFile, 'a') as file:
                    portalocker.lock(file, portalocker.LOCK_EX)
                    file.write(folderKeyWord + "Filename: %s with background direction of: %s\n" % (original_filename_split, background_direction))
                    portalocker.unlock(file)
                # original_filename = '2_14_23_I_75_exit_265_3_C'
                original_coordinates_filename = original_filename_split + '_original'
                formatted_coordinates_filename = original_filename_split + '_formatted'
                # speed_background = 2.40 # pixels/frame at 10mph
                
                # 1. Vehicle detection — use pre-computed results if available, else OpenCV DNN
                precomputed_dir = "C:/Users/moseikuffour/Downloads/Drone_project/bailiRes/wholeDataset3s_new_56px_fixy/darknetRes/trajLen_3/"
                precomputed_file = precomputed_dir + formatted_coordinates_filename + '.txt'
                formatted_out_path = darknetResPath + formatted_coordinates_filename + '.txt'

                if os.path.exists(precomputed_file):
                    # Fast path: use pre-computed darknet results
                    shutil.copy(precomputed_file, formatted_out_path)
                    print(folderKeyWord + 'Using pre-computed darknet results!')
                    with open(outputFile, 'a') as file:
                        portalocker.lock(file, portalocker.LOCK_EX)
                        file.write(folderKeyWord + 'Using pre-computed darknet results!\n')
                        portalocker.unlock(file)
                else:
                    # Slow path: run YOLOv4 via OpenCV DNN on CPU
                    print(folderKeyWord + 'Running YOLOv4 detection via OpenCV DNN...')
                    with open(outputFile, 'a') as file:
                        portalocker.lock(file, portalocker.LOCK_EX)
                        file.write(folderKeyWord + 'Running YOLOv4 detection via OpenCV DNN...\n')
                        portalocker.unlock(file)

                    det_cap = cv.VideoCapture(video_path)
                    det_w = int(det_cap.get(cv.CAP_PROP_FRAME_WIDTH))
                    det_h = int(det_cap.get(cv.CAP_PROP_FRAME_HEIGHT))
                    outFile = open(formatted_out_path, 'w')
                    outFile.write('frame,x,y,width,height' + "\n")
                    det_frame_num = 0
                    while True:
                        ret, det_frame = det_cap.read()
                        if not ret:
                            break
                        det_frame_num += 1
                        if det_frame_num % detect_interval != 0:
                            continue
                        blob = cv.dnn.blobFromImage(det_frame, 1/255.0, (416, 416), swapRB=True, crop=False)
                        yolo_net.setInput(blob)
                        outputs = yolo_net.forward(yolo_output_layers)
                        boxes = []
                        confidences = []
                        for output in outputs:
                            for detection in output:
                                scores = detection[5:]
                                confidence = scores[0]
                                if confidence >= 0.70:
                                    cx = int(detection[0] * det_w)
                                    cy = int(detection[1] * det_h)
                                    bw = int(detection[2] * det_w)
                                    bh = int(detection[3] * det_h)
                                    bx = cx - bw // 2
                                    by = cy - bh // 2
                                    boxes.append([bx, by, bw, bh])
                                    confidences.append(float(confidence))
                        if len(boxes) > 0:
                            indices = cv.dnn.NMSBoxes(boxes, confidences, 0.70, 0.4)
                            for i in indices:
                                idx = i if isinstance(i, int) else i[0]
                                bx, by, bw, bh = boxes[idx]
                                outFile.write(f"{det_frame_num}, {bx}, {by}, {bw}, {bh}\n")
                    outFile.close()
                    det_cap.release()

                    print(folderKeyWord + 'YOLOv4 detection finished!')
                    with open(outputFile, 'a') as file:
                        portalocker.lock(file, portalocker.LOCK_EX)
                        file.write(folderKeyWord + 'YOLOv4 detection finished!\n')
                        portalocker.unlock(file)
                
                ######################################################################## Generate trajectories Figure ##############################################################################
                # print('Making middle files folder...\n')
                print(folderKeyWord + '*'*10 + '   Trajectories generating   ' + '*'*10)
                with open(outputFile, 'a') as file:
                    portalocker.lock(file, portalocker.LOCK_EX)
                    file.write(folderKeyWord + '*'*10 + '   Trajectories generating   ' + '*'*10 + '\n')
                    portalocker.unlock(file)
                middleFilePath = middleFilePathPre + original_filename_split + "/"
                os.makedirs(middleFilePath, exist_ok=True)
                datasetFilePath = datasetFilePathPre + original_filename_split + "/"
                os.makedirs(datasetFilePath, exist_ok=True)

                # print('Generate trajectory figures...')
                df = pd.read_csv(darknetResPath + formatted_coordinates_filename + '.txt')
                
                # df.isnull().sum()
                df = df[df['frame'].notnull()]
                df = df.astype(int)
                df = df.set_index('frame', drop=True)
                # df.head()

                # parameters setting 
                # read video
                cap = cv.VideoCapture(video_path)
                trajectories = []
                
                # added by Keerthana
                total_count = []
                avg_median_speed = []
                
                # middleFilePathDetailed = middleFilePath + 'detectInterval_' + str(detect_interval) + '-trajLen_' + str(trajectory_len) + '/'
                # print("Improving middle folder: %s" % middleFilePathDetailed)
                # os.makedirs(middleFilePath, exist_ok=True)
                middleFilePathCSV = middleFilePath + 'csv/'
                middleFilePathFIG = middleFilePath + 'fig/'
                middleFilePathGRAY = middleFilePath + 'gray/'
                os.makedirs(middleFilePathCSV, exist_ok=True)
                os.makedirs(middleFilePathFIG, exist_ok=True)
                os.makedirs(middleFilePathGRAY, exist_ok=True)
                figIdx = 0
                # processingCount = 0
                
                # print("going to process the video...")
                if(original_filename in videoStartSkip):
                    delaySeconds = videoStartSkip[original_filename]
                else:
                    delaySeconds = 0
                
                while(1):
                    suc, frame = cap.read()
                    if frame is not None:
                        frame_gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
                        img = frame.copy()
                
                        # index of frame 
                        frame_idx = cap.get(cv.CAP_PROP_POS_FRAMES)
                
                        # # put the frame index on the frame
                        # cv.putText(img,str(round(frame_idx)),
                        #             (50,50),
                        #             cv.FONT_HERSHEY_SIMPLEX, 1,
                        #             (255,0,255),2)
                
                        total_count.append(len(trajectories))

                        if(frame_idx >= (delaySeconds*video_frame)):
                            # Calculate optical flow for a sparse feature set using the iterative Lucas-Kanade Method
                            if len(trajectories) > 0:
                                img0, img1 = prev_gray, frame_gray
                                p0 = np.float32([trajectory[-1] for trajectory in trajectories]).reshape(-1, 1, 2)
                                p1, _st, _err = cv.calcOpticalFlowPyrLK(img0, img1, p0, None, **lk_params)
                                p0r, _st, _err = cv.calcOpticalFlowPyrLK(img1, img0, p1, None, **lk_params)
                                d = abs(p0-p0r).reshape(-1, 2).max(-1)
                                good = d < 1
                    
                                new_trajectories = []
                    
                                # Get all the trajectories
                                for trajectory, (x, y), good_flag in zip(trajectories, p1.reshape(-1, 2), good):
                                    if not good_flag:
                                        continue
                                    trajectory.append((x, y))
                                    if len(trajectory) > trajectory_len:
                                        del trajectory[0]
                                    new_trajectories.append(trajectory)
                                    # # Newest detected point
                                    # cv.circle(img, (int(x), int(y)), 8, (0, 0, 255), -1)
                    
                                trajectories = new_trajectories
                    
                    
                            # Update interval - When to update and detect new features
                            if ((frame_idx-delaySeconds*video_frame) % detect_interval == 0):
                                if frame_idx in df.index: # if there are objects detected
                    
                                    bb_potential = df.loc[frame_idx].to_numpy()
                                    #print(len(bb_potential))
                                    #print(bb_potential)
                                    if len(bb_potential.shape) == 1: # only one object detected
                                        x,y,w,h = bb_potential[0],bb_potential[1],bb_potential[2],bb_potential[3]
                                        # cv.rectangle(img,(x,y),(x+w,y+h),(0,255,0),2)
                    
                                        if len(trajectories)<=0:
                                            trajectories = [[(x+w/2, y+h/2)]]
                                        else:
                                            ii=0
                                            for x_center,y_center in [trajectory[-1] for trajectory in trajectories]:
                                                    if x_center<=x+w+30 and x_center>=x-30 and y_center<=y+h and y_center>=y:
                                                        # print('break')
                                                        break
                                                    else:
                                                        ii+=1
                    
                                            if ii >= len(trajectories):
                                                trajectories.append([(x+w/2, y+h/2)])
                    
                    
                    
                                    else: 
                                        # for x,y,w,h in bb_potential:
                                        #     if x+y+w+h >= 1:
                                        #         cv.rectangle(img,(x,y),(x+w,y+h),(0,255,0),2)
                    
                    
                                        if len(trajectories)<=0:
                                            trajectories = [[(x+w/2, y+h/2)] for x,y,w,h in bb_potential]
                    
                                        else:
                                            for x,y,w,h in bb_potential:
                                                ii=0
                                                for x_center,y_center in [trajectory[-1] for trajectory in trajectories]:
                                                    if x_center<=x+w+30 and x_center>=x-30 and y_center<=y+h and y_center>=y:
                                                        # print('break')
                                                        break
                                                    else:
                                                        ii+=1
                    
                                                if ii >= len(trajectories):
                                                    trajectories.append([(x+w/2, y+h/2)])
                
                            # This part begins to create the trajectories and corresponding trajectory figures.
                            if ((frame_idx-detect_interval-delaySeconds*video_frame) % slidingWindow_frame == 0) and ((frame_idx-detect_interval-delaySeconds*video_frame) >= trajectory_len):
                                # If no cars in this time period, no need to draw
                                
                                # # Determine whether this time step locates in the incident happending period.
                                # if (original_filename in incidentTimePeriodWITHDirection):
                                #     if (math.floor((frame_idx-detect_interval-trajectory_len) / video_frame) >= (incidentTimePeriodWITHDirection[original_filename][1])) or \
                                #     (math.floor((frame_idx-detect_interval) / video_frame) <= (incidentTimePeriodWITHDirection[original_filename][0])):
                                #         incidentFlag = 0
                                #     else:
                                #         incidentFlag = 1
                                # else:
                                #     incidentFlag = 0
                                # print("incidentFlag of %d s is %d" % (math.floor((frame_idx-detect_interval-trajectory_len) / video_frame), incidentFlag))
                                # print("incidentFlag of %d s is %d" % (math.floor((frame_idx-detect_interval) / video_frame), incidentFlag))
                                # print("The section is: %d to %d" % (incidentTimePeriodWITHDirection[original_filename][0], incidentTimePeriodWITHDirection[original_filename][1]))
                            
                                trajectories_df = pd.DataFrame(trajectories)
                                trajectories_df.to_csv(middleFilePathCSV + "trajectories_%d_%d_figNum_%d.csv" % (trajectory_len, frame_idx-detect_interval, figIdx))
                                # Begin to draw the figure
                                # plt.figure(figsize=((video_width+speed_background*detect_interval)/100.0, video_height/100.0))
                                selectedTrajectories = []
                                for trajectory in trajectories:
                                    x = []
                                    y = []
                                    count = 0
                                    if len(trajectory) >=0:
                                        # # Drop the trajectories with the car moving from right to left, that move to west
                                        # if (background_direction == "left") and (trajectory[-1][0] - trajectory[0][0] + abs(speed_background) * (len(trajectory)-1) < 0):
                                        #     continue
                                        # if (background_direction == "right") and (trajectory[-1][0] - trajectory[0][0] - abs(speed_background) * (len(trajectory)-1) < 0):
                                        #     continue
                                        # Compensate the drone's movement
                                        for point in trajectory:
                                            if background_direction == "right":
                                                x.append(point[0]-speed_background*count)
                                            # add the movement distance of the drone in the case of non-right direction
                                            else:
                                                x.append(point[0]+speed_background*count)
                                            y.append(point[1])
                                            count+=1
                                    # Select vehicles only move to the right direction of the footage or fixed in one point
                                    if(len(x)==1):
                                        selectedTrajectories.append([x, y])
                                    elif((len(x)>1) and (x[-1]-x[0]>=0)):
                                        selectedTrajectories.append([x, y])
                                if(len(selectedTrajectories)>=0):
                                    saveFigName = middleFilePathFIG + "trajectories_%d_%d_figNum_%d.png" % (trajectory_len, frame_idx-detect_interval, figIdx)
                                    # saveFigNameGray = middleFilePathGRAY + "trajectories_%d_%d_figNum_%d_grayed.png" % (trajectory_len, frame_idx-detect_interval, figIdx)
                                    saveDatasetName = datasetFilePath + str(figIdx) + '.png'
                                    # txtResDf.loc[figIdx, 'path'] = saveDatasetName
                                    # txtResDf.loc[figIdx, 'incidentFlag'] = incidentFlag
                                    fig = plt.figure(figsize=(4, 4))
                                    ax = fig.gca()
                                    for drawTrajectory in selectedTrajectories:
                                        plt.plot(drawTrajectory[0], drawTrajectory[1], color='black', linewidth=6)
                                        # plt.plot(drawTrajectory[0], drawTrajectory[1], linewidth=4)
                                    # Scale the generated figure
                                    if background_direction == "left":
                                        plt.xlim([0, video_width+speed_background*detect_interval])
                                    else:
                                        plt.xlim([-speed_background*detect_interval, video_width])
                                    plt.ylim([0, video_height])
                                    # invert y axis
                                    ax.invert_yaxis()
                                    plt.axis('off')
                                    plt.savefig(saveFigName, dpi=14)
                                    if not grayfigFlag:
                                        plt.savefig(saveDatasetName, dpi=14)
                                    plt.close(fig)
                                    # plt.show()
                                    # if grayfigFlag:
                                    #     # Convert the figure to grayed figure
                                    #     figprops = dict(figsize=(4,4), dpi=14)
                                    #     fig1 = p.figure(**figprops)
                                    #     #fig1 = p.figure()
                                    #     #ax1 = fig.add_subplot(111)
                                    #     adjustprops = dict()
                                    #     image=Image.open(saveFigName).convert("L")
                                    #     arr=np.asarray(image)
                                    #     image.close()
                                    #     p.figimage(arr,cmap=cm.Greys)
                                    #     p.savefig(saveFigNameGray)
                                    #     p.savefig(saveDatasetName)
                                    #     plt.close(fig1)
                                    # Increase the count of whole figures
                                    figIdx += 1
                            
                        # frame_idx += 1
                        prev_gray = frame_gray
                
                
                
                        # # Show Results
                        # img = cv.resize(img, None, fx=0.5, fy=0.5)
                        # ## This is used to show the processed video
                        # cv.imshow('Optical Flow', img) #comment it if dont want to see the frame o/p
                        # ## cv2.imshow('Mask', mask)
                
                        # if cv.waitKey(1) & 0xFF == ord('q'): #change 0 to 1
                        #     break
                    
                    else:
                        print(folderKeyWord + "end of video: %s" % (original_filename))
                        with open(outputFile, 'a') as file:
                            portalocker.lock(file, portalocker.LOCK_EX)
                            file.write(folderKeyWord + "end of video: %s\n" % (original_filename))
                            portalocker.unlock(file)
                        break
                
                cap.release()
                cv.destroyAllWindows()
                # end of trajectory detection
                # processingCount += 1
                # print('Finnished! Going to the next one\n')
                # time.sleep(1)

                # print("Done with the video: %s" % original_filename)
                # time.sleep(2)
                # # Move video to the processed folder
                # shutil.move(videoFolder + original_filename, videoFolderProcessed + original_filename)
                # shutil.move(darknetResPath + original_coordinates_filename + '.txt', darknetResPathProcessed + original_coordinates_filename + '.txt')
                # shutil.move(darknetResPath + formatted_coordinates_filename + '.txt', darknetResPathProcessed + formatted_coordinates_filename + '.txt')
                # shutil.move(middleFilePathPre + original_filename_split, middleFilePathPreProcessed + original_filename_split)
                # trajectoryTime = time.perf_counter()

                ##########################################################  CNN Model Processing  ####################################################
                print(folderKeyWord + '*'*10 + '   ML model processing   ' + '*'*10)
                with open(outputFile, 'a') as file:
                    portalocker.lock(file, portalocker.LOCK_EX)
                    file.write(folderKeyWord + '*'*10 + '   ML model processing   ' + '*'*10 + '\n')
                    portalocker.unlock(file)
                # original_filename_split = "left-4_26_23_I_4_at_MLK10"
                # datasetFilePath = "C:/Users/baili/Documents/GitHub/Drone_project/bailiRes/dataset/processedFolder/left-4_26_23_I_4_at_MLK10/"
                # Load dataset
                # testset = torchvision.datasets.ImageFolder(middleFilePathGRAY, transform=transforms.ToTensor(), loader=default_loader)
                testset = MyDataset(txt=datasetFilePath, transform=transforms.Compose([transforms.Resize((56, 56)), transforms.ToTensor()]))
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
                if preds:
                    preds = torch.cat(preds, dim=0).numpy()     # concatenate all predictions and convert to a numpy array
                    ''' Save predictions to specified file '''
                    modelPredFile = modelResFolderPerVideo+original_filename_split+'_pred.csv'
                    print(folderKeyWord + 'Saving prediction results to {}'.format(modelPredFile))
                    with open(outputFile, 'a') as file:
                        portalocker.lock(file, portalocker.LOCK_EX)
                        file.write(folderKeyWord + 'Saving prediction results to {}\n'.format(modelPredFile))
                        portalocker.unlock(file)
                    with open(modelPredFile, 'w', newline='', encoding='utf-8') as fp:
                        writer = csv.writer(fp)
                        writer.writerow(['second of video', 'incidentDetected?'])
                        for i, p in enumerate(preds):
                            writer.writerow([i+trajectory_len/video_frame, p])
                            # formatStr = formatStr + str(i+trajectory_len/video_frame) + "s, "
                    # Judge whether incidents occured in the video
                    incidentRatio = np.sum(preds == 2) / preds.size
                    congestionRatio = np.sum(preds == 1) / preds.size
                    if incidentRatio >= 0.3:
                        tempWriteStr = original_filename_split + ',' + str(videoDuration) + ",Incident Detected!"
                    elif congestionRatio >= 0.3:
                        tempWriteStr = original_filename_split + ',' + str(videoDuration) + ",Congestion Detected."
                    else:
                        tempWriteStr = original_filename_split + ',' + str(videoDuration) + ",No Incident."
                else:
                    tempWriteStr = original_filename_split + ',' + str(videoDuration) + ",No Incident."
                with open(resFileName, 'a') as tempWriter:
                    portalocker.lock(tempWriter, portalocker.LOCK_EX)
                    tempWriter.write(tempWriteStr + '\n')
                    portalocker.unlock(tempWriter)
                with open(outputFile, 'a') as file:
                    portalocker.lock(file, portalocker.LOCK_EX)
                    file.write(tempWriteStr + '\n')
                    portalocker.unlock(file)
                # shutil.move(datasetFilePathPre + original_filename_split, datasetFilePathPreProcessed + original_filename_split)
                # modelTime = time.perf_counter()

                # Move video to the processed folder
                shutil.move(videoFolder + original_filename, videoFolderProcessed + original_filename)
                with open(outputFile, 'a') as file:
                    portalocker.lock(file, portalocker.LOCK_EX)
                    file.write(f"Video Processing {folderKeyWord} {original_filename} ends, move video to processed folder!\n")
                    portalocker.unlock(file)

                # try:
                #     childPipe.send(tempWriteStr)
                # except Exception as err:
                #     """ 当out_pipe接受不到输出的时候且输入被关闭的时候，会抛出EORFError，可以捕获并且退出子进程 """
                #     print("Video processing process cannot send results back because of bad pipes\n")
                #     with open(outputFile, 'a') as file:
                #         portalocker.lock(file, portalocker.LOCK_EX)
                #         file.write(f"Video processing process cannot send results back because of {err}\n")
                #         portalocker.unlock(file)
                #     processingFlag = False
                #     childPipe.close()
                #     break

                # print('*'*10 + '   Time elasped   ' + '*'*10)
                # darknetDuration = round((darknetTime - startTime), 2)
                # trajectoriesDuration = round((trajectoryTime - darknetTime), 2)
                # machineLearningDuration = round((modelTime - trajectoryTime), 2)
                # totalProcessingDuration = darknetDuration+trajectoriesDuration+machineLearningDuration
                # print('darknet: %.2f seconds' % (darknetDuration))
                # print('trajectoriesGenerating: %.2f seconds' % (trajectoriesDuration))
                # print('machineLearningModel: %.2f seconds' % (machineLearningDuration))
                # print('#'*20 + '   Done   ' + '#'*20)

                ################################################ Save processing time ################################################
                # processTimePath = modelResFolder + 'processTimeRecord.csv'
                # if(not os.path.isfile(processTimePath)):
                #     with open(processTimePath, 'w', newline='', encoding='utf-8') as fp:
                #         writer = csv.writer(fp)
                #         writer.writerow(['ProcessingDatetime', 'videoName', 'darknetTime (s)', 'trajectoriesTime (s)', 'machineLearningTime (s)', 'TotalProcessingTime (s)', 'videoDuration (s)', 'processingDuration/videoDuration', 'darknetPercentage', 'trajectoriesPercentage', 'machingLearningPercentage'])
                # with open(processTimePath, 'a', newline='', encoding='utf-8') as fp:
                #     writer = csv.writer(fp)
                #     writer.writerow([TIMESTAMP, original_filename_split, darknetDuration, trajectoriesDuration, machineLearningDuration, totalProcessingDuration, videoDuration, round((totalProcessingDuration/videoDuration), 2), round(darknetDuration/videoDuration*100, 2), round(trajectoriesDuration/videoDuration*100, 2), round(machineLearningDuration/videoDuration*100, 2)])
                # print('#'*20 + '   Writing Duration to File Done   ' + '#'*20)

                # sys.exit(0)
                # print(folderKeyWord + 'Video processing process Listening...')
                # with open(outputFile, 'a') as file:
                #     portalocker.lock(file, portalocker.LOCK_EX)
                #     file.write(folderKeyWord + 'Video processing process Listening...\n')
                #     portalocker.unlock(file)
                
                if(shutdown_event.is_set()):
                    with open(outputFile, 'a') as file:
                        portalocker.lock(file, portalocker.LOCK_EX)
                        file.write(f"Video Processing {folderKeyWord} ends!\n")
                        portalocker.unlock(file)
                    break

        else:
            # print(folderKeyWord + 'Video processing process Listening...')
            # with open(outputFile, 'a') as file:
            #     portalocker.lock(file, portalocker.LOCK_EX)
            #     file.write(folderKeyWord + 'Video processing process Listening...\n')
            #     portalocker.unlock(file)
            if(shutdown_event.is_set()):
                with open(outputFile, 'a') as file:
                    portalocker.lock(file, portalocker.LOCK_EX)
                    file.write(f"Video Processing {folderKeyWord} ends!\n")
                    portalocker.unlock(file)
                break
            
        time.sleep(3)
            