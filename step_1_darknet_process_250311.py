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
import matplotlib.pyplot as plt
import pylab as p
import matplotlib.image as mpimg
import matplotlib.cm as cm
from PIL import Image

filePath = os.path.abspath(os.path.dirname(__file__))
print("Current file path is: %s" % filePath)
# Prevent to run the darknet executable file for multiple times and save time.
darknetResPath = os.path.join(filePath, "bailiRes", "wholeDataset3s_new", "darknetRes")
os.makedirs(darknetResPath, exist_ok=True)

# startTime = datetime.now();

# change current path to the path of the yolo model being used to detect coordinates
# os.chdir("C:/yoloV4/RGB_model_phase3_higher_resolution/darknet/")
os.chdir("C:/yoloV4/thermal_90_degrees_phase1/darknet/")
print('Now the direction is: %s' % os.getcwd())

# background_direction = 'left' #set as right or left
# parameters
# path = 'C:/Users/keerthana/Desktop/yoloV4/RGB_model_phase3_higher_resolution/darknet/test_videos/SVM/'
path = 'C:/yoloV4/thermal_90_degrees_phase1/darknet/test_videos/Test/videos/baili/'
videoFolder = 'C:/yoloV4/thermal_90_degrees_phase1/darknet/test_videos/Test/videos/baili_new_dataset/'

# videoFiles = incidentVideos + noIncidentVideos
# videoFiles = ['right-9_19_22_Bearss_Ave_I_275_S_Ramp4.MP4']                # This file cannot be processed.
# videoFiles = ['left-downstream_300_West_10_IRX(1).MP4']

# Choose all files or an individual file
# Choose all files
videoFiles = [f for f in os.listdir(videoFolder) if f.lower().endswith('.mp4')]
# videoFiles = os.listdir(os.path.join(videoFolder, "trajLen_3"))
# if('.DS_Store' in videoFiles):
#     videoFiles.remove('.DS_Store')
# Choose an individual file
# videoFiles = ["right-9_19_22_Bearss_Ave_I_275_S_Ramp4.mp4"]
    
for original_filename in videoFiles:
    background_direction = original_filename.split('-')[1]
    original_filename_split = original_filename.split('.')[0]
    print("Going to process filename: %s with background direction of: %s\n\n" % (original_filename_split, background_direction))
    # original_filename = '2_14_23_I_75_exit_265_3_C'
    original_coordinates_filename = original_filename_split + '_original'
    formatted_coordinates_filename = original_filename_split + '_formatted'
    
    # num_of_lanes = 4
    # east_features_filename = original_filename + '_Near_features'
    # west_features_filename = original_filename + '_Far_features'
    video_path = videoFolder + original_filename
    # video_width = 640
    # video_height = 512
    
    # print('Making middle files folder...\n')
    # middleFilePath = middleFilePathPre + original_filename_split + "\\"
    # os.makedirs(middleFilePath, exist_ok=True)
    
    
    
    # 1. get coordinates using yolov4 algorithm
    
    # path of of the test video
    # new_path = path + 'videos/'
    # for file in os.listdir(new_path):
        # if original_filename in file: 

    command = "darknet.exe detector demo data/obj.data cfg/yolov4-custom.cfg backup/yolov4-custom_final.weights "+ video_path + " -ext_output > " + os.path.join(darknetResPath, original_coordinates_filename + ".txt")
    final_command = 'cmd /c ' + command
    # print(file)
    print(final_command)
    os.system(str(final_command))
    
    # Give the command some time to finish
    print(f'Darknet is finished with video: {original_filename}\n')
    time.sleep(3)
    
    # 2. convert those original coordinates to the format we want
    # input("\nPlease check the original coordinates file. If there is a 'Stream closed' follow a 'vheicles: ', just delete it. \n")
    
    inFile  = open(darknetResPath + "\\" + original_coordinates_filename + '.txt', 'r')
    outFile = open(darknetResPath + "\\" + formatted_coordinates_filename + '.txt', 'w')
    
    frame = 0
    counter = 0
    nextLineFlag = False
    outFile.write('frame,x,y,width,height' + "\n")
    for line in inFile:
        if line[0] == 'F':
            frame += 1
        
        if line[0:8] == "vehicle:" or nextLineFlag:
            if not nextLineFlag:
                # print(line)
                # print('\n')
                tempStr = line.split('%')[0]
                tempNum = int(tempStr.split(' ')[1])
                # print("tempNum is: %d" % tempNum)
                # sys.exit(0)
            
            if "Stream" in line:
                nextLineFlag = True
                continue
            
            if(tempNum==100):
                result1 = re.search('left_x:(.*?)top_y:', line)
                result2 = re.search('top_y:(.*?)width:', line)
                result3 = re.search('width:(.*?)height:', line)
                result4 = line[(line.index("height:")+7):len(line)-2]
            
                newLine =str(frame) + ", " + str(int(result1.group(1))) + ", " + str(int(result2.group(1))) + ", " + str(int(result3.group(1))) + ", " + str(int(result4)) + "\n"
                outFile.write(newLine)
                counter += 1
                
                if nextLineFlag:
                    nextLineFlag = False
    
    
    #close file
    outFile.close()
    inFile.close()
    print(counter)
    
    print("Done with the video: %s" % original_filename)
    time.sleep(2)


    