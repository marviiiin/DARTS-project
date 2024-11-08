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
import csv

incidentTimePeriodWITHDirection = {'left-2_14_23_I_75_exit_265_1_C.MP4': (0, 999), 'right-2_14_23_I_75_exit_265_4.MP4': (30, 999),
                       'right-4_20_22_Road_Ranger_Incident_2_1_C.MP4': (0, 999), 'right-4_20_22_Road_Ranger_Incident_2_2_C.MP4': (0, 999), 
                       'left-4_26_23_I_4_at_MLK2.MP4': (20, 999), 'left-4_26_23_I_4_at_MLK4.MP4': (50, 999), 
                       'left-4_26_23_I_4_at_MLK6.MP4': (0, 30), 'right-8_24_22_I_75_incidentUpstream1_C.MP4': (0, 999), 
                       'left-8_24_22_I_75_incidentUpstream3_C.MP4': (0, 999), 'left-9_19_22_Bearss_Ave_I_275_S_Ramp1_C.MP4': (0, 999), 
                       'left-2_14_23_I_75_exit_265_3_C.MP4': (0, 30), 'left-4_20_22_Road_Ranger_Incident_2_3.MP4': (0, 999), 
                       'left-4_20_22_Road_Ranger_Incident_2_4.MP4': (0, 999), 'left-4_26_23_I_4_at_MLK8.MP4': (0, 40), 
                       'right-4_26_23_I_4_at_MLK9.MP4': (0, 999), 'left-4_26_23_I_4_at_MLK10.MP4': (0, 999), 
                       'left-4_26_23_I_4_at_MLK12.MP4': (0, 30), 'right-8_24_22_I_75_incidentDownstream1.MP4': (0, 999), 
                       'right-8_24_22_I_75_incidentUpstream4.MP4': (0, 999), 'right-8_24_22_I_75_incidentUpstream5.MP4': (0, 999), 
                       'left-9_19_22_Bearss_Ave_I_275_S_Ramp2.MP4': (0, 999), 'right-9_19_22_Bearss_Ave_I_275_S_Ramp4.MP4': (0, 999),
                        'left-upstream_300_West_10_IRX(1).MP4': (0, 999), 'left-upstream_300_West_10_IRX(2).MP4': (0, 999), 
                        'left-upstream_300_West_10_IRX(3).MP4': (0, 999), 'left-upstream_300_West_10_IRX.MP4': (0, 999), 
                        'right-upstream_300_East_10_(3).MP4': (0, 999), 'right-upstream_300_East_10_IRX(1).MP4': (0, 999), 
                        'right-upstream_300_East_10_IRX(2).MP4': (0, 90), 'right-upstream_300_East_10_IRX.MP4': (0, 45),
                        'right-9_19_22_Bearss_Ave_I_275_S_Ramp4.MP4': (0, 999)}

videoStartSkip = {'left-downstream_300_West_10_IRX(1).MP4': 9, 'left-downstream_300_West_10_IRX(2).MP4': 8, 
                    'left-downstream_300_West_10_IRX(3).MP4': 12, 'left-downstream_300_West_10_IRX.MP4': 18, 
                    'left-upstream_300_West_10_IRX(1).MP4': 9, 'left-upstream_300_West_10_IRX(2).MP4': 9, 
                    'left-upstream_300_West_10_IRX(3).MP4': 7, 'left-upstream_300_West_10_IRX.MP4': 11,
                    'right-downstream_300_East_10_IRX(1).MP4': 7, 'right-downstream_300_East_10_IRX(2).MP4': 11,
                    'right-downstream_300_East_10_IRX(3).MP4': 6, 'right-downstream_300_East_10_IRX.MP4': 5, 
                    'right-upstream_300_East_10_(3).MP4': 9, 'right-upstream_300_East_10_IRX(1).MP4': 7, 
                    'right-upstream_300_East_10_IRX(2).MP4': 3, 'right-upstream_300_East_10_IRX.MP4': 4,
                    'right-9_19_22_Bearss_Ave_I_275_S_Ramp4.MP4': 11}


incidentVideos = ['left-2_14_23_I_75_exit_265_1_C.MP4', 'right-2_14_23_I_75_exit_265_4.MP4',
                    'right-4_20_22_Road_Ranger_Incident_2_1_C.MP4', 'right-4_20_22_Road_Ranger_Incident_2_2_C.MP4', 
                    'left-4_26_23_I_4_at_MLK2.MP4', 'left-4_26_23_I_4_at_MLK4.MP4', 
                    'left-4_26_23_I_4_at_MLK6.MP4', 'right-8_24_22_I_75_incidentUpstream1_C.MP4', 
                    'left-8_24_22_I_75_incidentUpstream3_C.MP4', 'left-9_19_22_Bearss_Ave_I_275_S_Ramp1_C.MP4', 
                    'left-2_14_23_I_75_exit_265_3_C.MP4', 'left-4_20_22_Road_Ranger_Incident_2_3.MP4', 
                    'left-4_20_22_Road_Ranger_Incident_2_4.MP4', 'left-4_26_23_I_4_at_MLK8.MP4', 
                    'right-4_26_23_I_4_at_MLK9.MP4', 'left-4_26_23_I_4_at_MLK10.MP4', 
                    'left-4_26_23_I_4_at_MLK12.MP4', 'right-8_24_22_I_75_incidentDownstream1.MP4', 
                    'right-8_24_22_I_75_incidentUpstream4.MP4', 'right-8_24_22_I_75_incidentUpstream5.MP4', 
                    'left-9_19_22_Bearss_Ave_I_275_S_Ramp2.MP4', 'right-9_19_22_Bearss_Ave_I_275_S_Ramp4.MP4',
                    'left-upstream_300_West_10_IRX(1).MP4', 'left-upstream_300_West_10_IRX(2).MP4', 
                    'left-upstream_300_West_10_IRX(3).MP4', 'left-upstream_300_West_10_IRX.MP4', 
                    'right-upstream_300_East_10_(3).MP4', 'right-upstream_300_East_10_IRX(1).MP4', 
                    'right-upstream_300_East_10_IRX(2).MP4', 'right-upstream_300_East_10_IRX.MP4'
                    ]

noIncidentVideos = ['left-2_14_23_I_75_exit_265_5.mp4', 'left-5_31_22_Road_Ranger_3.MP4',
                     'left-Dual_Controller_Test_3_8_23_I_4_ramp_to_I_75_N1.MP4', 'left-Dual_Controller_Test_3_8_23_I_75_N1.MP4',
                     'left-Uncongested_conditions_videos1.MP4', 'right-2_14_23_I_75_exit_265_2.MP4',
                     'right-2_14_23_I_75_exit_265_6.MP4', 'right-4_26_23_I_4_at_MLK1.MP4',
                     'right-4_26_23_I_4_at_MLK3.MP4', 'right-4_26_23_I_4_at_MLK5.MP4', 
                     'right-4_26_23_I_4_at_MLK7.MP4', 'right-Congested_conditions_Videos.MP4',
                     'right-Dual_Controller_Test_3_8_23_I_4_ramp_to_I_75_N2.MP4',
                     'left-downstream_300_West_10_IRX(1).MP4', 'left-downstream_300_West_10_IRX(2).MP4', 
                    'left-downstream_300_West_10_IRX(3).MP4', 'left-downstream_300_West_10_IRX.MP4', 
                    'right-downstream_300_East_10_IRX(1).MP4', 'right-downstream_300_East_10_IRX(2).MP4', 
                    'right-downstream_300_East_10_IRX(3).MP4', 'right-downstream_300_East_10_IRX.MP4']

# Get the video duration time
def get_video_duration(filename):
  cap = cv.VideoCapture(filename)
  if cap.isOpened():
    rate = cap.get(5)
    frame_num =cap.get(7)
    duration = frame_num/rate
    return duration
  return -1

allVideos = incidentVideos + noIncidentVideos
# allVideos = ['left-2_14_23_I_75_exit_265_1_C.MP4', 'left-2_14_23_I_75_exit_265_3_C.MP4', 'left-2_14_23_I_75_exit_265_5.mp4']

filePath = os.getcwd() + "\\"
videoPath = 'C:/yoloV4/thermal_90_degrees_phase1/darknet/test_videos/Test/videos/baili_aggregates/'
outputPath = filePath + "bailiRes\\machineLearningRes\\originalDataset\\"

for videoFile in allVideos:
    videoName = videoFile.split('.')[0]
    videoDuration = math.floor(get_video_duration(videoPath + videoFile))
    print("Processing video: %s with duration of %f seconds" % (videoFile, get_video_duration(videoPath + videoFile)))
    startTime = videoStartSkip[videoFile] if videoFile in videoStartSkip else 0
    resFile = outputPath + videoName + '_real.csv'
    with open(resFile, 'w', newline='', encoding='utf-8') as resWriter:
        writer = csv.writer(resWriter)
        writer.writerow(['id', 'ifPositive'])
        for i in range(startTime, videoDuration-14):
            print("    Processing %d seconds" % (i+15))
            if(videoFile in noIncidentVideos):
                incidentFlag = 0
            elif(((i+15)<incidentTimePeriodWITHDirection[videoFile][0]) or ((i)>incidentTimePeriodWITHDirection[videoFile][1])):
                incidentFlag = 0
            else:
                incidentFlag = 1
            # writer = csv.writer(resWriter)
            writer.writerow([str(i), str(incidentFlag)])
    print("\n")
       









