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
import matplotlib.pyplot as plt
import pylab as p
import matplotlib.image as mpimg
import matplotlib.cm as cm
from PIL import Image, ImageOps

filePath = os.path.abspath(os.path.dirname(__file__)) + "/"
middleFilePathPrimary = filePath + "bailiRes\\wholeDataset3s\\middleFiles\\"
datasetFilePathPrimary = filePath + "bailiRes\\wholeDataset3s\\dataset\\"
print("Current file path is: %s" % filePath)
print("Middlle file path is: %s" % middleFilePathPrimary)
print("Dataset file path is: %s" % datasetFilePathPrimary)
os.makedirs(middleFilePathPrimary, exist_ok=True)
os.makedirs(datasetFilePathPrimary, exist_ok=True)
# Prevent to run the darknet executable file for multiple times and save time.
darknetFlag = False
darknetResPath = filePath + "bailiRes\\darknetRes\\"

# startTime = datetime.now();

# change current path to the path of the yolo model being used to detect coordinates
# os.chdir("C:/yoloV4/RGB_model_phase3_higher_resolution/darknet/")
os.chdir("C:/yoloV4/thermal_90_degrees_phase1/darknet/")

# background_direction = 'left' #set as right or left
# parameters
# path = 'C:/Users/keerthana/Desktop/yoloV4/RGB_model_phase3_higher_resolution/darknet/test_videos/SVM/'
path = 'C:/yoloV4/thermal_90_degrees_phase1/darknet/test_videos/Test/videos/baili/'
videoFolder = 'C:/yoloV4/thermal_90_degrees_phase1/darknet/test_videos/Test/videos/baili_aggregates/'

video_frame = 25
slidingWindow_frame = video_frame    # 25 /25 = 1 second
trajectory_len_list = [video_frame*3, video_frame*5, video_frame*10, video_frame*15, video_frame*20] # 30     25 Frames / second in the video

detect_interval = 3

# The detailed information of each video. Pointing out the time period representing the incident in the each video. The unit in the tunple is Second.
incidentTimePeriod = {'2_14_23_I_75_exit_265_1_C.MP4': (0, 999), '2_14_23_I_75_exit_265_4.MP4': (30, 999),
                       '4_20_22_Road_Ranger_Incident_2_1_C.MP4': (0, 999), '4_20_22_Road_Ranger_Incident_2_2_C.MP4': (0, 999), 
                       '4_26_23_I_4_at_MLK2.MP4': (20, 999), '4_26_23_I_4_at_MLK4.MP4': (50, 999), 
                       '4_26_23_I_4_at_MLK6.MP4': (0, 30), '8_24_22_I_75_incidentUpstream1_C.MP4': (0, 999), 
                       '8_24_22_I_75_incidentUpstream3_C.MP4': (0, 999), '9_19_22_Bearss_Ave_I_275_S_Ramp1_C.MP4': (0, 999), 
                       '2_14_23_I_75_exit_265_3_C.MP4': (0, 30), '4_20_22_Road_Ranger_Incident_2_3.MP4': (0, 999), 
                       '4_20_22_Road_Ranger_Incident_2_4.MP4': (0, 999), '4_26_23_I_4_at_MLK8.MP4': (0, 40), 
                       '4_26_23_I_4_at_MLK9.MP4': (0, 999), '4_26_23_I_4_at_MLK10.MP4': (0, 999), 
                       '4_26_23_I_4_at_MLK12.MP4': (0, 30), '8_24_22_I_75_incidentDownstream1.MP4': (0, 999), 
                       '8_24_22_I_75_incidentUpstream4.MP4': (0, 999), '8_24_22_I_75_incidentUpstream5.MP4': (0, 999), 
                       '9_19_22_Bearss_Ave_I_275_S_Ramp2.MP4': (0, 999), '9_19_22_Bearss_Ave_I_275_S_Ramp4.MP4': (0, 999)}

incidentTimePeriodWITHDirection = {# 'left-2_14_23_I_75_exit_265_1_C.MP4': (0, 999), 'right-2_14_23_I_75_exit_265_4.MP4': (30, 999),
                       'right-4_20_22_Road_Ranger_Incident_2_1_C.MP4': (0, 999), 'right-4_20_22_Road_Ranger_Incident_2_2_C.MP4': (0, 999), 
                       # 'left-4_26_23_I_4_at_MLK2.MP4': (20, 999), 'left-4_26_23_I_4_at_MLK4.MP4': (50, 999), 
                       # 'left-4_26_23_I_4_at_MLK6.MP4': (0, 30), 
                       'right-8_24_22_I_75_incidentUpstream1_C.MP4': (0, 999), 
                       'left-8_24_22_I_75_incidentUpstream3_C.MP4': (0, 999), 'left-9_19_22_Bearss_Ave_I_275_S_Ramp1_C.MP4': (0, 999), 
                       # 'left-2_14_23_I_75_exit_265_3_C.MP4': (0, 30), 
                       'left-4_20_22_Road_Ranger_Incident_2_3.MP4': (0, 999), 
                       'left-4_20_22_Road_Ranger_Incident_2_4.MP4': (0, 999), 
                       # 'left-4_26_23_I_4_at_MLK8.MP4': (0, 40), 'right-4_26_23_I_4_at_MLK9.MP4': (0, 999), 
                       # 'left-4_26_23_I_4_at_MLK10.MP4': (0, 999), 'left-4_26_23_I_4_at_MLK12.MP4': (0, 30), 
                       'right-8_24_22_I_75_incidentDownstream1.MP4': (0, 999), 
                       'right-8_24_22_I_75_incidentUpstream4.MP4': (0, 999), 'right-8_24_22_I_75_incidentUpstream5.MP4': (0, 999), 
                       'left-9_19_22_Bearss_Ave_I_275_S_Ramp2.MP4': (0, 999), 'right-9_19_22_Bearss_Ave_I_275_S_Ramp4.MP4': (0, 999),
                        # 'left-upstream_300_West_10_IRX(1).MP4': (0, 999), 'left-upstream_300_West_10_IRX(2).MP4': (0, 999), 
                        # 'left-upstream_300_West_10_IRX(3).MP4': (0, 999), 'left-upstream_300_West_10_IRX.MP4': (0, 999), 
                        # 'right-upstream_300_East_10_(3).MP4': (0, 999), 'right-upstream_300_East_10_IRX(1).MP4': (0, 999), 
                        # 'right-upstream_300_East_10_IRX(2).MP4': (0, 90), 'right-upstream_300_East_10_IRX.MP4': (0, 45),
                        'left-downstream_300_West_10_IRX(1).MP4': (22, 81), 'left-downstream_300_West_10_IRX(2).MP4': (22, 81), 
                        'left-downstream_300_West_10_IRX(3).MP4': (25, 84), 'left-downstream_300_West_10_IRX.MP4': (23, 82), 
                        'right-downstream_300_East_10_IRX(1).MP4': (34, 93), 'right-downstream_300_East_10_IRX(2).MP4': (44, 103), 
                        'right-downstream_300_East_10_IRX(3).MP4': (35, 94), 'right-downstream_300_East_10_IRX.MP4': (37, 95)}

congestionTimePeriodWITHDirection = {'left-2_14_23_I_75_exit_265_1_C.MP4': (0, 999), 'right-2_14_23_I_75_exit_265_4.MP4': (30, 999),
                       'left-4_26_23_I_4_at_MLK2.MP4': (20, 999), 'left-4_26_23_I_4_at_MLK4.MP4': (50, 999), 
                       'left-4_26_23_I_4_at_MLK6.MP4': (0, 30), 'left-2_14_23_I_75_exit_265_3_C.MP4': (0, 30), 
                       'left-4_26_23_I_4_at_MLK8.MP4': (0, 40), 'right-4_26_23_I_4_at_MLK9.MP4': (0, 999), 
                       'left-4_26_23_I_4_at_MLK10.MP4': (0, 999), 'left-4_26_23_I_4_at_MLK12.MP4': (0, 30)}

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
                    'right-upstream_300_East_10_IRX(2).MP4', 'right-upstream_300_East_10_IRX.MP4',
                    # the following downstream videos need to be recognized as indicating incidents causing they captured the incident scene
                    'left-downstream_300_West_10_IRX(1).MP4', 'left-downstream_300_West_10_IRX(2).MP4', 
                    'left-downstream_300_West_10_IRX(3).MP4', 'left-downstream_300_West_10_IRX.MP4', 
                    'right-downstream_300_East_10_IRX(1).MP4', 'right-downstream_300_East_10_IRX(2).MP4', 
                    'right-downstream_300_East_10_IRX(3).MP4', 'right-downstream_300_East_10_IRX.MP4']

noIncidentVideos = ['left-2_14_23_I_75_exit_265_5.mp4', 'left-5_31_22_Road_Ranger_3.MP4',
                     'left-Dual_Controller_Test_3_8_23_I_4_ramp_to_I_75_N1.MP4', 'left-Dual_Controller_Test_3_8_23_I_75_N1.MP4',
                     'left-Uncongested_conditions_videos1.MP4', 'right-2_14_23_I_75_exit_265_2.MP4',
                     'right-2_14_23_I_75_exit_265_6.MP4', 'right-4_26_23_I_4_at_MLK1.MP4',
                     'right-4_26_23_I_4_at_MLK3.MP4', 'right-4_26_23_I_4_at_MLK5.MP4', 
                     'right-4_26_23_I_4_at_MLK7.MP4', 'right-Congested_conditions_Videos.MP4',
                     'right-Dual_Controller_Test_3_8_23_I_4_ramp_to_I_75_N2.MP4']


trainVideos = ['left-2_14_23_I_75_exit_265_1_C.MP4', 'right-2_14_23_I_75_exit_265_4.MP4',
                    'right-4_20_22_Road_Ranger_Incident_2_1_C.MP4', 'right-4_20_22_Road_Ranger_Incident_2_2_C.MP4', 
                    'left-4_26_23_I_4_at_MLK2.MP4', 'left-4_26_23_I_4_at_MLK4.MP4', 
                    'left-4_26_23_I_4_at_MLK6.MP4', 'right-8_24_22_I_75_incidentUpstream1_C.MP4', 
                    'left-8_24_22_I_75_incidentUpstream3_C.MP4', 'left-9_19_22_Bearss_Ave_I_275_S_Ramp1_C.MP4', 
                    'left-2_14_23_I_75_exit_265_3_C.MP4', 'left-4_20_22_Road_Ranger_Incident_2_3.MP4', 
                    'left-4_20_22_Road_Ranger_Incident_2_4.MP4', 'left-4_26_23_I_4_at_MLK8.MP4', 
                    'right-4_26_23_I_4_at_MLK9.MP4', 'left-4_26_23_I_4_at_MLK10.MP4', 
                    'left-4_26_23_I_4_at_MLK12.MP4', 'right-8_24_22_I_75_incidentDownstream1.MP4',
                    'left-2_14_23_I_75_exit_265_5.mp4', 'left-5_31_22_Road_Ranger_3.MP4',
                    'left-Dual_Controller_Test_3_8_23_I_4_ramp_to_I_75_N1.MP4', 'left-Dual_Controller_Test_3_8_23_I_75_N1.MP4',
                    'left-Uncongested_conditions_videos1.MP4', 'right-2_14_23_I_75_exit_265_2.MP4',
                    'right-2_14_23_I_75_exit_265_6.MP4', 'right-4_26_23_I_4_at_MLK1.MP4',
                    'right-4_26_23_I_4_at_MLK3.MP4', 'right-4_26_23_I_4_at_MLK5.MP4',
                    'left-downstream_300_West_10_IRX(1).MP4', 'left-downstream_300_West_10_IRX(2).MP4',
                    'left-upstream_300_West_10_IRX(1).MP4', 'left-upstream_300_West_10_IRX(2).MP4', 
                    'right-downstream_300_East_10_IRX(1).MP4', 'right-downstream_300_East_10_IRX(2).MP4',
                    'right-upstream_300_East_10_(3).MP4', 'right-upstream_300_East_10_IRX(1).MP4']
                    # 'right-9_19_22_Bearss_Ave_I_275_S_Ramp4.MP4']

testVideos = ['right-8_24_22_I_75_incidentUpstream4.MP4', 'right-8_24_22_I_75_incidentUpstream5.MP4',
              'left-9_19_22_Bearss_Ave_I_275_S_Ramp2.MP4',
              'right-4_26_23_I_4_at_MLK7.MP4', 'right-Congested_conditions_Videos.MP4',
              'right-Dual_Controller_Test_3_8_23_I_4_ramp_to_I_75_N2.MP4']

validationVideos = ['left-downstream_300_West_10_IRX(3).MP4', 'left-downstream_300_West_10_IRX.MP4', 
                    'left-upstream_300_West_10_IRX(3).MP4', 'left-upstream_300_West_10_IRX.MP4', 
                    'right-downstream_300_East_10_IRX(3).MP4', 'right-downstream_300_East_10_IRX.MP4', 
                    'right-upstream_300_East_10_IRX(2).MP4', 'right-upstream_300_East_10_IRX.MP4']

incidentVideoDurations = {'left-2_14_23_I_75_exit_265_1_C.MP4': 56.64, 'right-2_14_23_I_75_exit_265_4.MP4': 110.16, 
                          'right-4_20_22_Road_Ranger_Incident_2_1_C.MP4': 60.16, 'right-4_20_22_Road_Ranger_Incident_2_2_C.MP4': 77.88, 
                          'left-4_26_23_I_4_at_MLK2.MP4': 118.24, 'left-4_26_23_I_4_at_MLK4.MP4': 135.56, 
                          'left-4_26_23_I_4_at_MLK6.MP4': 143.32, 'right-8_24_22_I_75_incidentUpstream1_C.MP4': 99.0, 
                          'left-8_24_22_I_75_incidentUpstream3_C.MP4': 96.88, 'left-9_19_22_Bearss_Ave_I_275_S_Ramp1_C.MP4': 60.04, 
                          'left-2_14_23_I_75_exit_265_3_C.MP4': 43.32, 'left-4_20_22_Road_Ranger_Incident_2_3.MP4': 33.16, 
                          'left-4_20_22_Road_Ranger_Incident_2_4.MP4': 44.92, 'left-4_26_23_I_4_at_MLK8.MP4': 136.48, 
                          'right-4_26_23_I_4_at_MLK9.MP4': 120.08, 'left-4_26_23_I_4_at_MLK10.MP4': 69.32, 
                          'left-4_26_23_I_4_at_MLK12.MP4': 80.76, 'right-8_24_22_I_75_incidentDownstream1.MP4': 26.84, 
                          'right-8_24_22_I_75_incidentUpstream4.MP4': 100.08, 'right-8_24_22_I_75_incidentUpstream5.MP4': 93.48, 
                          'left-9_19_22_Bearss_Ave_I_275_S_Ramp2.MP4': 63.16, 'right-9_19_22_Bearss_Ave_I_275_S_Ramp4.MP4': 39.36, 
                          'left-upstream_300_West_10_IRX(1).MP4': 136.28, 'left-upstream_300_West_10_IRX(2).MP4': 136.16, 
                          'left-upstream_300_West_10_IRX(3).MP4': 136.32, 'left-upstream_300_West_10_IRX.MP4': 103.72, 
                          'right-upstream_300_East_10_(3).MP4': 122.28, 'right-upstream_300_East_10_IRX(1).MP4': 129.92, 
                          'right-upstream_300_East_10_IRX(2).MP4': 132.08, 'right-upstream_300_East_10_IRX.MP4': 101.96, 
                            'left-downstream_300_West_10_IRX(1).MP4': 119.2, 'left-downstream_300_West_10_IRX(2).MP4': 119.32, 
                            'left-downstream_300_West_10_IRX(3).MP4': 120.24, 'left-downstream_300_West_10_IRX.MP4': 120.64, 
                            'right-downstream_300_East_10_IRX(1).MP4': 115.8, 'right-downstream_300_East_10_IRX(2).MP4': 126.56, 
                            'right-downstream_300_East_10_IRX(3).MP4': 119.96, 'right-downstream_300_East_10_IRX.MP4': 122.24}

noIncidentVideoDurations = {'left-2_14_23_I_75_exit_265_5.mp4': 89.12, 'left-5_31_22_Road_Ranger_3.MP4': 86.04, 
                            'left-Dual_Controller_Test_3_8_23_I_4_ramp_to_I_75_N1.MP4': 49.2, 'left-Dual_Controller_Test_3_8_23_I_75_N1.MP4': 70.88, 
                            'left-Uncongested_conditions_videos1.MP4': 42.72, 'right-2_14_23_I_75_exit_265_2.MP4': 64.4, 
                            'right-2_14_23_I_75_exit_265_6.MP4': 70.28, 'right-4_26_23_I_4_at_MLK1.MP4': 121.2, 
                            'right-4_26_23_I_4_at_MLK3.MP4': 131.84, 'right-4_26_23_I_4_at_MLK5.MP4': 142.64, 
                            'right-4_26_23_I_4_at_MLK7.MP4': 114.4, 'right-Congested_conditions_Videos.MP4': 32.84, 
                            'right-Dual_Controller_Test_3_8_23_I_4_ramp_to_I_75_N2.MP4': 82.0}

print("Number of incident Videos: {}".format(len(incidentVideos)))
print("Number of incidentTimePeriodWITHDirection: {}".format(len(incidentTimePeriodWITHDirection)))
print("Number of non-incident Videos: {}".format(len(noIncidentVideos)))
print("Number of training Videos: {}".format(len(trainVideos)))
print("Number of test Videos: {}".format(len(testVideos)))
print("\n")

# # Get the video duration time
# def get_video_duration(filename):
#   cap = cv.VideoCapture(filename)
#   if cap.isOpened():
#     rate = cap.get(5)
#     frame_num =cap.get(7)
#     duration = frame_num/rate
#     return duration
#   return -1
# # Calculate video durations
# incidentVideoDurations = {}
# noIncidentVideoDurations = {}
# print(f"processing incident video durations...")
# for i in range(len(incidentVideos)):
#     finalPath = os.path.join(videoFolder, incidentVideos[i])
#     incidentVideoDurations[incidentVideos[i]] = get_video_duration(finalPath)
# print(f"processing non-incident video durations...")
# for i in range(len(noIncidentVideos)):
#     finalPath = os.path.join(videoFolder, noIncidentVideos[i])
#     noIncidentVideoDurations[noIncidentVideos[i]] = get_video_duration(finalPath)
# print(incidentVideoDurations)
# print(noIncidentVideoDurations)


# # Function to count incidents and noincidents in a dataset
# def count_incidents(dataset, incident_videos, noincident_videos):
#     incident_count = len([video for video in dataset if video in incident_videos])
#     noincident_count = len([video for video in dataset if video in noincident_videos])
#     return incident_count, noincident_count
# # Count for each dataset
# train_incident, train_noincident = count_incidents(trainVideos, incidentVideos, noIncidentVideos)
# test_incident, test_noincident = count_incidents(testVideos, incidentVideos, noIncidentVideos)
# validation_incident, validation_noincident = count_incidents(validationVideos, incidentVideos, noIncidentVideos)
# # Print results
# print(f"Train set: {train_incident} incident, {train_noincident} noincident")
# print(f"Test set: {test_incident} incident, {test_noincident} noincident")
# print(f"Validation set: {validation_incident} incident, {validation_noincident} noincident")

# sys.exit(0)

##### Selected videos
# trainVideos = ['left-2_14_23_I_75_exit_265_1_C.MP4', 'right-2_14_23_I_75_exit_265_4.MP4',
#                     'right-4_20_22_Road_Ranger_Incident_2_1_C.MP4', 'right-4_20_22_Road_Ranger_Incident_2_2_C.MP4', 
#                     'left-4_26_23_I_4_at_MLK2.MP4', 
#                     'left-4_26_23_I_4_at_MLK6.MP4', 'right-8_24_22_I_75_incidentUpstream1_C.MP4', 
#                     'left-8_24_22_I_75_incidentUpstream3_C.MP4', 'left-9_19_22_Bearss_Ave_I_275_S_Ramp1_C.MP4', 
#                     'left-2_14_23_I_75_exit_265_3_C.MP4', 
#                     'left-4_20_22_Road_Ranger_Incident_2_4.MP4', 'left-4_26_23_I_4_at_MLK8.MP4', 
#                     'left-4_26_23_I_4_at_MLK10.MP4', 
#                     'left-4_26_23_I_4_at_MLK12.MP4', 'right-8_24_22_I_75_incidentDownstream1.MP4', 
#                     'right-8_24_22_I_75_incidentUpstream4.MP4', 'right-8_24_22_I_75_incidentUpstream5.MP4', 
#                     'left-9_19_22_Bearss_Ave_I_275_S_Ramp2.MP4',
#                     # No-incident Videos
#                     'left-2_14_23_I_75_exit_265_5.mp4', 'left-5_31_22_Road_Ranger_3.MP4',
#                      'left-Dual_Controller_Test_3_8_23_I_4_ramp_to_I_75_N1.MP4', 'left-Dual_Controller_Test_3_8_23_I_75_N1.MP4',
#                      'left-Uncongested_conditions_videos1.MP4', 'right-2_14_23_I_75_exit_265_2.MP4',
#                      'right-2_14_23_I_75_exit_265_6.MP4', 'right-4_26_23_I_4_at_MLK1.MP4',
#                      'right-4_26_23_I_4_at_MLK5.MP4', 
#                      'right-Congested_conditions_Videos.MP4'
#                      ]

# testVideos = ['right-4_26_23_I_4_at_MLK9.MP4', 'left-4_26_23_I_4_at_MLK4.MP4', 'left-4_20_22_Road_Ranger_Incident_2_3.MP4', 
#               # No-incident Videos
#               'right-4_26_23_I_4_at_MLK3.MP4', 'right-Dual_Controller_Test_3_8_23_I_4_ramp_to_I_75_N2.MP4', 'right-4_26_23_I_4_at_MLK7.MP4']

# videoFiles = {'train': trainVideos, 'test': testVideos, 'validation': validationVideos}

# videoFiles = {'validation': ['right-upstream_300_East_10_IRX.MP4', 'left-Uncongested_conditions_videos1.MP4']}
# trajectory_len_list = [75]

videoFiles = os.listdir(videoFolder)
if('.DS_Store' in videoFiles):
    videoFiles.remove('.DS_Store')


for trajectory_len in trajectory_len_list:
    print("Processing trajectory length with: %d" % trajectory_len)
    middleFilePathOri = middleFilePathPrimary + 'slidingWin_' + str(slidingWindow_frame) + '_trajectoryLen_' + str(trajectory_len) + '\\'
    datasetFilePathOri = datasetFilePathPrimary + 'slidingWin_' + str(slidingWindow_frame) + '_trajectoryLen_' + str(trajectory_len) + '\\'
    os.makedirs(middleFilePathOri, exist_ok=True)
    os.makedirs(datasetFilePathOri, exist_ok=True)
    figIdx = 0
    txtResDf = pd.DataFrame(columns=['path', 'incidentFlag'])
    # for key, value in videoFiles.items():
    #     print('Processing %s dataset first...\n' % key)
    #     middleFilePathPre = middleFilePathOri + key + '\\'
    #     datasetFilePath = datasetFilePathOri + key + '\\'
    #     os.makedirs(middleFilePathPre, exist_ok=True)
    #     os.makedirs(datasetFilePath, exist_ok=True)
    for idx in range(0, len(videoFiles)):
        middleFilePathPre = middleFilePathOri
        datasetFilePath = datasetFilePathOri
        # txtResDf = pd.DataFrame(columns=['path', 'incidentFlag'])
        # figIdx = 0
        videoFigIdx = 0
        incidentFlag = 0

        original_filename = videoFiles[idx]
        
        background_direction = original_filename.split('-')[0]
    
        original_filename_split = original_filename.split('.')[0]
        print("Going to process filename: %s with background direction of: %s" % (original_filename_split, background_direction))
        # original_filename = '2_14_23_I_75_exit_265_3_C'
        original_coordinates_filename = original_filename_split + '_original'
        formatted_coordinates_filename = original_filename_split + '_formatted'
        speed_background = 2.40 # pixels/frame at 10m/h
        
        # num_of_lanes = 4
        # east_features_filename = original_filename + '_Near_features'
        # west_features_filename = original_filename + '_Far_features'
        video_path = os.path.join(videoFolder, original_filename)
        video_width = 640
        video_height = 512
        
        print('Making middle files folder...')
        middleFilePath = middleFilePathPre + original_filename_split + "\\"
        os.makedirs(middleFilePath, exist_ok=True)
        # create folders to save figures inside
        os.makedirs(datasetFilePath + "gray/", exist_ok=True)
        os.makedirs(datasetFilePath + "black/", exist_ok=True)
        os.makedirs(datasetFilePath + "RGB/", exist_ok=True)
        
        
        
        # 1. get coordinates using yolov4 algorithm
        
        # path of of the test video
        # new_path = path + 'videos/'
        # for file in os.listdir(new_path):
            # if original_filename in file: 
        if darknetFlag:
            command = "darknet.exe detector demo data/obj.data cfg/yolov4-custom.cfg backup/yolov4-custom_final.weights "+ video_path + " -ext_output > " + middleFilePath + original_coordinates_filename + ".txt"
            final_command = 'cmd /c ' + command
            # print(file)
            print(final_command)
            os.system(str(final_command))
            
            # Give the command some time to finish
            time.sleep(3)
            print('Darknet is finished!')
            
            # 2. convert those original coordinates to the format we want
            
            # inFile  = open(path + "original_cord/" + original_coordinates_filename + '.txt', 'r');
            # outFile = open(path + "formatted_cord/" + formatted_coordinates_filename + '.txt', 'w');
            # input("\nPlease check the original coordinates file. If there is a 'Stream closed' follow a 'vheicles: ', just delete it. \n")
            
            inFile  = open(middleFilePath + original_coordinates_filename + '.txt', 'r')
            outFile = open(middleFilePath + formatted_coordinates_filename + '.txt', 'w')
            
            frame = 0
            counter = 0
            outFile.write('frame,x,y,width,height' + "\n")
            buffer = ""  # 初始化缓冲区

            for line in inFile:
                if line[0] == 'F':
                    frame += 1
                
                if line[0:8] == "vehicle:" and len(line)>60:
                    # print(line)
                    # print('\n')
                    tempStr = line.split('%')[0]
                    tempNum = int(tempStr.split(' ')[1])
                    # print("tempNum is: %d" % tempNum)
                    # sys.exit(0)
                    
                    if(tempNum>=90):
                        result1 = re.search('left_x:(.*?)top_y:', line)
                        result2 = re.search('top_y:(.*?)width:', line)
                        result3 = re.search('width:(.*?)height:', line)
                        result4 = line[(line.index("height:")+7):len(line)-2]
                    
                        newLine =str(frame) + ", " + str(int(result1.group(1))) + ", " + str(int(result2.group(1))) + ", " + str(int(result3.group(1))) + ", " + str(int(result4)) + "\n"
                        outFile.write(newLine)
                        counter += 1
            
            
            #close file
            outFile.close()
            inFile.close()
            print(counter)
        
        # # Copy both input and output files to the 'bailiRes' folder
        # copy(path + "original_cord/" + original_coordinates_filename + '.txt', middleFilePath)
        # copy(path + "formatted_cord/" + formatted_coordinates_filename + '.txt', middleFilePath)
        
        
        # 3. retrieve spatial temporal fatures of the trajectories
        
        # read data

        if darknetFlag:
            file_path = middleFilePath + formatted_coordinates_filename + '.txt'
        else:
            file_path = darknetResPath + formatted_coordinates_filename + '.txt'
            # file_path = middleFilePath + formatted_coordinates_filename + '.txt'
        
        df = pd.read_csv(file_path)
        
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
        
        trajectories = []
        
        data_east_count = []
        data_east_v_median = []
        data_east_v_max = []
        data_east_v_sd = []
        
        data_west_count = []
        data_west_v_median = []
        data_west_v_max = []
        data_west_v_sd = []
        
        v_east, v_west = [], []
        
        # added by Keerthana
        total_count = []
        avg_median_speed = []
        
        
        middleFilePathDetailed = middleFilePath + 'detectInterval_' + str(detect_interval) + '-trajLen_' + str(trajectory_len) + '\\'
        print("Improving middle folder: %s" % middleFilePathDetailed)
        os.makedirs(middleFilePathDetailed, exist_ok=True)
        middleFilePathCSV = middleFilePathDetailed + 'csv\\'
        middleFilePathRGB = middleFilePathDetailed + 'RGB\\'
        middleFilePathBLACK = middleFilePathDetailed + 'black\\'
        middleFilePathGRAY = middleFilePathDetailed + 'gray\\'
        os.makedirs(middleFilePathCSV, exist_ok=True)
        os.makedirs(middleFilePathRGB, exist_ok=True)
        os.makedirs(middleFilePathBLACK, exist_ok=True)
        os.makedirs(middleFilePathGRAY, exist_ok=True)
        
        print("going to process the video...")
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
        
                # put the frame index on the frame
                cv.putText(img,str(round(frame_idx)),
                            (50,50),
                            cv.FONT_HERSHEY_SIMPLEX, 1,
                            (255,0,255),2)
        
                total_count.append(len(trajectories))

                if(frame_idx >= (delaySeconds*video_frame)):
                    # Calculate optical flow for a sparse feature set using the iterative Lucas-Kanade Method
                    if len(trajectories) > 0:
                        img0, img1 = prev_gray, frame_gray
                        p0 = np.float32([trajectory[-1] for trajectory in trajectories]).reshape(-1, 1, 2)
                        p1, _st, _err = cv.calcOpticalFlowPyrLK(img0, img1, p0, None, **lk_params)
                        p0r, _st, _err = cv.calcOpticalFlowPyrLK(img1, img0, p1, None, **lk_params)
                        d = abs(p0-p0r).reshape(-1, 2).max(-1)
                        good = d < 2
            
                        new_trajectories = []
            
                        # Get all the trajectories
                        for trajectory, (x, y), good_flag in zip(trajectories, p1.reshape(-1, 2), good):
                            if not good_flag:
                                continue
                            trajectory.append((x, y))
                            if len(trajectory) > trajectory_len:
                                del trajectory[0]
                            new_trajectories.append(trajectory)
                            # Newest detected point
                            cv.circle(img, (int(x), int(y)), 8, (0, 0, 255), -1)
            
                        trajectories = new_trajectories
            
            
                    # Update interval - When to update and detect new features
                    if ((frame_idx-delaySeconds*video_frame) % detect_interval == 0):
                        if frame_idx in df.index: # if there are objects detected
            
                            bb_potential = df.loc[frame_idx].to_numpy()
                            #print(len(bb_potential))
                            #print(bb_potential)
                            if len(bb_potential.shape) == 1: # only one object detected
                                x,y,w,h = bb_potential[0],bb_potential[1],bb_potential[2],bb_potential[3]
                                cv.rectangle(img,(x,y),(x+w,y+h),(0,255,0),2)
            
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
                                for x,y,w,h in bb_potential:
                                    if x+y+w+h >= 1:
                                        cv.rectangle(img,(x,y),(x+w,y+h),(0,255,0),2)
            
            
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
                        
                        # Determine whether this time step locates in the incident happending period.
                        if (original_filename in incidentTimePeriodWITHDirection):
                            incidentStartTime = incidentTimePeriodWITHDirection[original_filename][0]
                            incidentEndTime = incidentTimePeriodWITHDirection[original_filename][1]
                            if (math.floor((frame_idx-trajectory_len) / video_frame) >= incidentEndTime) or \
                            (math.ceil((frame_idx) / video_frame) <= incidentStartTime):
                                incidentFlag = 0
                            else:
                                incidentFlag = 2
                        elif(original_filename in congestionTimePeriodWITHDirection):
                            incidentStartTime = congestionTimePeriodWITHDirection[original_filename][0]
                            incidentEndTime = congestionTimePeriodWITHDirection[original_filename][1]
                            if (math.floor((frame_idx-trajectory_len) / video_frame) >= incidentEndTime) or \
                            (math.ceil((frame_idx) / video_frame) <= incidentStartTime):
                                incidentFlag = 0
                            else:
                                incidentFlag = 1
                        else:
                            incidentFlag = 0
                        # print("incidentFlag of %d s is %d" % (math.floor((frame_idx-detect_interval-trajectory_len) / video_frame), incidentFlag))
                        # print("incidentFlag of %d s is %d" % (math.floor((frame_idx-detect_interval) / video_frame), incidentFlag))
                        # print("The section is: %d to %d" % (incidentTimePeriodWITHDirection[original_filename][0], incidentTimePeriodWITHDirection[original_filename][1]))
                    
                        trajectories_df = pd.DataFrame(trajectories)
                        trajectories_df.to_csv(middleFilePathCSV + "second_%d_figNum_%d.csv" % ((frame_idx)/video_frame, videoFigIdx))
                        # Begin to draw the figure
                        # plt.figure(figsize=((640+speed_background*detect_interval)/100, 5.12))
                        selectedTrajectories = []
                        for trajectory in trajectories:
                            x = []
                            y = []
                            count = 0
                            # if len(trajectory) >=2:
                            #     # Drop the trajectories with the car moving from right to left, that move to west
                            #     if (background_direction == "left") and (trajectory[-1][0] - trajectory[0][0] + abs(speed_background) * (len(trajectory)-1) < 0):
                            #         continue
                            #     if (background_direction == "right") and (trajectory[-1][0] - trajectory[0][0] - abs(speed_background) * (len(trajectory)-1) < 0):
                            #         continue
                            #     # Compensate the drone's movement
                            #     for point in trajectory:
                            #         if background_direction == "left":
                            #             x.append(point[0]+speed_background*count)
                            #         else:
                            #             x.append(point[0]-speed_background*count)
                            #         y.append(point[1])
                            #         count+=1
                            # if(len(x)>0):
                            #     selectedTrajectories.append([x, y])
                            if len(trajectory) >=0:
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
                        if(len(selectedTrajectories)>0):
                            saveFigNameRGB = middleFilePathRGB + "second_%d_figNum_%d_incident_%d.png" % ((frame_idx)/video_frame, videoFigIdx, incidentFlag)
                            saveFigNameBLACK = middleFilePathBLACK + "second_%d_figNum_%d_black_incident_%d.png" % ((frame_idx)/video_frame, videoFigIdx, incidentFlag)
                            saveFigNameGray = middleFilePathGRAY + "second_%d_figNum_%d_grayed_incident_%d.png" % ((frame_idx)/video_frame, videoFigIdx, incidentFlag)
                            saveDatasetName = datasetFilePath + str(figIdx) + '.png'
                            saveGrayFigName = datasetFilePath + "gray/" + str(figIdx) + '.png'
                            saveRGBFigName = datasetFilePath + "RGB/" + str(figIdx) + '.png'
                            saveBLACKFigName = datasetFilePath + "black/" + str(figIdx) + '.png'
                            txtResDf.loc[figIdx, 'path'] = saveDatasetName
                            txtResDf.loc[figIdx, 'incidentFlag'] = incidentFlag
                            # draw RGB figure
                            # fig = plt.figure(figsize=(4, 4))
                            fig, ax = plt.subplots(figsize=(4, 4))
                            for drawTrajectory in selectedTrajectories:
                                # plt.plot(drawTrajectory[0], drawTrajectory[1], color='black', linewidth=4)
                                ax.plot(drawTrajectory[0], drawTrajectory[1], linewidth=4)
                            # Scale the generated figure
                            if background_direction == "left":
                                ax.set_xlim([0, 640+speed_background*detect_interval])
                            else:
                                ax.set_xlim([-speed_background*detect_interval, 640])
                            ax.set_ylim([0, 512])
                            # invert y axis
                            ax.invert_yaxis()
                            ax.axis('off')
                            plt.savefig(saveFigNameRGB, dpi=14)
                            plt.savefig(saveRGBFigName, dpi=14)
                            plt.close(fig)
                            # plt.show()

                            # draw black lines figure
                            # fig = plt.figure(figsize=(4, 4))
                            fig, ax = plt.subplots(figsize=(4, 4))
                            for drawTrajectory in selectedTrajectories:
                                ax.plot(drawTrajectory[0], drawTrajectory[1], color='black', linewidth=4)
                            # Scale the generated figure
                            if background_direction == "left":
                                ax.set_xlim([0, 640+speed_background*detect_interval])
                            else:
                                ax.set_xlim([-speed_background*detect_interval, 640])
                            ax.set_ylim([0, 512])
                            # invert y axis
                            ax.invert_yaxis()
                            ax.axis('off')
                            plt.savefig(saveFigNameBLACK, dpi=14)
                            plt.savefig(saveBLACKFigName, dpi=14)
                            plt.close(fig)

                            # Convert the figure to grayed figure & Save gray figures to the dataset
                            # 打开图像并转换为灰度
                            image = Image.open(saveBLACKFigName).convert("L")
                            # 反转黑白颜色
                            inverted_image = ImageOps.invert(image)
                            # 保存为 8 位灰度图像
                            inverted_image.save(saveFigNameGray, format="PNG")
                            inverted_image.save(saveGrayFigName, format="PNG")
                            # 关闭原始图像
                            image.close()
                            # Increase the count of whole figures
                            figIdx += 1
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
                print("end of %d video of %s" % (idx, original_filename))
                break
        
        cap.release()
        cv.destroyAllWindows()
        # end of trajectory detection
        print(f'##################### Finnished processing {idx} of {len(videoFiles)} ##################')
        # time.sleep(1)
    
    print('Saving the Final Table!')
    txtResDf.to_csv(datasetFilePath + 'dataset.csv', index=False, header=False)
    # print('All %s Videos are Finished!\n' % key)

    print(f"number of figures: {figIdx}")
    print(f"==============Processed trajectory length with: {trajectory_len/video_frame:.2f}====================\n")

# sys.exit(0)








