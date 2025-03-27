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

videoFolder = 'C:/yoloV4/thermal_90_degrees_phase1/darknet/test_videos/Test/videos/baili_new_dataset_new_added/trajLen_20/'

# Get the video duration time
def get_video_duration(filename):
  cap = cv.VideoCapture(filename)
  if cap.isOpened():
    rate = cap.get(5)
    frame_num =cap.get(7)
    duration = frame_num/rate
    return duration
  return -1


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


videoFiles = os.listdir(videoFolder)
if('.DS_Store' in videoFiles):
    videoFiles.remove('.DS_Store')

# Calculate video durations
incidentVideoDurations = {}
noIncidentVideoDurations = {}
print(f"processing incident video durations...")
total_duration = 0
for videoFile in videoFiles:
   videoPath = os.path.join(videoFolder, videoFile)
   videoDuration = get_video_duration(videoPath)
   total_duration += videoDuration
   print(f"{videoFile} duration: {videoDuration}s")
print(f"Total duration time: {total_duration/60.0}min")

