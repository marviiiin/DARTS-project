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
darknetResPath = os.path.join(filePath, "bailiRes", "darknetRes", "original")
formattedResPath = os.path.join(filePath, "bailiRes", "darknetRes", "formatted")
os.makedirs(formattedResPath, exist_ok=True)


videoFiles = os.listdir(darknetResPath)
if('.DS_Store' in videoFiles):
    videoFiles.remove('.DS_Store')
    
for original_filename in videoFiles:
    background_direction = original_filename.split('-')[0]
    formatted_filename = original_filename.replace("original", "formatted")
    print("Going to process %s with background direction of: %s\n\n" % (original_filename, background_direction))
    # original_filename = '2_14_23_I_75_exit_265_3_C_original.txt'
    speed_background = 2.40 # pixels/frame at 10m/h
    
    # 2. convert those original coordinates to the format we want
    
    # inFile  = open(path + "original_cord/" + original_coordinates_filename + '.txt', 'r');
    # outFile = open(path + "formatted_cord/" + formatted_coordinates_filename + '.txt', 'w');
    # input("\nPlease check the original coordinates file. If there is a 'Stream closed' follow a 'vheicles: ', just delete it. \n")
    
    inFile  = open(os.path.join(darknetResPath, original_filename), 'r')
    outFile = open(os.path.join(formattedResPath, formatted_filename), 'w')
    
    frame = 0
    counter = 0
    outFile.write('frame,x,y,width,height' + "\n")
    for line in inFile:
        if line[0] == 'F':
            frame += 1
        
        if line[0:8] == "vehicle:":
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
    
    print("Done with the video: %s" % original_filename)
    time.sleep(2)


    