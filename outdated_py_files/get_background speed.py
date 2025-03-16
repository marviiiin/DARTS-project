# -*- coding: utf-8 -*-
"""
Created on Sun Jul 18 20:31:36 2021

@author: hualongtang
"""





""" estimate the background speed"""

import cv2 as cv
print(1)
import time
import numpy as np
import math
print(2)
import pandas as pd
import matplotlib.pyplot as plt
print(3)



file_name = 'C:/Users/keerthana/Desktop/anomoly detection/I-275_300_5MPH_TA_RGB_con.mp4'

cap = cv.VideoCapture(file_name) 

frame_wid = int(cap.get(cv.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))
frame_fps = cap.get(cv.CAP_PROP_FPS) 
frame_count = cap.get(cv.CAP_PROP_FRAME_COUNT ) # total number of frames

print(frame_count)
print(frame_wid, frame_height)
 

return_coordi = [] 
# mouse click in the picture to get the pixel coordinates 
def on_EVENT_LBUTTONDOWN(event, x, y, flags, param):
    if event == cv.EVENT_LBUTTONDOWN:
        xy = "%d,%d" % (x, y)
        a.append(x)
        b.append(y)
        cv.circle(img, (x, y), 2, (0, 0, 255), thickness=-1)
        cv.putText(img, xy, (x, y-10), cv.FONT_HERSHEY_PLAIN,
                    1.0, (0, 255, 0), thickness=1)

    
        cv.imshow("frame", img)

        print(x,y)
        
        global return_coordi
        return_coordi.append([x,y])
 
 

lk_params = dict(winSize  = (15, 15),
                maxLevel = 2,
                criteria = (cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 10, 0.03))



trajectory_len = 30
detect_interval = 1
trajectories = []
speed_mean = []

while(1):
    
    # start time to calculate FPS
    # start = time.time()
    
    suc, frame = cap.read()
    frame_gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    img = frame.copy()

    # index of frame 
    frame_idx = cap.get(cv.CAP_PROP_POS_FRAMES)

    # draw on the frame
    cv.putText(img,str(round(frame_idx)),
                (50,50),
                cv.FONT_HERSHEY_SIMPLEX, 1,
                (255,0,255),2)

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
            # Newest detected point
            cv.circle(img, (int(x), int(y)), 5, (0, 0, 255), -1)

        trajectories = new_trajectories
        
        
        

        # Draw all the trajectories
        cv.polylines(img, [np.int32(trajectory) for trajectory in trajectories], \
                      False, (200, 255, 0), 2)
            
    
            
            
    # speed calculation (pixel/frame)
    if frame_idx % 5 == 0:
        v_back= []
        for traj in trajectories:
            if len(traj) >=2:
          
                v_back.append((traj[-1][0]-traj[0][0])/(len(traj)-1)) # speed on x 
    
        if v_back:
            v_mean = np.array(v_back).mean()

            
            cv.putText(img, 'V-back mean V: %.2f' % v_mean, (420, 50), \
                cv.FONT_HERSHEY_PLAIN, 3, (0,255,0), 3)

            
         
            """save speed"""
            speed_mean.append(v_mean)
            
            
            

    # Update interval - When to update and detect new features
    if frame_idx % detect_interval == 0:
            
                
        for x_mouse, y_mouse in return_coordi:
            trajectories.append([(x_mouse, y_mouse)])
        
        print('coordi:')
        print(return_coordi)
        
        
        return_coordi=[]
        
        a = []
        b = []
        cv.namedWindow("frame")
        cv.setMouseCallback("frame", on_EVENT_LBUTTONDOWN)
        
       
            
    prev_gray = frame_gray

    # img = cv.resize(img, None, fx=0.5, fy=0.5)
    cv.imshow('frame', img)

    if cv.waitKey(0) & 0xFF == ord('q'):
        break    

  

    
cap.release()
cv.destroyAllWindows()
# out.release()


# plot
speed_mean = np.array(speed_mean)
result_plot = plt.hist(speed_mean, bins=20, color='c', edgecolor='k', alpha=1)
plt.axvline(speed_mean.mean(), color='k', linestyle='dashed', linewidth=1)
print ('Mean background v: %.2f' % speed_mean.mean())
         