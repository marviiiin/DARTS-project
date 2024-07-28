import pandas as pd
import numpy as np
import os, sys
import csv
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size'] = 12

full_path = os.path.dirname(os.path.realpath(__file__))
filePath = full_path + "/../"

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

allVideos = incidentVideos + noIncidentVideos
# allVideos = ['left-2_14_23_I_75_exit_265_5.mp4']
datasetPath = filePath + "bailiRes\\machineLearningRes\\originalDataset\\"
modelPath = filePath + "bailiRes\\machineLearningRes\\modelOutput\\"
resFile = filePath + "bailiRes\\machineLearningRes\\calAcc.csv"
newResFile = filePath + "bailiRes\\machineLearningRes\\calAccNew.csv"
incidentFlag = 0

# with open(resFile, 'w', newline='', encoding='utf-8') as resWriter:
#     writer = csv.writer(resWriter)
#     writer.writerow(['videoName', 'accuracy', 'incidentOccured'])
#     for videoFile in allVideos:
#         videoName = videoFile.split('.')[0]
#         print("Processing video: %s" % videoName)
#         if(videoFile in incidentVideos):
#             incidentFlag = 1
#         else:
#             incidentFlag = 0
#         modelDf = pd.read_csv(modelPath + videoName + '_pred.csv')
#         realDf = pd.read_csv(datasetPath + videoName + '_real.csv')
#         mergedDf = pd.merge(modelDf, realDf, on='id', how='inner')
#         realList = mergedDf['ifPositive'].values
#         predList = mergedDf['tested_positive'].values
#         predCorrect = (predList == realList).sum()
#         acc = predCorrect / len(predList) * 100
#         writer.writerow([videoName, str(acc), str(incidentFlag)])

criterionList = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
criterionResList = []
for testCriterion in criterionList:
    with open(newResFile, 'w', newline='', encoding='utf-8') as resWriter:
        writer = csv.writer(resWriter)
        writer.writerow(['videoName', 'judgeRes', 'incidentOccured'])
        for videoFile in allVideos:
            videoName = videoFile.split('.')[0]
            # print("Processing video: %s" % videoName)
            if(videoFile in incidentVideos):
                incidentFlag = 1
            else:
                incidentFlag = 0
            modelDf = pd.read_csv(modelPath + videoName + '_pred.csv')
            # realDf = pd.read_csv(datasetPath + videoName + '_real.csv')
            # mergedDf = pd.merge(modelDf, realDf, on='id', how='inner')
            # realList = mergedDf['ifPositive'].values
            predList = modelDf['tested_positive'].values
            predTrueNum = np.sum(predList == 1)
            predTrueRatio = predTrueNum / len(predList.tolist())
            writer.writerow([videoName, '1' if predTrueRatio>=testCriterion else '0', str(incidentFlag)])

    resDf = pd.read_csv(newResFile)
    calACC = (resDf['judgeRes'].values == resDf['incidentOccured'].values).sum()
    calRatio = calACC/len(resDf['incidentOccured'].values.tolist())
    criterionResList.append(calRatio)
    print('The acc of critetion: ' + str(testCriterion) + ' is: ' + str(calRatio))

plt.figure(figsize=(6,4))
plt.plot(criterionList, criterionResList, 'o-')
plt.annotate('Max Accuracy: ' + str(round(criterionResList[2], 2)), xy=(0.3, criterionResList[2]), xytext=(0.15, 0.85),
            xycoords='data',
            arrowprops=dict(facecolor='black', arrowstyle = "->")
            )
plt.xlabel('Thresholds')
plt.ylabel('Accuracy')
plt.title('Accuracy distribution under different thresholds')
plt.savefig(os.path.join(full_path, 'AccFig.png'), dpi=300, bbox_inches='tight')
plt.show(block=False)
plt.pause(1)
plt.close()





