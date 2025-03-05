import pandas as pd
import numpy as np
import os, sys
import csv
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size'] = 12

current_path = os.path.dirname(os.path.realpath(__file__))
os.chdir(current_path)

incidentVideos = [# 'left-2_14_23_I_75_exit_265_1_C.MP4', 'right-2_14_23_I_75_exit_265_4.MP4',
                    'right-4_20_22_Road_Ranger_Incident_2_1_C.MP4', 'right-4_20_22_Road_Ranger_Incident_2_2_C.MP4', 
                    # 'left-4_26_23_I_4_at_MLK2.MP4', 'left-4_26_23_I_4_at_MLK4.MP4', 
                    # 'left-4_26_23_I_4_at_MLK6.MP4', 
                    'right-8_24_22_I_75_incidentUpstream1_C.MP4', 
                    'left-8_24_22_I_75_incidentUpstream3_C.MP4', 'left-9_19_22_Bearss_Ave_I_275_S_Ramp1_C.MP4', 
                    # 'left-2_14_23_I_75_exit_265_3_C.MP4', 
                    'left-4_20_22_Road_Ranger_Incident_2_3.MP4', 
                    'left-4_20_22_Road_Ranger_Incident_2_4.MP4', 
                    # 'left-4_26_23_I_4_at_MLK8.MP4', 'right-4_26_23_I_4_at_MLK9.MP4', 
                    # 'left-4_26_23_I_4_at_MLK10.MP4', 'left-4_26_23_I_4_at_MLK12.MP4', 
                    'right-8_24_22_I_75_incidentDownstream1.MP4', 
                    'right-8_24_22_I_75_incidentUpstream4.MP4', 'right-8_24_22_I_75_incidentUpstream5.MP4', 
                    'left-9_19_22_Bearss_Ave_I_275_S_Ramp2.MP4', 'right-9_19_22_Bearss_Ave_I_275_S_Ramp4.MP4',
                    'left-downstream_300_West_10_IRX(1).MP4', 'left-downstream_300_West_10_IRX(2).MP4', 
                    'left-downstream_300_West_10_IRX(3).MP4', 'left-downstream_300_West_10_IRX.MP4', 
                    'right-downstream_300_East_10_IRX(1).MP4', 'right-downstream_300_East_10_IRX(2).MP4', 
                    'right-downstream_300_East_10_IRX(3).MP4', 'right-downstream_300_East_10_IRX.MP4']

congestionVideos = ['left-2_14_23_I_75_exit_265_1_C.MP4', 'right-2_14_23_I_75_exit_265_4.MP4',
                    'left-4_26_23_I_4_at_MLK2.MP4', 'left-4_26_23_I_4_at_MLK4.MP4', 
                    'left-4_26_23_I_4_at_MLK6.MP4', 'left-2_14_23_I_75_exit_265_3_C.MP4', 
                    'left-4_26_23_I_4_at_MLK8.MP4', 'right-4_26_23_I_4_at_MLK9.MP4', 
                    'left-4_26_23_I_4_at_MLK10.MP4', 'left-4_26_23_I_4_at_MLK12.MP4']

noIncidentVideos = ['left-2_14_23_I_75_exit_265_5.mp4', 'left-5_31_22_Road_Ranger_3.MP4',
                     'left-Dual_Controller_Test_3_8_23_I_4_ramp_to_I_75_N1.MP4', 'left-Dual_Controller_Test_3_8_23_I_75_N1.MP4',
                     'left-Uncongested_conditions_videos1.MP4', 'right-2_14_23_I_75_exit_265_2.MP4',
                     'right-2_14_23_I_75_exit_265_6.MP4', 'right-4_26_23_I_4_at_MLK1.MP4',
                     'right-4_26_23_I_4_at_MLK3.MP4', 'right-4_26_23_I_4_at_MLK5.MP4', 
                     'right-4_26_23_I_4_at_MLK7.MP4', 'right-Congested_conditions_Videos.MP4',
                     'right-Dual_Controller_Test_3_8_23_I_4_ramp_to_I_75_N2.MP4',
                     'left-upstream_300_West_10_IRX(1).MP4', 'left-upstream_300_West_10_IRX(2).MP4', 
                    'left-upstream_300_West_10_IRX(3).MP4', 'left-upstream_300_West_10_IRX.MP4', 
                    'right-upstream_300_East_10_(3).MP4', 'right-upstream_300_East_10_IRX(1).MP4', 
                    'right-upstream_300_East_10_IRX(2).MP4', 'right-upstream_300_East_10_IRX.MP4']

allVideos = incidentVideos + congestionVideos + noIncidentVideos
# allVideos = ['left-2_14_23_I_75_exit_265_5.mp4']
modelPredPath = os.path.join(current_path, "bailiRes", "wholeDataset3s", "ModelPre3s", "CNN")
aggregationResPath = os.path.join(current_path, "bailiRes", "wholeDataset3s", "AggreRes3s")
os.makedirs(aggregationResPath, exist_ok=True)
wholeRes = pd.DataFrame(columns=['incidentCrite', 'typeCrite', 'videoName', 'predRes', 'incidentOccured'])
accRes = pd.DataFrame(columns=['incidentCrite', 'typeCrite', 'accuracy', 'accurateNum'])
incidentFlag = 0
predFlag = 0

criterionList = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
criterionResList = []
for testCriterion in criterionList:
    for incidentCriterion in criterionList:
        partRes = pd.DataFrame(columns=['incidentCrite', 'typeCrite', 'videoName', 'predRes', 'incidentOccured'])
        for videoFile in allVideos:
            videoName = videoFile.split('.')[0]
            # print("Processing video: %s" % videoName)
            if(videoFile in incidentVideos):
                incidentFlag = 2
            elif(videoFile in congestionVideos):
                incidentFlag = 1
            else:
                incidentFlag = 0
            modelDf = pd.read_csv(os.path.join(modelPredPath, videoName + '_pred.csv'))
            predList = modelDf['incidentType'].values
            predTrueNum = np.sum(predList > 0)
            predTrueRatio = predTrueNum / len(predList.tolist())
            if predTrueRatio>=testCriterion:
                predinciNum = np.sum(predList == 2)
                predInciRatio = predinciNum / predTrueNum
                if predInciRatio>=incidentCriterion:
                    predFlag = 2
                else:
                    predFlag = 1
            else:
                predFlag = 0
            partRes.loc[len(partRes)] = [testCriterion, incidentCriterion, videoName, str(predFlag), str(incidentFlag)]

        wholeRes = pd.concat([wholeRes, partRes], axis=0, ignore_index=True)
        accNum = (partRes['predRes'].values == partRes['incidentOccured'].values).sum()
        accRatio = accNum/len(partRes['incidentOccured'].values.tolist())
        accRes.loc[len(accRes)] = [testCriterion, incidentCriterion, accRatio, accNum]
        print('The acc of critetion: ' + str(testCriterion) + ' - ' + str(incidentCriterion) + ' is: ' + str(accRatio))

wholeRes.to_csv(os.path.join(aggregationResPath, 'wholeRes.csv'), index=False)
accRes.to_csv(os.path.join(aggregationResPath, 'accRes.csv'), index=False)
# plt.figure(figsize=(6,4))
# plt.plot(criterionList, criterionResList, 'o-')
# plt.annotate('Max Accuracy: ' + str(round(criterionResList[2], 2)), xy=(0.3, criterionResList[2]), xytext=(0.15, 0.85),
#             xycoords='data',
#             arrowprops=dict(facecolor='black', arrowstyle = "->")
#             )
# plt.xlabel('Thresholds')
# plt.ylabel('Accuracy')
# plt.title('Accuracy distribution under different thresholds')
# plt.savefig(os.path.join(full_path, 'AccFig.png'), dpi=300, bbox_inches='tight')
# plt.show(block=False)
# plt.pause(1)
# plt.close()





