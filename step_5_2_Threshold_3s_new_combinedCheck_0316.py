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

incidentVideos = ['10_27_22-right-200ft_South_IRX(6)', '10_27_22-right-200ft_South_IRX(5)', 
                       '10_27_22-right-200ft_South_IRX(4)', '10_27_22-right-200ft_South_IRX(3)',
                       '10_27_22-right-200ft_South_IRX(2)',  '10_27_22-left-200ft_North_IRX', 
                       '10_27_22-left-200ft_North_IRX(6)', '10_27_22-left-200ft_North_IRX(5)', 
                       '10_27_22-left-200ft_North_IRX(4)', '10_27_22-left-200ft_North_IRX(3)',
                        '10_27_22-left-200ft_North_IRX(1)', '09_19_22-left-200ft_AA_IRX']

congestionVideos = ['05_31_22-left-200ft_AA_Congested_IRX-I275-Hillsborough',
                        '05_31_22-right-200ft_TA_Free_IRX-I275-Hillsborough',
                       '05_31_22-right-200ft_TA_Congested_IRX2-I275-Hillsborough']

# allVideos = ['left-2_14_23_I_75_exit_265_5.mp4']
modelPredPath = os.path.join(current_path, "bailiRes", "wholeDataset3s_new_56px_framerate", "ModelPre3s")
aggregationResPath = os.path.join(current_path, "bailiRes", "wholeDataset3s_new_56px_framerate", "AggreRes3s", "combined_check")
os.makedirs(aggregationResPath, exist_ok=True)

criterionList = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
# criterionResList = []

traj_list = ["trajLen_3", "trajLen_5", "trajLen_10", "trajLen_15", "trajLen_20"]
model_list = ["CNN_add1x7_cbam", "CNN_matrix_cbam", "CNN_no5x5", "CNN_no5x5_cbam", "CNN_no3x3", "CNN_no3x3_cbam"]

for selectedModel in model_list:
    print(f"Model: {selectedModel}")
    modelResDf = pd.DataFrame(columns=['trajectoryLen', 'incidentCriterion', 'congestionCriterion', 'videoName', 'predRes', 'groundTruth'])
    accResDf = pd.DataFrame(columns=['trajectoryLen', 'incidentCriterion', 'congestionCriterion', 'accuracyRate', 'accurateNum'])
    for traj_len in traj_list:
        print(f"  trajLen: {traj_len}")
        pred_folder = os.path.join(modelPredPath, selectedModel, traj_len)
        pred_files = os.listdir(pred_folder)
        # set different ratios
        for incidentCriterion in criterionList:
            for congestionCriterion in criterionList:
                print(f"    incidentCri: {incidentCriterion}, congestionCri: {congestionCriterion}")
                partResDf = pd.DataFrame(columns=['trajectoryLen', 'incidentCriterion', 'congestionCriterion', 'videoName', 'predRes', 'groundTruth'])
                for pred_file in pred_files:
                    incidentFlag = 0
                    predFlag = 0
                    video_name = pred_file.split('.')[0][0:-5]
                    if video_name in incidentVideos:
                        incidentFlag = 2
                    elif video_name in congestionVideos:
                        incidentFlag = 1
                    else:
                        incidentFlag = 0
                    # read model pre results
                    modelPreDf = pd.read_csv(os.path.join(pred_folder, pred_file))
                    predList = modelPreDf['incidentType'].values
                    predIncidentNum = np.sum(predList == 2)
                    predCongestionNum = np.sum(predList == 1)
                    predNormalNum = np.sum(predList == 0)
                    predIncidentRatio = predIncidentNum / len(predList.tolist())
                    predCongestionRatio = predCongestionNum / len(predList.tolist())
                    predNormalRatio = predNormalNum / len(predList.tolist())
                    if predNormalRatio > incidentCriterion:
                        predFlag = 0
                    else:
                        if predIncidentRatio > congestionCriterion:
                            predFlag = 2
                        else:
                            predFlag = 1
                    partResDf.loc[len(partResDf)] = [traj_len, incidentCriterion, congestionCriterion, video_name, predFlag, incidentFlag]
                # modelResDf = pd.concat([modelResDf, partResDf], ignore_index=True)
                if modelResDf.empty:
                    modelResDf = partResDf.copy()
                else:
                    modelResDf = pd.concat([modelResDf, partResDf], ignore_index=True)
                # calculate accuracy
                # 计算predRes和groundTruth相等的行数量
                match_count = (partResDf['predRes'] == partResDf['groundTruth']).sum()
                # 获取总行数
                total_rows = len(partResDf)
                # 计算比例，注意要防止除零错误
                match_ratio = match_count / total_rows if total_rows > 0 else 0
                accResDf.loc[len(accResDf)] = [traj_len, incidentCriterion, congestionCriterion, round(match_ratio, 2), match_count]
                print(f"Res: {traj_len}, {incidentCriterion}, {congestionCriterion}, {round(match_ratio, 2)}, {match_count}")
    modelResDf.to_csv(os.path.join(aggregationResPath, selectedModel+"_whole_res.csv"), index=True)
    accResDf.to_csv(os.path.join(aggregationResPath, selectedModel+"_accuracy_res.csv"), index=True)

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





