import pandas as pd
import numpy as np
import os, sys
import shutil

# Specify positions of folders and files
current_dir = os.path.abspath(os.path.dirname(__file__))
print(f"The dir of this py file is: {current_dir}")
os.chdir("D:/WorkSpace/NICR/")
print(f"Current workding dir: {os.getcwd()}")
current_dir = os.getcwd()
middle_files_dir = os.path.join(current_dir, "middlefiles")
datasets_dir = os.path.join(current_dir, "datasets")
os.makedirs(datasets_dir, exist_ok=True)

# Create trajectory duration variables
trajectory_durations = ["75", "125", "250", "375", "500"]
image_types = ["gray", "RGB"]

# Specify detailed files used in Train, Validation, Test datasets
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
                        'left-downstream_300_West_10_IRX(1).MP4': (22, 81), 'left-downstream_300_West_10_IRX(2).MP4': (22, 81), 
                        'left-downstream_300_West_10_IRX(3).MP4': (25, 84), 'left-downstream_300_West_10_IRX.MP4': (23, 82), 
                        'right-downstream_300_East_10_IRX(1).MP4': (34, 93), 'right-downstream_300_East_10_IRX(2).MP4': (44, 103), 
                        'right-downstream_300_East_10_IRX(3).MP4': (35, 94), 'right-downstream_300_East_10_IRX.MP4': (37, 95)}
incidentVideos = []
noIncidentVideos = []
print(f"incident videos number: {len(incidentVideos)}, no incident videos number: {len(noIncidentVideos)}")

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

# train_files = ['left-2_14_23_I_75_exit_265_1_C.MP4', 'right-2_14_23_I_75_exit_265_4.MP4',
#                 'right-4_20_22_Road_Ranger_Incident_2_1_C.MP4', 'left-4_26_23_I_4_at_MLK2.MP4', 
#                 'left-4_26_23_I_4_at_MLK4.MP4', 
#                 'left-8_24_22_I_75_incidentUpstream3_C.MP4', 'left-9_19_22_Bearss_Ave_I_275_S_Ramp1_C.MP4', 
#                 'left-2_14_23_I_75_exit_265_3_C.MP4', 'left-4_20_22_Road_Ranger_Incident_2_4.MP4', 
#                 'right-4_26_23_I_4_at_MLK9.MP4', 
#                 'right-8_24_22_I_75_incidentDownstream1.MP4', 'right-8_24_22_I_75_incidentUpstream4.MP4', 
#                 'left-9_19_22_Bearss_Ave_I_275_S_Ramp2.MP4', 'right-9_19_22_Bearss_Ave_I_275_S_Ramp4.MP4',
#                 # 'left-upstream_300_West_10_IRX(2).MP4', 'left-upstream_300_West_10_IRX.MP4', 
#                 # 'right-upstream_300_East_10_IRX(2).MP4', 'right-upstream_300_East_10_IRX.MP4',
#                 # the following downstream videos need to be recognized as indicating incidents causing they captured the incident scene
#                 # 'right-downstream_300_East_10_IRX(3).MP4', 'right-downstream_300_East_10_IRX.MP4', 
#                 # 'left-downstream_300_West_10_IRX(3).MP4', 'left-downstream_300_West_10_IRX.MP4', 
#                 # validation_files
#                 # 'left-downstream_300_West_10_IRX(1).MP4', 'right-downstream_300_East_10_IRX(2).MP4',
#                 # test files
#                 # 'left-downstream_300_West_10_IRX(2).MP4', 'right-downstream_300_East_10_IRX(1).MP4',
#                 # no incident videos
#                 'left-2_14_23_I_75_exit_265_5.mp4', 'left-5_31_22_Road_Ranger_3.MP4',
#                 'left-Dual_Controller_Test_3_8_23_I_75_N1.MP4', 'right-2_14_23_I_75_exit_265_2.MP4',
#                 'right-2_14_23_I_75_exit_265_6.MP4', 
#                 'right-4_26_23_I_4_at_MLK5.MP4', 
#                 'right-Congested_conditions_Videos.MP4', 'left-Uncongested_conditions_videos1.MP4'
#                 'right-4_26_23_I_4_at_MLK7.MP4']

# validation_files = ['left-4_20_22_Road_Ranger_Incident_2_3.MP4', 'right-8_24_22_I_75_incidentUpstream1_C.MP4', 
#                     # 'left-upstream_300_West_10_IRX(1).MP4', 'right-upstream_300_East_10_(3).MP4', 
#                     'left-4_26_23_I_4_at_MLK6.MP4', 'left-4_26_23_I_4_at_MLK10.MP4', 
#                     # no incident videos
#                     'left-Dual_Controller_Test_3_8_23_I_4_ramp_to_I_75_N1.MP4', 'right-4_26_23_I_4_at_MLK1.MP4']

# test_files = ['right-4_20_22_Road_Ranger_Incident_2_2_C.MP4', 'right-8_24_22_I_75_incidentUpstream5.MP4', 
#             # 'left-upstream_300_West_10_IRX(3).MP4', 'right-upstream_300_East_10_IRX(1).MP4', 
#             'left-4_26_23_I_4_at_MLK8.MP4', 'left-4_26_23_I_4_at_MLK12.MP4', 
#             # no incidnet videos
#             'right-Dual_Controller_Test_3_8_23_I_4_ramp_to_I_75_N2.MP4', 'right-4_26_23_I_4_at_MLK3.MP4']

train_files = ['left-2_14_23_I_75_exit_265_1_C.MP4', 'right-2_14_23_I_75_exit_265_4.MP4',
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

validation_files = ['right-8_24_22_I_75_incidentUpstream4.MP4', 'right-8_24_22_I_75_incidentUpstream5.MP4',
              'left-9_19_22_Bearss_Ave_I_275_S_Ramp2.MP4',
              'right-4_26_23_I_4_at_MLK7.MP4', 'right-Congested_conditions_Videos.MP4',
              'right-Dual_Controller_Test_3_8_23_I_4_ramp_to_I_75_N2.MP4']

test_files = ['left-downstream_300_West_10_IRX(3).MP4', 'left-downstream_300_West_10_IRX.MP4', 
                    'left-upstream_300_West_10_IRX(3).MP4', 'left-upstream_300_West_10_IRX.MP4', 
                    'right-downstream_300_East_10_IRX(3).MP4', 'right-downstream_300_East_10_IRX.MP4', 
                    'right-upstream_300_East_10_IRX(2).MP4', 'right-upstream_300_East_10_IRX.MP4']


dataset_files = {"train": train_files, "validation": validation_files, "test": test_files}
print(f"Train video num: {len(train_files)}, Validation video num: {len(validation_files)}. Test video num: {len(test_files)}")

# Generate datasets
for image_type in image_types:
    print(f"============== image type: {image_type} ================")
    for trajectory_duration in trajectory_durations:
        print(f"########## trajectory duration: {trajectory_duration} #############")
        dataset_folder = os.path.join(datasets_dir, image_type, "trajectory_duration_"+trajectory_duration)
        os.makedirs(dataset_folder, exist_ok=True)
        for key, value in dataset_files.items():
            print(f"----------- dataset type: {key} ---------------")
            dataset_sub_folder = os.path.join(dataset_folder, key)
            os.makedirs(dataset_sub_folder, exist_ok=True)
            dataset_df = pd.DataFrame(columns=['path', 'incidentFlag'])
            image_idx = 0
            for video_file in value:
                print(f"video name: {video_file}")
                video_file_name = video_file.split('.')[0]
                images_folder = os.path.join(middle_files_dir, "slidingWin_25_trajectoryLen_"+trajectory_duration,
                                 video_file_name, "detectInterval_5-trajLen_"+trajectory_duration, image_type)
                image_files = os.listdir(images_folder)
                if('.DS_Store' in image_files):
                    image_files.remove('.DS_Store')
                for image_name in image_files:
                    incident_flag = int(image_name.split('_')[4])
                    image_new_name = os.path.join(dataset_sub_folder, str(image_idx) + ".png")
                    shutil.copy(os.path.join(images_folder, image_name), image_new_name)
                    dataset_df.loc[image_idx, 'path'] = image_new_name
                    dataset_df.loc[image_idx, 'incidentFlag'] = incident_flag
                    image_idx += 1
            print(f"Image number in {key} dataset: {image_idx+1}")
            dataset_df.to_csv(os.path.join(dataset_folder, key+".csv"), index=False, header=False)


















