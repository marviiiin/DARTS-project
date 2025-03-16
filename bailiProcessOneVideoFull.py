import numpy as np
import pandas as pd
import os, sys

# tmp_df = pd.DataFrame(columns=['track_id']).set_index('track_id')

# tmp_df['tuple'] = pd.Series([None] * len(tmp_df), index=tmp_df.index, dtype=object)
# print(tmp_df)
# tmp_df.at[0, 'tuple'] = (4,5,6)
# tmp_df = tmp_df.dropna(subset=['tuple'])
# tmp_df['tuple1'] = pd.Series([None] * len(tmp_df), index=tmp_df.index, dtype=object)
# print(tmp_df)
# tmp_df.at[1, 'tuple1'] = (4,5,6)
# print(tmp_df)

# tmp_list = [np.nan, np.nan, np.nan, 1, 2, 3, np.nan]
# print(tmp_list)
# print(tmp_list[-3:])
# print(tmp_list[-10:])

mylist = [np.nan]*3 + [(1,2),(3,4),(5,6)]
print(mylist)
mylist.extend([np.nan]*0)
print(mylist)
for idx in range(len(mylist)):
    ele = mylist[idx]
    if ele is not np.nan:
        mylist[idx] = (ele[0] + 2 * idx, ele[1])
    else:
        mylist[idx]=ele
print(mylist)



# myarray = np.array(mylist)
# counts = np.arange(len(myarray))
# res_x = myarray[:, 0] + 2 * counts
# res_y = myarray[:, 1]
# print(res_x)
# print(res_y)


root_path = "C:/yoloV4/thermal_90_degrees_phase1/darknet/test_videos/Test/videos/baili_new_dataset_new_added/trajLen_3"
file_list = os.listdir(root_path)
print(file_list)

frame_rate_25 = set(['05_31_22-left-200ft_AA_Congested_IRX-I275-Hillsborough.MP4', '05_31_22-left-200ft_AA_Free_IRX3-I275-Hillsborough.MP4', 
                 '05_31_22-right-200ft_TA_Congested_IRX2-I275-Hillsborough.MP4', '05_31_22-right-200ft_TA_Free_IRX-I275-Hillsborough.MP4',
                '05_31_22-right-200ft_TA_Free_IRX-I75_SR56.MP4', '05_31_22-right-200ft_TA_Free_IRX2-I75_SR56.MP4', 
                '09_10_21-left-200_90_IRX.MP4', '10_27_22-left-200ft_North_IRX(1).MP4', '10_27_22-left-200ft_North_IRX(3).MP4', 
                '10_27_22-left-200ft_North_IRX(4).MP4', '10_27_22-left-200ft_North_IRX(5).MP4', '10_27_22-left-200ft_North_IRX(6).MP4', 
                '10_27_22-left-200ft_North_IRX.MP4', '10_27_22-right-200ft_South_IRX(2).MP4', '10_27_22-right-200ft_South_IRX(3).MP4', 
                '10_27_22-right-200ft_South_IRX(4).MP4', '10_27_22-right-200ft_South_IRX(5).MP4', '10_27_22-right-200ft_South_IRX(6).MP4'])
print(f"len of set is: {len(frame_rate_25)}")



