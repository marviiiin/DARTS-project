import numpy as np
import pandas as pd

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

mylist = [np.nan]*3.extend([(1,2),(3,4),(5,6)])
mylist.extend([(1,2),(3,4),(5,6)])
mylist.extend([np.nan]*3)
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

