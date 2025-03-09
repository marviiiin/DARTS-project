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

tmp_list = [np.nan, np.nan, np.nan, 1, 2, 3, np.nan]
print(tmp_list)
print(tmp_list[-3:])
print(tmp_list[-10:])