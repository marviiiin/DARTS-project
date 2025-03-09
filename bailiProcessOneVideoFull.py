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

import timeit

# 元组列表场景：
def tuple_version_full_processing():
    # 模拟提取最后有效点并计算光流：
    selected_last_points = [(np.random.rand(), np.random.rand()) for _ in range(1000)]
    
    # 转换为 numpy 数组（必须的步骤）
    p0 = np.float32(selected_last_points).reshape(-1, 1, 2)
    return p0

# NumPy 数组列表场景：
def numpy_version_full_processing():
    selected_last_points = [np.array([np.random.rand(), np.random.rand()]) for _ in range(1000)]
    
    # 直接堆叠（无需类型转换）
    p0 = np.stack(selected_last_points).astype(np.float32).reshape(-1, 1, 2)
    return p0

time_tuple_full = timeit.timeit(tuple_version_full_processing, number=1000)  # 带类型转换的元组方式
time_numpy_full = timeit.timeit(numpy_version_full_processing, number=1000)   # numpy 方式

# 预期结果（具体数值取决于硬件）：
print(f"元组列表 + 类型转换耗时: {time_tuple_full:.5f}秒")
print(f"numpy 数组方式耗时: {time_numpy_full:.5f}秒")

# 例如输出可能为：
# 元组列表 + 类型转换耗时: 2.0秒
# numpy 数组方式耗时: 1.8秒