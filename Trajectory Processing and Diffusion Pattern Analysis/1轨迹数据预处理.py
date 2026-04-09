# -*- coding: utf-8 -*-
"""
Created on Sat Jan 31 23:30:21 2026

@author: user
"""

import os
import glob
import warnings
import pandas as pd
import transbigdata as tbd
from tqdm import tqdm
import osmnx as ox
import geopandas as gpd
warnings.filterwarnings('ignore')

def preprocess_trajectory(df,
                          id_col='id',
                          time_col='time',
                          lat_col='lat',
                          lon_col='lon',
                          disgap=5000,
                          timegap=1800,
                          speedlimit=80,
                          dislimit=1000,
                          anglelimit=30):
    """
    轨迹预处理：断点重编号 + 去漂移 + 去冗余
    返回处理后的 DataFrame，列名与输入一致
    """
    print("🔄 开始轨迹预处理...")

    # 重命名临时列名
    temp_df = df.rename(columns={
        id_col: 'id',
        time_col: 'time',
        lat_col: 'lat',
        lon_col: 'lon'
    }).copy()

    # 检查必要列
    if not {'id', 'time', 'lat', 'lon'}.issubset(temp_df.columns):
        raise ValueError("数据中缺少必要列，请检查列名映射")

    # 确保 time 为 datetime
    if not pd.api.types.is_datetime64_any_dtype(temp_df['time']):
        temp_df['time'] = pd.to_datetime(temp_df['time'], errors='coerce')

    temp_df = temp_df.dropna(subset=['time', 'lon', 'lat'])
    temp_df = temp_df.sort_values(['id', 'time']).reset_index(drop=True)

    # 步骤1: 按空间跳跃重新编号
    print("  🔹 按空间跳跃重新编号 (disgap)")
    temp_df = tbd.id_reindex_disgap(temp_df, col=['id', 'lon', 'lat'], disgap=disgap, suffix='_new')

    # 步骤2: 按时间间隔重新编号
    print("  🔹 按时间间隔重新编号 (timegap)")
    temp_df = tbd.id_reindex(temp_df, 'id_new', new=True, timegap=timegap, timecol='time', suffix=False)
    temp_df['id'] = temp_df['id_new']
    temp_df.drop(columns=['id_new'], inplace=True)

    # 步骤3: 清除漂移点
    print("  🔹 清除漂移点 (速度/距离/角度过滤)")
    temp_df = tbd.traj_clean_drift(
        temp_df,
        col=['id', 'time', 'lon', 'lat'],
        method='twoside',
        speedlimit=speedlimit,
        dislimit=dislimit,
        anglelimit=anglelimit
    )

    # 步骤4: 删除冗余点
    print("  🔹 删除逗留点（冗余停留点）")
    temp_df = tbd.traj_clean_redundant(temp_df, col=['id', 'time', 'lon', 'lat'])

    # 恢复原始列名
    temp_df.rename(columns={
        'id': id_col,
        'time': time_col,
        'lat': lat_col,
        'lon': lon_col
    }, inplace=True)

    temp_df = temp_df.sort_values([id_col, time_col]).reset_index(drop=True)

    print(f"✅ 预处理完成！共 {temp_df[id_col].nunique()} 条轨迹")
    return temp_df


# ===================== 1) 配置路径 =====================
folder_path = r'H:\各种数据\轨迹数据集\南通出租车数据\2020年2月出租车数据\2020年2月出租车数据'
output_raw = os.path.join(folder_path, "heavy_raw_merged.csv")

# ========== 2) 找到所有 xlsx ==========
file_list = sorted(glob.glob(os.path.join(folder_path, "*.xlsx")))

if not file_list:
    raise FileNotFoundError(f"在该文件夹下没有找到 .xlsx 文件: {folder_path}")

# ========== 3) 批量读取 + 筛选 ==========
all_data = []
failed_files = []

for file in tqdm(file_list, desc="Reading & filtering xlsx", unit="file"):
    try:
        df = pd.read_excel(
            file,
            skiprows=2,
            engine="openpyxl"
        )

        # 清理列名可能存在的空格/不可见字符
        df.columns = df.columns.astype(str).str.strip()

        # 检查是否存在“状态”列
        if "状态" not in df.columns:
            failed_files.append((file, "缺少列: 状态"))
            continue

        # 筛选“重车”，并 copy() 避免 SettingWithCopyWarning
        df_heavy = df.loc[df["状态"] == "重车"].copy()

        # 如果这个文件没有“重车”记录，直接跳过也行（这里选择跳过）
        if df_heavy.empty:
            continue

        # 加入溯源列（车牌/文件名信息通常就在文件名里）
        df_heavy["source_file"] = os.path.basename(file)

        all_data.append(df_heavy)

    except Exception as e:
        failed_files.append((file, repr(e)))

# ========== 4) 合并结果 ==========
if not all_data:
    print("所有文件读取完成，但没有筛选到任何“状态=重车”的记录。")
    data = pd.DataFrame()
else:
    data = pd.concat(all_data, ignore_index=True)

# ========== 5) 输出统计 ==========
print("\n========== Done ==========")
print(f"总文件数: {len(file_list)}")
print(f"成功筛到重车数据的文件数: {data['source_file'].nunique() if not data.empty else 0}")
print(f"重车轨迹总记录数: {len(data)}")

if failed_files:
    print("\n========== Failed files (show first 10) ==========")
    for f, err in failed_files[:10]:
        print(f"- {f} | {err}")
    print(f"失败/跳过总数: {len(failed_files)}")



# ===================== 4) 拆分经纬度，构造 data_final =====================
lon_lat = data["经纬度"].astype(str).str.strip().str.split(",", expand=True)
if lon_lat.shape[1] < 2:
    raise ValueError("经纬度列无法按逗号拆成两列，请检查是否为 '经度,纬度' 格式")

data["lon"] = pd.to_numeric(lon_lat[0].str.strip(), errors="coerce")
data["lat"] = pd.to_numeric(lon_lat[1].str.strip(), errors="coerce")
data["time"] = pd.to_datetime(data["时间"], errors="coerce")

data_final = data.loc[:, ["车牌号", "time", "lon", "lat", "速度", "方向"]].copy()
data_final = data_final.dropna(subset=["time", "lon", "lat"])
data_final.columns = ["id", "time", "lon", "lat", "speed", "direction"]
data_final = data_final.sort_values(["id", "time"], kind="mergesort").reset_index(drop=True)

# 可选：保存“清洗前的重车合并数据”
data_final.to_csv(output_raw, index=False, encoding="utf-8-sig")
print(f"\n✅ 已保存重车合并原始轨迹: {output_raw}")

# ===================== 5) transbigdata 预处理 =====================
# 这里可以调整参数：disgap/timegap/speedlimit/dislimit/anglelimit
data_clean = preprocess_trajectory(
    data_final,
    id_col="id",
    time_col="time",
    lon_col="lon",
    lat_col="lat",
    disgap=5000,
    timegap=600,
    speedlimit=80,
    dislimit=1000,
    anglelimit=30
)

# ===================== 6) 保存预处理结果 =====================
data_clean = data_clean[data_clean['time'] != pd.Timestamp('1899-12-30 00:00:00')].reset_index(drop=True)
data_clean['lon'],data_clean['lat'] = tbd.gcj02towgs84(data_clean['lon'],data_clean['lat'])


#筛选范围内的轨迹数据
boundary = ox.geocode_to_gdf("崇川区, 南通, 江苏, 中国").to_crs("EPSG:4326")

gdf = gpd.GeoDataFrame(
    data_clean.copy(),
    geometry=gpd.points_from_xy(data_clean['lon'], data_clean['lat']),
    crs="EPSG:4326"
)

gdf_in = gpd.sjoin(gdf, boundary[['geometry']], how='inner', predicate='within')
data_clean = pd.DataFrame(gdf_in.drop(columns=['geometry', 'index_right'], errors='ignore')).reset_index(drop=True)
data_clean.to_csv(r"I:\数据恢复\On the quantum nature of human mobility\结果数据\Nantong\整体情况\预处理后的轨迹数据.csv", index=False, encoding="utf-8-sig")
print("✅ OSM边界精筛后：点数=", len(data_clean), "轨迹数=", data_clean['id'].nunique())

data_clean.to_csv(r"I:\数据恢复\On the quantum nature of human mobility\结果数据\Nantong\整体情况\预处理后的轨迹数据.csv", index=False, encoding="utf-8-sig")

# ===================== 7) 打印失败文件信息 =====================
if failed_files:
    print("\n========== Failed / skipped files (show first 10) ==========")
    for f, err in failed_files[:10]:
        print(f"- {f} | {err}")
    print(f"失败/跳过总数: {len(failed_files)}")