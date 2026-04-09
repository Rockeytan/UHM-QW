# -*- coding: utf-8 -*-
"""
Created on Sun Feb  1 23:09:28 2026

@author: user
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import seaborn as sns
import warnings
import transbigdata as tbd
import geopandas as gpd  # 用于导出 shp1

warnings.filterwarnings("ignore")

plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

tqdm.pandas()

# =========================
# 0) 输入数据：data_clean
# =========================
df = pd.read_csv(r'I:\数据恢复\On the quantum nature of human mobility\结果数据\Nantong\整体情况\预处理后的轨迹数据.csv')
df['time'] = pd.to_datetime(df['time'], errors='coerce')
df = df.dropna(subset=['id', 'time', 'lon', 'lat'])
df = df.sort_values(['id', 'time']).reset_index(drop=True)

print(f"✅ 输入数据：点数={len(df):,} 轨迹数={df['id'].nunique():,}")
print(f"⏱ 时间范围：{df['time'].min()} ~ {df['time'].max()}")

# =========================
# 1) 计算回转半径 Rg（向量化 haversine）
# =========================
R = 6371000  # 地球半径（米）

def haversine_vec(lat1, lon1, lat2, lon2):
    lat1 = np.radians(lat1); lon1 = np.radians(lon1)
    lat2 = np.radians(lat2); lon2 = np.radians(lon2)
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin(dlon/2)**2
    c = 2 * np.arcsin(np.sqrt(a))
    return R * c

print("\n🔍 正在计算每条轨迹的回转半径 Rg...")
rg_list = []
all_ids = df['id'].unique()

for traj_id in tqdm(all_ids, desc="Processing trajectories", unit="traj"):
    traj = df[df['id'] == traj_id]
    if len(traj) < 2:
        continue
    centroid_lat = traj['lat'].mean()
    centroid_lon = traj['lon'].mean()
    d = haversine_vec(traj['lat'].values, traj['lon'].values, centroid_lat, centroid_lon)
    rg = np.sqrt(np.mean(d**2))
    rg_list.append({'id': traj_id, 'Rg': rg})

rg_df = pd.DataFrame(rg_list).dropna(subset=['Rg'])
print(f"✅ Rg 计算完成！有效轨迹数: {len(rg_df):,}")

# =========================
# 2) 肘部法则（可选）+ 选择 k
# =========================
X = rg_df[['Rg']].values
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

k_range = range(1, 6)
inertias = []
for k in k_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X_scaled)
    inertias.append(km.inertia_)

plt.figure(figsize=(8, 5))
plt.plot(list(k_range), inertias, 'o-', linewidth=2, markersize=8)
plt.xlabel('聚类数量 k')
plt.ylabel('簇内平方和 (Inertia)')
plt.title('肘部法则选择最优 k')
plt.grid(True, alpha=0.3)
plt.xticks(list(k_range))
plt.show()

# —— 这里你直接改 k 值即可（不再 input）——
k = 3
print(f"\n✅ 使用聚类数量 k = {k}")

# =========================
# 3) KMeans 聚类 + 按 Rg 均值重排序
# =========================
kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
rg_df['cluster_raw'] = kmeans.fit_predict(X_scaled)

cluster_order = rg_df.groupby('cluster_raw')['Rg'].mean().sort_values().index
cluster_mapping = {old: new for new, old in enumerate(cluster_order)}
rg_df['cluster'] = rg_df['cluster_raw'].map(cluster_mapping).astype(int)

print("\n🎯 聚类完成！重排序后类别含义：")
for c in sorted(rg_df['cluster'].unique()):
    mean_rg = rg_df.loc[rg_df['cluster'] == c, 'Rg'].mean()
    cnt = (rg_df['cluster'] == c).sum()
    print(f"  cluster={c}: 平均 Rg = {mean_rg:.1f} m ({cnt} 条轨迹)")

# =========================
# 4) 回写 cluster & Rg 到点级数据（不导出）
# =========================
data_with_cluster = df.merge(rg_df[['id', 'Rg', 'cluster']], on='id', how='left')
data_with_cluster = data_with_cluster.dropna(subset=['cluster']).copy()
data_with_cluster['cluster'] = data_with_cluster['cluster'].astype(int)

# 拆分为字典（不导出）
clustered_dfs = {i: data_with_cluster[data_with_cluster['cluster'] == i].copy()
                 for i in range(k)}

# 可选：生成全局变量 data_cluster_0/1/2...
for i in range(k):
    globals()[f"data_cluster_{i}"] = clustered_dfs[i]

print("\n✅ 已在内存中生成：")
print("  - rg_df：每条轨迹的 Rg 与 cluster")
print("  - data_with_cluster：点级数据附带 Rg 和 cluster")
print("  - clustered_dfs：按 cluster 拆分的字典（以及 data_cluster_i 变量）")

# =========================
# 5) 可视化：按 cluster 的 Rg 箱线图
# =========================
plt.figure(figsize=(10, 6))
sns.boxplot(data=rg_df, x='cluster', y='Rg', order=sorted(rg_df['cluster'].unique()))
plt.ylabel('回转半径 $R_g$ (m)')
plt.xlabel('聚类类别（0=最小活动范围）')
plt.title('按活动范围排序的回转半径分布')
plt.grid(True, alpha=0.3)
plt.show()

data_cluster_0.to_csv(r'I:\数据恢复\On the quantum nature of human mobility\结果数据\Nantong\聚类1\聚类1轨迹数据.csv')
data_cluster_1.to_csv(r'I:\数据恢复\On the quantum nature of human mobility\结果数据\Nantong\聚类2\聚类2轨迹数据.csv')
data_cluster_2.to_csv(r'I:\数据恢复\On the quantum nature of human mobility\结果数据\Nantong\聚类3\聚类3轨迹数据.csv')


def plot_trajectory_density_network(df_in, lon_col='lon', lat_col='lat',
                                   accuracy=20, count_threshold=0,
                                   zoom='auto', style=4, cmap='autumn_r',
                                   figsize=(10, 10), dpi=200):
    lon = df_in[lon_col]
    lat = df_in[lat_col]

    minx, maxx = lon.min(), lon.max()
    miny, maxy = lat.min(), lat.max()
    padding = 0.005
    bounds = [minx - padding, miny - padding, maxx + padding, maxy + padding]

    params = tbd.area_to_params(bounds, accuracy=accuracy)
    loncol, latcol = tbd.GPS_to_grid(lon, lat, params)

    grid_agg = pd.DataFrame({'LONCOL': loncol, 'LATCOL': latcol})
    grid_agg = grid_agg.groupby(['LONCOL', 'LATCOL']).size().reset_index(name='Record_Count')

    grid_agg['geometry'] = tbd.grid_to_polygon((grid_agg['LONCOL'], grid_agg['LATCOL']), params)
    grid_agg = gpd.GeoDataFrame(grid_agg, geometry='geometry', crs="EPSG:4326")

    network = grid_agg[grid_agg['Record_Count'] > count_threshold]
    if network.empty:
        network = grid_agg.copy()

    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
    tbd.plot_map(ax, bounds=bounds, zoom=zoom, style=style)

    network.plot(
        ax=ax,
        column='Record_Count',
        cmap=cmap,
        linewidth=0.4,
        edgecolor='k',
        alpha=0.6,
        legend=False
    )

    plt.xlim(bounds[0], bounds[2])
    plt.ylim(bounds[1], bounds[3])
    plt.axis('off')
    plt.tight_layout(pad=0.8)
    plt.show()

    return grid_agg


# —— 输出 shp 的目录 —— #
import os
shp_dir = r'I:\数据恢复\On the quantum nature of human mobility\结果数据\Nantong\聚类1'
os.makedirs(shp_dir, exist_ok=True)
tbd.set_mapboxtoken('pk.eyJ1IjoidGFubHVvamlhbjY2NiIsImEiOiJjbTFpd2R1dGwwcTVnMmtzMmp4eDdpdHJxIn0.i5l7GEWsqtZSCjwWKtrX-w') 
tbd.set_imgsavepath(r'I:\数据恢复\On the quantum nature of human mobility\结果数据\Palermocity')
# 示例：对 cluster=1 画图并导出 shp
for i in range(k):
    print(f"\n🗺 绘制 cluster={i} 的栅格密度图并导出 shp...")
    grid_result = plot_trajectory_density_network(
        df_in=clustered_dfs[i],
        lon_col='lon',
        lat_col='lat',
        accuracy=10,
        count_threshold=0,
        zoom='auto',
        style=4,
        cmap='autumn_r'
    )
    shp_path = os.path.join(shp_dir, f"cluster_{i}_grid.shp")
    grid_result.to_file(shp_path)
    print(f"✅ 已保存: {shp_path}")

print("\n✅ 全流程完成：Rg 聚类 + 点级数据导出 + 栅格图 shp 导出")






