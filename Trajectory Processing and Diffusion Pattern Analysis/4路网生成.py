# -*- coding: utf-8 -*-
"""
Created on Mon Feb  2 00:54:17 2026

@author: user
"""

# -*- coding: utf-8 -*-
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings
from tqdm import tqdm

import transbigdata as tbd
import geopandas as gpd

from shapely.geometry import LineString, MultiLineString
from shapely.ops import linemerge
from skimage import morphology, measure, filters, draw
from scipy.ndimage import gaussian_filter, convolve
from scipy.spatial import cKDTree

warnings.filterwarnings("ignore")
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


# =============================================================================
# 🔧 你需要改的参数
# =============================================================================
OUTPUT_ROOT = r'I:\数据恢复\On the quantum nature of human mobility\结果数据\Nantong\聚类3'   # <<< 改成你要保存到的目录
ACCURACY = 20
DENSITY_THRESHOLD = 0.8
GAUSSIAN_SIGMA = 2.0
HIGH_PERCENTILE = 80
LOW_PERCENTILE  = 25
CONNECT_THRESHOLD_DIST = 8     # 80m
SMOOTH_TOLERANCE = 0.0001


# 你要处理的 cluster（你说的是 0、2、3）
# TARGET_CLUSTERS = [0, 1, 2]
TARGET_CLUSTERS = [2]
# =============================================================================


# =============================================================================
# ✅ 工具函数：栅格参数（统一用“道路提取脚本”的版本，包含 num_lng/num_lat）
# =============================================================================
def create_grid_params_full(df_lonlat, accuracy_m):
    """
    生成网格参数（含 num_lng/num_lat），供密度分析 + 道路提取共用
    """
    min_lng, max_lng = df_lonlat['经度'].min(), df_lonlat['经度'].max()
    min_lat, max_lat = df_lonlat['纬度'].min(), df_lonlat['纬度'].max()

    accuracy_deg = accuracy_m / 111320.0
    buffer = accuracy_deg * 20

    params = {
        'slon': min_lng - buffer,
        'slat': min_lat - buffer,
        'deltalon': accuracy_deg,
        'deltalat': accuracy_deg,
        'num_lng': int((max_lng - min_lng + 2 * buffer) / accuracy_deg) + 1,
        'num_lat': int((max_lat - min_lat + 2 * buffer) / accuracy_deg) + 1
    }
    return params


# =============================================================================
# ✅ Step 1：密度分区（在内存 DataFrame 上做）
# =============================================================================
def density_partition_from_df(df_in, out_dir, name_tag,
                              accuracy_m=40, density_threshold=0.5,
                              make_plots=True):
    """
    输入 df_in: 你的 data_cluster_i（列结构 id,time,lon,lat,...）
    输出:
      - grid_gdf: 栅格面 + count
      - top_traj: 落在高密度网格内的点（用于道路提取）
      - params: 栅格参数
    """
    os.makedirs(out_dir, exist_ok=True)

    # 只取经纬度列，并改名成脚本的中文列名
    df = df_in.copy()
    if 'lat' in df.columns and df['lat'].abs().max() > 90:
        df = df.rename(columns={'lat': 'lon', 'lon': 'lat'})

    df = df.rename(columns={'lon': '经度', 'lat': '纬度'})
    df = df.dropna(subset=['经度', '纬度']).copy()

    if df.empty:
        raise ValueError(f"[{name_tag}] 数据为空，无法做密度分析")

    # 生成统一栅格参数
    params = create_grid_params_full(df[['经度', '纬度']], accuracy_m)

    # GPS -> grid
    df['LONCOL'], df['LATCOL'] = tbd.GPS_to_grid(df['经度'], df['纬度'], params)

    # grid count
    grid_density = df.groupby(['LONCOL', 'LATCOL']).size().reset_index(name='count')

    # grid polygon
    grid_density['geometry'] = tbd.grid_to_polygon([grid_density['LONCOL'], grid_density['LATCOL']], params)
    grid_gdf = gpd.GeoDataFrame(grid_density, geometry='geometry', crs="EPSG:4326")

    # top grids -> top traj points
    th_val = grid_density['count'].quantile(density_threshold)
    top_traj = df.merge(
        grid_density[grid_density['count'] >= th_val][['LONCOL', 'LATCOL']],
        on=['LONCOL', 'LATCOL'],
        how='inner'
    )

    # 可选输出：栅格 shp、top_traj csv（你如果暂时不想要可注释）
    grid_shp = os.path.join(out_dir, f"{name_tag}_grid_{accuracy_m}m.shp")
    grid_gdf.to_file(grid_shp, driver="ESRI Shapefile", encoding="utf-8")

    top_csv = os.path.join(out_dir, f"{name_tag}_topTraj_{int(density_threshold*100)}pct.csv")
    top_traj.to_csv(top_csv, index=False, encoding="utf-8-sig")

    # 画热力图（两套配色：OrRd/Blues）
    if make_plots:
        plot_configs = [
            {'col': 'count', 'cmap': 'OrRd',  'scheme': 'quantiles', 'k': 7, 'suffix': '_01_OrRd',  'title': '区域热度 (OrRd)'},
            {'col': 'count', 'cmap': 'Blues', 'scheme': 'quantiles', 'k': 7, 'suffix': '_02_Blues', 'title': '区域密度 (Blues)'},
        ]
        for cfg in plot_configs:
            fig, ax = plt.subplots(figsize=(12, 10), dpi=250)
            grid_gdf.plot(
                ax=ax,
                column=cfg['col'],
                cmap=cfg['cmap'],
                scheme=cfg['scheme'],
                k=cfg['k'],
                legend=True,
                edgecolor='#aaaaaa',
                linewidth=0.5,
                alpha=0.8,
                legend_kwds={'loc': 'lower right', 'fmt': '{:.0f}'}
            )
            ax.set_title(f"{name_tag} - {cfg['title']} (网格:{accuracy_m}m)", fontsize=14)
            ax.set_axis_off()
            fig.savefig(os.path.join(out_dir, f"{name_tag}{cfg['suffix']}.png"), dpi=250, bbox_inches='tight')
            plt.close(fig)

    print(f"✅ [{name_tag}] 密度分区完成：grid={len(grid_gdf):,} top_points={len(top_traj):,} 阈值count≥{th_val:.2f}")
    return grid_gdf, top_traj, params


# =============================================================================
# ✅ Step 2：道路提取（直接吃 top_traj DataFrame）
# =============================================================================
def smart_connect_and_filter(binary_matrix, max_dist_px, accuracy_m):
    """
    近连远删：对每个孤岛判断到主网最短距离，小于阈值连上，否则删掉
    """
    matrix = binary_matrix.copy()
    labels = measure.label(matrix, connectivity=2)
    props = measure.regionprops(labels)
    if not props:
        return matrix

    props_sorted = sorted(props, key=lambda x: x.area, reverse=True)
    main_prop = props_sorted[0]
    main_coords = main_prop.coords
    tree = cKDTree(main_coords)

    connected = 0
    removed = 0

    for prop in props_sorted[1:]:
        island_coords = prop.coords
        dists, idxs = tree.query(island_coords, k=1)
        min_dist = np.min(dists)

        if min_dist <= max_dist_px:
            min_idx = np.argmin(dists)
            start_pt = island_coords[min_idx]
            end_pt = main_coords[idxs[min_idx]]
            rr, cc = draw.line(start_pt[0], start_pt[1], end_pt[0], end_pt[1])
            matrix[rr, cc] = 1
            connected += 1
        else:
            matrix[labels == prop.label] = 0
            removed += 1

    print(f"   🧠 智能连通：连接 {connected} 处；剔除 {removed} 处（阈值={max_dist_px}像素≈{max_dist_px*accuracy_m}m）")
    return matrix


def iterative_prune(skeleton, iterations=6):
    cleaned = skeleton.copy().astype(np.uint8)
    kernel = np.array([[1, 1, 1],
                       [1,10, 1],
                       [1, 1, 1]])
    for _ in range(iterations):
        neighbors = convolve(cleaned, kernel, mode='constant', cval=0)
        is_endpoint = (neighbors >= 10) & (neighbors <= 11)
        if not np.any(is_endpoint):
            break
        cleaned[is_endpoint] = 0
    return cleaned.astype(bool)


def skeleton_to_lines(skeleton, params, simplify_tol):
    rows, cols = np.where(skeleton)

    def get_geo_coord(r, c):
        lon = params['slon'] + c * params['deltalon'] + params['deltalon'] / 2
        lat = params['slat'] + r * params['deltalat'] + params['deltalat'] / 2
        return (lon, lat)

    lines = []
    for r, c in zip(rows, cols):
        neighbors = [(r, c+1), (r+1, c), (r+1, c+1), (r+1, c-1)]
        cur = get_geo_coord(r, c)
        for nr, nc in neighbors:
            if 0 <= nr < skeleton.shape[0] and 0 <= nc < skeleton.shape[1] and skeleton[nr, nc]:
                lines.append(LineString([cur, get_geo_coord(nr, nc)]))

    if not lines:
        return None

    merged = linemerge(lines)
    geoms = []
    if isinstance(merged, LineString):
        geoms.append(merged)
    elif isinstance(merged, MultiLineString):
        geoms.extend(list(merged.geoms))
    else:
        try:
            geoms.extend([g for g in merged.geoms if isinstance(g, LineString)])
        except:
            return None

    smoothed = [ln.simplify(simplify_tol, preserve_topology=True) for ln in geoms]
    return gpd.GeoDataFrame(geometry=smoothed, crs="EPSG:4326")


def road_extract_from_toptraj(top_traj_df, out_dir, name_tag, params,
                             accuracy_m=40,
                             gaussian_sigma=2.0,
                             high_percentile=80,
                             low_percentile=25,
                             connect_threshold_dist=12,
                             smooth_tolerance=0.0001):
    """
    输入 top_traj_df：密度分区选出来的高密度点
    输出：道路网络 shp + preview.png
    """
    os.makedirs(out_dir, exist_ok=True)

    # top_traj_df 里应该已经是 经度/纬度/LONCOL/LATCOL
    df = top_traj_df.copy()
    if '经度' not in df.columns or '纬度' not in df.columns:
        # 兜底
        if 'lon' in df.columns and 'lat' in df.columns:
            df = df.rename(columns={'lon': '经度', 'lat': '纬度'})
        else:
            raise ValueError(f"[{name_tag}] top_traj 缺少经纬度列")

    # 网格化（再次保证一致）
    df['LONCOL'], df['LATCOL'] = tbd.GPS_to_grid(df['经度'], df['纬度'], params)

    grid_count = df.groupby(['LONCOL', 'LATCOL']).size().reset_index(name='count')

    matrix_shape = (params['num_lat'] + 1, params['num_lng'] + 1)
    heatmap = np.zeros(matrix_shape, dtype=float)

    start_lon, start_lat = tbd.GPS_to_grid(params['slon'], params['slat'], params)
    start_lon = int(start_lon)
    start_lat = int(start_lat)

    rel_lon = (grid_count['LONCOL'] - start_lon).astype(int)
    rel_lat = (grid_count['LATCOL'] - start_lat).astype(int)

    valid = (rel_lon >= 0) & (rel_lon < matrix_shape[1]) & (rel_lat >= 0) & (rel_lat < matrix_shape[0])
    heatmap[rel_lat[valid], rel_lon[valid]] = np.log1p(grid_count['count'][valid])

    # 图像处理：高斯模糊 + hysteresis threshold
    smoothed = gaussian_filter(heatmap, sigma=gaussian_sigma)
    valid_vals = smoothed[smoothed > 0]
    if len(valid_vals) == 0:
        print(f"⚠️ [{name_tag}] 热力矩阵为空，跳过道路提取")
        return None

    high_val = np.percentile(valid_vals, high_percentile)
    low_val  = np.percentile(valid_vals, low_percentile)

    binary = filters.apply_hysteresis_threshold(smoothed, low_val, high_val)
    binary = morphology.binary_closing(binary, footprint=morphology.disk(2))

    # 核心：近连远删
    connected = smart_connect_and_filter(binary, max_dist_px=connect_threshold_dist, accuracy_m=accuracy_m)

    # 骨架化 + 剪枝
    skeleton = morphology.skeletonize(connected)
    final_skeleton = iterative_prune(skeleton, iterations=6)

    # 骨架 -> 线
    gdf_lines = skeleton_to_lines(final_skeleton, params, simplify_tol=smooth_tolerance)
    if gdf_lines is None or gdf_lines.empty:
        print(f"⚠️ [{name_tag}] 道路提取结果为空")
        return None

    # 保存 shp
    shp_path = os.path.join(out_dir, f"{name_tag}_smart_connected.shp")
    gdf_lines.to_file(shp_path, driver='ESRI Shapefile', encoding='utf-8')

    # 预览图
    fig, ax = plt.subplots(figsize=(10, 10), dpi=150)
    gdf_lines.plot(ax=ax, color='black', linewidth=0.8)
    ax.set_title(f"Smart Connected Network: {name_tag}\n(Connect < {connect_threshold_dist*accuracy_m}m)", fontsize=12)
    ax.set_axis_off()
    fig.savefig(os.path.join(out_dir, "preview.png"), dpi=150, bbox_inches='tight')
    plt.close(fig)

    print(f"✅ [{name_tag}] 道路网络已保存：{shp_path}")
    return gdf_lines


# =============================================================================
# 🚀 主程序：对 data_cluster_0 / 2 / 3 批处理
# =============================================================================
def get_cluster_df(i):
    # 你之前生成过 globals()[f"data_cluster_{i}"]
    name = f"data_cluster_{i}"
    if name not in globals():
        raise KeyError(f"未找到变量 {name}，请确认你已生成它（聚类那一步已跑完）")
    return globals()[name]

os.makedirs(OUTPUT_ROOT, exist_ok=True)

for i in TARGET_CLUSTERS:
    print(f"\n==================== 处理 cluster {i} ====================")
    df_cluster = get_cluster_df(i)

    # 结果目录
    out_dir = os.path.join(OUTPUT_ROOT, f"cluster_{i}")
    os.makedirs(out_dir, exist_ok=True)

    # Step 1: 密度分区
    grid_gdf, top_traj, params = density_partition_from_df(
        df_in=df_cluster,
        out_dir=out_dir,
        name_tag=f"cluster_{i}",
        accuracy_m=ACCURACY,
        density_threshold=DENSITY_THRESHOLD,
        make_plots=True
    )

    # Step 2: 道路提取
    road_extract_from_toptraj(
        top_traj_df=top_traj,
        out_dir=out_dir,
        name_tag=f"cluster_{i}",
        params=params,
        accuracy_m=ACCURACY,
        gaussian_sigma=GAUSSIAN_SIGMA,
        high_percentile=HIGH_PERCENTILE,
        low_percentile=LOW_PERCENTILE,
        connect_threshold_dist=CONNECT_THRESHOLD_DIST,
        smooth_tolerance=SMOOTH_TOLERANCE
    )

print("\n🎉 全部 cluster 处理完成！")

