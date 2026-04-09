# -*- coding: utf-8 -*-
"""
Created on Mon Feb  2 23:41:12 2026

@author: user
"""

import numpy as np
import pandas as pd
import networkx as nx
import geopandas as gpd
import matplotlib.pyplot as plt
import os
import glob
import scipy.linalg
from scipy.optimize import nnls
from scipy.interpolate import interp1d
from scipy.signal import savgol_filter
from tqdm import tqdm
import warnings

warnings.filterwarnings('ignore')

# 中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


# ==============================================================================
# 🔧 只改这里：你的文件夹（里面有 network_nodes/edges + MSD csv）
# ==============================================================================
BASE_DIR = r'I:\数据恢复\On the quantum nature of human mobility\结果数据\Nantong\聚类1'

REAL_DATA_ROOT = BASE_DIR
TOPO_DATA_ROOT = BASE_DIR
OUTPUT_ROOT = BASE_DIR
LIB_CACHE_ROOT = BASE_DIR


# ==============================================================================
# 🔧 搜索策略配置
# ==============================================================================
START_NODE_STRATEGY = 'grid'    # 'centroid' or 'grid'
GAMMA_MAX = 2000.0

STEP_COARSE = 50.0
STEP_MEDIUM = 5.0
STEP_FINE   = 0.01

AUTO_SCALE_TIME = True


# ==============================================================================
# ✅ 工具函数
# ==============================================================================
def compute_alpha(msd, t, window_length=7, polyorder=2):
    """计算扩散指数 alpha(t) = dlog(MSD)/dlog(t)"""
    try:
        msd = np.asarray(msd, dtype=float)
        t = np.asarray(t, dtype=float)

        mask = (msd > 0) & (t > 0) & (~np.isnan(msd)) & (~np.isnan(t))
        if np.sum(mask) < 5:
            return np.full_like(msd, np.nan, dtype=float)

        t_clean = t[mask]
        msd_clean = msd[mask]
        log_t = np.log(t_clean)
        log_msd = np.log(msd_clean)

        win = min(window_length, len(log_msd))
        if win % 2 == 0:
            win -= 1
        if win < 3:
            win = 3

        smooth = savgol_filter(log_msd, window_length=win, polyorder=min(polyorder, win-1))
        alpha_clean = np.gradient(smooth, log_t)

        alpha = np.full_like(msd, np.nan, dtype=float)
        alpha[mask] = alpha_clean
        return alpha
    except Exception:
        return np.full_like(msd, np.nan, dtype=float)


def get_real_data_info(csv_path):
    """
    读取真实MSD数据（你的文件：聚类1的MSD变化以及扩散指数α.csv）
    自动识别时间列与MSD列；alpha若不存在则计算
    """
    try:
        df = pd.read_csv(csv_path, encoding='utf-8')
    except UnicodeDecodeError:
        df = pd.read_csv(csv_path, encoding='gbk')

    # 时间列
    if 'TimeInterval' in df.columns:
        col_t = 'TimeInterval'
    elif 'Time' in df.columns:
        col_t = 'Time'
    elif 't' in df.columns:
        col_t = 't'
    else:
        raise ValueError(f"❌ 找不到时间列(TimeInterval/Time/t)，当前列={list(df.columns)}")

    # MSD列
    if 'MSD_mean' in df.columns:
        col_m = 'MSD_mean'
    elif 'MSD' in df.columns:
        col_m = 'MSD'
    elif 'Real_MSD' in df.columns:
        col_m = 'Real_MSD'
    else:
        raise ValueError(f"❌ 找不到MSD列(MSD_mean/MSD/Real_MSD)，当前列={list(df.columns)}")

    t = df[col_t].astype(float).values
    msd = df[col_m].astype(float).values

    # dt
    dif = np.diff(t)
    dif = dif[np.isfinite(dif) & (dif > 0)]
    dt = np.min(dif) if len(dif) else 1.0

    # alpha
    if 'Alpha_t' in df.columns:
        alpha = df['Alpha_t'].astype(float).values
    elif 'alpha' in df.columns:
        alpha = df['alpha'].astype(float).values
    else:
        alpha = compute_alpha(msd, t)

    return {'dt': dt, 'time': t, 'msd': msd, 'alpha': alpha}


def build_graph(topo_folder):
    """
    固定读取：
      - network_nodes.shp
      - network_edges.shp
    """
    node_path = os.path.join(topo_folder, "network_nodes.shp")
    edge_path = os.path.join(topo_folder, "network_edges.shp")
    if not (os.path.exists(node_path) and os.path.exists(edge_path)):
        raise FileNotFoundError(
            f"❌ 未找到拓扑文件：\n{node_path}\n{edge_path}\n请检查 TOPO_DATA_ROOT / BASE_DIR"
        )

    nodes = gpd.read_file(node_path)
    edges = gpd.read_file(edge_path)

    # 字段兼容（如有不同字段名可在这里加映射）
    if 'node_id' not in nodes.columns:
        for c in ['id', 'ID', 'nid']:
            if c in nodes.columns:
                nodes = nodes.rename(columns={c: 'node_id'})
                break
    if 'node_id' not in nodes.columns:
        raise ValueError(f"❌ nodes 缺少 node_id 字段，当前列={list(nodes.columns)}")

    if 'from_node' not in edges.columns:
        for c in ['u', 'from', 'src']:
            if c in edges.columns:
                edges = edges.rename(columns={c: 'from_node'})
                break
    if 'to_node' not in edges.columns:
        for c in ['v', 'to', 'dst']:
            if c in edges.columns:
                edges = edges.rename(columns={c: 'to_node'})
                break

    if 'length_m' not in edges.columns:
        # 没有就用几何长度（若是经纬度坐标不准，建议你提前算好length_m）
        edges['length_m'] = edges.geometry.length

    G = nx.Graph()

    # 节点
    for _, row in nodes.iterrows():
        nid = int(row['node_id'])
        G.add_node(nid, pos=(row.geometry.x, row.geometry.y))

    # 边：同时存 length(最短路距离) 与 weight(用于Hamiltonian)
    for _, row in edges.iterrows():
        u = int(row['from_node'])
        v = int(row['to_node'])
        L = float(row['length_m']) if float(row['length_m']) > 0 else 1.0
        w = 1.0 / L
        G.add_edge(u, v, length=L, weight=w)

    node_list = sorted(G.nodes())
    return G, nodes, node_list, edges


def select_candidate_starts(nodes_gdf, strategy='centroid'):
    """选择候选起点"""
    if strategy == 'centroid':
        avg_x, avg_y = nodes_gdf.geometry.x.mean(), nodes_gdf.geometry.y.mean()
        dists = (nodes_gdf.geometry.x - avg_x)**2 + (nodes_gdf.geometry.y - avg_y)**2
        return [int(nodes_gdf.loc[dists.idxmin(), 'node_id'])]

    elif strategy == 'grid':
        candidates = []
        cx, cy = nodes_gdf.geometry.x.mean(), nodes_gdf.geometry.y.mean()
        minx, miny, maxx, maxy = nodes_gdf.total_bounds
        targets = [
            (cx, cy),
            (minx + (maxx-minx)*0.25, cy), (minx + (maxx-minx)*0.75, cy),
            (cx, miny + (maxy-miny)*0.25), (cx, miny + (maxy-miny)*0.75)
        ]
        for tx, ty in targets:
            dists = (nodes_gdf.geometry.x - tx)**2 + (nodes_gdf.geometry.y - ty)**2
            candidates.append(int(nodes_gdf.loc[dists.idxmin(), 'node_id']))
        return list(set(candidates))

    return []


def run_simulation(G, start_node, node_list, dist_array, gammas, steps, dt_sim=1.0):
    """批量运行CTQW模拟"""
    n = len(node_list)
    start_idx = node_list.index(start_node)

    # Hamiltonian 邻接矩阵（使用 weight=1/length）
    A = nx.to_numpy_array(G, nodelist=node_list, weight='weight')

    results = {}
    for g in gammas:
        if g <= 0:
            continue
        H = g * A
        U = scipy.linalg.expm(-1j * H * dt_sim)

        psi = np.zeros(n, dtype=complex)
        psi[start_idx] = 1.0

        seq = []
        for _ in range(steps):
            psi = U @ psi
            prob = np.abs(psi) ** 2
            msd = np.sum(prob * (dist_array ** 2))
            seq.append(msd)

        results[g] = np.array(seq, dtype=float)

    return results


def align_and_fit(sim_results, real_time, real_msd, dt_sim):
    """
    原始空间NNLS缩放对齐量级；
    log-space MSE 比较曲线形状（alpha趋势）
    """
    if not sim_results:
        return None, np.inf, None

    steps = len(next(iter(sim_results.values())))
    sim_time = np.arange(1, steps + 1) * dt_sim

    if AUTO_SCALE_TIME:
        scale = real_time[0] / sim_time[0] if len(real_time) > 0 else 1.0
        sim_time = sim_time * scale

    t_min = max(real_time.min(), sim_time.min())
    t_max = min(real_time.max(), sim_time.max())
    mask = (real_time >= t_min) & (real_time <= t_max)
    if np.sum(mask) < 3:
        return None, np.inf, None

    t_target = real_time[mask]
    y_target = real_msd[mask]
    log_y_target = np.log(np.maximum(y_target, 1e-9))

    best_g, best_mse, best_pred_full = None, np.inf, None

    for g, y_sim in sim_results.items():
        f = interp1d(sim_time, y_sim, kind='linear', fill_value="extrapolate")
        y_interp = f(t_target)

        coef, _ = nnls(y_interp.reshape(-1, 1), y_target)
        scale_factor = float(coef[0]) if len(coef) else 1.0

        y_scaled = y_interp * scale_factor
        log_y_scaled = np.log(np.maximum(y_scaled, 1e-9))
        mse_log = np.mean((log_y_target - log_y_scaled) ** 2)

        if mse_log < best_mse:
            best_mse = mse_log
            best_g = g
            f_full = interp1d(sim_time, y_sim, kind='linear', fill_value="extrapolate")
            best_pred_full = f_full(real_time) * scale_factor

    return best_g, best_mse, best_pred_full


def plot_result(time, y_true, a_true, y_pred, a_pred, gamma, save_dir):
    """绘制 MSD(t) + alpha(t) 双图"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

    # 左：MSD
    ax1.plot(time, y_true, 'o', label='真实 MSD', markersize=4, alpha=0.8)
    ax1.plot(time, y_pred, '--', label=f'拟合 MSD ($\\gamma={gamma:.2f}$)', linewidth=2)
    ax1.set_xlabel('时间 $t$')
    ax1.set_ylabel('MSD(t)')
    ax1.set_title('MSD(t) 拟合效果')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # 右：alpha
    ax2.plot(time, a_true, '-', marker='o', markersize=3, label='真实 $\\alpha(t)$', alpha=0.9)
    ax2.plot(time, a_pred, '-', marker='s', markersize=3, label='拟合 $\\alpha(t)$', alpha=0.8)
    ax2.axhline(1.0, color='k', linestyle='--', alpha=0.7, label='正常扩散 ($\\alpha=1$)')
    ax2.set_xlabel('时间 $t$')
    ax2.set_ylabel('$\\alpha(t)$')
    ax2.set_title('扩散指数对比')
    ax2.legend(fontsize=9, ncol=2)
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(-0.2, 3.2)

    plt.tight_layout()
    out_png = os.path.join(save_dir, 'MSD_and_Anomalous_Exponent_Analysis.png')
    plt.savefig(out_png, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✅ 图已保存: {out_png}")


def pipeline_single_case(real_file):
    filename = os.path.basename(real_file)
    case_name = os.path.splitext(filename)[0]
    print(f"\n🧩 正在分析: {case_name}")

    # 1) 真实MSD
    info = get_real_data_info(real_file)

    # 2) 路网（固定同目录）
    G, nodes_gdf, node_list, _ = build_graph(TOPO_DATA_ROOT)

    # 3) 候选起点
    print(f"   📍 搜索最佳起点 (策略: {START_NODE_STRATEGY})...")
    start_candidates = select_candidate_starts(nodes_gdf, START_NODE_STRATEGY)
    if not start_candidates:
        print("   ❌ 没有候选起点")
        return None

    # 4) 预计算候选起点最短路距离（用 length）
    dists_map = {}
    for sn in start_candidates:
        try:
            d = nx.single_source_dijkstra_path_length(G, sn, weight='length')
            dists_map[sn] = np.array([d.get(n, 0.0) for n in node_list], dtype=float)
        except Exception as e:
            print(f"   ⚠️ 起点 {sn} dijkstra失败: {e}")

    coarse_gammas = np.arange(10, GAMMA_MAX, STEP_COARSE).tolist() + [0.1, 1.0, 5.0]
    coarse_gammas = sorted(list(set(coarse_gammas)))

    # 5) 用粗搜锁定起点
    best_start_node, best_start_mse = None, np.inf
    for sn in tqdm(start_candidates, desc="   遍历候选起点", unit="node"):
        if sn not in dists_map:
            continue
        res = run_simulation(G, sn, node_list, dists_map[sn], coarse_gammas, steps=50, dt_sim=1.0)
        g, mse, _ = align_and_fit(res, info['time'], info['msd'], dt_sim=1.0)
        if mse < best_start_mse:
            best_start_mse = mse
            best_start_node = sn

    if best_start_node is None:
        print("   ❌ 无法锁定起点")
        return None

    print(f"   ✅ 最佳起点锁定: Node {best_start_node}")
    dist_array = dists_map[best_start_node]

    # 6) 三级Gamma搜索
    print("   🔍 Phase 1: 粗略搜索 Gamma...")
    res1 = run_simulation(G, best_start_node, node_list, dist_array, coarse_gammas, steps=100, dt_sim=1.0)
    g1, _, _ = align_and_fit(res1, info['time'], info['msd'], dt_sim=1.0)
    print(f"      -> 初步 Gamma: {g1}")

    print("   🎯 Phase 2: 中级搜索 Gamma...")
    min_g2 = max(0.1, g1 - 50)
    max_g2 = min(GAMMA_MAX, g1 + 50)
    gammas2 = np.arange(min_g2, max_g2, STEP_MEDIUM)
    res2 = run_simulation(G, best_start_node, node_list, dist_array, gammas2, steps=100, dt_sim=1.0)
    g2, _, _ = align_and_fit(res2, info['time'], info['msd'], dt_sim=1.0)
    print(f"      -> 进阶 Gamma: {g2}")

    print("   🔬 Phase 3: 高精微调...")
    min_g3 = max(0.01, g2 - 5)
    max_g3 = min(GAMMA_MAX, g2 + 5)
    gammas3 = np.arange(min_g3, max_g3, STEP_FINE)
    if len(gammas3) > 1000:
        gammas3 = np.arange(min_g3, max_g3, 0.05)

    res3 = run_simulation(G, best_start_node, node_list, dist_array, gammas3, steps=100, dt_sim=1.0)
    g_final, mse_final, y_pred_final = align_and_fit(res3, info['time'], info['msd'], dt_sim=1.0)
    print(f"   🏆 最终结果: Gamma = {g_final:.4f}")

    # 7) alpha与绘图
    alpha_pred = compute_alpha(y_pred_final, info['time'])

    save_dir = os.path.join(OUTPUT_ROOT, case_name)
    os.makedirs(save_dir, exist_ok=True)

    plot_result(info['time'], info['msd'], info['alpha'], y_pred_final, alpha_pred, g_final, save_dir)

    # 保存结果
    out_csv = os.path.join(save_dir, "final_result.csv")
    pd.DataFrame({
        'Time': info['time'],
        'Real_MSD': info['msd'],
        'Fit_MSD': y_pred_final,
        'Real_Alpha': info['alpha'],
        'Fit_Alpha': alpha_pred
    }).to_csv(out_csv, index=False, encoding='utf-8-sig')
    print(f"✅ 已保存: {out_csv}")

    return {'File': case_name, 'Gamma': g_final, 'MSE_log': mse_final, 'Start_Node': best_start_node}


# ==============================================================================
# 🚀 主程序
# ==============================================================================
if __name__ == "__main__":
    os.makedirs(OUTPUT_ROOT, exist_ok=True)
    os.makedirs(LIB_CACHE_ROOT, exist_ok=True)

    print("🚀 启动全自动量子求解器（适配你的 Nantong/聚类1 文件结构）...")

    # 你的真实MSD是：聚类1的MSD变化以及扩散指数α.csv
    # 这里用关键字匹配，目录里有多个也会一起跑
    files = []
    files += glob.glob(os.path.join(REAL_DATA_ROOT, "*MSD*.csv"))
    files += glob.glob(os.path.join(REAL_DATA_ROOT, "*msd*.csv"))
    files += glob.glob(os.path.join(REAL_DATA_ROOT, "*扩散指数*.csv"))
    files += glob.glob(os.path.join(REAL_DATA_ROOT, "*alpha*.csv"))
    files = sorted(list(set(files)))

    if not files:
        print("❌ 未找到 MSD csv 文件。请确认目录下存在：聚类1的MSD变化以及扩散指数α.csv")
    else:
        summary = []
        for f in tqdm(files, desc="处理MSD文件", unit="file"):
            try:
                res = pipeline_single_case(f)
                if res:
                    summary.append(res)
            except Exception as e:
                print(f"⚠️ 文件处理失败: {f}\n   错误: {e}")

        if summary:
            report_path = os.path.join(OUTPUT_ROOT, "Final_Report.csv")
            pd.DataFrame(summary).to_csv(report_path, index=False, encoding='utf-8-sig')
            print(f"\n🎉 全部完成！汇总报告：{report_path}")
