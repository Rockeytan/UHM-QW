# -*- coding: utf-8 -*-
"""
Created on Sun Feb  1 12:05:27 2026

@author: user
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ===================== 基础设置 =====================
plt.rcParams['font.sans-serif'] = ['SimHei']   # 中文
plt.rcParams['axes.unicode_minus'] = False

# 地球半径（米）
R = 6371000  

def haversine(lon1, lat1, lon2, lat2):
    lon1, lat1, lon2, lat2 = map(np.radians, [lon1, lat1, lon2, lat2])
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = np.sin(dlat/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin(dlon/2)**2
    c = 2 * np.arcsin(np.sqrt(a))
    return R * c


# ===================== 1. 数据准备 =====================
df = pd.read_csv(r'I:\数据恢复\On the quantum nature of human mobility\结果数据\Nantong\整体情况\预处理后的轨迹数据.csv')
df['time'] = pd.to_datetime(df['time'])
df = df.sort_values(['id', 'time']).reset_index(drop=True)

# 相邻点
df['lon_next'] = df.groupby('id')['lon'].shift(-1)
df['lat_next'] = df.groupby('id')['lat'].shift(-1)
df['time_next'] = df.groupby('id')['time'].shift(-1)

# 单次飞行长度 & 时间差
df['flight_m'] = haversine(df['lon'], df['lat'], df['lon_next'], df['lat_next'])
df['dt'] = (df['time_next'] - df['time']).dt.total_seconds()

df = df.dropna(subset=['flight_m', 'dt'])
df = df[(df['flight_m'] > 0) & (df['dt'] > 0)]

# 瞬时速度
df['inst_speed_kmh'] = df['flight_m'] / df['dt'] * 3.6
df = df[(df['inst_speed_kmh'] > 0) & (df['inst_speed_kmh'] < 200)]

# ===================== 2. 轨迹级统计 =====================
traj_stats = (
    df.groupby('id')
      .agg(
          total_dist_m=('flight_m', 'sum'),
          total_time_s=('dt', 'sum')
      )
      .reset_index()
)

traj_stats['total_time_min'] = traj_stats['total_time_s'] / 60

# ===================== 3. 画图 =====================
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('基础统计分布概览: taxi_february_cleaned', fontsize=16)

# ---------- (a) 轨迹总位移 ----------
ax = axes[0, 0]
x = traj_stats['total_dist_m']
ax.hist(x, bins=50, color='#4C9BE8', alpha=0.8)
ax.set_title('轨迹总位移分布')
ax.set_xlabel('直线距离 (m)')
ax.set_ylabel('频数')

ax.text(
    0.98, 0.95,
    f'样本数: {len(x):,}\n'
    f'均值: {x.mean():.2f} m\n'
    f'中位数: {x.median():.2f} m\n'
    f'最大值: {x.max():.2f} m',
    transform=ax.transAxes,
    ha='right', va='top'
)

# ---------- (b) 轨迹总时长 ----------
ax = axes[0, 1]
x = traj_stats['total_time_min']
ax.set_xlim(0, 100)
ax.hist(x, bins=800, color='#3CB371', alpha=0.8)
ax.set_title('轨迹总时长分布')
ax.set_xlabel('持续时间 (min)')
ax.set_ylabel('频数')

ax.text(
    0.98, 0.95,
    f'样本数: {len(x):,}\n'
    f'均值: {x.mean():.2f} min\n'
    f'中位数: {x.median():.2f} min\n'
    f'最大值: {x.max():.2f} min',
    transform=ax.transAxes,
    ha='right', va='top'
)

# ---------- (c) 单次飞行长度 ----------
ax = axes[1, 0]
x = df['flight_m']
ax.hist(x, bins=80, color='#8A2BE2', alpha=0.7)
ax.set_title('单次飞行长度分布')
ax.set_xlabel('步长 (m)')
ax.set_ylabel('频数')

ax.text(
    0.98, 0.95,
    f'样本数: {len(x):,}\n'
    f'均值: {x.mean():.2f} m\n'
    f'中位数: {x.median():.2f} m\n'
    f'最大值: {x.max():.2f} m',
    transform=ax.transAxes,
    ha='right', va='top'
)

# ---------- (d) 瞬时速度 ----------
ax = axes[1, 1]
x = df['inst_speed_kmh']
ax.hist(x, bins=80, color='#FF6A6A', alpha=0.7)
ax.set_title('瞬时速度分布')
ax.set_xlabel('速度 (km/h)')
ax.set_ylabel('频数')

ax.text(
    0.98, 0.95,
    f'样本数: {len(x):,}\n'
    f'均值: {x.mean():.2f} km/h\n'
    f'中位数: {x.median():.2f} km/h\n'
    f'最大值: {x.max():.2f} km/h',
    transform=ax.transAxes,
    ha='right', va='top'
)

plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.show()


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from scipy.signal import savgol_filter
from scipy.stats import linregress
import warnings

warnings.filterwarnings("ignore")

# ============================
# 字体设置（中文可显示）
# ============================
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


# ============================
# 用户参数区
# ============================
ID_COL = 'id'
TIME_COL = 'time'
LAT_COL = 'lat'
LON_COL = 'lon'

MIN_TRAJECTORY_POINTS = 5          # 每条轨迹最少点数（出租车建议 ≥10）
TIME_INTERVALS_SEC = np.arange(60, 3600, 60)   # Δt: 60s ~ 2000s
TIME_TOLERANCE = 60                # 时间匹配容差（秒）
MIN_TOTAL_SAMPLES = 50             # 每个 Δt 的最小样本数
SAVGOL_WINDOW = 7                  # Savitzky–Golay 平滑窗口（奇数）
SAVGOL_ORDER = 2                   # 平滑阶数


# ============================
# 工具函数
# ============================
def haversine_distance(lat1, lon1, lat2, lon2):
    R = 6371000  # 地球半径（米）
    phi1 = np.radians(lat1)
    phi2 = np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlambda = np.radians(lon2 - lon1)
    a = np.sin(dphi/2)**2 + np.cos(phi1)*np.cos(phi2)*np.sin(dlambda/2)**2
    return 2 * R * np.arcsin(np.sqrt(a))


def ensure_datetime_column(df, time_col):
    if not pd.api.types.is_datetime64_any_dtype(df[time_col]):
        df = df.copy()
        df[time_col] = pd.to_datetime(df[time_col], errors='coerce')
    return df


def calculate_msd_individual(group, time_intervals, tolerance):
    group = group.sort_values('time').reset_index(drop=True)
    if len(group) < 2:
        return None

    times_sec = (group['time'].astype('int64') // 10**9).values
    lats = group['lat'].values
    lons = group['lon'].values

    msd_vals = []
    sample_counts = []

    for dt in time_intervals:
        dispsq = []
        for i in range(len(group)):
            t_target = times_sec[i] + dt
            diffs = np.abs(times_sec - t_target)
            j = np.argmin(diffs)
            if j > i and diffs[j] <= tolerance:
                d = haversine_distance(lats[i], lons[i], lats[j], lons[j])
                dispsq.append(d**2)

        sample_counts.append(len(dispsq))
        msd_vals.append(np.mean(dispsq) if dispsq else np.nan)

    return pd.DataFrame({
        'TimeInterval': time_intervals,
        'MSD': msd_vals,
        'SampleCount': sample_counts
    })


def fit_power_law_loglog(df):
    valid = df[(df['TimeInterval'] > 0) & (df['MSD_mean'] > 0)].dropna()
    if len(valid) < 2:
        return np.nan, np.nan, np.nan

    logt = np.log(valid['TimeInterval'])
    logmsd = np.log(valid['MSD_mean'])
    slope, intercept, r, _, _ = linregress(logt, logmsd)
    return np.exp(intercept), slope, r**2


def compute_alpha(msd, t, window, order):
    mask = (~np.isnan(msd)) & (msd > 0)
    alpha = np.full_like(msd, np.nan)

    logt = np.log(t[mask])
    logmsd = np.log(msd[mask])

    if len(logmsd) >= window and window % 2 == 1:
        logmsd = savgol_filter(logmsd, window, order)

    alpha_clean = np.gradient(logmsd, logt)
    alpha[mask] = alpha_clean
    return alpha


def find_transition(t, alpha):
    mask = (~np.isnan(alpha))
    t, alpha = t[mask], alpha[mask]
    for i in range(1, len(alpha)):
        if alpha[i-1] > 1 and alpha[i] <= 1:
            return t[i], alpha[i]
    return np.nan, np.nan


# ============================
# 🚀 主流程
# ============================

data = pd.read_csv(r'I:\数据恢复\On the quantum nature of human mobility\结果数据\Nantong\整体情况\预处理后的轨迹数据.csv')
data = ensure_datetime_column(data, TIME_COL)

# 2. 轨迹筛选
counts = data[ID_COL].value_counts()
valid_ids = counts[counts >= MIN_TRAJECTORY_POINTS].index
data = data[data[ID_COL].isin(valid_ids)].copy()

data = data[[ID_COL, TIME_COL, LAT_COL, LON_COL]]
data.columns = ['id', 'time', 'lat', 'lon']
data = data.sort_values(['id', 'time']).reset_index(drop=True)

print(f"✅ 有效轨迹数: {data['id'].nunique():,}")
print(f"✅ 数据点总数: {len(data):,}")

# 3. 个体 MSD
msd_all = []
for uid, grp in tqdm(data.groupby('id'), desc='计算个体 MSD', unit='traj'):
    res = calculate_msd_individual(grp, TIME_INTERVALS_SEC, TIME_TOLERANCE)
    if res is not None:
        res['id'] = uid
        msd_all.append(res)

msd_df = pd.concat(msd_all, ignore_index=True)

# 4. 群体平均 MSD
msd_group = (
    msd_df.groupby('TimeInterval')
          .agg(
              MSD_mean=('MSD', 'mean'),
              TotalSamples=('SampleCount', 'sum')
          )
          .reset_index()
)

valid_msd = msd_group[msd_group['TotalSamples'] >= MIN_TOTAL_SAMPLES].copy()

# 5. 全局拟合
a, b, r2 = fit_power_law_loglog(valid_msd)

# 6. α(t)
valid_msd['Alpha'] = compute_alpha(
    valid_msd['MSD_mean'].values,
    valid_msd['TimeInterval'].values,
    SAVGOL_WINDOW,
    SAVGOL_ORDER
)

# 7. 转变点
tc, alpha_c = find_transition(
    valid_msd['TimeInterval'].values,
    valid_msd['Alpha'].values
)

# ============================
# 📊 绘图
# ============================
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 9), sharex=True)

# MSD
ax1.scatter(valid_msd['TimeInterval'], valid_msd['MSD_mean'],
            s=50, color='steelblue', edgecolor='black', label='MSD')
if not np.isnan(b):
    tfit = np.logspace(np.log10(valid_msd['TimeInterval'].min()),
                       np.log10(valid_msd['TimeInterval'].max()), 200)
    ax1.plot(tfit, a * tfit**b, 'r-', lw=2,
             label=f'MSD ∝ t^{b:.2f} (R²={r2:.2f})')

ax1.set_xscale('log')
ax1.set_yscale('log')
ax1.set_ylabel('MSD (m²)')
ax1.set_title('MSD 与局部扩散指数 α(t)')
ax1.legend()
ax1.grid(True, which='both', ls='--', alpha=0.5)

# α(t)
ax2.plot(valid_msd['TimeInterval'], valid_msd['Alpha'], 'g-', lw=2.5)
ax2.axhline(1.0, color='gray', ls='--')
ax2.set_xlabel('Δt (s)')
ax2.set_ylabel('α(t)')
ax2.set_ylim(0, 3)
ax2.grid(True, which='both', ls='--', alpha=0.5)

if not np.isnan(tc):
    ax2.axvline(tc, color='red', lw=2)
    ax2.annotate(f'tc={tc:.0f}s\nα={alpha_c:.2f}',
                 xy=(tc, alpha_c),
                 xytext=(tc*1.3, alpha_c+0.3),
                 arrowprops=dict(arrowstyle='->', color='red'))

plt.tight_layout()
plt.show()

# ============================
# 输出结果
# ============================
print("\n📊 结果汇总")
print(f"全局扩散指数 b = {b:.3f}")
if not np.isnan(tc):
    print(f"首次转变时间 tc = {tc:.0f} s ({tc/60:.1f} min)")
else:
    print("未检测到 α>1 → α≤1 转变")
    
valid_msd.to_csv(r'I:\数据恢复\On the quantum nature of human mobility\结果数据\Nantong\整体情况\整体轨迹的MSD变化以及扩散指数α.csv')
