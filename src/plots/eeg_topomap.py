# 用 MNE 绘制 EEG 地形图（topomap）
# 数据为人工生成，仅用于演示：类别 1 的试次在左侧额-中央区有一个正性成分，
# 在右侧顶-中央区有一个较弱的负性成分。

from pathlib import Path

import matplotlib.pyplot as plt
import mne
import numpy as np

# 0. 中文字体设置（macOS 自带字体，按优先级回退）
plt.rcParams['font.sans-serif'] = [
    'PingFang SC',
    'Hiragino Sans GB',
    'Heiti SC',
    'Arial Unicode MS',
    'DejaVu Sans',
]
plt.rcParams['axes.unicode_minus'] = False

# 1. 通道设置：BioSemi64 标准电极帽，只取其中 22 个通道
fs = 250.0          # 采样率
n_samples = 500     # 单个试次 2 s
n_trials = 120

biosemi_montage = mne.channels.make_standard_montage('biosemi64')
index = [37, 9, 10, 46, 45, 44, 13, 12, 11, 47, 48, 49, 50,
         17, 18, 31, 55, 54, 19, 30, 56, 29]

info_full = mne.create_info(ch_names=biosemi_montage.ch_names, sfreq=fs, ch_types='eeg')
info_full.set_montage(biosemi_montage)
info = mne.pick_info(info_full, sel=index)  # 按索引选通道，电极位置按名字匹配

# 2. 生成模拟数据
rng = np.random.default_rng(42)

# 所选电极在头顶平面的二维坐标（米），用来定义空间分布
pos = np.array([info_full['chs'][i]['loc'][:2] for i in index])


def gauss(center, sigma):
    return np.exp(-((pos - center) ** 2).sum(axis=1) / (2 * sigma ** 2))


# 左侧额-中央正性源 + 右侧顶-中央负性源（单位 µV，时间平均后约为 1~2 µV）
gain = (20.0 * gauss(np.array([-0.035, 0.045]), 0.040)
        - 12.0 * gauss(np.array([0.030, -0.035]), 0.035))

t = np.arange(n_samples) / fs
erp = np.exp(-((t - 0.35) / 0.06) ** 2)  # 单个正性峰，时间平均不为零

n_class1 = n_trials // 2
label = np.zeros(n_trials, dtype=int)
label[:n_class1] = 1
rng.shuffle(label)

# data - (samples, channels, trials)
data = np.zeros((n_samples, len(index), n_trials))
for k, lab in enumerate(label):
    amp = 1.0 if lab == 1 else 0.25  # 只有类别 1 有明显成分
    signal = amp * np.outer(gain, erp) # signal (channels, samples)
    noise = rng.normal(0, 0.35, size=(len(index), n_samples))
    data[:, :, k] = (signal + noise).T

# 3. 取类别 1 的试次，做试次平均和时间平均
data = np.transpose(data, (2, 1, 0))  # (trials, channels, samples)
data_draw = data[np.where(label == 1)]

mean_trial = np.mean(data_draw, axis=0)  # 试次平均 (channels, samples)
mean_ch = np.mean(mean_trial, axis=1)    # 时间平均 (channels,)

# 4. 绘制地形图
fig, ax = plt.subplots(figsize=(5.5, 5))
im, cn = mne.viz.plot_topomap(
    mean_ch, info, axes=ax, show=False,
    cmap='RdBu_r', contours=6, sensors=True,
)
fig.colorbar(im, ax=ax, label='幅值 (µV)')
ax.set_title('类别 1 平均地形图', fontsize=12)

out = Path('figures')
out.mkdir(exist_ok=True)
fig.savefig(out / 'eeg_topomap.png', dpi=200, bbox_inches='tight')
plt.show()
