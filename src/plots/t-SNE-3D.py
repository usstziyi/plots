import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.datasets import make_classification

# 0. 中文字体设置（macOS 自带字体，按优先级回退）
plt.rcParams['font.sans-serif'] = [
    'PingFang SC',
    'Hiragino Sans GB',
    'Heiti SC',
    'Arial Unicode MS',
    'DejaVu Sans',
]
plt.rcParams['axes.unicode_minus'] = False

# 1. 生成四分类模拟数据（高维特征）
# 50 维里只有 25 维有意义（15 informative + 10 redundant），剩下 25 维是纯噪声。
# X(600,50),y(600,)
X, y = make_classification(
    n_samples=600,
    n_features=50,
    n_informative=15, # 其中 15 维是真正携带类别区分信息的特征
    n_redundant=10, # 再生成 10 维冗余特征，它们是那 15 维信息特征的线性组合（本身不含新信息）
    n_classes=4,
    n_clusters_per_class=1, # 每个类别只由 1 个簇构成
    class_sep=2.5, # 拉开类中心间距，信噪比更高，四类才能被 t-SNE 分开
    random_state=42
)

# 2. t-SNE 降维到三维
# perplexity 通常取 5~50，样本量较小时取小一些
tsne = TSNE(
    n_components=3, # 这里是三维
    perplexity=15,
    learning_rate='auto',
    init='pca',
    random_state=42,
    max_iter=2000
)
# X_tsne(600,3),三维坐标
X_tsne = tsne.fit_transform(X)
print("实际迭代次数:", tsne.n_iter_)

# 3. 按类别分别绘制，确保图例清晰
fig = plt.figure(figsize=(9, 7))
ax = fig.add_subplot(111, projection='3d') # 关键：三维坐标系
colors = ['tab:blue', 'tab:orange', 'tab:green', 'tab:red']
markers = ['o', 's', '^', 'D']
class_names = ['类别 0', '类别 1', '类别 2', '类别 3']

for i, (color, marker, name) in enumerate(zip(colors, markers, class_names)):
    mask = (y == i)
    ax.scatter(
        X_tsne[mask, 0], # x
        X_tsne[mask, 1], # y
        X_tsne[mask, 2], # z
        c=color,
        marker=marker,
        label=name,
        alpha=0.75,
        edgecolors='white',
        linewidths=0.5,
        s=50,
        depthshade=True # 远处的点自动变淡，增强立体感
    )

ax.set_title('t-SNE 三维四分类可视化', fontsize=14)
ax.set_xlabel('t-SNE 维度 1')
ax.set_ylabel('t-SNE 维度 2')
ax.set_zlabel('t-SNE 维度 3')
ax.legend(title='类别', loc='best', framealpha=0.9)

ax.set_xticks([]) # 去掉 x 轴刻度
ax.set_yticks([]) # 去掉 y 轴刻度
ax.set_zticks([]) # 去掉 z 轴刻度
ax.set_box_aspect((1, 1, 1)) # 三个坐标轴等长，避免拉伸变形
ax.view_init(elev=20, azim=135) # 调整观察角度（俯仰角、方位角）

plt.tight_layout()
plt.show()
