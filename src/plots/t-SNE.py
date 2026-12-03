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
# 也就是说真实有效的信息维度只有 15 维左右，剩下都是干扰项。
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

# 2. t-SNE 降维到二维
# perplexity 通常取 5~50，样本量较小时取小一些
tsne = TSNE(
    n_components=2,
    perplexity=15,
    learning_rate='auto',
    init='pca',
    random_state=42,
    max_iter=2000
)
# X_tsne(600,2),二维坐标
X_tsne = tsne.fit_transform(X)
print("实际迭代次数:", tsne.n_iter_)

# 3. 按类别分别绘制，确保图例清晰
plt.figure(figsize=(9, 7))
colors = ['tab:blue', 'tab:orange', 'tab:green', 'tab:red']
markers = ['o', 's', '^', 'D']
class_names = ['类别 0', '类别 1', '类别 2', '类别 3']

for i, (color, marker, name) in enumerate(zip(colors, markers, class_names)):
    mask = (y == i)
    plt.scatter(
        X_tsne[mask, 0], # x
        X_tsne[mask, 1], # y
        c=color,
        marker=marker,
        label=name,
        alpha=0.75,
        edgecolors='white',
        linewidths=0.5,
        s=50
    )

plt.title('t-SNE 四分类可视化', fontsize=14)
plt.xlabel('t-SNE 维度 1')
plt.ylabel('t-SNE 维度 2')
plt.legend(title='类别', loc='best', framealpha=0.9)
plt.xticks([])  # 去掉 x 轴刻度
plt.yticks([])  # 去掉 y 轴刻度
plt.tight_layout()
plt.show()