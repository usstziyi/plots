import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.datasets import make_classification

# 1. 生成四分类模拟数据（高维特征）
X, y = make_classification(
    n_samples=600,
    n_features=50,
    n_informative=15,
    n_redundant=10,
    n_classes=4,
    n_clusters_per_class=1,
    random_state=42
)

# 2. t-SNE 降维到二维
# perplexity 通常取 5~50，样本量较小时取小一些
tsne = TSNE(
    n_components=2,
    perplexity=30,
    learning_rate='auto',
    init='pca',
    random_state=42,
    max_iter=1000
)
X_tsne = tsne.fit_transform(X)

# 3. 按类别分别绘制，确保图例清晰
plt.figure(figsize=(9, 7))
colors = ['tab:blue', 'tab:orange', 'tab:green', 'tab:red']
markers = ['o', 's', '^', 'D']
class_names = ['类别 0', '类别 1', '类别 2', '类别 3']

for i, (color, marker, name) in enumerate(zip(colors, markers, class_names)):
    mask = (y == i)
    plt.scatter(
        X_tsne[mask, 0],
        X_tsne[mask, 1],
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
plt.grid(alpha=0.25)
plt.tight_layout()
plt.show()