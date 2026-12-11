import matplotlib

# 使用非交互式绘图后端，适合网页服务器
matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np


def plot_scores(scores, output_path):

    # 1. 生成图库记录编号
    indices = np.arange(1, len(scores) + 1)

    # 2. 找到匹配度最高的记录
    best_index = np.argmax(scores)

    # 3. 设置柱子的颜色
    colors = ['steelblue'] * len(scores)
    colors[best_index] = 'seagreen'

    # 4. 创建画布和坐标轴
    fig, ax = plt.subplots(figsize=(10, 5))

    # 5. 绘制柱状图
    ax.bar(indices, scores, color=colors)

    # 6. 设置标题和坐标轴
    ax.set_title('CLIP Similarity Scores')
    ax.set_xlabel('Gallery Record ID')
    ax.set_ylabel('Cosine Similarity')
    ax.set_xticks(indices)
    ax.axhline(0, color='gray', linewidth=0.8)

    # 7. 在柱子上标注分数
    for i, score in enumerate(scores):
        ax.annotate(
            f'{score:.3f}',
            (indices[i], score),
            xytext=(0, 4 if score >= 0 else -4),
            textcoords='offset points',
            ha='center',
            va='bottom' if score >= 0 else 'top'
        )

    # 8. 保存图片并释放画布
    ax.margins(y=0.15)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)