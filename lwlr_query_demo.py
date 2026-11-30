"""在 ex0.txt 上演示局部加权线性回归 (lwlr) 中"查询点"和"权重"的含义。"""
import os

import numpy as np
import matplotlib.pyplot as plt

import regression

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

K = 0.1
QUERIES = [0.25, 0.75]
COLORS = ['#d62728', '#2ca02c']

xArr, yArr = regression.loadDataSet('ex0.txt')
X = np.array(xArr)
y = np.array(yArr)
x = X[:, 1]


def weights_for(xq, k):
    """与 lwlr 中 weights[j,j] 的计算相同。"""
    testPoint = np.array([1.0, xq])
    diff = X - testPoint
    return np.exp((diff ** 2).sum(axis=1) / (-2.0 * k ** 2))


def local_fit(xq, k):
    """θ = (XᵀWX)⁻¹XᵀWy，以及用 regression.lwlr 算出的预测值做核对。"""
    W = np.diag(weights_for(xq, k))
    theta = np.linalg.solve(X.T @ W @ X, X.T @ W @ y)
    yq = float(regression.lwlr(np.asmatrix([1.0, xq]), xArr, yArr, k).item())
    assert abs(yq - (theta[0] + theta[1] * xq)) < 1e-8
    return theta, yq


ws = np.asarray(regression.standRegres(xArr, yArr)).ravel()

fig, axes = plt.subplots(2, 3, figsize=(18, 9.5), gridspec_kw=dict(height_ratios=[2.2, 1]))
fig.suptitle('局部加权线性回归：每个查询点都用"附近的样本"单独拟合一条直线（k = %.2f）' % K,
             fontsize=16, fontweight='bold')

for col, (xq, color) in enumerate(zip(QUERIES, COLORS)):
    w = weights_for(xq, K)
    theta, yq = local_fit(xq, K)
    order = np.argsort(w)

    ax = axes[0, col]
    sc = ax.scatter(x[order], y[order], c=w[order], cmap='Blues', vmin=0, vmax=1,
                    s=12 + 110 * w[order], edgecolors='gray', linewidths=0.4, zorder=2)
    ax.plot([0, 1], [ws[0], ws[0] + ws[1]], color='gray', ls=':', lw=1.5,
            label='普通线性回归（全局一条直线）')
    xs = np.linspace(max(0, xq - 2.5 * K), min(1, xq + 2.5 * K), 50)
    ax.plot(xs, theta[0] + theta[1] * xs, color=color, lw=3, zorder=3,
            label='局部直线 y = %.2f + %.2f x' % (theta[0], theta[1]))
    ax.axvline(xq, color=color, ls='--', lw=1.2, zorder=1)
    ax.scatter([xq], [yq], marker='*', s=420, c=color, edgecolors='k', zorder=5,
               label='预测值 ŷ(%.2f) = %.3f' % (xq, yq))
    ax.annotate('查询点 x = %.2f\n（要预测的位置）' % xq, xy=(xq, 2.9), ha='center', va='bottom',
                fontsize=11, color=color, fontweight='bold', zorder=6,
                bbox=dict(fc='white', ec=color, alpha=0.9, boxstyle='round,pad=0.3'))
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(2.85, 5.0)
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.set_title('查询点 x = %.2f：颜色越深、点越大，权重越高' % xq, fontsize=12)
    ax.legend(loc='upper left', fontsize=9.5)
    fig.colorbar(sc, ax=ax, fraction=0.04, pad=0.01, label='权重 w')

    axw = axes[1, col]
    xx = np.linspace(0, 1, 400)
    axw.plot(xx, np.exp(-(xx - xq) ** 2 / (2 * K ** 2)), color=color, lw=2)
    axw.scatter(x, w, s=10, c='#1f77b4', zorder=3)
    for d, lab in [(K, 'k'), (2 * K, '2k')]:
        for s in (-1, 1):
            xd = xq + s * d
            if 0 <= xd <= 1:
                wd = np.exp(-d ** 2 / (2 * K ** 2))
                axw.plot([xd, xd], [0, wd], color='gray', ls=':', lw=1)
                axw.text(xd + s * 0.012, wd + 0.06, '%s: %.2f' % (lab, wd), ha='left' if s > 0 else 'right',
                         fontsize=8.5, color='dimgray', bbox=dict(fc='white', ec='none', pad=0.5))
    axw.axvline(xq, color=color, ls='--', lw=1.2)
    axw.set_xlim(-0.02, 1.02)
    axw.set_ylim(0, 1.25)
    axw.set_xlabel('训练样本的 x')
    axw.set_ylabel('权重 w')
    axw.set_title('w = exp(−(x − %.2f)² / (2k²))，有效样本约 %.0f 个（权重之和）' % (xq, w.sum()), fontsize=11)

# 第三列：对很多查询点重复上面的过程，连起来就是 LWLR 曲线
ax = axes[0, 2]
ax.scatter(x, y, s=10, c='lightgray', edgecolors='gray', linewidths=0.3, label='训练数据')
grid = np.linspace(0, 1, 60)
preds = [local_fit(q, K)[1] for q in grid]
ax.plot(grid, preds, color='#ff7f0e', lw=1.5, alpha=0.8, label='60 个查询点的预测值连成的曲线')
ax.scatter(grid, preds, s=14, c='#ff7f0e', zorder=3)
ax.plot([0, 1], [ws[0], ws[0] + ws[1]], color='gray', ls=':', lw=1.5, label='普通线性回归')
for xq, color in zip(QUERIES, COLORS):
    theta, yq = local_fit(xq, K)
    ax.scatter([xq], [yq], marker='*', s=420, c=color, edgecolors='k', zorder=5)
    ax.annotate('左边两张图\n的预测值', xy=(xq, yq), xytext=(xq + 0.05, yq - 0.45), fontsize=9.5, color=color,
                arrowprops=dict(arrowstyle='->', color=color))
ax.set_xlim(-0.02, 1.02)
ax.set_ylim(2.85, 5.0)
ax.set_xlabel('x')
ax.set_ylabel('y')
ax.set_title('对每个查询点都重复一次，连起来就是 LWLR 曲线', fontsize=12)
ax.legend(loc='upper left', fontsize=9.5)

# 第三列下方：k 控制"局部"的范围
axk = axes[1, 2]
xx = np.linspace(0, 1, 400)
for k, ls in [(0.5, '-'), (0.1, '-'), (0.03, '-'), (0.01, '-')]:
    axk.plot(xx, np.exp(-(xx - 0.5) ** 2 / (2 * k ** 2)), ls=ls, lw=2, label='k = %g' % k)
axk.axvline(0.5, color='gray', ls='--', lw=1)
axk.set_xlim(-0.02, 1.02)
axk.set_ylim(0, 1.25)
axk.set_xlabel('训练样本的 x（查询点 x = 0.5）')
axk.set_ylabel('权重 w')
axk.set_title('k 越小，"附近"的范围越窄', fontsize=11)
axk.legend(loc='upper right', fontsize=9, ncol=2)

fig.tight_layout(rect=(0, 0, 1, 0.95))
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'lwlr_query_demo.png')
fig.savefig(out, dpi=110)
print('图片已保存:', out)
for xq in QUERIES:
    w = weights_for(xq, K)
    theta, yq = local_fit(xq, K)
    print('查询点 x=%.2f: 局部直线 y=%.3f+%.3fx, 预测 %.3f, 权重>0.5 的样本 %d 个, 权重<0.01 的样本 %d 个'
          % (xq, theta[0], theta[1], yq, (w > 0.5).sum(), (w < 0.01).sum()))
plt.show()
