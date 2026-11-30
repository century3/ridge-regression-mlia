"""调用 regression.ridgeTest 在 abalone.txt 上测试 30 个 λ，画出回归系数随 log(λ) 的变化。"""
import os

import numpy as np
import matplotlib.pyplot as plt

import regression

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

FEATURES = ['性别', '长度', '直径', '高度', '整体重量', '去壳重量', '内脏重量', '壳重']

abX, abY = regression.loadDataSet('abalone.txt')
ridgeWeights = regression.ridgeTest(abX, abY)   # 30 x 8，第 i 行对应 λ = exp(i - 10)
logLam = np.arange(ridgeWeights.shape[0]) - 10  # log(λ) = i - 10

fig, ax = plt.subplots(figsize=(11, 6.5))
for j, name in enumerate(FEATURES):
    ax.plot(logLam, ridgeWeights[:, j], marker='o', ms=3, lw=1.8, label=name)
ax.axhline(0, color='gray', lw=0.8, ls='--')
ax.set_xlabel('log(λ)')
ax.set_ylabel('回归系数 w')
ax.set_title('岭回归：abalone 数据集的回归系数随 log(λ) 的变化（30 个 λ）', fontsize=13)
ax.legend(loc='upper right', fontsize=10)
ax.grid(alpha=0.3)
fig.tight_layout()

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ridge_weights_vs_loglam.png')
fig.savefig(out, dpi=110)
print('图片已保存:', out)
np.set_printoptions(precision=4, suppress=True, linewidth=120)
for i in (0, 10, 15, 20, 29):
    print('log(λ)=%3d:' % logLam[i], ridgeWeights[i])
plt.show()
