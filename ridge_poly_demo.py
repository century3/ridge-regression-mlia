"""用 9 次多项式拟合 10 个带噪声的点，演示岭回归中 λ 越大、参数越小、曲线越简单。"""
import os

import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

DEGREE = 9
LAMS = [0, 1e-6, 1e-3, 1, 100]

rng = np.random.default_rng(0)
x = np.linspace(0, 1, 10)
y = np.sin(2 * np.pi * x) + rng.normal(0, 0.2, x.size)
xTest = np.linspace(0, 1, 200)
yTrue = np.sin(2 * np.pi * xTest)


def poly(v):
    return np.vander(v, DEGREE + 1, increasing=True)   # 列: 1, x, x^2, ..., x^9


X = poly(x)
yMean = y.mean()

np.set_printoptions(precision=2, suppress=True, linewidth=150)
fig, axes = plt.subplots(1, len(LAMS), figsize=(20, 4.5), sharey=True)
for ax, lam in zip(axes, LAMS):
    # 截距不参与惩罚：特征和 y 都去均值后再做岭回归
    Xc = X[:, 1:] - X[:, 1:].mean(0)
    w = np.linalg.solve(Xc.T @ Xc + lam * np.eye(DEGREE), Xc.T @ (y - yMean))
    b = yMean - X[:, 1:].mean(0) @ w
    yFit = b + poly(xTest)[:, 1:] @ w
    trainRSS = ((y - (b + X[:, 1:] @ w)) ** 2).sum()
    testErr = ((yFit - yTrue) ** 2).mean()
    print('λ=%-6g max|w|=%10.1f  Σw²=%12.1f  训练RSS=%.3f  与真实曲线的误差=%.3f'
          % (lam, np.abs(w).max(), (w ** 2).sum(), trainRSS, testErr))
    print('        w =', w)

    ax.plot(xTest, yTrue, 'g--', lw=1.2, label='真实曲线 sin(2πx)')
    ax.plot(xTest, yFit, 'r', lw=2, label='拟合曲线')
    ax.scatter(x, y, s=30, c='b', zorder=3, label='训练数据')
    ax.set_ylim(-1.8, 1.8)
    ax.set_title('λ = %g\nmax|w| = %.1f' % (lam, np.abs(w).max()))
    ax.set_xlabel('x')
axes[0].set_ylabel('y')
axes[0].legend(loc='lower left', fontsize=9)
fig.suptitle('9 次多项式的岭回归：λ 越大，参数越小，曲线越平滑', fontsize=14)
fig.tight_layout()
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ridge_poly_demo.png')
fig.savefig(out, dpi=100)
print('图片已保存:', out)
plt.show()
