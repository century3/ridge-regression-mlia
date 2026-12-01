# 岭回归与线性回归的缩减方法（《机器学习实战》第 8 章 · Python 3）

本项目是《机器学习实战》（*Machine Learning in Action*）第 8 章“预测数值型数据：回归”的 Python 3 实现，适配 NumPy 2.x 与新版 matplotlib。内容包括：

- 普通最小二乘线性回归（OLS）
- 局部加权线性回归（LWLR）
- **岭回归（Ridge Regression）** 及其系数路径
- 前向逐步回归（Forward Stagewise，与 Lasso 近似）
- 用交叉验证为岭回归选择 λ，并预测二手乐高套装价格

README 后半部分详细推导了这些方法背后的数学原理。

## 目录

- [文件说明](#文件说明)
- [快速开始](#快速开始)
- [数学原理](#数学原理)
  - [1. 普通最小二乘与正规方程](#1-普通最小二乘与正规方程)
  - [2. 为什么 XᵀX 会不可逆](#2-为什么-xᵀx-会不可逆)
  - [3. 岭回归](#3-岭回归)
  - [4. 岭回归为什么能压缩不重要的参数](#4-岭回归为什么能压缩不重要的参数)
  - [5. 偏差与方差的权衡](#5-偏差与方差的权衡)
  - [6. Lasso 与软阈值](#6-lasso-与软阈值)
  - [7. 前向逐步回归](#7-前向逐步回归)
  - [8. 局部加权线性回归](#8-局部加权线性回归)
  - [9. 交叉验证选择 λ 与系数还原](#9-交叉验证选择-λ-与系数还原)
- [实验结果](#实验结果)
- [相对原书代码的修改](#相对原书代码的修改)

## 文件说明

| 文件 | 说明 |
|---|---|
| `regression.py` | 本章全部算法：`standRegres`、`lwlr`、`ridgeRegres`、`ridgeTest`、`stageWise`、`crossValidation` 等 |
| `ridge_plot.py` | 在 abalone 数据上测试 30 个 λ，画出回归系数随 log(λ) 变化的曲线 |
| `ridge_poly_demo.py` | 用 9 次多项式拟合带噪声的数据，演示 λ 对参数大小和曲线复杂度的影响 |
| `lwlr_query_demo.py` | 演示局部加权线性回归中“查询点”和“权重”的含义 |
| `Ch08.ipynb` | 本章的 Jupyter Notebook |
| `abalone.txt` | 鲍鱼数据集：8 个特征，预测鲍鱼年龄 |
| `ex0.txt`、`ex1.txt` | 一维线性回归示例数据，第 0 列为常数 1.0 |
| `setHtml/` | 6 套乐高的 eBay 拍卖页面快照，用于预测二手乐高价格 |
| `*.png` | 各脚本生成的图片 |

## 快速开始

```bash
pip install -r requirements.txt

python regression.py        # 解析乐高数据，用交叉验证为岭回归选择 λ
python ridge_plot.py        # 岭回归系数路径
python ridge_poly_demo.py   # λ 对多项式拟合的影响
python lwlr_query_demo.py   # 局部加权线性回归演示
```

`regression.py` 的 `__main__` 中保留了普通线性回归、LWLR 和前向逐步回归的示例代码，取消注释即可运行。

## 数学原理

以下记号：样本数为 $`m`$ ，特征数为 $`n`$ ； $`X\in\mathbb R^{m\times n}`$ 的每行是一个样本， $`y\in\mathbb R^{m}`$ 是目标值， $`w\in\mathbb R^{n}`$ 是回归系数。

### 1. 普通最小二乘与正规方程

线性模型为 $`\hat y = Xw`$ 。最小二乘的目标是让残差平方和（RSS）最小：

```math
J(w)=\|y-Xw\|^2=(y-Xw)^T(y-Xw)
```

展开：

```math
J(w)=y^Ty-2w^TX^Ty+w^TX^TXw
```

其中用到了 $`y^TXw`$ 是标量、等于它自己的转置 $`w^TX^Ty`$ 。对 $`w`$ 求导并令导数为 0：

```math
\frac{\partial J}{\partial w}=-2X^Ty+2X^TXw=0
\quad\Rightarrow\quad
X^TXw=X^Ty
```

如果 $`X^TX`$ 可逆，就得到**正规方程**的解：

```math
\hat w=(X^TX)^{-1}X^Ty
```

对应代码 `standRegres`：`ws = xTx.I * (xMat.T*yMat)`。

### 2. 为什么 XᵀX 会不可逆

$`X^TX`$ 是 $`n\times n`$ 矩阵，但它的秩满足：

```math
\mathrm{rank}(X^TX)=\mathrm{rank}(X)\le\min(m,n)
```

当**特征数多于样本数**（ $`n>m`$ ），或者特征之间存在线性相关时， $`\mathrm{rank}(X^TX)<n`$ ，矩阵不满秩，行列式为 0，不能求逆。

**例子**：2 个样本、3 个特征。

```math
X=\begin{bmatrix}1&0&1\\0&1&1\end{bmatrix},\qquad
X^TX=\begin{bmatrix}1&0&1\\0&1&1\\1&1&2\end{bmatrix}
```

第 3 行等于第 1 行加第 2 行， $`\det(X^TX)=0`$ 。此时方程 $`Xw=y`$ 只有 2 个方程却有 3 个未知数，有无穷多个解。例如 $`y=[1,2]^T`$ 时， $`w=[1,2,0]^T`$ 和 $`w=[0,1,1]^T`$ 都能完全拟合数据。

### 3. 岭回归

岭回归在最小二乘的目标函数上加一个 L2 惩罚项：

```math
J(w)=\|y-Xw\|^2+\lambda\|w\|^2,\qquad\lambda>0
```

同样求导并令导数为 0：

```math
-2X^Ty+2X^TXw+2\lambda w=0
\quad\Rightarrow\quad
\hat w_{\text{ridge}}=(X^TX+\lambda I)^{-1}X^Ty
```

对应代码 `ridgeRegres`：`denom = xTx + eye(n)*lam`。

**为什么加上 λI 后一定可逆？**

$`X^TX`$ 是半正定矩阵，特征值都满足 $`\mu_i\ge0`$ 。不可逆，是因为其中有特征值等于 0。加上 $`\lambda I`$ 后，每个特征值都增加 $`\lambda`$ ：

```math
\mu_i+\lambda\ge\lambda>0
```

行列式等于特征值的乘积，所以 $`\det(X^TX+\lambda I)=\prod_i(\mu_i+\lambda)>0`$ ，矩阵一定可逆。

继续上面的例子： $`X^TX`$ 的特征值为 $`0,1,3`$ 。取 $`\lambda=1`$ ：

```math
X^TX+I=\begin{bmatrix}2&0&1\\0&2&1\\1&1&3\end{bmatrix},\qquad
\det=1\times2\times4=8\ne0
```

```math
(X^TX+I)^{-1}=\frac18\begin{bmatrix}5&1&-2\\1&5&-2\\-2&-2&4\end{bmatrix},\qquad
w=(X^TX+I)^{-1}X^Ty=\begin{bmatrix}0.125\\0.625\\0.75\end{bmatrix}
```

原来有无穷多个解，现在得到了唯一解。

从向量角度看：原矩阵中 $`v=[1,1,-1]^T`$ 满足 $`X^TXv=0`$ ；加上 $`\lambda I`$ 后， $`(X^TX+\lambda I)v=\lambda v\ne0`$ ，原来被压成 0 的方向不再被压成 0。

### 4. 岭回归为什么能压缩不重要的参数

考虑 $`X^TX`$ 为对角矩阵 $`\mathrm{diag}(d_1,\dots,d_n)`$ 的情形，其中 $`d_j=\sum_i x_{ij}^2`$ 。记 $`b=X^Ty`$ ，最小二乘解为 $`\hat w_j=b_j/d_j`$ 。

把平方误差展开并配方：

```math
\|y-Xw\|^2=y^Ty+\sum_j\left(d_jw_j^2-2b_jw_j\right)
=\underbrace{y^Ty-\sum_jd_j\hat w_j^2}_{\text{最小误差（常数）}}+\sum_jd_j(w_j-\hat w_j)^2
```

所以岭回归的目标函数可以拆成每个参数单独优化：

```math
J(w)=\text{常数}+\sum_j\Big[\underbrace{d_j(w_j-\hat w_j)^2}_{\text{偏离最优值的误差代价}}+\underbrace{\lambda w_j^2}_{\text{参数大小的惩罚}}\Big]
```

对 $`w_j`$ 求导并令导数为 0：

```math
2d_j(w_j-\hat w_j)+2\lambda w_j=0
\quad\Rightarrow\quad
w_j=\underbrace{\frac{d_j}{d_j+\lambda}}_{\text{收缩系数}}\hat w_j
```

- $`w_j`$ 偏离最优值时，误差增加 $`d_j\times(\text{偏离量})^2`$ 。 $`d_j`$ 越大，这个参数对降低误差越重要。
- 惩罚项对每个参数都一样。 $`d_j`$ 小的参数，降低误差的收益抵不过惩罚，收缩系数小，被压得更多。

**数值例子**：

```math
X=\begin{bmatrix}2&0\\-2&0\\0&1\\0&-1\end{bmatrix},\quad
y=\begin{bmatrix}4.1\\-3.9\\0.2\\-0.1\end{bmatrix},\quad
X^TX=\begin{bmatrix}8&0\\0&2\end{bmatrix},\quad
X^Ty=\begin{bmatrix}16\\0.3\end{bmatrix}
```

| λ | $`w_1`$ （重要， $`d_1=8`$ ） | 保留比例 | $`w_2`$ （不重要， $`d_2=2`$ ） | 保留比例 |
|---|---|---|---|---|
| 0 | 2.00 | 100% | 0.150 | 100% |
| 2 | 1.60 | 80% | 0.075 | 50% |
| 8 | 1.00 | 50% | 0.030 | 20% |
| 50 | 0.28 | 14% | 0.006 | 4% |

λ 越大，两个参数都越小，但不重要的 $`w_2`$ 下降得更快。

一般情况下 $`X^TX`$ 不是对角矩阵。对它做特征分解 $`X^TX=Q\mathrm{diag}(\mu_i)Q^T`$ ，在每个特征向量方向上，收缩系数为 $`\mu_i/(\mu_i+\lambda)`$ 。结论相同：**数据信息少（特征值小）的方向，被压缩得最多。**

这也解释了特征高度相关时的情况：最小二乘可能得到 $`[50,-47]`$ 这类一正一负、互相抵消的大系数。它们对应特征值很小的方向，岭回归会把这类系数压成更稳定的结果。

### 5. 偏差与方差的权衡

测试误差可以分解为：

```math
\text{测试误差}=\text{偏差}^2+\text{方差}+\text{噪声}
```

仍以单个参数为例。设真实参数为 $`w^*`$ ，噪声方差为 $`\sigma^2`$ 。最小二乘的 $`\hat w`$ 无偏，方差为 $`\sigma^2/d`$ 。岭回归的解是 $`w=s\hat w`$ ，其中 $`s=\dfrac{d}{d+\lambda}`$ ，于是：

```math
\text{偏差}^2=(1-s)^2w^{*2},\qquad\text{方差}=s^2\frac{\sigma^2}{d}
```

两者由同一个收缩系数 $`s`$ 控制，方向相反：

- λ 小， $`s\to1`$ ：偏差小，方差大，容易过拟合。
- λ 大， $`s\to0`$ ：方差小，偏差大，容易欠拟合。

最小化两者之和，可以得到最优的 $`\lambda=\sigma^2/w^{*2}`$ ：噪声越大，越需要大的 λ；真实信号越强，越需要小的 λ。

这就是**正则化**的含义：主动限制模型复杂度，用少量偏差换取更多方差的降低，让模型在新数据上表现更好。

### 6. Lasso 与软阈值

Lasso 把惩罚项换成 L1 范数：

```math
J(w)=\|y-Xw\|^2+\lambda\sum_j|w_j|
```

在同样的对角情形下，每个参数单独优化 $`d_j(w_j-\hat w_j)^2+\lambda|w_j|`$ ，得到**软阈值**解：

```math
w_j=\mathrm{sign}(\hat w_j)\cdot\max\!\left(|\hat w_j|-\frac{\lambda}{2d_j},\;0\right)
```

- 岭回归是**按比例缩小**，参数通常不会恰好为 0。
- Lasso 是**先减去一个固定量**，减到负数就截断为 0，所以能把不重要的参数直接变成 0，起到特征选择的作用。

原因在于 0 点附近惩罚项的导数：岭回归惩罚 $`\lambda w_j^2`$ 的导数 $`2\lambda w_j`$ 在 0 附近趋于 0；Lasso 惩罚 $`\lambda|w_j|`$ 的导数大小始终是 $`\lambda`$ 。当 $`2|(X^Ty)_j|\le\lambda`$ 时，增大参数的收益抵不过惩罚，参数停在 0。

几何上，Lasso 的约束区域 $`\sum|w_j|\le t`$ 是带尖角的菱形，尖角落在坐标轴上；岭回归的约束区域 $`\sum w_j^2\le t`$ 是圆，没有尖角。

在上面的例子中，λ = 1 时 Lasso 得到 $`w=(1.938,\,0)`$ ：不重要的 $`w_2`$ 被直接置 0，而 $`w_1`$ 几乎不变。岭回归则得到 $`w=(1.778,\,0.1)`$ 。

Lasso 没有闭式解，常用坐标下降或 LARS 求解。

### 7. 前向逐步回归

`stageWise` 是一种贪心算法：

1. 对 $`y`$ 去均值，对 $`X`$ 标准化，从 $`w=0`$ 开始。
2. 每一轮尝试 $`2n`$ 种改动：把某个 $`w_j`$ 增加或减少一个很小的步长 $`\varepsilon`$ 。
3. 只保留让 RSS 最小的那一次改动，重复 `numIt` 轮。

记当前残差为 $`r=y-Xw`$ 。把 $`w_j`$ 改变 $`s\varepsilon`$ （ $`s=\pm1`$ ），RSS 的变化量为：

```math
\Delta\text{RSS}=-2s\varepsilon\,x_j^Tr+\varepsilon^2x_j^Tx_j
```

$`\varepsilon`$ 很小时，算法基本是在选择与当前残差相关性 $`|x_j^Tr|`$ 最大的特征，并朝梯度下降的方向移动一步。

**为什么迭代次数起到正则化作用？** 每一步最多让 $`\sum_j|w_j|`$ 增加 $`\varepsilon`$ ，所以迭代 $`k`$ 次后：

```math
\sum_j|w_j|\le k\varepsilon
```

这正是 Lasso 约束形式 $`\sum_j|w_j|\le t`$ 中的 L1 约束，迭代次数 $`k`$ 起着 $`t`$ 的作用。迭代越少，正则化越强。当 $`\varepsilon\to0`$ 时，系数路径与 Lasso 非常接近（Efron 等，2004，LARS）。

在 abalone 数据上，`eps=0.005` 时：

| 迭代次数 | 非零系数个数 | $`\sum\|w\|`$ | 上限 $`k\varepsilon`$ |
|---|---|---|---|
| 10 | 1 | 0.05 | 0.05 |
| 100 | 4 | 0.46 | 0.5 |
| 500 | 7 | 2.26 | 2.5 |
| ≥1000 | 7 | 2.62 | — |
| 最小二乘 | 8 | 3.73 | — |

特征按重要性依次加入模型。由于步长固定，算法最后会在两个值之间来回振荡，无法精确到达最小二乘解。

### 8. 局部加权线性回归

LWLR 为每个待预测的查询点 $`x`$ 单独拟合一条直线，离查询点越近的样本权重越大。权重使用高斯核：

```math
W_{ii}=\exp\!\left(-\frac{\|x^{(i)}-x\|^2}{2k^2}\right)
```

带权最小二乘的目标与解为：

```math
J(\theta)=\sum_iW_{ii}\big(y^{(i)}-x^{(i)}\theta\big)^2,\qquad
\hat\theta=(X^TWX)^{-1}X^TWy
```

预测值为 $`\hat y=x\hat\theta`$ 。核宽度 $`k`$ 控制“附近”的范围：

- $`k`$ 大：几乎所有样本权重相同，接近普通线性回归，偏差大。
- $`k`$ 小：只看极少数邻近样本，曲线会贴合噪声，方差大。

### 9. 交叉验证选择 λ 与系数还原

`crossValidation` 用数据估计每个 λ 的泛化误差：

1. 随机打乱样本，90% 作训练集、10% 作测试集，重复 10 次。
2. 在训练集上用 `ridgeTest` 求出 30 个 λ（ $`\lambda=e^{-10},\dots,e^{19}`$ ）对应的权重。
3. 用**训练集**的均值和方差标准化测试集，避免数据泄漏，再计算测试 RSS。
4. 对每个 λ 求 10 轮的平均误差，选择最小者：

```math
\lambda^*=\arg\min_k\frac{1}{10}\sum_{i=1}^{10}\text{RSS}_{\text{test}}^{(i)}(\lambda_k)
```

**系数还原**：训练时特征经过了标准化 $`\tilde x_j=(x_j-\mu_j)/v_j`$ （书中代码除以的是方差 $`v_j`$ ）。展开模型即可换算回原始特征：

```math
\hat y=\sum_j\frac{x_j-\mu_j}{v_j}w_j+\bar y
=\sum_jx_j\frac{w_j}{v_j}+\Big(\bar y-\sum_j\mu_j\frac{w_j}{v_j}\Big)
```

所以原始尺度的系数为 $`w_j/v_j`$ ，常数项为 $`\bar y-\sum_j\mu_jw_j/v_j`$ ，与代码中的 `unReg` 和 `constant term` 一一对应。

## 实验结果

### 岭回归系数路径（abalone 数据集）

![岭回归系数随 log(λ) 的变化](ridge_weights_vs_loglam.png)

- log(λ) 很小时，系数与最小二乘基本相同。
- 整体重量与去壳重量高度相关，λ 很小时是一正一负的大系数；随着 λ 增大，两者都被压向 0。
- log(λ) 接近 19 时，所有系数接近 0，模型欠拟合。

### λ 对模型复杂度的影响（9 次多项式）

![9 次多项式的岭回归](ridge_poly_demo.png)

| λ | 最大 $`\|w\|`$ | 训练 RSS | 与真实曲线的误差 |
|---|---|---|---|
| 0 | 53066 | 0.000 | 0.027 |
| 1e-6 | 55.3 | 0.028 | **0.021** |
| 0.001 | 10.3 | 0.201 | 0.029 |
| 1 | 0.4 | 2.022 | 0.248 |
| 100 | ≈0 | 4.003 | 0.478 |

λ = 0 时参数大到上万，训练误差为 0，却拟合了噪声；稍加惩罚，参数大幅下降，曲线更接近真实规律；λ 过大则欠拟合。

### 局部加权线性回归

![LWLR 查询点演示](lwlr_query_demo.png)

![不同 k 的 LWLR 拟合](lwlr_k_compare.png)

k = 0.01 时留出集误差最低；k = 1 接近普通线性回归，欠拟合；k = 0.003 过拟合。

## 相对原书代码的修改

- **NumPy 2.x 兼容**：`numpy.mat` 已移除，改用 `asmatrix`；`lwlr` 中把 1×1 矩阵显式转成标量。
- **matplotlib 兼容**：绘图前把 `numpy.matrix` 转为一维数组，避免形状错误。
- **乐高数据**：原书调用的 Google Shopping API 已下线，`searchForSet` 改为用 BeautifulSoup 解析 `setHtml/` 中保存的网页，共得到 63 条成交记录。
- **交叉验证**：Python 3 的 `range` 不能被打乱，改为 `list(range(m))`。
- 数据文件不在当前工作目录时，`loadDataSet` 会自动到脚本所在目录查找。

## 参考

- Peter Harrington，《机器学习实战》（*Machine Learning in Action*），第 8 章
- Hoerl & Kennard (1970). *Ridge Regression: Biased Estimation for Nonorthogonal Problems*
- Tibshirani (1996). *Regression Shrinkage and Selection via the Lasso*
- Efron, Hastie, Johnstone & Tibshirani (2004). *Least Angle Regression*
