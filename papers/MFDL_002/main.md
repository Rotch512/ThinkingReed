# 第二章 回归

## 2.1 线性回归

### 2.1.1 线性回归模型及其损失函数

所谓回归任务，就是根据输入特征来预测连续数值输出．数学上，一个回归模型可以写为：
$$
\begin{align}
\mathfrak{m}: \mathcal{X} \times \boldsymbol{\Theta} \to \mathcal{Y},
\end{align}
$$
其中特征空间 $\mathcal{X} = \mathbb{R}^F$，输出空间 $\mathcal{Y} = \mathbb{R}^L$，参数空间 $\boldsymbol{\Theta}$ 由具体模型形式确定．

本小节使用 $F = L = 1$ 这一最为简单的情况来讨论**线性回归**（linear regression），即：
$$
\begin{align}
\mathfrak{m}: \mathbb{R} \times \mathbb{R}^2 \to \mathbb{R}, \qquad (x, \boldsymbol{\theta}) \mapsto \boldsymbol{\theta}^{\mathrm{T}} \boldsymbol{\phi}(x),
\end{align}
$$
其中 $\boldsymbol{\theta} = (w, b)^{\mathrm{T}}$，$\boldsymbol{\phi}(x) = (x, 1)^{\mathrm{T}}$．这就是说，一个线性回归模型就是一个仿射变换：
$$
\begin{align}
\mathfrak{m}(x; \boldsymbol{\theta}) = \boldsymbol{\theta}^{\mathrm{T}} \boldsymbol{\phi}(x) = wx + b.
\end{align}
$$
![线性回归示意图](src/fig_001.png)

给定预测值 $\widehat{y}$ 和真实值 $y$，取平方误差作为误差函数：
$$
\begin{align}
\ell_y(\widehat{y}) = (\widehat{y} - y)^2.
\end{align}
$$
记数据集为 $\mathcal{D} = \{ (x_m, y_m) \}_{m = 1}^{M}$，定义逐点损失与经验损失函数：
$$
\begin{align}
\lambda_{(x, y)}(\boldsymbol{\theta}) = \ell_y(\mathfrak{m}(x; \boldsymbol{\theta})), \qquad \Lambda(\boldsymbol{\theta}) = \dfrac{1}{M} \sum\limits_{(x, y) \in \mathcal{D}} \lambda_{(x, y)}(\boldsymbol{\theta}).
\end{align}
$$
模型训练的目标是找到使经验损失最小的参数：
$$
\begin{align}
\boldsymbol{\theta}^* \in \underset{\boldsymbol{\theta} \in \boldsymbol{\Theta}}{\operatorname{argmin}} \Lambda (\boldsymbol{\theta}).
\end{align}
$$

### 2.1.2 线性回归的解析解

因为线性回归模型的损失函数形式相对简单且性质良好，我们可以从它的梯度入手探索最优参数：
$$
\begin{align}
\nabla_{\boldsymbol{\theta}} \, \Lambda (\boldsymbol{\theta})
& = \dfrac{1}{M} \sum\limits_{(x, y) \in \mathcal{D}} \nabla_{\boldsymbol{\theta}} \, \lambda_{(x, y)}(\boldsymbol{\theta}) \nonumber \\
& = \dfrac{1}{M} \sum\limits_{(x, y) \in \mathcal{D}} \ell_y'(\mathfrak{m}(x; \boldsymbol{\theta})) \cdot \nabla_{\boldsymbol{\theta}} \, \mathfrak{m}(x; \boldsymbol{\theta}) \nonumber \\
& = \dfrac{1}{M} \sum\limits_{(x, y) \in \mathcal{D}} 2[\boldsymbol{\theta}^{\mathrm{T}} \boldsymbol{\phi}(x) - y] \cdot \boldsymbol{\phi}(x) \nonumber \\
& = \dfrac{2}{M} \sum\limits_{(x, y) \in \mathcal{D}} \left[ \boldsymbol{\phi}(x)\boldsymbol{\phi}(x)^{\mathrm{T}}\boldsymbol{\theta} - y\boldsymbol{\phi}(x) \right] \nonumber \\
& = \dfrac{2}{M} \left[ \left( \sum\limits_{(x, y) \in \mathcal{D}} \boldsymbol{\phi}(x)\boldsymbol{\phi}(x)^{\mathrm{T}} \right) \boldsymbol{\theta} - \sum\limits_{(x, y) \in \mathcal{D}} y \cdot \boldsymbol{\phi}(x) \right] \nonumber \\
& = \dfrac{2}{M} \left[ \boldsymbol{\Phi}^{\mathrm{T}} \boldsymbol{\Phi} \boldsymbol{\theta} - \boldsymbol{\Phi}^{\mathrm{T}} \boldsymbol{y} \right].
\end{align}
$$
其中：
$$
\begin{align}
\boldsymbol{\Phi} = \begin{pmatrix}
\boldsymbol{\phi}(x_1)^{\mathrm{T}} \\
\boldsymbol{\phi}(x_2)^{\mathrm{T}} \\
\vdots \\
\boldsymbol{\phi}(x_M)^{\mathrm{T}}
\end{pmatrix} = \begin{pmatrix}
x_1 & 1 \\
x_2 & 1 \\
\vdots & \vdots \\
x_M & 1
\end{pmatrix} \in \mathbb{R}^{M \times 2}, \qquad \boldsymbol{y} = \begin{pmatrix}
y_1 \\
y_2 \\
\vdots \\
y_M
\end{pmatrix}.
\end{align}
$$
令 $\nabla_{\boldsymbol{\theta}} \, \Lambda (\boldsymbol{\theta}) = \boldsymbol{0}$，得：
$$
\begin{align}
\boldsymbol{\Phi}^{\mathrm{T}} \boldsymbol{\Phi} \boldsymbol{\theta} = \boldsymbol{\Phi}^{\mathrm{T}} \boldsymbol{y}.
\end{align}
$$
展开，得：
$$
\begin{align}
\begin{pmatrix}
\sum\limits_{i = 1}^{M} x_i^2 & \sum\limits_{i = 1}^{M} x_i \\
\sum\limits_{i = 1}^{M} x_i & M
\end{pmatrix} \cdot \begin{pmatrix}
w \\
b
\end{pmatrix} = \begin{pmatrix}
\sum\limits_{i = 1}^{M} x_i y_i \\
\sum\limits_{i = 1}^{M} y_i
\end{pmatrix}.
\end{align}
$$
假设 $\boldsymbol{\Phi}^{\mathrm{T}} \boldsymbol{\Phi}$ 非奇异，则有解析解：
$$
\begin{align}
\boldsymbol{\theta}^*
&= \left[ \boldsymbol{\Phi}^{\mathrm{T}} \boldsymbol{\Phi} \right]^{-1}\boldsymbol{\Phi}^{\mathrm{T}} \boldsymbol{y} \\
&= \dfrac{1}{M \sum\limits_{i = 1}^{M} x_i^2 - \left( \sum\limits_{i = 1}^{M} x_i \right)^2}\begin{pmatrix}
M \sum\limits_{i = 1}^{M} x_i y_i - \sum\limits_{i = 1}^{M} x_i \cdot \sum\limits_{i = 1}^{M} y_i\\
-\sum\limits_{i = 1}^{M} x_i \cdot \sum\limits_{i = 1}^{M} x_i y_i + \sum\limits_{i = 1}^{M} x_i^2 \sum\limits_{i = 1}^{M} y_i
\end{pmatrix} \\
&= \dfrac{1}{\overline{x^2} - (\overline{x})^2} \begin{pmatrix}
\overline{xy} - \overline{x} \cdot \overline{y} \\
-\overline{x} \cdot \overline{xy} + \overline{x^2} \cdot \overline{y}
\end{pmatrix}.
\end{align}
$$
其中第三个等号是把求和形式改写成平均值形式．

> 事实上，由式子 $(11) \sim (13)$ 可知，$\boldsymbol{\Phi}^{\mathrm{T}} \boldsymbol{\Phi}$ 非奇异等价于 $\overline{x^2} - (\overline{x})^2 \neq 0$，亦即数据集特征样本方差非零．保证这一条件很简单，只需 $M \geq 2$ 且特征样本不完全相同，这也等价于 $\boldsymbol{\Phi}$ 列满秩．

下面验证 $\boldsymbol{\theta}^*$ 是最优参数，注意到 $\nabla_{\boldsymbol{\theta}}^2 \, \Lambda (\boldsymbol{\theta}) = \dfrac{2}{M} \boldsymbol{\Phi}^{\mathrm{T}} \boldsymbol{\Phi}$ 半正定且非奇异，故其正定．因此经验损失函数严格凸，从而 $\boldsymbol{\theta}^*$ 是全局唯一最小值点．这种通过最小化预测值与真实值之间的残差平方和来确定模型参数的方法称为**最小二乘法**（ordinary least squares, OLS）．

![损失函数与最优参数](src/fig_002.png)

### 2.1.3 应用梯度下降法

尽管我们已经给出了线性回归的解析解，但我们同样指出这一解析解极度依赖线性回归的简单形式和损失函数的良好性质．一般而言，深度学习模型很难或无法计算解析解，因此需要探寻其它求解最小化问题的方法．第一章提到的梯度下降法正是最小化问题的核心解法．接下来，我们使用梯度下降法，对线性回归进行求解．

为方便起见，仍然假设 $\boldsymbol{\Phi}$ 列满秩，记 $\boldsymbol{A} = \dfrac{2}{M} \boldsymbol{\Phi}^{\mathrm{T}} \boldsymbol{\Phi}$，$\boldsymbol{d} = \dfrac{2}{M} \boldsymbol{\Phi}^{\mathrm{T}} \boldsymbol{y}$，应用梯度下降法：
$$
\begin{align}
\boldsymbol{\theta}_{k + 1} = \boldsymbol{\theta}_k - \eta (\boldsymbol{A \boldsymbol{\theta}_k} - \boldsymbol{d}) = (\boldsymbol{I} - \eta \boldsymbol{A}) \boldsymbol{\theta}_k + \eta \boldsymbol{d}.
\end{align}
$$
![梯度下降法](src/fig_003.png)

一个自然的问题是：随着迭代次数不断增加，参数序列是否能足够靠近最优参数 $\boldsymbol{\theta}^*$？也就是说，这样的迭代法是否**收敛**（convergence）？我们将证明，如果合理选择学习率 $\eta$，则算法收敛．首先我们给出前置定义和引理．

::: definition 1 谱半径

设矩阵 $\boldsymbol{M} \in \mathbb{R}^{n \times n}$ 实对称，其**谱半径**定义为：
$$
\begin{align}
\rho(\boldsymbol{M}) = \max\limits_{1 \leq i \leq n} | \lambda_i |,
\end{align}
$$
其中 $\lambda_i \space (i = 1, \dots, n)$ 是 $\boldsymbol{M}$ 的特征值．

:::

::: lemma 1

设矩阵 $\boldsymbol{M} \in \mathbb{R}^{n \times n}$ 实对称，则 $\rho(\boldsymbol{M}) < 1$ 当且仅当对任意的 $\boldsymbol{v} \in \mathbb{R}^n$，均有 $\boldsymbol{M}^k \boldsymbol{v} \to \boldsymbol{0} \space (k \to \infty)$ ．

:::

::: proof

因为 $\boldsymbol{M}$ 实对称，故存在正交矩阵 $\boldsymbol{Q} \in \mathbb{R}^{n \times n}$，使得：
$$
\begin{align}
\boldsymbol{M} = \boldsymbol{Q \Lambda} \boldsymbol{Q}^{\mathrm{T}}, \qquad \boldsymbol{\Lambda} = \operatorname{diag}(\lambda_1, \dots, \lambda_n), \qquad \boldsymbol{Q}^{\mathrm{T}} \boldsymbol{Q} = \boldsymbol{I}.
\end{align}
$$
其中 $\lambda_i \space (i = 1, \dots, n)$ 是 $\boldsymbol{M}$ 的特征值．从而：
$$
\begin{align}
\boldsymbol{M}^k = \boldsymbol{Q \Lambda}^k \boldsymbol{Q}^{\mathrm{T}}.
\end{align}
$$
$(\Rightarrow)$：对任意 $\boldsymbol{v} \in \mathbb{R}^n \setminus \{ \boldsymbol{0} \}$，记 $\boldsymbol{c} = \boldsymbol{Q}^{\mathrm{T}} \boldsymbol{v} = (c_1, \dots, c_n)^{\mathrm{T}}$，则：
$$
\begin{align}
\boldsymbol{M}^k \boldsymbol{v} = \boldsymbol{Q \Lambda}^k \boldsymbol{c}.
\end{align}
$$
因此：
$$
\begin{align}
\| \boldsymbol{M}^k \boldsymbol{v} \|_2^2 = (\boldsymbol{Q \Lambda}^k \boldsymbol{c})^{\mathrm{T}} (\boldsymbol{Q \Lambda}^k \boldsymbol{c})
&= \boldsymbol{c}^{\mathrm{T}} \boldsymbol{\Lambda}^{2k} \boldsymbol{c} \nonumber \\
&= \sum\limits_{i = 1}^{n} | \lambda_i |^{2k} \cdot | c_i |^2 \nonumber \\
&\leq \rho^{2k}(\boldsymbol{M}) \sum\limits_{i = 1}^{n} | c_i |^2.
\end{align}
$$
注意到 $\sum\limits_{i = 1}^{n} | c_i |^2$ 有界，故不等式右侧在 $k \to \infty$ 时收敛到 $0$ 当且仅当 $\rho(\boldsymbol{M}) < 1$．

$(\Leftarrow)$：取 $\boldsymbol{M}$ 的从属于 $\lambda_i$ 的单位特征向量 $\boldsymbol{q}_i$，即：
$$
\begin{align}
\boldsymbol{Mq}_i = \lambda_i \boldsymbol{q}_i, \qquad \| \boldsymbol{q}_i \|_2 = 1.
\end{align}
$$
则：
$$
\begin{align}
\boldsymbol{M}^k\boldsymbol{q}_i = \lambda_i^k \boldsymbol{q}_i, \qquad \| \boldsymbol{M}^k\boldsymbol{q}_i \|_2 = | \lambda_i |^k.
\end{align}
$$
取 $\boldsymbol{v} = \boldsymbol{q}_i$，则：
$$
\begin{align}
\| \boldsymbol{M}^k\boldsymbol{q}_i \|_2 = | \lambda_i |^k \to 0 \implies | \lambda_i | < 1 \space (k \to \infty).
\end{align}
$$
由于 $\lambda_i$ 是任取的 $\boldsymbol{M}$ 的特征值，故：
$$
\begin{align}
\rho(\boldsymbol{M}) = \max\limits_{1 \leq i \leq n} | \lambda_i | < 1.
\end{align}
$$
综上，命题成立．$\square$

:::

回到线性回归问题中来，仍然记最优参数为 $\boldsymbol{\theta}^*$，对式 $(14)$ 两侧同时减去 $\boldsymbol{\theta}^*$，注意到 $\boldsymbol{A \theta}^* = \boldsymbol{d}$，得：
$$
\begin{align}
\boldsymbol{\theta}_{k + 1} - \boldsymbol{\theta}^*
&= (\boldsymbol{I} - \eta \boldsymbol{A}) \boldsymbol{\theta}_k + \eta \boldsymbol{d} - (\boldsymbol{I} - \eta \boldsymbol{A}) \boldsymbol{\theta}^* - \eta \boldsymbol{A \theta}^* \nonumber \\
&= (\boldsymbol{I} - \eta \boldsymbol{A}) (\boldsymbol{\theta}_k - \boldsymbol{\theta}^*) \nonumber \\
&= \cdots \nonumber \\
&= (\boldsymbol{I} - \eta \boldsymbol{A})^k (\boldsymbol{\theta}_1 - \boldsymbol{\theta}^*).
\end{align}
$$
应用引理，对任意的初值选择 $\boldsymbol{\theta}_1$，梯度下降法收敛等价于 $\rho(\boldsymbol{I} - \eta \boldsymbol{A}) < 1$．下面我们讨论 $\boldsymbol{A}$ 的特征值：
$$
\begin{align}
\det(\lambda \boldsymbol{I} - \boldsymbol{A})
&= \det\begin{pmatrix}
\lambda - 2\overline{x^2} & -2\overline{x} \\
-2\overline{x} & \lambda - 2
\end{pmatrix} \nonumber \\
&= \lambda^2 - 2\left( \overline{x^2} + 1 \right) \lambda + 4 \overline{x^2} - 4(\overline{x})^2.
\end{align}
$$
解得：
$$
\begin{align}
\lambda_{\pm} = \left( \overline{x^2} + 1 \right) \pm \sqrt{\left( \overline{x^2} + 1 \right)^2 - 4\left( \overline{x^2} - (\overline{x})^2 \right)}.
\end{align}
$$
由 $\boldsymbol{A}$ 实正定知 $\lambda_{\pm} \in \mathbb{R}$ 且 $0 < \lambda_- \leq \lambda_+$．

> 或将根式内多项式展开得：
> $$
> \begin{align}
> \left( \overline{x^2} + 1 \right)^2 - 4\left( \overline{x^2} - (\overline{x})^2 \right) = \left( \overline{x^2} - 1 \right)^2 + 4 (\overline{x})^2 \geq 0.
> \end{align}
> $$

易知矩阵 $\boldsymbol{I} - \eta \boldsymbol{A}$ 的特征值为 $1 - \eta \cdot \lambda_{\pm}$，故：
$$
\begin{align}
\rho(\boldsymbol{I} - \eta \boldsymbol{A}) = \max \{ | 1 - \eta \cdot \lambda_{\pm} | \}
\end{align}
$$
若使 $\rho(\boldsymbol{I} - \eta \boldsymbol{A}) < 1$，只需使 $\max \{ | 1 - \eta \cdot \lambda_{\pm} | \} < 1$，即：
$$
\begin{align}
| 1 - \eta \cdot \lambda_{\pm} | < 1 \implies 0 < \eta < \min \left\{ \frac{2}{\lambda_-}, \frac{2}{\lambda_+} \right\} = \frac{2}{\lambda_+}.
\end{align}
$$
由于 $\lambda_+ \leq \lambda_+ + \lambda_- = 2\left( \overline{x^2} + 1 \right)$，故只需 $0 < \eta < \dfrac{1}{\overline{x^2} + 1} \leq \dfrac{2}{\lambda_+}$，则**梯度下降法对任意初值选择均收敛**．

![不同学习率迭代路径对比（学习率精确临界值为 $\eta_{\text{exact}} = 0.1$）](src/fig_004.png)

![不同学习率损失函数与参数误差对比](src/fig_005.png)

## 2.2 线性回归的非线性推广

### 2.2.1 基函数与非线性特征映射

线性回归原理简单且性质良好，但是局限性同样明显：无论如何调整参数 $\boldsymbol{\theta}$，得到的模型都是一个仿射变换 $\mathfrak{m}(x; \boldsymbol{\theta}) = \boldsymbol{\theta}^{\mathrm{T}} \boldsymbol{\phi}(x)$．因此模型只能使用直线或超平面来预测结果．一个自然的改进就是，在维持模型关于参数的线性关系的同时，对输入特征施加非线性变换．这样既保留了模型关于参数的线性关系，又增强了模型对非线性关系的表达能力．

仍以 $F = L = 1$ 为例，取 $P$ 个关于输入 $x$ 的固定函数 $\phi_1, \dots, \phi_P$，并令 $\phi_{P + 1}(x) \equiv 1$，定义特征映射：
$$
\begin{align}
\boldsymbol{\phi}: \mathbb{R} \to \mathbb{R}^{P + 1}, \qquad x \mapsto (\phi_1(x), \dots, \phi_{P + 1}(x))^{\mathrm{T}}.
\end{align}
$$
其中 $\phi_j \space (j = 1, \dots, P + 1)$ 被称为**基函数**（basis function）．

记参数 $\boldsymbol{\theta} = (w_1, \dots, w_P, b)^{\mathrm{T}} \in \mathbb{R}^{P + 1}$，则回归模型可以写作：
$$
\begin{align}
\mathfrak{m}(x; \boldsymbol{\theta}) = \boldsymbol{\theta}^{\mathrm{T}} \boldsymbol{\phi}(x) = \sum\limits_{j = 1}^{P} w_j \phi_j(x) + b.
\end{align}
$$
常见的基函数包括：

- **多项式基函数：**$\phi_j(x) = x^j$；
- **高斯基函数：**$\phi_j(x) = \exp \left( -\dfrac{(x - \mu_j)^2}{2s_j^2} \right)$，其中 $\mu_j$ 控制基函数的中心位置，$s_j > 0$ 控制基函数的空间尺度；
- **Sigmoid 基函数：**$\phi_j(x) = \dfrac{1}{1 + \exp \left( -(x - \mu_j) / s_j \right)}$，其中 $\mu_j$ 控制基函数的中心位置，$s_j > 0$ 控制基函数变化的快慢；
- **傅里叶基函数：**$\phi_j(x) = \sin(\omega_j x)$ 或 $\phi_j(x) = \cos(\omega_j x)$，其中 $\omega_j$ 为给定的角频率．

![基函数示意图](src/fig_006.png)

::: example

例如，若取 $\boldsymbol{\phi}(x) = (x, x^2, 1)^{\mathrm{T}}$，则有：
$$
\begin{align}
\mathfrak{m}(x; \boldsymbol{\theta}) = w_1 x + w_2 x^2 + b.
\end{align}
$$
此时，模型能够表达输入与输出之间的二次函数关系．

:::

通过选取适当的非线性基函数，我们可以将原始特征映射至新的特征空间，再通过线性组合得到关于原始输入的非线性函数．

![非线性推广拟合结果](src/fig_007.png)

### 2.2.2 多输入与多输出回归

接下来，我们考虑将一维输入输出推广到更一般的情况，设特征空间 $\mathcal{X} = \mathbb{R}^F$，输出空间 $\mathcal{Y} = \mathbb{R}^L$．对于输入特征 $\boldsymbol{x} \in \mathbb{R}^F$，选取 $(P + 1)$ 个基函数 $\phi_j : \mathbb{R}^F \to \mathbb{R}$，定义特征映射：

$$
\begin{align}
\boldsymbol{\phi}: \mathbb{R}^F \to \mathbb{R}^{P + 1}, \qquad \boldsymbol{x} \mapsto (\phi_1(\boldsymbol{x}), \dots, \phi_{P + 1}(\boldsymbol{x}))^{\mathrm{T}}.
\end{align}
$$
其中仍然有 $\phi_{P + 1}(\boldsymbol{x}) \equiv 1$．

::: remark

若不对原始输入特征进行变换，则 $P = F$，且：
$$
\begin{align}
\boldsymbol{\phi}(\boldsymbol{x}) = (\boldsymbol{x}, 1 )^{\mathrm{T}}.
\end{align}
$$

:::

对于输出的每一个分量，我们均可选取一组独立的可学习参数．记第 $l$ 个输出分量对应的参数为 $\boldsymbol{w}_l \in \mathbb{R}^{P + 1} \space (l = 1, \dots, L)$，将其按列排列，构成参数矩阵：
$$
\begin{align}
\boldsymbol{\theta} = (\boldsymbol{w}_1, \dots, \boldsymbol{w}_L) \in \mathbb{R}^{(P + 1) \times L}.
\end{align}
$$
进而回归模型可以写为：
$$
\begin{align}
\mathfrak{m}: \mathbb{R}^F \times \mathbb{R}^{(P + 1) \times L} \to \mathbb{R}^L, \qquad (\boldsymbol{x}, \boldsymbol{\theta}) \mapsto \boldsymbol{\theta}^{\mathrm{T}} \boldsymbol{\phi}(\boldsymbol{x}).
\end{align}
$$

给定预测值 $\widehat{\boldsymbol{y}}$ 与真实值 $\boldsymbol{y}$，记数据集为 $\mathcal{D} = \{ (\boldsymbol{x}_m, \boldsymbol{y}_m) \}_{m = 1}^{M}$，将 2.1.1 节定义的平方误差与经验损失推广至向量的情况：
$$
\begin{align}
\ell_{\boldsymbol{y}}(\widehat{\boldsymbol{y}}) &= \| \widehat{\boldsymbol{y}} - \boldsymbol{y} \|_2^2. \\
\Lambda(\boldsymbol{\theta}) &= \dfrac{1}{M} \sum\limits_{m = 1}^{M} \| \boldsymbol{\theta}^{\mathrm{T}} \boldsymbol{\phi}(\boldsymbol{x}_m) - \boldsymbol{y}_m \|_2^2 \nonumber \\
&= \dfrac{1}{M} \| \boldsymbol{\Phi \theta} - \boldsymbol{Y} \|_{\mathrm{F}}^2,
\end{align}
$$
其中 $\| \cdot \|_{\mathrm{F}}$ 为 Frobenius 范数（矩阵各元素平方和的平方根），其余新符号定义如下：
$$
\begin{align}
\boldsymbol{\Phi} = \begin{pmatrix}
\boldsymbol{\phi}(\boldsymbol{x}_1)^{\mathrm{T}} \\
\boldsymbol{\phi}(\boldsymbol{x}_2)^{\mathrm{T}} \\
\vdots \\
\boldsymbol{\phi}(\boldsymbol{x}_M)^{\mathrm{T}}
\end{pmatrix} \in \mathbb{R}^{M \times (P + 1)}, \qquad \boldsymbol{Y} = \begin{pmatrix}
\boldsymbol{y}_1^{\mathrm{T}} \\
\boldsymbol{y}_2^{\mathrm{T}} \\
\vdots \\
\boldsymbol{y}_M^{\mathrm{T}}
\end{pmatrix} \in \mathbb{R}^{M \times L}.
\end{align}
$$
![模型示意图](src/fig_008.svg)

类似地，计算经验损失函数关于参数矩阵的梯度：
$$
\begin{align}
\nabla_{\boldsymbol{\theta}} \, \Lambda(\boldsymbol{\theta}) = \dfrac{2}{M} \boldsymbol{\Phi}^{\mathrm{T}} (\boldsymbol{\Phi \theta} - \boldsymbol{Y}).
\end{align}
$$
令梯度为零，得：
$$
\begin{align}
\boldsymbol{\Phi}^{\mathrm{T}} \boldsymbol{\Phi \theta} = \boldsymbol{\Phi}^{\mathrm{T}} \boldsymbol{Y}.
\end{align}
$$
上述方程称为**正规方程**（normal equation）．假设 $\boldsymbol{\Phi}^{\mathrm{T}} \boldsymbol{\Phi}$ 非奇异，则有唯一的最优解：
$$
\begin{align}
\boldsymbol{\theta}^* = (\boldsymbol{\Phi}^{\mathrm{T}} \boldsymbol{\Phi})^{-1} \boldsymbol{\Phi}^{\mathrm{T}} \boldsymbol{Y}.
\end{align}
$$
由此可见，尽管我们推广了输入与输出的维度，并允许对输入特征施加非线性变换，但最小二乘解的基本形式并未发生改变．这正是因为模型始终关于可学习参数是线性的．

### 2.2.3 最小二乘的几何解释

在前面的讨论中，我们始终假设 $\boldsymbol{\Phi}^{\mathrm{T}} \boldsymbol{\Phi}$ 非奇异．事实上，对于一般的回归模型，这一条件不一定成立．为进一步探讨最小二乘解的存在性与唯一性，我们从几何角度理解最小二乘问题．

为方便理解，取 $L = 1$ 的情况，此时参数矩阵 $\boldsymbol{\theta}$ 与输出矩阵 $\boldsymbol{Y}$ 分别退化为向量 $\boldsymbol{\theta} \in \mathbb{R}^{P + 1}$ 与 $\boldsymbol{y} \in \mathbb{R}^M$．经验损失函数可以写为：
$$
\begin{align}
\Lambda(\boldsymbol{\theta}) = \dfrac{1}{M} \| \boldsymbol{\Phi \theta} - \boldsymbol{y} \|_2^2.
\end{align}
$$

记矩阵 $\boldsymbol{\Phi}$ 的列空间为：
$$
\begin{align}
\mathcal{S} = \operatorname{Im}(\boldsymbol{\Phi}) = \left\{ \boldsymbol{\Phi \theta} : \boldsymbol{\theta} \in \mathbb{R}^{P + 1} \right\} \subseteq \mathbb{R}^M.
\end{align}
$$
对于任意参数 $\boldsymbol{\theta} \in \mathbb{R}^{P + 1}$，模型在训练集上给出的预测向量 $\boldsymbol{\Phi \theta}$ 必然位于子空间 $\mathcal{S}$ 中．因此，最小二乘问题在几何上等价于在子空间 $\mathcal{S}$ 中寻找距离真实输出向量 $\boldsymbol{y}$ 最近的点．这个点就是 $\boldsymbol{y}$ 在子空间 $\mathcal{S}$ 上的正交投影．

![正交投影](src/fig_009.svg)

记最优预测向量为 $\widehat{\boldsymbol{y}}^* = \boldsymbol{\Phi \theta}^*$，则残差向量 $\boldsymbol{y} - \widehat{\boldsymbol{y}}^*$ 必然垂直于 $\mathcal{S}$，亦即垂直于 $\boldsymbol{\Phi}$ 的每一个列向量．因此：
$$
\begin{align}
\boldsymbol{\Phi}^{\mathrm{T}} (\boldsymbol{y} - \boldsymbol{\Phi \theta}^*) = \boldsymbol{0}.
\end{align}
$$
::: lemma 2

设 $\mathcal{S} \subseteq \mathbb{R}^M$ 为一个线性子空间，则对于任意向量 $\boldsymbol{y} \in \mathbb{R}^M$，其在子空间 $\mathcal{S}$ 上的正交投影存在且唯一．

:::

::: proof

记 $r = \dim(\mathcal{S})$，取 $\mathcal{S}$ 的一组标准正交基 $\boldsymbol{u}_1, \dots, \boldsymbol{u}_r$．

**存在性**：构造向量：
$$
\begin{align}
\boldsymbol{p} = \sum\limits_{i = 1}^{r} (\boldsymbol{u}_i^{\mathrm{T}} \boldsymbol{y}) \boldsymbol{u}_i \in \mathcal{S}.
\end{align}
$$
由基向量的标准正交性知，对于任意 $j \in \{ 1, \dots, r \}$，均有：
$$
\begin{align}
\boldsymbol{u}_j^{\mathrm{T}} (\boldsymbol{y} - \boldsymbol{p})
&= \boldsymbol{u}_j^{\mathrm{T}} \boldsymbol{y} - \sum\limits_{i = 1}^{r} (\boldsymbol{u}_i^{\mathrm{T}} \boldsymbol{y}) (\boldsymbol{u}_j^{\mathrm{T}} \boldsymbol{u}_i) \nonumber \\
&= \boldsymbol{u}_j^{\mathrm{T}} \boldsymbol{y} - \boldsymbol{u}_j^{\mathrm{T}} \boldsymbol{y} \nonumber \\
&= 0.
\end{align}
$$
由于 $\boldsymbol{y} - \boldsymbol{p}$ 垂直于 $\mathcal{S}$ 的所有基向量，故 $\boldsymbol{y} - \boldsymbol{p} \perp \mathcal{S}$．因此，$\boldsymbol{p}$ 是 $\boldsymbol{y}$ 在 $\mathcal{S}$ 上的一个正交投影．

**唯一性**：假设还存在另一个正交投影 $\boldsymbol{q} \in \mathcal{S}$，则：
$$
\begin{align}
\boldsymbol{y} - \boldsymbol{p} \perp \mathcal{S}, \qquad \boldsymbol{y} - \boldsymbol{q} \perp \mathcal{S}.
\end{align}
$$
从而：
$$
\begin{align}
\boldsymbol{p} - \boldsymbol{q} = (\boldsymbol{y} - \boldsymbol{q}) - (\boldsymbol{y} - \boldsymbol{p}) \perp \mathcal{S}.
\end{align}
$$
另一方面，由 $\mathcal{S}$ 是线性子空间且 $\boldsymbol{p}, \boldsymbol{q} \in \mathcal{S}$ 知，$\boldsymbol{p} - \boldsymbol{q} \in \mathcal{S}$．因此：
$$
\begin{align}
\| \boldsymbol{p} - \boldsymbol{q} \|_2^2 = (\boldsymbol{p} - \boldsymbol{q})^{\mathrm{T}} (\boldsymbol{p} - \boldsymbol{q}) = 0.
\end{align}
$$
从而 $\boldsymbol{p} = \boldsymbol{q}$，即正交投影是唯一的．

综上，命题成立．$\square$

:::

由引理可知，一个向量在有限维子空间上的正交投影是存在且唯一的．这说明，即使 $\boldsymbol{\Phi}^{\mathrm{T}} \boldsymbol{\Phi}$ 是奇异的，最小二乘解仍然存在．值得注意的是，此时具有唯一性的是最优预测向量 $\widehat{\boldsymbol{y}}^* = \boldsymbol{\Phi \theta}^*$，而非最优参数 $\boldsymbol{\theta}^*$．

事实上，若 $\boldsymbol{\Phi}$ 的列向量线性相关，则存在非零向量 $\boldsymbol{v} \in \mathbb{R}^{P + 1}$，使得 $\boldsymbol{\Phi v} = \boldsymbol{0}$．从而，对于任意最优参数 $\boldsymbol{\theta}^*$，有：
$$
\begin{align}
\boldsymbol{\Phi} (\boldsymbol{\theta}^* + \boldsymbol{v}) = \boldsymbol{\Phi \theta}^* + \boldsymbol{\Phi v} = \boldsymbol{\Phi \theta}^*.
\end{align}
$$
总而言之，不同的参数可以在训练集上产生完全相同的预测结果，此时最优参数并不唯一．

为了在 $\boldsymbol{\Phi}^{\mathrm{T}} \boldsymbol{\Phi}$ 奇异的情况下求解最小二乘问题，我们引入 **Moore–Penrose 伪逆**（Moore–Penrose pseudoinverse）．

::: definition 2 Moore–Penrose 伪逆

记 $r = \operatorname{rank}(\boldsymbol{\Phi})$，对矩阵 $\boldsymbol{\Phi} \in \mathbb{R}^{M \times (P + 1)}$ 作紧致奇异值分解：
$$
\begin{align}
\boldsymbol{\Phi} = \boldsymbol{U \Sigma V}^{\mathrm{T}},
\end{align}
$$
其中 $\boldsymbol{U} \in \mathbb{R}^{M \times r}$ 与 $\boldsymbol{V} \in \mathbb{R}^{(P + 1) \times r}$ 具有标准正交的列向量，$\boldsymbol{\Sigma} = \operatorname{diag}(\sigma_1, \dots, \sigma_r)$，且 $\sigma_1 \geq \cdots \geq \sigma_r > 0$ 为 $\boldsymbol{\Phi}$ 的非零奇异值．

定义 $\boldsymbol{\Phi}$ 的 **Moore–Penrose 伪逆**为：
$$
\begin{align}
\boldsymbol{\Phi}^{\dagger} = \boldsymbol{V \Sigma}^{-1} \boldsymbol{U}^{\mathrm{T}} \in \mathbb{R}^{(P + 1) \times M}.
\end{align}
$$
:::

::: remark

有关奇异值分解以及 Moore–Penrose 伪逆的内容可以参考[《奇异值分解与 Moore-Penrose 广义逆》](https://thinkingreed.rotch.workers.dev/post-b441905f3ebff3864468)．

:::

由于 $\boldsymbol{U}$ 的列向量构成子空间 $\mathcal{S}$ 的一组标准正交基，$\boldsymbol{y}$ 在 $\mathcal{S}$ 上的正交投影为：
$$
\begin{align}
\widehat{\boldsymbol{y}}^*
&= \sum_{i = 1}^{r} (\boldsymbol{u}_i^{\mathrm T}\boldsymbol{y})\boldsymbol{u}_i \nonumber \\
&= \begin{pmatrix}
\boldsymbol{u}_1, \cdots, \boldsymbol{u}_r
\end{pmatrix} \begin{pmatrix}
\boldsymbol{u}_1^{\mathrm T} \boldsymbol{y} \\
\vdots \\
\boldsymbol{u}_r^{\mathrm T} \boldsymbol{y}
\end{pmatrix} \nonumber \\
&= \boldsymbol{UU}^{\mathrm{T}} \boldsymbol{y}.
\end{align}
$$
注意到 $\boldsymbol{\Phi \Phi}^{\dagger} = \left( \boldsymbol{U \Sigma V}^{\mathrm{T}} \right) \left( \boldsymbol{V \Sigma}^{-1} \boldsymbol{U}^{\mathrm{T}} \right) = \boldsymbol{UU}^{\mathrm{T}}$，故：
$$
\begin{align}
\widehat{\boldsymbol{y}}^* = \boldsymbol{\Phi \theta}^* = \boldsymbol{U U}^{\mathrm{T}} \boldsymbol{y} = \boldsymbol{\Phi \Phi}^{\dagger} \boldsymbol{y}.
\end{align}
$$
上式蕴含了最小二乘问题的一个解：
$$
\begin{align}
\boldsymbol{\theta}^* = \boldsymbol{\Phi}^{\dagger} \boldsymbol{y}.
\end{align}
$$
事实上，该解还是所有最小二乘解中 $2$ 范数最小的解．

![普通解与最小范数解](src/fig_010.svg)

特别地，当 $\boldsymbol{\Phi}$ 列满秩时，$\boldsymbol{\Phi}^{\mathrm{T}} \boldsymbol{\Phi}$ 非奇异，此时有：
$$
\begin{align}
\boldsymbol{\Phi}^{\dagger}
= (\boldsymbol{\Phi}^{\mathrm{T}} \boldsymbol{\Phi})^{-1} \boldsymbol{\Phi}^{\mathrm{T}}.
\end{align}
$$
最后，我们利用伪逆给出一般回归模型的一个最小二乘解：
$$
\begin{align}
\boldsymbol{\theta}^* = \boldsymbol{\Phi}^{\dagger} \boldsymbol{Y}.
\end{align}
$$
该解在所有最小二乘解中具有最小的 Frobenius 范数，证明如下：

::: proof

设 $\boldsymbol{\theta}'$ 为最小二乘问题的任意一个解，由各输出分量对应的最优预测向量的唯一性知：
$$
\begin{align}
\boldsymbol{\Phi \theta}' = \boldsymbol{\Phi \theta}^*.
\end{align}
$$
记 $\boldsymbol{H} = \boldsymbol{\theta}' - \boldsymbol{\theta}^*$，则 $\boldsymbol{\Phi H} = \boldsymbol{0}$．利用 $\boldsymbol{\Phi}$ 的紧致奇异值分解，有：
$$
\begin{align}
\boldsymbol{U \Sigma V}^{\mathrm{T}} \boldsymbol{H} = \boldsymbol{0}.
\end{align}
$$
等式两侧同时左乘 $\boldsymbol{U}^{\mathrm{T}}$，由 $\boldsymbol{U}^{\mathrm{T}} \boldsymbol{U} = \boldsymbol{I}$ 及 $\boldsymbol{\Sigma}$ 非奇异可知 $\boldsymbol{V}^{\mathrm{T}} \boldsymbol{H} = \boldsymbol{0}$．

注意到 $\boldsymbol{\theta}^* = \boldsymbol{\Phi}^{\dagger} \boldsymbol{Y} = \boldsymbol{V \Sigma}^{-1} \boldsymbol{U}^{\mathrm{T}} \boldsymbol{Y}$，从而：
$$
\begin{align}
(\boldsymbol{\theta}^*)^{\mathrm{T}} \boldsymbol{H} = \boldsymbol{Y}^{\mathrm{T}} \boldsymbol{U \Sigma}^{-1} \boldsymbol{V}^{\mathrm{T}} \boldsymbol{H} = \boldsymbol{0}.
\end{align}
$$
这说明 $\boldsymbol{\theta}^*$ 与 $\boldsymbol{H}$ 的对应列向量相互正交．由于矩阵 Frobenius 范数的平方等于各列向量 $2$ 范数的平方和，由勾股定理知：
$$
\begin{align}
\| \boldsymbol{\theta}' \|_{\mathrm{F}}^2
&= \| \boldsymbol{\theta}^* + \boldsymbol{H} \|_{\mathrm{F}}^2 \nonumber \\
&= \| \boldsymbol{\theta}^* \|_{\mathrm{F}}^2 + \| \boldsymbol{H} \|_{\mathrm{F}}^2 \nonumber \\
&\geq \| \boldsymbol{\theta}^* \|_{\mathrm{F}}^2.
\end{align}
$$
等号成立当且仅当 $\boldsymbol{H} = \boldsymbol{0}$，即 $\boldsymbol{\theta}' = \boldsymbol{\theta}^*$．

因此，$\boldsymbol{\theta}^* = \boldsymbol{\Phi}^{\dagger} \boldsymbol{Y}$ 是所有最小二乘解中 Frobenius 范数最小的唯一解．$\square$

:::

## 2.3 概率视角下的回归解读

### 2.3.1 为什么选择平方误差

在前面的讨论中，我们始终将回归任务视为一个最小化经验损失函数的问题，并直接选取平方误差来衡量预测值与真实值之间的差异．这引发了读者的思考：为什么要选取平方误差？

为方便讨论，仍考虑 $F = L = 1$ 的情况．假设真实输出 $y$ 由某个模型输出 $\mathfrak{m}(x; \boldsymbol{\theta})$ 与一个随机噪声共同决定，即：
$$
\begin{align}
y = \mathfrak{m}(x; \boldsymbol{\theta}) + \varepsilon, \qquad \varepsilon \sim \mathcal{N}(0, s^2),
\end{align}
$$
其中噪声与输入特征相互独立，且 $s^2 > 0$．给定输入 $x$，输出 $y$ 的条件概率密度为：
$$
\begin{align}
p(y \mid x; \boldsymbol{\theta}, s^2)
&= \mathcal{N}(y \mid \mathfrak{m}(x; \boldsymbol{\theta}), s^2) \nonumber \\
&= \dfrac{1}{\sqrt{2 \pi s^2}} \exp \left( -\dfrac{[y - \mathfrak{m}(x; \boldsymbol{\theta})]^2}{2 s^2} \right).
\end{align}
$$

记数据集为 $\mathcal{D} = \{ (x_m, y_m) \}_{m = 1}^{M}$．假设各样本对应的随机噪声相互独立，则在给定输入特征的条件下，定义**似然函数**（likelihood function）：
$$
\begin{align}
\mathcal{L}_{\mathcal{D}}(\boldsymbol{\theta}, s^2)
= \prod\limits_{m = 1}^{M} p(y_m \mid x_m; \boldsymbol{\theta}, s^2).
\end{align}
$$
::: remark

最大似然估计的核心思想是，在观测数据（本例中的 $\mathcal{D}$）已经确定的情况下，选取使似然函数达到最大值的模型参数．

:::

由于对数函数严格单调递增，我们可以等价地对似然函数的对数进行最大化．取对数，得：
$$
\begin{align}
\ln \mathcal{L}_{\mathcal{D}}(\boldsymbol{\theta}, s^2)
&= \sum\limits_{m = 1}^{M} \ln p(y_m \mid x_m; \boldsymbol{\theta}, s^2) \nonumber \\
&= -\dfrac{M}{2} \ln (2 \pi s^2) - \dfrac{1}{2 s^2} \sum\limits_{m = 1}^{M} [y_m - \mathfrak{m}(x_m; \boldsymbol{\theta})]^2 \nonumber \\
&= -\dfrac{M}{2} \ln (2 \pi s^2) - \dfrac{M}{2 s^2} \Lambda(\boldsymbol{\theta}).
\end{align}
$$
注意到对数似然函数的第一项与参数 $\boldsymbol{\theta}$ 无关，故：

$$
\begin{align}
\underset{\boldsymbol{\theta} \in \boldsymbol{\Theta}}{\operatorname{argmax}}
\ln \mathcal{L}_{\mathcal{D}}(\boldsymbol{\theta}, s^2)
=
\underset{\boldsymbol{\theta} \in \boldsymbol{\Theta}}{\operatorname{argmin}}
\Lambda(\boldsymbol{\theta}).
\end{align}
$$
这就是说，**最大似然估计与最小二乘法关于模型参数的求解是等价的**．

![回归残差、残差的 Gauss 分布和负对数似然](src/fig_011.png)

此外，我们还可以通过最大似然估计确定噪声的方差．记 $\boldsymbol{\theta}^*$ 为最优模型参数，对对数似然函数关于 $s^2$ 求导：
$$
\begin{align}
\dfrac{\partial}{\partial s^2} \ln \mathcal{L}_{\mathcal{D}}(\boldsymbol{\theta}^*, s^2) = -\dfrac{M}{2s^2} + \dfrac{M}{2(s^2)^2} \Lambda(\boldsymbol{\theta}^*) =\frac{M}{2(s^2)^2} [\Lambda(\boldsymbol\theta^*) - s^2].
\end{align}
$$
假设 $\Lambda(\boldsymbol{\theta}^*) > 0$，令上述导数为零，得到噪声方差的最大似然估计：
$$
\begin{align}
\widehat{s}^2 = \Lambda(\boldsymbol{\theta}^*) = \dfrac{1}{M} \sum\limits_{m = 1}^{M} [y_m - \mathfrak{m}(x_m; \boldsymbol{\theta}^*)]^2.
\end{align}
$$
当 $0 < s^2 < \widehat{s}^2$ 时，导数为正；当 $s^2 > \widehat{s}^2$ 时，导数为负．因此，$\widehat{s}^2$ 为对数似然函数的唯一全局最大值点．

综上所述，最优模型在训练集上的均方误差恰好给出了上述概率模型中噪声方差的最大似然估计．

### 2.3.2 期望损失与最优预测

在实际应用中，完全相同的输入特征可能对应不同的真实标签．这种现象可能源于观测噪声、未被纳入模型的影响因素，或者系统本身的随机性．

::: example

例如，两辆汽车的型号、行驶里程完全相同，但是车辆的健康程度可能不同．这背后隐藏着驾驶员驾驶习惯的差异、零部件寿命的随机性等因素．

:::

因此，从概率论的角度来看，输入与输出之间的关系可以由一个条件概率分布描述．为方便讨论，仍考虑 $F = L = 1$ 的情况，记输入与输出对应的连续随机变量为 $X$ 和 $Y$，其联合概率密度为 $p(x, y)$，条件概率密度为 $p(y \mid x)$．

由于预测时真实输出尚未观测到，我们希望最小化预测误差的期望，记预测函数为 $\mathfrak{m}: \mathbb{R} \to \mathbb{R}$，定义**期望损失**（expected loss）：
$$
\begin{align}
R(\mathfrak{m})
&= \mathbb{E} [\ell_Y(\mathfrak{m}(X))] \nonumber \\
&= \int_{\mathbb{R}} \int_{\mathbb{R}} \ell_y(\mathfrak{m}(x)) p(x, y) \, \mathrm{d}y \, \mathrm{d}x.
\end{align}
$$
期望损失亦称为**期望风险**（expected risk）．它不同于此前定义的经验损失：前者是在数据的真实概率分布下计算的，后者是在有限的观测数据集上计算的．

::: remark

在实际应用中，由于真实概率分布通常是未知的，故我们往往通过最小化经验损失来近似求解期望损失最小化问题．

:::

记输入 $X$ 的边缘概率密度为 $p(x)$．对于给定输入 $x$ 与预测值 $\widehat{y}$，定义条件期望损失：
$$
\begin{align}
R_x(\widehat{y}) = \mathbb{E} [\ell_Y(\widehat{y}) \mid X = x] = \int_{\mathbb{R}} \ell_y(\widehat{y}) p(y \mid x) \, \mathrm{d}y.
\end{align}
$$
由 $p(x, y) = p(y \mid x) p(x)$，可将期望损失改写为：
$$
\begin{align}
R(\mathfrak{m}) = \int_{\mathbb{R}} R_x(\mathfrak{m}(x)) p(x) \, \mathrm{d}x.
\end{align}
$$
这就是说，当不限制预测函数的具体模型形式时，我们可以针对每个输入 $x$，寻找使条件期望损失 $R_x$ 最小的预测值，进而构造最优预测函数 $\mathfrak{m}(x)$．

### 2.3.3 常见回归误差函数

回顾第一章，我们已经证明在平方误差条件下，使得条件期望损失 $R_x$ 最小的预测函数为：
$$
\begin{align}
\mathfrak{m}_{\text{opt}}(x) = \mathbb{E}[Y \mid X = x] = \int_{\mathbb{R}} y \cdot p(y \mid x) \, \mathrm{d}y.
\end{align}
$$
这一函数称为**回归函数**（regression function）．如果采用其他误差函数，最优预测函数又会发生怎样的变化？

记预测残差为 $\varepsilon = \widehat{y} - y$，常见的回归误差函数及其特点如下：

- **平方误差（squared error）**：
  $$
  \begin{align}
  \ell_y(\widehat{y}) = \varepsilon^2.
  \end{align}
  $$
  平方误差对较大的预测误差施加更大的惩罚，其梯度随残差的增大而线性增大．因此，少量异常值也可能对模型的训练产生较大的影响．
- **绝对值误差（absolute error）**：
  $$
  \begin{align}
  \ell_y(\widehat{y}) = |\varepsilon|.
  \end{align}
  $$
  

  绝对值误差对预测误差施加线性惩罚．当残差非零时，其关于预测值的梯度的绝对值始终为 $1$，因此相较于平方误差，对异常值具有更强的鲁棒性．该误差函数在残差为零时不可导．

- **Huber 误差（Huber error）**：给定阈值 $\delta > 0$，定义：
  $$
  \begin{align}
  \ell_y(\widehat{y}) = \begin{cases}
  \dfrac{1}{2} \varepsilon^2, & |\varepsilon| \leq \delta, \\
  \delta |\varepsilon| - \dfrac{1}{2}\delta^2, & |\varepsilon| > \delta.
  \end{cases}
  \end{align}
  $$
  Huber 误差结合了平方误差与绝对值误差的特点：当残差较小时采用二次惩罚，当残差较大时采用线性惩罚．该误差函数处处连续可导，同时能够限制较大残差对梯度的影响．

![三种误差函数对比](src/fig_012.png)

在实际应用中，对上述误差关于样本逐点平均，便可分别得到**均方误差**（mean squared error, MSE）、**平均绝对误差**（mean absolute error, MAE）与**平均 Huber 损失**．

接下来，我们探讨绝对值误差下的最优预测函数．对于给定输入 $x$，有：

$$
\begin{align}
R_x(\widehat{y})
&= \mathbb{E}[|\widehat{y} - Y| \mid X = x] \nonumber \\
&= \int_{\mathbb{R}} |\widehat{y} - y| p(y \mid x) \, \mathrm{d}y \nonumber \\
&= \int_{-\infty}^{\widehat{y}} (\widehat{y} - y) p(y \mid x) \, \mathrm{d}y + \int_{\widehat{y}}^{+\infty} (y - \widehat{y}) p(y \mid x) \, \mathrm{d}y.
\end{align}
$$
假设上述期望存在且有限，对 $\widehat{y}$ 求导，得：
$$
\begin{align}
R_x'(\widehat{y})
&= \int_{-\infty}^{\widehat{y}} p(y \mid x) \, \mathrm{d}y - \int_{\widehat{y}}^{+\infty} p(y \mid x) \, \mathrm{d}y \nonumber \\
&= 2 \int_{-\infty}^{\widehat{y}} p(y \mid x) \, \mathrm{d}y - 1.
\end{align}
$$
令 $R_x'(\widehat{y}) = 0$，得：
$$
\begin{align}
\int_{-\infty}^{\widehat{y}} p(y \mid x) \, \mathrm{d}y = \dfrac{1}{2}.
\end{align}
$$
由于 $R_x(\widehat{y})$ 关于 $\widehat{y}$ 是凸函数，故满足上述条件的预测值均为全局最小值点．由中位数的定义可知，**在绝对值误差下，最优预测为给定输入条件下输出的条件中位数**．

::: remark

类似地，对于 Huber 误差，使条件期望损失最小的预测值满足：
$$
\begin{align}
R_x'(\widehat{y})
&= \int_{\mathbb{R}} \ell_y'(\widehat{y}) p(y \mid x) \, \mathrm{d}y \nonumber \\
&= \int_{-\infty}^{\widehat{y} - \delta} \delta \, p(y \mid x) \, \mathrm{d}y + \int_{\widehat{y} - \delta}^{\widehat{y} + \delta} (\widehat{y} - y) p(y \mid x) \, \mathrm{d}y - \int_{\widehat{y} + \delta}^{+\infty} \delta \, p(y \mid x) \, \mathrm{d}y \nonumber \\
&= 0.
\end{align}
$$
其最优预测取决于阈值 $\delta$ 与输出的条件概率分布，不一定等于条件均值或条件中位数．

:::

由此可见，误差函数的选择决定了回归任务的统计估计目标：平方误差对应条件均值，绝对值误差对应条件中位数，而 Huber 误差则通过阈值 $\delta$ 调节估计的鲁棒性．因此，即使使用相同的模型与数据集，不同的误差函数也可能使模型学习到不同的映射关系．
