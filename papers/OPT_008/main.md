# 第八章 罚函数方法

## 1. 外点罚函数方法

### 1.1 等式约束最优化问题

先考虑仅含等式约束的最优化问题：
$$
\begin{align}
&\min f(\boldsymbol{x}), \space \text{s.t.} \tag{*.a} \\
&c_i(\boldsymbol{x}) = 0, \space i \in \mathcal{E}. \tag{*.b}
\end{align}
$$
**罚函数方法**的核心思想是将约束最优化问题 $(*)$ 转化为无约束最优化问题去求解，其中无约束最优化问题的目标函数包含 $(*)$ 的目标函数和约束函数. 其中，含约束函数的部分有如下特点：在某点，若约束均满足，则该项为 $0$；若有的约束不满足，则该项为正，意即对其进行惩罚.

对等式约束最优化问题 $(*)$，定义其罚函数为：
$$
\begin{equation}
P_{\mathrm{E}} (\boldsymbol{x}, \sigma) = f(\boldsymbol{x}) + \frac{1}{2} \sigma \sum\limits_{i \in \mathcal{E}} c_i^2 (\boldsymbol{x}).
\end{equation}
$$
其中 $\sigma > 0$ 称为**惩罚因子**，$\dfrac{1}{2} \sigma \sum\limits_{i \in \mathcal{E}} c_i^2 (\boldsymbol{x})$ 称为**惩罚项**. 由于该函数的惩罚是针对非可行点的，因此又称**外点罚函数**.

上述罚函数有如下特点：

1. 对非可行点而言，当 $\sigma$ 变大时，惩罚项在罚函数中的比重加大. 我们对函数 $P_{\mathrm{E}}(\boldsymbol{x}, \sigma)$ 求极小，相当于迫使其极小点向可行域靠近；
1. 在可行域中，$c_i(\boldsymbol{x}) = 0 \space (i \in \mathcal{E})$ 的极小值点与约束最优化问题 $(*)$ 的最优解相同.

记 $\boldsymbol{c} = (c_1, c_2, \dots, c_m)$，则罚函数可写为 $P_{\mathrm{E}} (\boldsymbol{x}, \sigma) = f(\boldsymbol{x}) + \frac{1}{2} \sigma \boldsymbol{c}(\boldsymbol{x})^{\mathrm{T}} \boldsymbol{c}(\boldsymbol{x})$. 外点罚函数方法的算法过程如下：

1. 给定 $\sigma_1 > 0$，$\varepsilon_1 > 0$，$\varepsilon > 0$，初始点 $\boldsymbol{x}_0$ 及 $k = 1$；
2. 以 $\boldsymbol{x}_{k - 1}$ 为初始点，求解无约束优化问题 $\boldsymbol{x}(\sigma_k) = \arg\min P_{\mathrm{E}}(\boldsymbol{x}, \sigma_k)$；求解该问题的停机准则为 $\| \nabla_{\boldsymbol{x}} P_{\mathrm{E}} \| \leq \varepsilon_1$；
3. 若 $\| \boldsymbol{c}(\boldsymbol{x}(\sigma_k)) \| \leq \varepsilon$，则算法停止；
4. 记 $\boldsymbol{x}_k = \boldsymbol{x}(\sigma_k)$，选取 $\sigma_{k + 1} > \sigma_k$，令 $k:= k + 1$，转步 $2$.

在上述算法中，步 $2$ 为内层子迭代，可选用某一合适的、求解无约束最优化问题的方法迭代求解. 在求解时，我们假设其存在局部极小值点，否则增大 $\sigma_k$，重新计算. 关于 $\sigma_k$ 的选取也十分重要：若 $\sigma_k$ 增长迅速，则影响子问题的求解；若 $\sigma_k$ 增长缓慢，则迭代次数增多，算法效率降低. 一般地，可选取 $\{ \sigma_k = 10^k \}$.

::: example
约束最优化问题：
$$
\begin{align}
&\min f(x_1, x_2) = x_1^2 + x_2^2, \text{ s.t. } \tag{A.a} \\
&x_1 - x_2 + 1 = 0. \tag{A.b}
\end{align}
$$
该问题的最优解为 $\boldsymbol{x}^* = (-\frac{1}{2}, \frac{1}{2})^{\mathrm{T}}$；罚函数为 $P_{\mathrm{E}}(\boldsymbol{x}, \sigma) = x_1^2 + x_2^2 + \frac{\sigma}{2} (x_1 - x_2 + 1)^2$，其极小值点为 $\boldsymbol{x}(\sigma) = \frac{\sigma}{2(1 + \sigma)} (-1, 1)^{\mathrm{T}}$. 可以发现，$\sigma \rightarrow +\infty$ 时，$\boldsymbol{x}(\sigma) \rightarrow \boldsymbol{x}^*$.

以下给出了 $P_{\mathrm{E}}(\boldsymbol{x}, \sigma)$ 对不同的 $\sigma$ 的等高线（红色虚线为可行域，绿色实心点为最优解，红色空心点为罚函数极小值点）：

![等高线图](src/8-1.png)
:::

### 1.2 方法的收敛性

记 $\boldsymbol{x}_k = \boldsymbol{x}(\sigma_k)$，$f_k = f(\boldsymbol{x}_k)$ 及 $\boldsymbol{c}_k = \boldsymbol{c}(\boldsymbol{x}(\sigma_k))$，我们给出外点罚函数方法的收敛性定理：

::: theorem 8.1 外点罚函数方法收敛性-1
在问题 $(*)$ 中，假定 $f(\boldsymbol{x})$ 在可行域 $\mathcal{D}$ 上有下界，且在外点罚函数方法的步 $2$ 中能计算出 $P_{\mathrm{E}}(\boldsymbol{x}, \sigma)$ 的全局极小值点 $\boldsymbol{x}(\sigma_k)$. 若序列满足 $\sigma_{k + 1} \geq \sigma_k$，则：
$$
\begin{align}
P_{\mathrm{E}} (\boldsymbol{x}_k, \sigma_k) &\leq P(\boldsymbol{x}_k, \sigma_{k + 1}), \\
\boldsymbol{c}_k^{\mathrm{T}} \boldsymbol{c}_k &\geq \boldsymbol{c}_{k + 1}^{\mathrm{T}} \boldsymbol{c}_{k + 1}, \\
f_k &\leq f_{k + 1}.
\end{align}
$$
且当 $\sigma_k \rightarrow +\infty$ 时，成立 $\boldsymbol{c}_k \rightarrow \boldsymbol{0}$ 且 $\{ \boldsymbol{x}_k \}$ 的任何聚点 $\boldsymbol{x}^*$ 为问题 $(*)$ 的全局最优解.
:::

::: proof
注意到 $\boldsymbol{x}_k$ 是 $P_{\mathrm{E}}(\boldsymbol{x}_k, \sigma_k)$ 的全局极小值点及 $\sigma_{k + 1} \geq \sigma_k$，有：
$$
\begin{equation}
P_{\mathrm{E}}(\boldsymbol{x}_k, \sigma_k) \leq P_{\mathrm{E}}(\boldsymbol{x}_{k + 1}, \sigma_k) \leq P_{\mathrm{E}}(\boldsymbol{x}_{k + 1}, \sigma_{k + 1}) \leq P_{\mathrm{E}}(\boldsymbol{x}_k, \sigma_{k + 1}).
\end{equation}
$$
由不等式两端得 $(2)$，由第不等式的内层、外层分别相减，得：
$$
\begin{equation}
(\sigma_{k + 1} - \sigma_k) \boldsymbol{c}_k^{\mathrm{T}} \boldsymbol{c}_k \geq (\sigma_{k + 1} - \sigma_k) \boldsymbol{c}_{k + 1}^{\mathrm{T}} \boldsymbol{c}_{k + 1},
\end{equation}
$$
从而得到式 $(3)$. 再由不等式的第一个不等式及 $(3)$ 得：
$$
\begin{equation}
f_{k + 1} - f_k \geq \frac{\sigma}{2} (\boldsymbol{c}_k^{\mathrm{T}} \boldsymbol{c}_k - \boldsymbol{c}_{k + 1}^{\mathrm{T}} \boldsymbol{c}_{k + 1}) \geq 0.
\end{equation}
$$
注意到在 $\mathcal{D}$ 上，$f(\boldsymbol{x}) = P_{\mathrm{E}}(\boldsymbol{x}, \sigma)$，且 $\boldsymbol{x}_k$ 式 $P_{\mathrm{E}}(\boldsymbol{x}_k, \sigma_k)$ 的全局极小值点，故：
$$
\begin{equation}
f_k + \frac{\sigma_k}{2} \boldsymbol{c}_k^{\mathrm{T}} \boldsymbol{c}_k = P_{\mathrm{E}}(\boldsymbol{x}_k, \sigma_k) \leq \inf\limits_{\boldsymbol{x} \in \mathcal{D}} P_{\mathrm{E}} (\boldsymbol{x}, \sigma_k) = \inf\limits_{\boldsymbol{x} \in \mathcal{D}} f(\boldsymbol{x}),
\end{equation}
$$
令 $\sigma_k \rightarrow +\infty$，由于不等式右侧有限，且 $f_k$ 非减可知 $\boldsymbol{c}_k \rightarrow \boldsymbol{0}$. 最后，设 $\boldsymbol{x}^*$ 是 $\boldsymbol{x}_k$ 的一个聚点，不妨设 $\boldsymbol{x}_k \rightarrow \boldsymbol{x}^*$，则 $\boldsymbol{x}^*$ 是可行点（$\boldsymbol{c}(\boldsymbol{x}^*) = \boldsymbol{0}$），于是 $f(\boldsymbol{x}^*) \geq \inf\limits_{\boldsymbol{x} \in \mathcal{D}} f(\boldsymbol{x})$. 另一方面，由于 $f_k \leq \inf\limits_{\boldsymbol{x} \in \mathcal{D}} f(\boldsymbol{x})$，且 $f_k \rightarrow f(\boldsymbol{x}^*)$，得 $f(\boldsymbol{x}^*) = \inf\limits_{\boldsymbol{x} \in \mathcal{D}} f(\boldsymbol{x})$. 这说明 $\boldsymbol{x}^*$ 是全局最优解. $\square$ 
:::

上面的收敛性定理要求罚函数的全局极小值点，对于很多问题而言，这一点是很难做到的，因此我们给出下面的定理：

::: theorem 8.2 外点罚函数方法收敛性-2
在问题 $(*)$ 中使用外点罚函数方法，若在步 $2$ 中有 $\| \nabla P_{\mathrm{E}} \| \leq \varepsilon_k \space (\varepsilon_k \rightarrow 0), \space \sigma_k \rightarrow +\infty$，且对任何聚点 $\boldsymbol{x}^*$，若 $\{\boldsymbol{a}_i(\boldsymbol{x}^*) : i \in \mathcal{E} \}$ 线性无关，则 $\boldsymbol{x}^*$ 是问题 $(*)$ 的 KKT 点，且：
$$
\begin{equation}
\lim\limits_{k \rightarrow +\infty} (-\sigma_k c_i (\boldsymbol{x}_k)) = \lambda_i^*, \space i \in \mathcal{E}.
\end{equation}
$$
其中 $\lambda_i^*$ 是 $\boldsymbol{x}^*$ 相应的 Lagrange 乘子.
:::

::: proof
先证 $\boldsymbol{x}^*$ 是可行点，事实上：
$$
\begin{equation}
\nabla_{\boldsymbol{x}} P_{\mathrm{E}}(\boldsymbol{x}_k, \sigma_k) = \nabla f(\boldsymbol{x}_k) + \sum\limits_{i \in \mathcal{E}} \sigma_k c_i(\boldsymbol{x}_k) \boldsymbol{a}_i(\boldsymbol{x}_k),
\end{equation}
$$
由步 $2$ 的终止准则有：
$$
\begin{equation}
\Big\| \nabla f(\boldsymbol{x}_k) + \sum\limits_{i \in \mathcal{E}} \sigma_k c_i(\boldsymbol{x}_k) \boldsymbol{a}_i(\boldsymbol{x}_k) \Big\| \leq \varepsilon_k.
\end{equation}
$$
上式可化为：
$$
\begin{equation}
\Big\| \sum\limits_{i \in \mathcal{E}} c_i(\boldsymbol{x}_k) \boldsymbol{a}_i(\boldsymbol{x}_k) \Big\| \leq \frac{1}{\sigma_k} \left[ \varepsilon_k + \| \nabla f(\boldsymbol{x}_k) \| \right].
\end{equation}
$$

令 $k \rightarrow +\infty$，有 $\sigma_k \rightarrow +\infty$，则：
$$
\begin{equation}
\sum\limits_{i \in \mathcal{E}} c_i(\boldsymbol{x}^*) \boldsymbol{a}_i(\boldsymbol{x}^*) = \boldsymbol{0}.
\end{equation}
$$
由于 $\{\boldsymbol{a}_i(\boldsymbol{x}^*) : i \in \mathcal{E} \}$ 线性无关，故对任意 $i \in \mathcal{E}$，有 $c_i(\boldsymbol{x}^*) = \boldsymbol{0}$. 这说明 $\boldsymbol{x}^*$ 是可行点，下证 $\boldsymbol{x}^*$ 是 KKT 点.

记 $\boldsymbol{A}_k = \boldsymbol{A}(\boldsymbol{x}_k)$，$\boldsymbol{A}^* = \boldsymbol{A}(\boldsymbol{x}^*)$ 和 $\boldsymbol{\lambda}_k = -\sigma_k \boldsymbol{c}(\boldsymbol{x}_k)$，则式 $(10)$ 可写为：
$$
\begin{equation}
\boldsymbol{A}_k \boldsymbol{\lambda}_k = \nabla f(\boldsymbol{x}_k) - \nabla_{\boldsymbol{x}} P_{\mathrm{E}}(\boldsymbol{x}_k, \sigma_k).
\end{equation}
$$
对于足够大的 $k$，由连续性知 $\boldsymbol{A}_k$ 列满秩，因而 $\boldsymbol{A}_k^{\mathrm{T}} \boldsymbol{A}_k$ 非奇异. 在上式两侧同时左乘 $\boldsymbol{A}_k^{\mathrm{T}}$，得：
$$
\begin{equation}
\boldsymbol{\lambda}_k = (\boldsymbol{A}_k^{\mathrm{T}} \boldsymbol{A}_k)^{-1} \boldsymbol{A}_k^{\mathrm{T}} [\nabla f(\boldsymbol{x}_k) - \nabla_{\boldsymbol{x}} P_{\mathrm{E}}(\boldsymbol{x}_k, \sigma_k)].
\end{equation}
$$
因为 $\| \nabla P_{\mathrm{E}} \| \leq \varepsilon_k \space (\varepsilon_k \rightarrow 0)$，故：
$$
\begin{equation}
\boldsymbol{\lambda}_k \rightarrow (\boldsymbol{A}^{*\mathrm{T}} \boldsymbol{A}^*)^{-1} \boldsymbol{A}^{*\mathrm{T}} \nabla f(\boldsymbol{x}^*),
\end{equation}
$$
记上式右侧为 $\boldsymbol{\lambda}^*$，在式 $(14)$ 中令 $k \rightarrow +\infty$，得：
$$
\begin{equation}
\nabla f(\boldsymbol{x}^*) = \boldsymbol{A}^* \boldsymbol{\lambda}^*,
\end{equation}
$$
故 $\boldsymbol{x}^*$ 是 KKT 点，$\boldsymbol{\lambda}^*$ 是相应的 Lagrange 乘子. $\square$ 
:::


### 1.3 方法的数值困难

当 $\sigma_k \rightarrow +\infty$ 时，外点罚函数方法中的步 $2$ 的对子问题的求解会变得越来越困难，这是由于随着 $\sigma_k \rightarrow +\infty$，Hessian 矩阵 $\nabla^2_{\boldsymbol{x}} P_{\mathrm{E}}(\boldsymbol{x}_k, \sigma_k)$ 条件数越来越恶化. 仍使用 $\text{Thm }8.2$ 中的符号，我们得出：
$$
\begin{equation}
\nabla_{\boldsymbol{x}}^2 P_{\mathrm{E}}(\boldsymbol{x}_k, \sigma_k) = \nabla_{\boldsymbol{x}}^2 L(\boldsymbol{x}_k, \boldsymbol{\lambda}_k) + \sigma_k \boldsymbol{A}_k^{\mathrm{T}} \boldsymbol{A}_k.
\end{equation}
$$
其中 $L(\boldsymbol{x}, \boldsymbol{\lambda}) = f(\boldsymbol{x}) - \boldsymbol{\lambda}^{\mathrm{T}} \boldsymbol{c}(\boldsymbol{x})$ 为问题 $(*)$ 的 Lagrange 函数. 假定 $m < n$，则 $\boldsymbol{A}_k^{\mathrm{T}} \boldsymbol{A}_k$ 的秩为 $m$. 于是 $\nabla_{\boldsymbol{x}}^2 P_{\mathrm{E}}(\boldsymbol{x}_k, \sigma_k)$ 有 $m$ 个特征值随着 $\sigma_k \rightarrow +\infty$ 而趋于无穷，而另外 $n - m$ 个特征值保持不变. 这使得 $\nabla_{\boldsymbol{x}}^2 P_{\mathrm{E}}(\boldsymbol{x}_k, \sigma_k)$ 的条件数趋于无穷.

上述讨论说明，当 $\sigma$ 充分大时，由于舍入误差影响，算法即使继续迭代，$\boldsymbol{x}_k$ 的精度也不会有太大改善.

在问题 $(\text{A})$ 中，有：
$$
\begin{equation}
\nabla_{\boldsymbol{x}}^2 P_{\mathrm{E}}(\boldsymbol{x}_k, \sigma_k) = \begin{bmatrix}
2 + \sigma & -\sigma \\
-\sigma & 2 + \sigma
\end{bmatrix},
\end{equation}
$$
当 $\sigma = 5, 25, 100, 1000$ 时，条件数分别为 $6, 26, 101, 1001$. 从其可视化图像也可知，随着 $\sigma_k$ 增大，$\nabla_{\boldsymbol{x}}^2 P_{\mathrm{E}}(\boldsymbol{x}_k, \sigma_k)$ 越来越病态.

### 1.4 一般约束最优化问题

考虑不等式约束最优化问题：
$$
\begin{align}
&\min f(\boldsymbol{x}), \space \text{s.t.} \tag{**.a} \\
&c_i(\boldsymbol{x}) \geq 0, \space i \in \mathcal{I}. \tag{**.b}
\end{align}
$$
其外点罚函数定义为：
$$
\begin{equation}
P_{\mathrm{I}} (\boldsymbol{x}, \sigma) = f(\boldsymbol{x}) + \frac{1}{2} \sigma \sum\limits_{i \in \mathcal{I}} \widetilde{c}_i^2 (\boldsymbol{x}).
\end{equation}
$$
其中 $\sigma > 0$ 称为**惩罚因子**，$\dfrac{1}{2} \sigma \sum\limits_{i \in \mathcal{I}} \widetilde{c}_i^2 (\boldsymbol{x})$ 称为**惩罚项**，$\widetilde{c}_i(\boldsymbol{x}) = \min \{ c_i(\boldsymbol{x}), 0 \}$.

::: example
约束最优化问题：
$$
\begin{align}
&\min f(x_1, x_2) = x_1^2 + x_2^2, \text{ s.t. } \tag{B.a} \\
&x_1 - x_2 + 1 \leq 0. \tag{B.b}
\end{align}
$$
该问题的最优解为 $\boldsymbol{x}^* = (-\frac{1}{2}, \frac{1}{2})^{\mathrm{T}}$；罚函数为：
$$
\begin{align}
P_{\mathrm{E}}(\boldsymbol{x}, \sigma) &= x_1^2 + x_2^2 + \frac{\sigma}{2} (\min \{-x_1 + x_2 - 1, 0 \})^2 \nonumber \\
&= \begin{cases}
x_1^2 + x_2^2, & x_1 - x_2 + 1 \leq 0, \\
x_1^2 + x_2^2 + \dfrac{1}{2}\sigma (-x_1 + x_2 - 1)^2, & x_1 - x_2 + 1 > 0.
\end{cases}
\end{align}
$$
对两种情况分别求梯度，解得在其极小值点为 $\boldsymbol{x}(\sigma) = \frac{\sigma}{2(1 + \sigma)} (-1, 1)^{\mathrm{T}}$.

以下给出了 $P_{\mathrm{I}}(\boldsymbol{x}, \sigma)$ 对不同的 $\sigma$ 的等高线（红色虚线为可行域，绿色实心点为最优解，红色空心点为罚函数极小值点）：

![等高线图](src/8-2.png)

对于 $P_{\mathrm{I}}(\boldsymbol{x}, \sigma) = c$，当 $c > \frac{1}{2}$ 时，等高线由两部分构成：

1. 在可行域内，等高线是一族圆的一部分；
2. 在可行域外，等高线是一族椭圆的一部分.

当 $c \leq \frac{1}{2}$ 时，等高线是一族椭圆.
:::

对于一般约束最优化问题，我们同时考虑等式约束和不等式约束，则得到如下外点罚函数：
$$
\begin{equation}
P_{\mathrm{EI}} (\boldsymbol{x}, \sigma) = f(\boldsymbol{x}) + \frac{1}{2} \sigma \left[ \sum\limits_{i \in \mathcal{E}} c_i^2 (\boldsymbol{x}) + \sum\limits_{i \in \mathcal{I}} \widetilde{c}_i^2 (\boldsymbol{x}) \right].
\end{equation}
$$
进一步定义：
$$
\begin{equation}
\overline{c}_i(\boldsymbol{x}) = \begin{cases}
c_i(\boldsymbol{x}), & i \in \mathcal{E}, \\
\widetilde{c}_i(\boldsymbol{x}), & i \in \mathcal{I}.
\end{cases}
\end{equation}
$$
则罚函数可简写为：
$$
\begin{equation}
P_{\mathrm{EI}} (\boldsymbol{x}, \sigma) = f(\boldsymbol{x}) + \frac{1}{2} \sigma \| \overline{\boldsymbol{c}}(\boldsymbol{x}) \|^2.
\end{equation}
$$
一般约束最优化问题的外点罚函数算法及其数值表现与等式约束最优化问题的类似，这里不再赘述. 在 $\text{Thm }8.1$ 中，若外点罚函数 为 $P_{\mathrm{EI}}(\boldsymbol{x}, \sigma)$，则定理结果依然成立.

## 2. 内点罚函数方法

### 2.1 障碍函数

外点罚函数方法通过对在可行域外的点进行惩罚，从而使当前解逼近最优解. 与之相反的是，**内点罚函数方法**在内点靠近靠近边界点时进行惩罚，从而保障内点不会越界成为外点.

以问题 $(**)$ 为例，常用的内点罚函数为**障碍函数**：
$$
\begin{align}
B_{\mathrm{I}} (\boldsymbol{x}, \mu) &= f(\boldsymbol{x}) + \mu \sum\limits_{i \in \mathcal{I}} c_i^{-1}(\boldsymbol{x}), \\
B_{\mathrm{L}} (\boldsymbol{x}, \mu) &= f(\boldsymbol{x}) - \mu \sum\limits_{i \in \mathcal{I}} \ln c_i(\boldsymbol{x}).
\end{align}
$$
其中 $\mu > 0$ 称为**障碍因子**，$B_{\mathrm{I}} (\boldsymbol{x}, \mu)$ 称为**倒数障碍因子**，$B_{\mathrm{L}} (\boldsymbol{x}, \mu)$ 称为对数**障碍因子**. 障碍函数有如下特点：

1. 当障碍函数的极小值点序列从可行域内部接近可行域的边界时，至少某一约束接近于起作用，此时障碍项会无限增大，以防止迭代点跃出可行域；
2. 因为约束最优化问题的最优解可能落在边界上，为了使障碍函数的极小值点序列能够接近可行域的边界，我们允许 $\mu \rightarrow 0$，以减少障碍项的数值.

内点罚函数方法的算法过程如下：

1. 给定 $\mu_1 > 0$，$\varepsilon_1 > 0$，$\varepsilon > 0$，初始内点 $\boldsymbol{x}_0 \in \mathcal{D}$ 及 $k = 1$；
2. 以 $\boldsymbol{x}_{k - 1}$ 为初始点，求解无约束优化问题 $\boldsymbol{x}(\mu_k) = \arg\min B(\boldsymbol{x}, \mu_k)$；求解该问题的停机准则为 $\| \nabla_{\boldsymbol{x}} B \| \leq \varepsilon_1$；
3. 若惩罚项（$\mu_k \sum\limits_{i \in \mathcal{I}} c_i^{-1}(\boldsymbol{x})$ 或 $-\mu_k \sum\limits_{i \in \mathcal{I}} \ln c_i(\boldsymbol{x})$）的范数小于等于 $\varepsilon$，则算法停止；
4. 记 $\boldsymbol{x}_k = \boldsymbol{x}(\mu_k)$，选取 $\mu_{k + 1} < \mu_k$，令 $k:= k + 1$，转步 $2$.

在上述算法中，我们要求 $\boldsymbol{x}_0 \in \mathcal{D}$，这说明在算法开始前，我们需要先计算一个可行点. 此外，根据算法的特性，我们可以知道该算法适用于解决不等式约束最优化问题.

::: example




【图片】
:::

### 2.2 方法的收敛性



### 2.3 方法的数值困难



## 3. 增广 Lagrange 函数方法

### 3.1 核心思想



### 3.2 等式约束最优化问题



### 3.3 充分条件和必要条件



### 3.4 一般约束最优化问题



### 3.5 乘子迭代格式与停止准则



## 4. 数值试验



## 5. 补充理论
