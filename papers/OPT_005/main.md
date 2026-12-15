# 第五章 共轭梯度法

## 1. 算法引入

### 1.1 从 Newton 型方法到共轭梯度法

在 Newton 型方法中，对 Hessian 矩阵的存储与求逆是不可或缺的核心环节，这使得其空间复杂度和计算复杂度均达到 $O(n^2)$. 当问题规模较大时，例如 $n = 10^5$ 且使用 $64$ 位浮点数进行存储，仅一个 Hessian 矩阵就需要约 $80\text{GB}$ 的存储空间，这已经完全超出了普通计算设备的内存承载能力. 此外，对如此大规模稠密矩阵进行显式求逆或分解的操作，其计算代价更是难以承受，这严重限制了 Newton 型方法在大规模优化问题中的应用.

为解决此瓶颈，Hestenes 和 Stiefel 于 1952 年分别独立提出了**共轭梯度法**. 该方法摒弃了显式构造和存储 Hessian 矩阵的思路，仅利用函数的一阶导数信息（梯度），通过一系列精巧构造的共轭方向进行迭代. 在每步迭代中，共轭梯度法主要进行矩阵与向量的乘法运算和向量内积运算，其计算复杂度为 $O(n)$，且仅需存储若干 $n$ 维向量，使得空间复杂度降至 $O(n)$. 这种特性使其能够有效处理变量数 $n$ 极大的优化问题。尤为重要的是，对于正定二次函数，共轭梯度法具有**有限步收敛性**（即至多 $n$ 步即可收敛到精确解）；而对于一般非线性函数，它亦能通过重启策略等手段保持超线性收敛速度. 因此，共轭梯度法被广泛应用于求解大规模线性方程组、非线性最优化问题以及偏微分方程数值解等众多科学与工程计算领域，成为大规模计算中不可或缺的核心算法之一.

### 1.2 对角正定二次函数解法

首先考虑对角正定二次函数：
$$
\begin{equation}
\widetilde{f}(\widetilde{\boldsymbol{x}}) = \frac{1}{2} \widetilde{\boldsymbol{x}}^{\mathrm{T}} \widetilde{\boldsymbol{G}}\widetilde{\boldsymbol{x}} + \widetilde{\boldsymbol{b}}^{\mathrm{T}}\widetilde{\boldsymbol{x}},
\end{equation}
$$
其中 $\widetilde{\boldsymbol{G}} \in \mathbb{R}^{n \times n}$ 是对角元素为正数的对角矩阵. 下面给出 $n = 2, \space 3$ 情况的等高线：

![等高线图](src/5-1.png)

可以发现，$n = 2$ 时，等高线为一族长轴、短轴与坐标轴方向相同的椭圆；$n = 3$ 时，等高面为一族长轴、中轴、短轴与坐标轴方向相同的椭球面. 

以 $n = 3$ 为例，设坐标轴方向分别为 $\boldsymbol{e}_0, \space \boldsymbol{e}_1, \space \boldsymbol{e}_2$，对任意的初始点 $\widetilde{\boldsymbol{x}}_0$，依次沿 $\boldsymbol{e}_0, \space \boldsymbol{e}_1, \space \boldsymbol{e}_2$ 方向作精确线搜索，得到迭代点 $\widetilde{\boldsymbol{x}}_1, \space \widetilde{\boldsymbol{x}}_2, \space \widetilde{\boldsymbol{x}}_3$，其中 $\widetilde{\boldsymbol{x}}_3$ 是 $\widetilde{f}(\widetilde{\boldsymbol{x}})$ 的全局极小值点.

![迭代示意图](src/5-2.png)

此外，我们还发现，$\widetilde{\boldsymbol{x}}_1$ 是 $\widetilde{f}(\widetilde{\boldsymbol{x}})$ 在 $\widetilde{\boldsymbol{x}}_0 + \mathrm{span} \{ \widetilde{\boldsymbol{e}}_0 \}$ 上的极小值点；$\widetilde{\boldsymbol{x}}_2$ 是 $\widetilde{f}(\widetilde{\boldsymbol{x}})$ 在 $\widetilde{\boldsymbol{x}}_0 + \mathrm{span} \{ \widetilde{\boldsymbol{e}}_0, \space \widetilde{\boldsymbol{e}}_1 \}$ 上的极小值点；$\widetilde{\boldsymbol{x}}_3$ 是 $\widetilde{f}(\widetilde{\boldsymbol{x}})$ 在 $\widetilde{\boldsymbol{x}}_0 + \mathrm{span} \{ \widetilde{\boldsymbol{e}}_0, \space \widetilde{\boldsymbol{e}}_1, \space \widetilde{\boldsymbol{e}}_2 \} = \mathbb{R}^3$ 上的极小值点. ${}^{[*]}$ 

对于任意的 $n \in \mathbb{N}_+$，从任意初始点 $\widetilde{\boldsymbol{x}}_0$ 出发，依次沿 $n$ 个坐标轴方向进行精确线搜索，则 $\widetilde{\boldsymbol{x}}_n$ 是函数 $\widetilde{f}(\widetilde{\boldsymbol{x}})$ 的全局极小值点. 这说明这种迭代方法具有**二次终止性**.

### 1.3 一般正定二次函数解法

具有二次终止性是一个好的算法的必要条件，但是上述方法只适用于正定对角矩阵，我们需要对其进行推广. 考虑一般正定二次函数：
$$
\begin{equation}
f(\boldsymbol{x}) = \frac{1}{2} \boldsymbol{x}^{\mathrm{T}} \boldsymbol{Gx} + \boldsymbol{b}^{\mathrm{T}}\boldsymbol{x},
\end{equation}
$$
其中 $\boldsymbol{G} \in \mathbb{R}^{n \times n}$ 正定. 仍然以 $n = 3$ 为例，给出其等高线面：

![5-3](src/5-3.png)

可以发现，椭球面的长轴、中轴、短轴方向与坐标轴方向并不相同. 因此我们可以考虑对坐标轴进行，使得变换后的坐标轴方向 $\boldsymbol{d}_0, \space \boldsymbol{d}_1, \space \boldsymbol{d}_2$ 与椭球面的长轴、中轴、短轴方向相同. 一般地，考虑任意 $n$ 阶情况，作如下变换：
$$
\begin{equation}
\space \boldsymbol{x} = \boldsymbol{D} \widetilde{\boldsymbol{x}}, \space \boldsymbol{D} = [\boldsymbol{d}_0, \space \boldsymbol{d}_1, \space \dots, \space \boldsymbol{d}_n],
\end{equation}
$$
其中 $\boldsymbol{d}_0, \space \boldsymbol{d}_1, \space \dots, \space \boldsymbol{d}_n$ 是椭球面各轴所在的方向，则：
$$
\begin{equation}
f(\boldsymbol{x}) = f(\boldsymbol{D} \widetilde{\boldsymbol{x}}) = \frac{1}{2} \widetilde{\boldsymbol{x}} (\boldsymbol{D}^{\mathrm{T}}\boldsymbol{GD}) \widetilde{\boldsymbol{x}} \xlongequal{\mathrm{def}} \widetilde{f}(\widetilde{\boldsymbol{x}}).
\end{equation}
$$
如果 $\boldsymbol{D}^{\mathrm{T}}\boldsymbol{GD}$ 是对角阵，则 $\widetilde{f}(\widetilde{\boldsymbol{x}})$ 是对角正定二次函数，于是目标 $\min f(\boldsymbol{x})$ 可以转换为 $\min \widetilde{f}(\widetilde{\boldsymbol{x}})$，且后者可以使用前文所述方法实现. 容易发现 $\boldsymbol{D}^{\mathrm{T}}\boldsymbol{GD}$ 的 $(i, \space j)$ 元是 $\boldsymbol{d}_i^{\mathrm{T}} \boldsymbol{Gd}_j$，于是 $\boldsymbol{D}^{\mathrm{T}}\boldsymbol{GD}$ 是对角阵等价于：
$$
\begin{equation}
\boldsymbol{d}_i^{\mathrm{T}} \boldsymbol{Gd}_j = 0, \space \forall \space i \not= j.
\end{equation}
$$
关于方向 $\boldsymbol{D}$ 的选取我们将在下一节说明. 假设已经确定了方向 $\boldsymbol{D} = [\boldsymbol{d}_0, \space \boldsymbol{d}_1, \space \dots, \space \boldsymbol{d}_{n - 1}]$，则对任意初始点 $\boldsymbol{x}_0$，只需要依次沿 $\boldsymbol{d}_0, \space \boldsymbol{d}_1, \space \dots, \space \boldsymbol{d}_n$ 方向进行 $n$ 次精确线搜索即可得到全局极小值点，这说明该方法同样具有二次终止性.

### 1.4 共轭方向及其性质

在上一节中，我们给出了 $\boldsymbol{D}^{\mathrm{T}}\boldsymbol{GD}$ 是对角阵的充要条件，下面我们给出共轭方向的定义：

::: definition 5.1 共轭方向
设 $\boldsymbol{G} \in \mathbb{R}^{n \times n}$ 是正定矩阵，若 $\mathbb{R}^n$ 中两个不同的非零向量 $\boldsymbol{d}_i, \space \boldsymbol{d}_j \space (i \not= j)$ 满足：
$$
\begin{equation}
\boldsymbol{d}_i^{\mathrm{T}} \boldsymbol{Gd}_j = 0,
\end{equation}
$$
 则称 $\boldsymbol{d}_i$ 与 $\boldsymbol{d}_j$ 是**关于 $\boldsymbol{G}$ 的共轭方向**. 若 $\mathbb{R}^n$ 中的 $n$ 个不同的非零向量 $\boldsymbol{d}_0, \space \boldsymbol{d}_1, \space \dots, \space \boldsymbol{d}_{n - 1}$ 满足：
$$
\begin{equation}
\boldsymbol{d}_i^{\mathrm{T}} \boldsymbol{Gd}_j = 0 \space (i, \space j = 1, \space 2, \space \dots, \space n - 1, \space i \not= j),
\end{equation}
$$
则称向量组 $\boldsymbol{d}_0, \space \boldsymbol{d}_1, \space \dots, \space \boldsymbol{d}_{n - 1}$ 为**关于 $\boldsymbol{G}$ 的两两共轭方向**，也称向量组是**关于 $\boldsymbol{G}$ 是共轭的**.
:::

::: remark
正交方向是共轭方向的特殊情况.
:::

::: theorem 5.2
设向量组 $\boldsymbol{d}_0, \space \boldsymbol{d}_1, \space \dots, \space \boldsymbol{d}_{n - 1}$ 关于 $\boldsymbol{G}$ 是共轭的，则该向量组线性无关.
:::

::: proof
反设向量组线性相关，不妨设 $\boldsymbol{d}_0 = \sum\limits_{i = 1}^{n - 1} a_i \boldsymbol{d}_i$，且 $a_1 \not= 0$，则：
$$
\begin{equation}
0 = \boldsymbol{d}_0^{\mathrm{T}} \boldsymbol{Gd}_1 = \left( \sum\limits_{i = 1}^{n - 1} a_i \boldsymbol{d}_i \right)^{\mathrm{T}} \boldsymbol{Gd}_1 = a_1 \boldsymbol{d}_1^{\mathrm{T}} \boldsymbol{Gd}_1 \not= 0,
\end{equation}
$$
矛盾，于是向量组线性无关. $\square$ 
:::

特别地，对于对称正定矩阵，这样的共轭方向是很容易构造的. 我们先给出平方根矩阵的定义及性质：

::: theorem 5.3
设 $\boldsymbol{G} \in \mathbb{R}^n$ 是对称正定矩阵，则存在唯一的对称正定矩阵 $\boldsymbol{T}$，使得 $\boldsymbol{T}^2 = \boldsymbol{G}$. 记 $\sqrt{\boldsymbol{G}} = \boldsymbol{T}$，称为 $\boldsymbol{G}$ 的**平方根矩阵**.
:::

::: proof
由于 $\boldsymbol{G}$ 对称正定，故存在正交阵 $\boldsymbol{Q}$ 和对角阵 $\boldsymbol{\Lambda} = \mathrm{diag}(\lambda_1, \space \lambda_2, \space \dots, \space \lambda_n)$ 使得：
$$
\begin{equation}
\boldsymbol{G} = \boldsymbol{Q}^{\mathrm{T}}\boldsymbol{\Lambda Q},
\end{equation}
$$
其中 $\lambda_i > 0 \space (i = 1, \space 2, \space \dots, \space n)$. 构造：
$$
\begin{equation}
\sqrt{\boldsymbol{\Lambda}} = \mathrm{diag}(\sqrt{\lambda_1}, \space \sqrt{\lambda_2}, \space \dots, \space \sqrt{\lambda_n}),
\end{equation}
$$
令 $\boldsymbol{T} = \boldsymbol{Q}^{\mathrm{T}} \sqrt{\boldsymbol{\Lambda}} \boldsymbol{Q}$，显然 $\boldsymbol{T}$ 对称正定，且：
$$
\begin{equation}
\boldsymbol{T}^2 = \boldsymbol{Q}^{\mathrm{T}} \sqrt{\boldsymbol{\Lambda}} \boldsymbol{Q} \boldsymbol{Q}^{\mathrm{T}} \sqrt{\boldsymbol{\Lambda}} \boldsymbol{Q} = \boldsymbol{Q}^{\mathrm{T}}\boldsymbol{\Lambda Q} = \boldsymbol{G}.
\end{equation}
$$
设 $\boldsymbol{S}$ 是另一个平方根矩阵，易证 $\mu_i = \sqrt{\lambda_i} \space (i = 1, \space 2, \space \dots, \space n)$ 是 $\boldsymbol{S}$ 的特征值，于是 $\boldsymbol{S}$ 可分解为：
$$
\begin{equation}
\boldsymbol{S} = \boldsymbol{P}^{\mathrm{T}} \boldsymbol{\Mu P}, \space \boldsymbol{\Mu} = \mathrm{diag}(\mu_1, \space \mu_2, \space \dots, \space \mu_n).
\end{equation}
$$
其中 $\boldsymbol{P} = [\boldsymbol{p}_1, \space \boldsymbol{p}_2, \space \dots, \space \boldsymbol{p}_n]$ 是正交矩阵. 于是：
$$
\begin{equation}
\boldsymbol{0} = (\boldsymbol{S}^2 - \boldsymbol{T}^2) \boldsymbol{p}_i = (\mu_i^2 \boldsymbol{I} - \boldsymbol{T}^2) \boldsymbol{p}_i = (\mu_i \boldsymbol{I} + \boldsymbol{T}) (\mu_i \boldsymbol{I} - \boldsymbol{T}) \boldsymbol{p}_i.
\end{equation}
$$
由于 $\boldsymbol{T}$ 正定，$\mu_i > 0$，故 $\mu_i \boldsymbol{I} + \boldsymbol{T}$ 仍然正定，于是有：
$$
\begin{equation}
(\mu_i \boldsymbol{I} - \boldsymbol{T}) \boldsymbol{p}_i = \boldsymbol{0} \implies (\boldsymbol{S} - \boldsymbol{T}) \boldsymbol{p}_i = \boldsymbol{0}.
\end{equation}
$$
联立 $i = 1, \space 2, \space \dots, \space n$，则有：
$$
\begin{equation}
\boldsymbol{T} \cdot [\boldsymbol{p}_1, \space \boldsymbol{p}_2, \space \dots, \space \boldsymbol{p}_n] = [\boldsymbol{p}_1, \space \boldsymbol{p}_2, \space \dots, \space \boldsymbol{p}_n] \cdot \mathrm{diag}(\mu_1, \space \mu_2, \space \dots, \space \mu_n),
\end{equation}
$$
整理得：
$$
\begin{equation}
\boldsymbol{T} = \boldsymbol{P} \boldsymbol{\Mu P}^{\mathrm{T}} = \boldsymbol{S}^{\mathrm{T}} = \boldsymbol{S}.
\end{equation}
$$
由 $\boldsymbol{S}$ 的任意性知平方根矩阵唯一. $\square$ 
:::

设 $\boldsymbol{G} \in \mathbb{R}^n$ 是对称正定矩阵，对于坐标轴方向 $\boldsymbol{e}_0, \space \boldsymbol{e}_1, \space \dots, \space \boldsymbol{e}_{n - 1}$，取变换矩阵 $\boldsymbol{D} = (\sqrt{\boldsymbol{G}})^{-1}$，则 $\{ \boldsymbol{d}_i = \boldsymbol{D} \boldsymbol{e}_i \}_{i = 0}^{n - 1}$ 是共轭方向. 事实上，考虑：
$$
\begin{equation}
\boldsymbol{d}_i = \boldsymbol{D} \boldsymbol{e}_i \implies \boldsymbol{e}_i = \sqrt{\boldsymbol{G}} \boldsymbol{d}_i,
\end{equation}
$$
于是有：
$$
\begin{equation}
\boldsymbol{e}_i^{\mathrm{T}} \boldsymbol{e}_j = (\sqrt{\boldsymbol{G}} \boldsymbol{d}_i)^{\mathrm{T}} (\sqrt{\boldsymbol{G}} \boldsymbol{d}_j) = \boldsymbol{d}_i^{\mathrm{T}} \boldsymbol{Gd}_j = 0.
\end{equation}
$$

### 1.5 子空间扩展定理

在 1.2 节我们得出了结论 [*]，在本节，我们给出严谨且完整的表述：

::: theorem 5.4 子空间扩展定理
设 $\boldsymbol{G} \in \mathbb{R}^n$ 是正定矩阵，向量组 $\boldsymbol{d}_0, \space \boldsymbol{d}_1, \space \dots, \space \boldsymbol{d}_{n - 1}$ 关于 $\boldsymbol{G}$ 是共轭的，对于函数：
$$
\begin{equation}
f(\boldsymbol{x}) = \frac{1}{2} \boldsymbol{x}^{\mathrm{T}} \boldsymbol{Gx} + \boldsymbol{b}^{\mathrm{T}}\boldsymbol{x},
\end{equation}
$$
由任意初始点 $\boldsymbol{x}_0$ 出发，依次沿直线 $\boldsymbol{x}_k + \alpha \boldsymbol{d}_k$ 作精确线搜索得 $\alpha_k \space (k = 0, \space 1, \space \dots, \space n - 1)$，则：
$$
\begin{equation}
\boldsymbol{g}_k^{\mathrm{T}} \boldsymbol{d}_j = 0, \space j = 0, \space 1, \space \dots, \space k - 1,
\end{equation}
$$
其中 $\boldsymbol{g}_k = \boldsymbol{Gx}_k + \boldsymbol{b}$ 是 $f(\boldsymbol{x})$ 在 $\boldsymbol{x}_k$ 处的梯度. 此外，还有如下式子成立：
$$
\begin{equation}
\boldsymbol{x}_k = \arg\min\limits_{\boldsymbol{x}} f(\boldsymbol{x}), \space \boldsymbol{x} \in \boldsymbol{x}_0 + \mathrm{span} \{ \boldsymbol{d}_0, \space \boldsymbol{d}_1, \space \dots, \space \boldsymbol{d}_{k - 1} \}.
\end{equation}
$$
:::
::: proof
对于式 $(20)$，当 $j = k - 1$ 时，显然成立（在梯度下降法一文中证明）；当 $j = 0, \space k = 0, \space 1, \space \dots, \space k - 2$ 时，注意到 $\boldsymbol{g}_i = \boldsymbol{Gx}_i + \boldsymbol{b}$ 和 $\boldsymbol{x}_{i + 1} - \boldsymbol{x}_{i} = \alpha_i \boldsymbol{d}_i$，于是：
$$
\begin{align}
\boldsymbol{g}_k &= \boldsymbol{g}_{j + 1} + \sum\limits_{i = j + 1}^{k - 1}(\boldsymbol{g}_{i + 1} - \boldsymbol{g}_i) \nonumber \\
&= \boldsymbol{g}_{j + 1} + \boldsymbol{G} \left[ \sum\limits_{i = j + 1}^{k - 1}(\boldsymbol{x}_{i + 1} - \boldsymbol{x}_i) \right] \nonumber \\
&= \boldsymbol{g}_{j + 1} + \sum\limits_{i = j + 1}^{k - 1}\alpha_i \boldsymbol{Gd}_i.
\end{align}
$$
于是由共轭性可得：
$$
\begin{equation}
\boldsymbol{g}_k^{\mathrm{T}} \boldsymbol{d}_j = \boldsymbol{g}_{j + 1}^{\mathrm{T}} \boldsymbol{d}_j + \sum\limits_{i = j + 1}^{k - 1}\alpha_i \boldsymbol{d}_i^{\mathrm{T}} \boldsymbol{Gd}_j =  \boldsymbol{g}_{j + 1}^{\mathrm{T}} \boldsymbol{d}_j = 0.
\end{equation}
$$
下面证明式 $(21)$：注意到 $\boldsymbol{x}_k = \boldsymbol{x}_0 + \sum\limits_{j = 0}^{k - 1} \alpha_j \boldsymbol{d}_j$，对任意的 $\boldsymbol{x} = \boldsymbol{x}_0 + \sum\limits_{j = 0}^{k - 1} \beta_j \boldsymbol{d}_j \in \boldsymbol{x}_0 + \mathrm{span} \{ \boldsymbol{d}_0, \space \boldsymbol{d}_1, \space \dots, \space \boldsymbol{d}_{k - 1} \}$，成立：
$$
\begin{align}
f(\boldsymbol{x}) &= f(\boldsymbol{x}_k) + (\boldsymbol{x} - \boldsymbol{x}_k)^{\mathrm{T}} \boldsymbol{g}_k + \frac{1}{2} (\boldsymbol{x} - \boldsymbol{x}_k)^{\mathrm{T}} \boldsymbol{G} (\boldsymbol{x} - \boldsymbol{x}_k) \nonumber \\
&= f(\boldsymbol{x}_k) + (\boldsymbol{x} - \boldsymbol{x}_k)^{\mathrm{T}} \boldsymbol{g}_k \nonumber \\
&= f(\boldsymbol{x}_k) + \sum\limits_{j = 0}^{k - 1} (\beta_j \boldsymbol{d}_j - \alpha_j \boldsymbol{d}_j)^{\mathrm{T}} \boldsymbol{g}_k \nonumber \\
&= f(\boldsymbol{x}_k) + \sum\limits_{j = 0}^{k - 1} (\beta_j - \alpha_j)\boldsymbol{d}_j^{\mathrm{T}} \boldsymbol{g}_k \nonumber \\
&= f(\boldsymbol{x}_k).
\end{align}
$$
故 $\boldsymbol{x}_k$ 是 $f(\boldsymbol{x})$ 在 $\boldsymbol{x}_0 + \mathrm{span} \{ \boldsymbol{d}_0, \space \boldsymbol{d}_1, \space \dots, \space \boldsymbol{d}_{k - 1} \}$ 上的全局极小值点. $\square$ 
:::

## 2. 线性共轭梯度法

### 2.1 方法的导出

在第 1 节，我们给出了对一般正定二次函数的解法思路. 在本节，我们将详细讨论基于梯度的共轭方向选取. 针对正定二次函数的梯度共轭法称为**线性共轭法**. 考虑正定二次函数：
$$
\begin{equation}
f(\boldsymbol{x}) = \frac{1}{2} \boldsymbol{x}^{\mathrm{T}} \boldsymbol{Gx} + \boldsymbol{b}^{\mathrm{T}}\boldsymbol{x},
\end{equation}
$$
取 $\boldsymbol{d}_0 = -\boldsymbol{g}_0 = -\nabla f(\boldsymbol{x}_0)$，假定已求出 $\boldsymbol{G}$ 的共轭方向 $\boldsymbol{d}_0, \space \boldsymbol{d}_1, \space \dots, \space \boldsymbol{d}_{k - 1}$，我们来讨论 $\boldsymbol{d}_k$ 的选取. 根据 $\text{Thm 5.2}$ 和 $\text{Thm 5.4}$ 可知，$\boldsymbol{d}_k$ 和 $\boldsymbol{g}_k$ 均不在 $\boldsymbol{d}_0, \space \boldsymbol{d}_1, \space \dots, \space \boldsymbol{d}_{k - 1}$ 张成的子空间中；且 $\boldsymbol{g}_k$ 可以与 $\boldsymbol{d}_0, \space \boldsymbol{d}_1, \space \dots, \space \boldsymbol{d}_{k - 1}$ 张成 $k + 1$ 维子空间，故取 $\boldsymbol{d}_k$ 为 $\boldsymbol{g}_k, \space \boldsymbol{d}_0, \space \boldsymbol{d}_1, \space \dots, \space \boldsymbol{d}_{k - 1}$ 的线性组合，且限制 $\boldsymbol{g}_k$ 的系数为 $-1$，则：
$$
\begin{equation}
\boldsymbol{d}_k = -\boldsymbol{g}_k + \sum\limits_{i = 0}^{k - 1} \xi_i^{(k - 1)} \boldsymbol{d}_i.
\end{equation}
$$
我们需要选取合适的系数 $\xi_1^{(k - 1)}, \space \xi_2^{(k - 1)}, \space \dots, \xi_{k - 1}^{(k - 1)}$，使得：
$$
\begin{equation}
\boldsymbol{d}_k^{\mathrm{T}} \boldsymbol{Gd}_j = 0, \space j = 0, \space 1, \space \dots, \space k - 1.
\end{equation}
$$
将式 $(27)$ 带入式 $(26)$，得：
$$
\begin{equation}
\left( -\boldsymbol{g}_k + \sum\limits_{i = 0}^{k - 1} \xi_i^{(k - 1)} \boldsymbol{d}_i \right) \boldsymbol{Gd}_j = 0 \implies \xi_j^{(k - 1)} = \frac{\boldsymbol{g}_k^{\mathrm{T}} \boldsymbol{Gd}_j}{\boldsymbol{d}_j^{\mathrm{T}} \boldsymbol{Gd}_j}, \space j = 0, \space 1, \space \dots, \space k - 1.
\end{equation}
$$
下面说明 $\xi_i^{(k - 1)} = 0 \space (j = 0, \space 1, \space \dots, \space k - 2)$，从而简化式 $(28)$. 用 $\alpha_j$ 乘以 $\xi_j^{(k - 1)}$ 的分子，得：
$$
\begin{equation}
\alpha_j \boldsymbol{g}_k^{\mathrm{T}} \boldsymbol{Gd}_j = \boldsymbol{g}_k^{\mathrm{T}} \boldsymbol{G} (\boldsymbol{x}_{j + 1} - \boldsymbol{x}_j) = \boldsymbol{g}_k^{\mathrm{T}} (\boldsymbol{g}_{j + 1} - \boldsymbol{g}_j).
\end{equation}
$$
由式 $(26)$ 得：
$$
\begin{equation}
\boldsymbol{g}_j = -\boldsymbol{d}_j + \sum\limits_{i = 0}^{j - 1} \xi_i^{(j - 1)} \boldsymbol{d}_i.
\end{equation}
$$
再由 $\text{Thm 5.4}$ 得：
$$
\begin{equation}
\boldsymbol{g}_k^{\mathrm{T}} \boldsymbol{g}_j = \boldsymbol{g}_k^{\mathrm{T}} \left( -\boldsymbol{d}_j + \sum\limits_{i = 0}^{j - 1} \xi_i^{(j - 1)} \boldsymbol{d}_i \right) = 0,
\end{equation}
$$
从而有：
$$
\begin{equation}
\boldsymbol{g}_k^{\mathrm{T}} (\boldsymbol{g}_{j + 1} - \boldsymbol{g}_j) = \begin{cases}
0, & j = 0, \space 1, \space \dots, \space k - 2, \\
\boldsymbol{g}_k^{\mathrm{T}}\boldsymbol{g}_k, & j = k - 1.
\end{cases}
\end{equation}
$$
于是式 $(26)$ 可简化为：
$$
\begin{equation}
\boldsymbol{d}_k = -\boldsymbol{g}_k + \xi_{k - 1}^{(k - 1)} \boldsymbol{d}_{k - 1}
\end{equation}
$$
用 $\alpha_{k - 1}$ 乘以 $\xi_{k - 1}^{(k - 1)}$ 的分子，当 $\space k \geq 2$ 时，有：
$$
\begin{align}
\alpha_{k - 1} \boldsymbol{d}_{k - 1}^{\mathrm{T}} \boldsymbol{Gd}_{k - 1} &= \boldsymbol{d}_{k - 1}^{\mathrm{T}} \boldsymbol{G} (\boldsymbol{x}_k - \boldsymbol{x}_{k - 1}) \nonumber \\
&= \boldsymbol{d}_{k - 1}^{\mathrm{T}} (\boldsymbol{g}_k - \boldsymbol{g}_{k - 1}) \nonumber \\
&= -\boldsymbol{d}_{k - 1}^{\mathrm{T}} \boldsymbol{g}_{k - 1} \nonumber \\
&= (\boldsymbol{g}_{k - 1} - \xi_{k - 2}^{(k - 2)} \boldsymbol{d}_{k - 2})^{\mathrm{T}}\boldsymbol{g}_{k - 1} \nonumber \\
&= \boldsymbol{g}_{k - 1}^{\mathrm{T}}\boldsymbol{g}_{k - 1}.
\end{align}
$$
当 $k = 1$ 时，有：
$$
\begin{equation}
\alpha_0 \boldsymbol{d}_0 \boldsymbol{Gd}_0 = -\boldsymbol{d}_0^{\mathrm{T}} \boldsymbol{g}_0 = \boldsymbol{g}_0^{\mathrm{T}} \boldsymbol{g}_0.
\end{equation}
$$
于是 $\xi_{k - 1}^{(k - 1)}$ 可以表示为：
$$
\begin{equation}
\xi_{k - 1}^{(k - 1)} = \frac{\alpha_{k - 1} \boldsymbol{g}_k^{\mathrm{T}} \boldsymbol{Gd}_{k - 1}}{\alpha_{k - 1} \boldsymbol{d}_{k - 1}^{\mathrm{T}} \boldsymbol{Gd}_{k - 1}} = \frac{\boldsymbol{g}_{k}^{\mathrm{T}}\boldsymbol{g}_{k}}{\boldsymbol{g}_{k - 1}^{\mathrm{T}}\boldsymbol{g}_{k - 1}}.
\end{equation}
$$
关于步长的选择，我们考虑：
$$
\begin{equation}
\alpha_k = \arg\min_{\alpha > 0} f(\boldsymbol{x}_k + \alpha \boldsymbol{d}_k),
\end{equation}
$$
对右侧函数关于 $\alpha$ 求偏导，并令导数值为 $0$，得：
$$
\begin{equation}
\frac{\partial}{\partial \alpha} f(\boldsymbol{x}_k + \alpha \boldsymbol{d}_k) = \boldsymbol{d}_k^{\mathrm{T}} \boldsymbol{Gx}_k + \alpha \boldsymbol{d}_k^{\mathrm{T}}\boldsymbol{Gd}_k + \boldsymbol{d}_k^{\mathrm{T}}\boldsymbol{b} = 0.
\end{equation}
$$
带入 $\boldsymbol{g}_k = \boldsymbol{Gx}_k + \boldsymbol{b}$，整理得：
$$
\begin{equation}
\alpha_k = -\frac{\boldsymbol{d}_k^{\mathrm{T}}\boldsymbol{g}_k}{\boldsymbol{d}_k^{\mathrm{T}}\boldsymbol{Gd}_k}.
\end{equation}
$$
综上所述，我们给出线性共轭梯度法：

::: algorithm 线性共轭梯度法
对于目标 $\min f(\boldsymbol{x})$，其中 $f(\boldsymbol{x}) = \frac{1}{2} \boldsymbol{x}^{\mathrm{T}} \boldsymbol{Gx} + \boldsymbol{b}^{\mathrm{T}}\boldsymbol{x}$ 是正定二次函数，构造迭代方向：
$$
\begin{equation}
\boldsymbol{d}_k = \begin{cases}
-\boldsymbol{g}_0, & k = 0, \\
-\boldsymbol{g}_{k} + \beta_{k - 1}\boldsymbol{d}_{k - 1}, & k = 1, \space 2, \space \dots, \space n - 1.
\end{cases}
\end{equation}
$$
其中 $\beta_{k - 1} = \frac{\boldsymbol{g}_{k}^{\mathrm{T}}\boldsymbol{g}_{k}}{\boldsymbol{g}_{k - 1}^{\mathrm{T}}\boldsymbol{g}_{k - 1}}$，则迭代序列 $\{ \boldsymbol{x}_{k + 1} = \boldsymbol{x}_k + \alpha_k \boldsymbol{d}_k \}_{k = 0}^{n - 1}$ 满足 $\boldsymbol{x}_n = \boldsymbol{x}^*$ 是 $f(\boldsymbol{x})$ 的全局极小值点，其中 $\alpha_k = -\frac{\boldsymbol{d}_k^{\mathrm{T}}\boldsymbol{g}_k}{\boldsymbol{d}_k^{\mathrm{T}}\boldsymbol{Gd}_k}$ 是对直线 $\boldsymbol{x}_k + \alpha_k \boldsymbol{d}_k$ 作精确线搜索得到的精确步长.
:::

### 2.2 方法的性质

::: theorem 5.5 线性共轭梯度法的性质
在共轭梯度法中（符号同上），算法具有二次终止性，且对所有的 $0 \leq k \leq m, \space m < n$，则下列关系成立：

1. 共轭性：$\boldsymbol{d}_k^{\mathrm{T}}\boldsymbol{Gd}_i = 0, \space i = 0, \space 1, \space \dots, \space k - 1$；
2. 正交性：$\boldsymbol{g}_k^{\mathrm{T}}\boldsymbol{g}_i = 0, \space i = 0, \space 1, \space \dots, \space k - 1$；
3. 下降性：$\boldsymbol{d}_k^{\mathrm{T}}\boldsymbol{g}_k = -\boldsymbol{g}_k^{\mathrm{T}}\boldsymbol{g}_k < 0$.

此外，还成立：
$$
\begin{equation}
\mathrm{span} \{ \boldsymbol{g}_0, \space \boldsymbol{g}_1, \space \dots, \space \boldsymbol{g}_k \} = \mathrm{span} \{ \boldsymbol{d}_0, \space \boldsymbol{d}_1, \space \dots, \space \boldsymbol{d}_k \} = \kappa(\boldsymbol{g}_0, \space k).
\end{equation}
$$
其中 $\kappa(\boldsymbol{g}_0, \space k) = \mathrm{span} \{ \boldsymbol{g}_0, \space \boldsymbol{Gg}_0, \space \dots, \space \boldsymbol{G}^k\boldsymbol{g}_0 \}$ 称为 **Krylov 子空间**.
:::

::: proof
共轭性由方法的导出可得；由 $\text{Thm 5.4}$ 及及式 $(30)$ 可得正交性；由共轭梯度法的定义得：
$$
\begin{equation}
\boldsymbol{d}_k^{\mathrm{T}}\boldsymbol{g}_k = (-\boldsymbol{g}_{k} + \beta_{k - 1}\boldsymbol{d}_{k - 1})^{\mathrm{T}} \boldsymbol{g}_k = -\boldsymbol{g}_k^{\mathrm{T}}\boldsymbol{g}_k < 0,
\end{equation}
$$
于是下降性成立. 接下来证明式 $(41)$. 当 $k = 0$ 时，式 $(41)$ 成立；假设对 $k = j \space (1 \leq j < m)$ 成立，下面证明该式对 $k = j + 1$ 亦成立. 由归纳假设：
$$
\begin{align}
\boldsymbol{g}_j \in \kappa(\boldsymbol{g}_0, \space j), \space \boldsymbol{d}_j \in \kappa(\boldsymbol{g}_0, \space j).
\end{align}
$$
由式 $(43)$ 可知：
$$
\begin{equation}
\boldsymbol{Gd}_j \in \mathrm{span} \{ \boldsymbol{Gg}_0, \space \boldsymbol{G}^2\boldsymbol{g}_0, \space \dots, \space \boldsymbol{G}^{j + 1}\boldsymbol{g}_0 \} \subset \kappa(\boldsymbol{g}_0, \space j + 1).
\end{equation}
$$
再由 $\boldsymbol{x}_{j + 1} = \boldsymbol{x}_j + \alpha_j \boldsymbol{d}_j$ 得 $\boldsymbol{Gx}_{j + 1} = \boldsymbol{Gx}_j + \alpha_j \boldsymbol{Gd}_j$，从而有 $\boldsymbol{g}_{j + 1} = \boldsymbol{g}_j + \alpha_j \boldsymbol{Gd}_j$，这表明：
$$
\begin{equation}
\boldsymbol{g}_{j + 1} \in \kappa(\boldsymbol{g}_0, \space j + 1) \implies
\mathrm{span} \{ \boldsymbol{g}_0, \space \boldsymbol{g}_1, \space \dots, \space \boldsymbol{g}_{j + 1} \} \subset \kappa(\boldsymbol{g}_0, \space j + 1).
\end{equation}
$$
下面证明反向. 由归纳假设得：
$$
\begin{equation}
\boldsymbol{G}^{j + 1}\boldsymbol{g}_0 = \boldsymbol{G}(\boldsymbol{G}^j\boldsymbol{g}_0) \in \mathrm{span} \{ \boldsymbol{Gd}_0, \space \boldsymbol{Gd}_1, \space \dots, \space \boldsymbol{Gd}_j \}.
\end{equation}
$$
由 $\boldsymbol{g}_{i + 1} = \boldsymbol{g}_i + \alpha_i \boldsymbol{Gd}_i$，得 $\boldsymbol{Gd}_i = \frac{\boldsymbol{g}_{i + 1} - \boldsymbol{g}_i}{\alpha_i}$，则：
$$
\begin{equation}
\boldsymbol{G}^{j + 1}\boldsymbol{g}_0 \in \mathrm{span} \{ \boldsymbol{g}_0, \space \boldsymbol{g}_1, \space \dots, \space \boldsymbol{g}_{j + 1} \} \implies \kappa(\boldsymbol{g}_0, \space j + 1) \subset \mathrm{span} \{ \boldsymbol{g}_0, \space \boldsymbol{g}_1, \space \dots, \space \boldsymbol{g}_{j + 1} \}.
\end{equation}
$$
此外，由于 $\boldsymbol{d}_{j + 1} = -\boldsymbol{g}_{j + 1} + \beta_j \boldsymbol{d}_j$，故：
$$
\begin{align}
\mathrm{span} \{ \boldsymbol{d}_0, \space \boldsymbol{d}_1, \space \dots, \space \boldsymbol{d}_{j + 1} \} &= \mathrm{span} \{ \boldsymbol{d}_0, \space \boldsymbol{d}_1, \space \dots, \space \boldsymbol{d}_j, \space \boldsymbol{g}_{j + 1} \} \nonumber \\
&= \mathrm{span} \{ \boldsymbol{g}_0, \space \boldsymbol{Gg}_0, \space \dots, \space \boldsymbol{G}^j\boldsymbol{g}_0, \space \boldsymbol{g}_{j + 1} \} \nonumber \\
&= \mathrm{span} \{ \boldsymbol{g}_0, \space \boldsymbol{g}_1, \space \dots, \space \boldsymbol{g}_j, \space \boldsymbol{g}_{j + 1} \}.
\end{align}
$$
由归纳法原理及式 $(50)$、式 $(52)$ 及式 $(53)$，式 $(41)$ 对一切 $0 \leq k \leq m$ 成立. $\square$ 
:::

上述定理表明 $\boldsymbol{g}_0, \space \boldsymbol{g}_1, \space \dots, \space \boldsymbol{g}_k$ 和 $\boldsymbol{d}_0, \space \boldsymbol{d}_1, \space \dots, \space \boldsymbol{d}_k$ 分别是 $\kappa(\boldsymbol{g}_0, \space k)$ 的一组正交基和一组共轭正交基；上文提到的 $\boldsymbol{x}_0 + \mathrm{span} \{ \boldsymbol{d}_0, \space \boldsymbol{d}_1, \space \dots, \space \boldsymbol{d}_{k - 1} \}$ 就是过点 $\boldsymbol{x}_0$ 由 $\boldsymbol{d}_0, \space \boldsymbol{d}_1, \space \dots, \space \boldsymbol{d}_{k - 1}$ 张成的 Krylov 子空间.

值得指出的是，共轭梯度法的正确性依赖于 $\boldsymbol{d}_0 = -\boldsymbol{g}_0$ 的选择，若非如此，则算法产生的方向不一定共轭.

::: example
考虑问题：$\min f(x_1, \space x_2) = x_1^2 + x_2^2$，选取初始点 $\boldsymbol{x}_0 = (1, \space 0)^{\mathrm{T}}$，$\boldsymbol{g}_0 = (2, \space 0)^{\mathrm{T}}$，若取 $\boldsymbol{d}_0 = (-1, \space -1)^{\mathrm{T}}$，则 $\boldsymbol{g}_0^{\mathrm{T}} \boldsymbol{d}_0 < 0$，步长 $\alpha_0 = \frac{1}{2}$，从而 $\boldsymbol{x}_1 = \boldsymbol{x}_0 + \alpha_0 \boldsymbol{d}_0 = \left( \frac{1}{2}, \space -\frac{1}{2} \right)^{\mathrm{T}}$，$\boldsymbol{g}_1 = (1, \space -1)^{\mathrm{T}}$，$\beta_0 = \frac{1}{2}$，$\boldsymbol{d}_1 = -\boldsymbol{g}_1 + \beta_0 \boldsymbol{d}_0 = \left( -\frac{3}{2}, \space \frac{1}{2} \right)^{\mathrm{T}}$，则有 $\boldsymbol{d}_1^{\mathrm{T}}\boldsymbol{Gd}_0 = 2 \not= 0$.
:::

上例表明，若要线性共轭梯度法具备二次终止性，则需取 $\boldsymbol{d}_0 = -\boldsymbol{g}_0$.

### 2.3 代码实现

下面给出线性共轭梯度法及其可视化的 `matlab` 代码：

```matlab
function [x_opt, f_opt, history] = linear_conjugate_gradient(G, b, x0)
  % [Args]
  %   G, b: target function (f(x) = 0.5x'Gx + b'x)
  %   x0: initial point
  %   max_iter: max iterations
  % [Returns]
  %   x_opt: optimal solution
  %   f_opt: optimal function value
  %   history: history of iteration

  n = length(x0);
  
  % Construct history
  history.x = zeros(n, n + 1);
  history.f = zeros(1, n + 1);
  history.grad_norm = zeros(1, n + 1);
  history.alpha = zeros(1, n);
  history.beta = zeros(1, n);

  % Init
  x_k = x0;
  g_k = G * x_k + b;
  d_k = -g_k;
  history.x(:, 1) = x0;
  history.f(1) = 0.5 * x0' * G * x0 + b' * x0;
  history.grad_norm(1) = norm(g_k);

  % Iteration
  for k = 1:n
    alpha_k = -(g_k' * d_k) / (d_k' * G * d_k);
    x_k = x_k + alpha_k * d_k;
    g_prev = g_k;
    g_k = G * x_k + b;
    
    beta_k = (g_k' * g_k) / (g_prev' * g_prev);
    d_k = -g_k + beta_k * d_k;

    history.beta(k) = beta_k;
    history.x(:, k + 1) = x_k;
    history.f(k + 1) = 0.5 * x_k' * G * x_k + b' * x_k;
    history.grad_norm(k + 1) = norm(g_k);
    history.alpha(k) = alpha_k;
  end

  % Result
  x_opt = x_k;
  f_opt = 0.5 * x_k' * G * x_k + b' * x_k;
end

```

### 2.4 初步测试

我们分别以 $n = 2$ 和 $n = 10$ 进行测试. 对于 $n = 2$ 的情况，我们使用：
$$
\begin{equation}
\boldsymbol{G} = \begin{bmatrix}
4 & 1 \\
1 & 3
\end{bmatrix}, \space \boldsymbol{b} = \begin{bmatrix}
1 \\
2
\end{bmatrix}.
\end{equation}
$$
运行结果为：

```python
Optimal solution: x = [-0.090909, -0.636364]
Optimal value: f = -0.681818
Number of iterations: 2
Function values: 
15.500000 -0.657933 -0.681818 
```

![可视化1](src/5-4.png)

对于 $n = 10$ 的情况，我们构造 $10 \times 10$ 的随机数矩阵 $\boldsymbol{A}$，并用 $\boldsymbol{G} = \boldsymbol{A} \boldsymbol{A}^{\mathrm{T}} + 10 \boldsymbol{I}$ 来生成正定矩阵；用 $10$ 个随机数构造向量 $\boldsymbol{b}$. 运行结果为：

```python
Generating 10x10 positive definite matrix...
Matrix generation completed, starting conjugate gradient method...
Computation completed!
Problem dimension: 10
Computation time: 0.00 seconds
Number of iterations: 10
Final function value: -1.785809e-01
Final gradient norm: 1.303791e-14
```

![可视化2](src/5-5.png)

以上测试及可视化代码见附录. 测试结果说明该算法能够有效地逼近最优解，且下降过程是单调的，避免了梯度下降法的震荡情况.

## 3. 非线性共轭梯度法

### 3.1 从线性共轭梯度法到非线性共轭梯度法

考虑一般优化问题，其局部往往可用二次函数近似，因此可以考虑将共轭梯度法推广到对一般优化问题的求解，称为**非线性共轭梯度法**. 一般优化问题相比正定二次函数更为复杂，一般而言有如下几方面的调整：

1. **步长确定**：不再使用精确线搜索，而是运用 Wolfe 准则等去计算非精确步长，保障计算稳定性；
2. **重启机制**：由于共轭性容易失效，故方向可能失效（导致函数值上升），此时算法会 “重启”，用当前的负梯度方向作为方向，重新构造共轭方向集，避免迭代跑偏；
3. **共轭系数调整**：调整共轭系数 $\beta$，捕获 Hessian 矩阵的变化，从而提升算法稳定性.

此外，由于共轭梯度法通过共轭方向来消除方向间的干扰，避免了梯度下降法的 “锯齿型” 收敛，在计算性能上有大幅提升（超线性收敛）；在内存占用方面，共轭梯度法只需记录同规模向量，内存占用量小.

### 3.2 Fletcher-Reeves 方法及其收敛性

Fletcher 和 Reeves 最早将共轭梯度法应用到非线性问题上，该方法是直接在线性共轭梯度法的基础上移植过来的，其迭代公式、共轭系数均与线性共轭梯度相同；不同的是，FR-GC 法不仅迭代 $n$ 次，而是重复迭代，直到满足迭代条件. 我们直接给出其 `matlab` 代码：

```matlab
function [x_opt, f_opt, history] = nonlinear_conjugate_gradient(f, df, x0, max_iter, epsilon, alpha_fun)
  % [Args]
  %   f: target function (nonlinear)
  %   df: gradient function of f
  %   x0: initial point
  %   max_iter: maximum iterations
  %   epsilon: epsilon
  %   alpha_fun: function to compute step size (optional)
  %              Default: @exact_line_search
  %              Signature: alpha = alpha_fun(f, x, d)
  % [Returns]
  %   x_opt: optimal solution
  %   f_opt: optimal function value
  %   history: history of iteration

  n = length(x0);

  % Set default step size function if not provided
  if nargin < 4
    max_iter = 100;
  end
  if nargin < 5
    epsilon = 1e-6;
  end
  if nargin < 6 || isempty(alpha_fun)
    alpha_fun = @exact_line_search;
  end

  % Check if the provided alpha function is valid
  if ~isa(alpha_fun, "function_handle")
    error("alpha_fun must be a function handle");
  end

  % Construct history
  history.x = zeros(n, max_iter + 1);
  history.f = zeros(1, max_iter + 1);
  history.grad_norm = zeros(1, max_iter + 1);
  history.alpha = zeros(1, max_iter);
  history.beta = zeros(1, max_iter);

  % Init
  x_k = x0;
  g_k = df(x_k);
  d_k = -g_k;
  history.x(:, 1) = x0;
  history.f(1) = f(x0);
  history.grad_norm(1) = norm(g_k);

  % Iteration
  for k = 1:max_iter

	  % Converged
    if norm(g_k) < epsilon
      break;
    end
    
    alpha_k = alpha_fun(f, x_k, d_k);
    x_k = x_k + alpha_k * d_k;
    g_prev = g_k;
    g_k = df(x_k);
    beta_k = (g_k' * g_k) / (g_prev' * g_prev);
    d_k = -g_k + beta_k * d_k;

    history.beta(k) = beta_k;
    history.x(:, k + 1) = x_k;
    history.f(k + 1) = f(x_k);
    history.grad_norm(k + 1) = norm(g_k);
    history.alpha(k) = alpha_k;
  end

  % Result
  x_opt = x_k;
  f_opt = f(x_k);
end

```





## 4. 数值试验



## 附录

### A. 可视化代码

`5-1.png`：

```matlab
% Case 1 (n = 2):
A2 = [2 0; 0 3];
b2 = [4; 6];
[u, v] = meshgrid(-6:0.1:2, -4:0.1:2);
n2 = numel(u);
X2_mat = [u(:) v(:)]';
F2_vals = 0.5 * sum((A2 * X2_mat) .* X2_mat, 1) + b2' * X2_mat;
F2 = reshape(F2_vals, size(u));

% Case 2 (n = 3):
A3 = [2 0 0; 0 3 0; 0 0 4];
b3 = [3; -2; 5];
[x, y, z] = meshgrid(-4:0.1:2, -3:0.1:3, -3:0.1:1);
n3 = numel(x);
X3_mat = [x(:) y(:) z(:)]';
F3_vals = 0.5 * sum((A3 * X3_mat) .* X3_mat, 1) + b3' * X3_mat;
F3 = reshape(F3_vals, size(x));

% Plot
figure
subplot(1,2,1)
contour(u, v, F2, 30);
axis equal;
title("n = 2 Contour Plot");

subplot(1,2,2)
isosurface(x, y, z, F3, 5);
isosurface(x, y, z, F3, 10);
isosurface(x, y, z, F3, 15);
isosurface(x, y, z, F3, 20);
axis equal;
view(3);
title("n = 3 Isosurface Plot");
xlabel("x");
ylabel("y");
zlabel("z");
colormap jet;
colorbar;

```

`5-2.png`：

```matlab
% Parameters
A3 = [2 0 0; 0 3 0; 0 0 4];
b3 = [3; -2; 5];
[x, y, z] = meshgrid(-4:0.1:2, -3:0.1:3, -3:0.1:1);
X3_mat = [x(:) y(:) z(:)]';
F3_vals = 0.5 * sum((A3 * X3_mat) .* X3_mat, 1) + b3' * X3_mat;
F3 = reshape(F3_vals, size(x));

x1_min = -3/2;
x2_min = 2/3;
x3_min = -5/4;
path3 = [
  -3      -2      -2;
  x1_min  -2      -2;
  x1_min  x2_min  -2;
  x1_min  x2_min  x3_min
];

% Plot
figure
h = patch(isosurface(x, y, z, F3, 10));
set(h, "FaceColor", "b", "EdgeColor", "none", "FaceAlpha", 0.5);
hold on;
plot3(path3(:,1), path3(:,2), path3(:,3), "ro-", "LineWidth", 1.5, "MarkerSize", 8);

text(path3(1,1)+0.1, path3(1,2)+0.1, path3(1,3)+0.2, "x_0", "Color", "r", "FontSize", 20);
text(path3(2,1)+0.1, path3(2,2)+0.1, path3(2,3)+0.2, "x_1", "Color", "r", "FontSize", 20);
text(path3(3,1)+0.1, path3(3,2)+0.1, path3(3,3)+0.2, "x_2", "Color", "r", "FontSize", 20);
text(path3(4,1)+0.1, path3(4,2)+0.1, path3(4,3)+0.2, "x_3=x^*", "Color", "r", "FontSize", 20);

axis equal;
view(3);
title("n = 3 Transparent Isosurface with Iteration Path");
xlabel("e_0");
ylabel("e_1");
zlabel("e_2");
colormap jet;
colorbar;

```

`5-3.png`：

```matlab
% Parameters
A3 = [4 5 3; 5 6 4; 3 4 5];
b3 = [2; -3; 1];
[x, y, z] = meshgrid(-8:0.3:6, -7:0.3:7, -6:0.3:5);
X3_mat = [x(:) y(:) z(:)]';
F3_vals = 0.5 * sum((A3 * X3_mat) .* X3_mat, 1) + b3' * X3_mat;
F3 = reshape(F3_vals, size(x));

% Plot
figure
isosurface(x, y, z, F3, 1);
isosurface(x, y, z, F3, 3);
isosurface(x, y, z, F3, 5);
axis equal;
view(3);
title("Skewed Ellipsoid");
xlabel("x");
ylabel("y");
zlabel("z");
colormap jet;
colorbar;

```

`5-4.png`：

```matlab
% Parameters (n = 2)
G = [4 1; 1 3];
b = [1; 2];
x0 = [2; 1];

[x_opt, f_opt, history] = linear_conjugate_gradient(G, b, x0);

% Result
fprintf("Optimal solution: x = [%.6f, %.6f]\n", x_opt(1), x_opt(2));
fprintf("Optimal value: f = %.6f\n", f_opt);
fprintf("Number of iterations: %d\n", length(x0));
fprintf("Function values: ");
fprintf("%.6f ", history.f);
fprintf("\n");

% Plot
figure("Position", [100, 100, 1200, 400]);
subplot(1, 3, 1);
[X1, X2] = meshgrid(linspace(-1, 3, 100), linspace(-1, 3, 100));
Z = zeros(size(X1));
for i = 1:size(X1, 1)
  for j = 1:size(X1, 2)
    x_vec = [X1(i, j); X2(i, j)];
    Z(i, j) = 0.5 * x_vec' * G * x_vec + b' * x_vec;
  end
end
contour(X1, X2, Z, 30);
hold on;
plot(history.x(1, :), history.x(2, :), "ro-", "LineWidth", 2, "MarkerSize", 6);
plot(x_opt(1), x_opt(2), "g*", "MarkerSize", 12, "LineWidth", 3);

for i = 1:size(history.x, 2)
  text(history.x(1, i) - 0.3, history.x(2, i), sprintf("x_%d", i - 1), "FontSize", 12);
end

xlabel("x_1");
ylabel("x_2");
title("Linear Conjugate Gradient Optimization Path");
grid on;

subplot(1, 3, 2);
plot(0:length(history.f) - 1, history.f, "b-o", "LineWidth", 2, "MarkerSize", 6);
xlabel("Iteration");
ylabel("Function Value");
title("Function Value Convergence");
grid on;

subplot(1, 3, 3);
plot(0:length(history.grad_norm) - 1, history.grad_norm, "r-o", "LineWidth", 2, "MarkerSize", 6);
xlabel("Iteration");
ylabel("Gradient Norm");
title("Gradient Norm Convergence");
grid on;

```

`5-5.png`：

```matlab
% Parameters
n = 1000;
% Construct matrix
fprintf("Generating %dx%d positive definite matrix...\n", n, n);
A = randn(n, n);
G = A * A' + 100 * speye(n);
b = randn(n, 1);
x0 = zeros(n, 1);

fprintf("Matrix generation completed, starting conjugate gradient method...\n");

% Result
tic;
[x_opt, f_opt, history] = linear_conjugate_gradient(G, b, x0);
elapsed_time = toc;

fprintf("Computation completed!\n");
fprintf("Problem dimension: %d\n", n);
fprintf("Computation time: %.2f seconds\n", elapsed_time);
fprintf("Number of iterations: %d\n", length(history.f)-1);
fprintf("Final function value: %.6e\n", f_opt);
fprintf("Final gradient norm: %.6e\n", history.grad_norm(end));

% Plot
figure("Position", [100, 100, 800, 600]);
subplot(2, 2, 1);
semilogy(0:length(history.f)-1, history.f - f_opt, "b-", "LineWidth", 2);
xlabel("Iteration");
ylabel("f(x_k) - f(x^*)");
title("Function Value Convergence");
grid on;

subplot(2, 2, 2);
semilogy(0:length(history.grad_norm)-1, history.grad_norm, "r-", "LineWidth", 2);
xlabel("Iteration");
ylabel("||∇f(x_k)||");
title("Gradient Norm Convergence");
grid on;

subplot(2, 2, 3);
plot(0:length(history.alpha)-1, history.alpha, "g-", "LineWidth", 2);
xlabel("Iteration");
ylabel("Step Size α_k");
title("Step Size Variation");
grid on;

subplot(2, 2, 4);
if length(history.beta) > 1
  plot(1:length(history.beta)-1, history.beta(1:end-1), "m-", "LineWidth", 2);
  xlabel("Iteration");
  ylabel("β_k");
  title("Conjugate Parameter Variation");
  grid on;
end

```

