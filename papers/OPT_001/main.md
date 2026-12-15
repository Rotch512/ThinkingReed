# 数值最优化：第一章 绪论

## 1. 参考文献及版权声明

本系列为**武汉大学数学与统计学院数值最优化课程**笔记. 课程参考教材为：

[1] 高立. *数值最优化方法.* 北京：北京大学出版社, 2022.

[2] 刘浩洋, 户将, 李勇锋, 文再文. *最优化：建模、算法与理论.* 北京：高等教育出版社, 2020.

[3] 袁亚湘, 孙文瑜. *最优化理论与方法.* 北京：科学出版社, 1997.

[4] 李董辉, 童小娇, 万中. *数值最优化算法与理论.* 第二版. 北京：科学出版社, 2010.

此外，本系列博客还参考了：

[5] 徐树方, 高立, 张平文. *数值线性代数.* 第二版. 北京：北京大学出版社, 2013.

[6] Luenberger D G, Yinyu Ye. *Linear and Nonlinear Programming.* Boston: Kluwer Academic Publishers, 2003.

本文仅为本人学习笔记，部分内容使用了原书示例、数据，其版权均归原作者所有. **未经原作者许可，不得以任何方式复制或抄袭本书部分或全部内容.** 若本文有任何侵权行为，请通过平台联系本人删除.

## 2. 符号约定

本报告将用粗体大写字母（如：$\boldsymbol{A}, \space \boldsymbol{B}, \space \boldsymbol{C}$）表示矩阵；用对应的带下标的小写字母（如：$a_{ij},b_{ij},c_{ij}$）来表示对应的矩阵的元素. 对于给定的数域 $\mathbb{K}$（如：$\mathbb{R}, \space \mathbb{C}$），用 $\mathbb{K}^{m \times n}$ 表示全体数域 $\mathbb{K}$上的 $m \times n$ 矩阵；对于给定的方阵 $\boldsymbol{A}$，分别用 $\mathrm{tr}(\boldsymbol{A}),\space \mathrm{rank}(\boldsymbol{A})$ 和 $\det(\boldsymbol{A})$ 表示 $\boldsymbol{A}$ 的迹、秩和行列式；当 $\boldsymbol{A}$ 非奇异时，用 $\boldsymbol{A}^{−1}$ 表示其逆矩阵. 对于任意 $\boldsymbol{A} \in \mathbb{R} ^ {m \times n}$，分别用 $\boldsymbol{A}^\text{T}$ 和 $\boldsymbol{A}^\text{H}$ 表示 $A$ 的转置和共轭转置；简单起见，有时用 $\boldsymbol{A}^{−T}$ 表示 $(\boldsymbol{A}^{−1})^\text{T}$. 

此外，本报告将用粗体小写字母（如：$\boldsymbol{x}, \space \boldsymbol{y}, \space \boldsymbol{z}$）表示列向量； 对于给定的向量 $\boldsymbol{x}$，用 $x_i$ 表示其第 $i$ 个分量，用 $\boldsymbol{A}^\mathrm{T}$ 表示其对应的行向量. 

特别地，用 $\boldsymbol{E}$ 表示单位阵，$\boldsymbol{e}_i$ 表示 $\boldsymbol{E}$ 的第 $i$ 列.

本报告使用 $T(n)$ 表示数据规模为 $n$ 的情况下的计算复杂度，用 $O(x)$ 表示关于 $x$ 的有界量.

对于其它涉及的符号，本文将在第一次提出时说明其含义，此处不多赘述.

## 3. 数学基础

以下给出了本系列博客涉及到的基础数学知识，读者可根据后续章节内容进行数学概念速查. 若要完整学习全部博客，则需完全掌握以下内容. 下面给出的定理的证明将在附录中给出，后续博客同理.

### 3.1 向量范数

::: definition 1.1 向量范数
一个非负函数 $\parallel \cdot \parallel: \mathbb{R}^n \rightarrow \mathbb{R}$ 叫做 $\mathbb{R}^n$ 上的**向量范数**，如果它满足：

（1）**正定性**：$\forall \boldsymbol{x} \in \mathbb{R}^n$，有 $\parallel \boldsymbol{x} \parallel \geq 0$，且 $\parallel \boldsymbol{x} \parallel = 0, \text{ iff. } \boldsymbol{x} = 0$；

（2）**齐次性**：$\forall \boldsymbol{x} \in \mathbb{R}^n$，成立 $\parallel \alpha \boldsymbol{x} \parallel = \lvert \alpha \rvert \parallel \boldsymbol{x} \parallel (\alpha \in \mathbb{R})$；

（3）**三角不等式**：$\forall \boldsymbol{x}, \space \boldsymbol{y} \in \mathbb{R}^n$，成立 $\parallel \boldsymbol{x} + \boldsymbol{y} \parallel \leq \parallel \boldsymbol{x} \parallel + \parallel \boldsymbol{y} \parallel$.
:::

::: remark
根据三角不等式，可以推出 $\lvert \parallel \boldsymbol{x} \parallel - \parallel \boldsymbol{y} \parallel \rvert \leq \parallel \boldsymbol{x} - \boldsymbol{y} \parallel$.
:::

::: definition 1.2 $p$-范数（Hölder 范数）
设 $p \in \mathbb{N}_+$，对 $\boldsymbol{x} = (x_1, \space x_2, \space \dots, \space x_n) \in \mathbb{R}^n$，定义其 **$p$-范数**为：
$$
\begin{equation}
\parallel \boldsymbol{x} \parallel_p = (\lvert x_1 \rvert^p + \dots + \lvert x_n \rvert^p)^{\frac{1}{p}}.
\end{equation}
$$
:::
::: remark
$p = 1, \space 2, \space \infty$ 是最常用的三种范数，分别称为 **$1$ 范数**、**$2$ 范数**和 **$\infty$ 范数**，即：
$$
\begin{align}
& \parallel \boldsymbol{x} \parallel_1 = \lvert x_1 \rvert + \dots + \lvert x_n \rvert, \\
& \parallel \boldsymbol{x} \parallel_2 = (x_1^2 + \dots + x_n^2)^{\frac{1}{2}} = \sqrt{\boldsymbol{x}^\mathrm{T}\boldsymbol{x}}, \\
& \parallel \boldsymbol{x} \parallel_\infty = \max\limits_{1 \leq i \leq n}\{\lvert x_i \rvert\}.
\end{align}
$$
:::
::: definition 1.3 $\boldsymbol{G}$ 度量意义下的范数
设 $\boldsymbol{G} \in \mathbb{R}^{n \times n}$ 对称正定，对 $\boldsymbol{x} \in \mathbb{R}^n$，定义其 **在 $\boldsymbol{G}$ 度量意义下的范数**为：
$$
\begin{equation}
\parallel \boldsymbol{x} \parallel_{\boldsymbol{G}} = \sqrt{\boldsymbol{x}^{\mathrm{T}} \boldsymbol{G} \boldsymbol{x}}.
\end{equation}
$$
:::
::: definition 1.4 范数的等价性
设 $\parallel \cdot \parallel_\alpha$ 和 $\parallel \cdot \parallel_\beta$ 是 $\mathbb{R}^n$ 上的两个范数，称两者**等价**当且仅当 $\exist c_1, \space c_2 \in \mathbb{R}$，成立：
$$
\begin{equation}
\space \parallel \boldsymbol{x} \parallel_{\alpha} \leq c_1 \parallel \boldsymbol{x} \parallel_{\beta}, \space \parallel \boldsymbol{x} \parallel_{\beta} \leq c_2 \parallel \boldsymbol{x} \parallel_{\alpha}.
\end{equation}
$$
等价地，也可表示为 $\exist m, \space M \in \mathbb{R}$，成立：
$$
\begin{equation}
m\parallel \boldsymbol{x} \parallel_{\alpha} \leq \parallel \boldsymbol{x} \parallel_{\beta} \leq M \parallel \boldsymbol{x} \parallel_{\alpha}.
\end{equation}
$$
:::

显然，范数的等价性是一种等价关系. 向量范数具有以下性质：

::: theorem 1.5 范数的连续性
范数 $\parallel \cdot \parallel$ 作为 $\mathbb{R}^n$ 上的 $n$ 元实函数是连续的.
:::

::: theorem 1.6 范数的等价性
$\mathbb{R}^n$ 上任意两个范数 $\parallel \cdot \parallel_{\alpha}$ 与 $\parallel \cdot \parallel_{\beta}$ 等价.
:::

::: remark
对于 **$1$ 范数**、**$2$ 范数**和 **$\infty$ 范数**，成立（不作证明）：
$$
\begin{align}
& \parallel \boldsymbol{x} \parallel_2 \leq \parallel \boldsymbol{x} \parallel_1 \leq \sqrt{n} \parallel \boldsymbol{x} \parallel_2, \\
& \parallel \boldsymbol{x} \parallel_\infty \leq \parallel \boldsymbol{x} \parallel_2 \leq \sqrt{n} \parallel \boldsymbol{x} \parallel_\infty, \\
& \parallel \boldsymbol{x} \parallel_\infty \leq \parallel \boldsymbol{x} \parallel_1 \leq n \parallel \boldsymbol{x} \parallel_\infty.
\end{align}
$$
:::
::: theorem 1.7
对任意范数 $\parallel \cdot \parallel$ 及点列 $\{\boldsymbol{x}_k \in \mathbb{R}^n \}_{k = 1}^{\infty}$，成立：
$$
\begin{equation}
\lim\limits_{k \rarr \infty} \parallel \boldsymbol{x}_k - \boldsymbol{x} \parallel = 0, \text{ iff. } \lim\limits_{k \rarr \infty} \lvert x_i^{(k)} - x_i \rvert = 0, \space \forall i = 1, \space 2, \space \dots, \space n.
\end{equation}
$$
:::

### 3.2 矩阵范数

::: definition 1.8 矩阵范数
一个非负函数 $\parallel \cdot \parallel: \mathbb{R}^{n \times n} \rightarrow \mathbb{R}$ 叫做 $\mathbb{R}^{n \times n}$ 上的**矩阵范数**，如果它满足：

（1）**正定性**：$\forall \boldsymbol{A} \in \mathbb{R}^{n \times n}$，有 $\parallel \boldsymbol{A} \parallel \geq 0$，且 $\parallel \boldsymbol{A} \parallel = 0, \text{ iff. } \boldsymbol{A} = 0$；

（2）**齐次性**：$\forall \boldsymbol{A} \in \mathbb{R}^{n \times n}$，成立 $\parallel \alpha \boldsymbol{A} \parallel = \lvert \alpha \rvert \parallel \boldsymbol{A} \parallel (\alpha \in \mathbb{R})$；

（3）**三角不等式**：$\forall \boldsymbol{A}, \space \boldsymbol{B} \in \mathbb{R}^n$，成立 $\parallel \boldsymbol{A} + \boldsymbol{B} \parallel \leq \parallel \boldsymbol{A} \parallel + \parallel \boldsymbol{B} \parallel$；

（4）**相容性**：$\forall \boldsymbol{A}, \space \boldsymbol{B} \in \mathbb{R}^n$，成立 $\parallel \boldsymbol{AB} \parallel \leq \parallel \boldsymbol{A} \parallel \parallel \boldsymbol{B} \parallel$.
:::

考虑到 $n$ 阶实矩阵空间 $\mathbb{R}^{n \times n}$ 可看作线性空间 $\mathbb{R}^{n^2}$，有如下定理（不作证明）：

::: theorem 1.5' （矩阵）范数的连续性
范数 $\parallel \cdot \parallel$ 作为 $\mathbb{R}^{n \times n}$ 上的 $n$ 元实函数是连续的.
:::

::: theorem 1.6' （矩阵）范数的等价性
$\mathbb{R}^{n \times n}$ 上任意两个范数 $\parallel \cdot \parallel_{\alpha}$ 与 $\parallel \cdot \parallel_{\beta}$ 等价.
:::

::: theorem 1.7'
对任意范数 $\parallel \cdot \parallel$ 及矩阵列 $\{\boldsymbol{A}_k \in \mathbb{R}^n \}_{k = 1}^{\infty}$，成立：
$$
\begin{equation}
\lim\limits_{k \rarr \infty} \parallel \boldsymbol{A}_k - \boldsymbol{A} \parallel = 0, \text{ iff. } \lim\limits_{k \rarr \infty} \lvert a_{ij}^{(k)} - a_{ij} \rvert = 0, \space \forall i, \space j = 1, \space 2, \space \dots, \space n.
\end{equation}
$$
:::
::: definition 1.9 从属于向量范数的矩阵范数
对于给定的向量范数 $\parallel \cdot \parallel_v$，称 $\parallel \boldsymbol{A} \parallel_M = \max\limits_{\parallel \boldsymbol{x} \parallel_v = 1} \parallel \boldsymbol{Ax} \parallel_v$ 为**从属于向量范数 $\parallel \cdot \parallel_v$ 的矩阵范数**，或称为由 $\parallel \cdot \parallel_v$ 诱导出的**算子范数**.
:::

::: definition 1.10 范数的相容性
称矩阵范数 $\parallel \cdot \parallel_M$ 和向量范数 $\parallel \cdot \parallel_v$ **相容**，当且仅当满足：
$$
\begin{equation}
\parallel \boldsymbol{Ax} \parallel_v \leq \parallel \boldsymbol{A} \parallel_M \parallel \boldsymbol{x} \parallel_v, \space \forall \boldsymbol{A} \in \mathbb{R}^{n \times n}, \boldsymbol{x} \in \mathbb{R}^n.
\end{equation}
$$
:::
::: theorem 1.11 相容范数存在性
对于任意给定的向量范数 $\parallel \cdot \parallel_v$，存在与其相容的矩阵范数 $\parallel \cdot \parallel_M$.
:::

::: remark
$\text{Thm 1.11}$ 中证明了 $\text{Def 1.9}$ 中从属于向量范数的矩阵范数的定义正确性，进而证明了从属于向量范数 $\parallel \cdot \parallel_v$ 的矩阵范数与 $\parallel \cdot \parallel_v$ 相容.
:::

::: remark
矩阵的 **$1$ 范数**、**$2$ 范数**和 **$\infty$ 范数**表达式为（不作证明，详见参考文献 [5]）：
$$
\begin{align}
& \parallel \boldsymbol{A} \parallel_1 = \max\limits_{1 \leq j \leq n} \sum\limits_{i = 1}^n \lvert a_{ij} \rvert, \\
& \parallel \boldsymbol{A} \parallel_2 = \sqrt{\lambda_{\max}(\boldsymbol{A}^{\mathrm{T}}\boldsymbol{A})}, \\
& \parallel \boldsymbol{A} \parallel_\infty = \max\limits_{1 \leq i \leq n} \sum\limits_{j = 1}^n \lvert a_{ij} \rvert. 
\end{align}
$$
:::
上述范数依次称为**列和范数**、**谱范数**和**行和范数**.

::: definition 1.12 Frobenius 范数
设 $\boldsymbol{A} \in \mathbb{R}^{n \times n}$，定义 $\parallel \boldsymbol{A} \parallel_F = \left( \sum\limits_{i, j = 1}^n \lvert a_{ij} \rvert^2 \right)^\frac{1}{2}$，称为矩阵的 **Frobenius 范数**.
:::

### 3.3 矩阵的条件数

::: definition 1.13 条件数
设 $\boldsymbol{A}$ 是 $n$ 阶可逆矩阵，$\parallel \cdot \parallel$ 是给定矩阵范数，定义 $\boldsymbol{A}$ 的**条件数**为：
$$
\begin{equation}
\kappa(\boldsymbol{A}) = \parallel \boldsymbol{A} \parallel \parallel \boldsymbol{A}^{-1} \parallel.
\end{equation}
$$
:::
::: remark
条件数与范数有关，如：$\parallel \boldsymbol{A} \parallel_2 \parallel \boldsymbol{A}^{-1} \parallel_2 = \frac{\lambda_{\max}}{\lambda_{\min}}$，其中 $\lambda_{\max}$ 和 $\lambda_{\min}$ 分别是 $\boldsymbol{A}$ 的最大、最小特征值.
:::

### 3.4 梯度与 Jacobi 矩阵

::: definition 1.14 梯度
设 $f: \mathbb{R}^n \rightarrow \mathbb{R}$，$\boldsymbol{x} = (x_1, \space x_2, \space \dots, \space x_n)$，若 $f \in C^1$，定义 $f$ 的梯度为向量：
$$
\begin{equation}
\boldsymbol{\mathrm{grad}} f(\boldsymbol{x}) = \left( \frac{\partial f(\boldsymbol{x})}{\partial x_1}, \space \frac{\partial f(\boldsymbol{x})}{\partial x_2}, \space \dots, \space \frac{\partial f(\boldsymbol{x})}{\partial x_n} \right) \in \mathbb{R}^n.
\end{equation}
$$
:::
::: remark
引入 Nabla 算子 $\nabla = (\frac{\partial}{\partial x_1}, \space \frac{\partial}{\partial x_2}, \space \dots, \space \frac{\partial}{\partial x_n})$，则 $f$ 的梯度可记为 $\nabla f = \boldsymbol{\mathrm{grad}} f$，下文中我们总使用 $\nabla f$ 表示 $f$ 的梯度.
:::

::: definition 1.15 Jacobi 矩阵
设 $\boldsymbol{f} = (f_1, \space f_2, \space \dots, \space f_m): \mathbb{R}^n \rightarrow \mathbb{R}^m$，$\boldsymbol{x} = (x_1, \space x_2, \space \dots, \space x_n)$，若 $\boldsymbol{f} \in C^1$，定义 $\boldsymbol{f}$ 的 Jacobi 矩阵为：
$$
\begin{equation}
J(\boldsymbol{f}) = \begin{bmatrix}
\frac{\partial f_1(\boldsymbol{x})}{\partial x_1}, & \frac{\partial f_1(\boldsymbol{x})}{\partial x_2}, & \dots, & \frac{\partial f_1(\boldsymbol{x})}{\partial x_n} \\
\frac{\partial f_2(\boldsymbol{x})}{\partial x_1}, & \frac{\partial f_2(\boldsymbol{x})}{\partial x_2}, & \dots, & \frac{\partial f_2(\boldsymbol{x})}{\partial x_n} \\
\vdots, & \vdots, & \ddots, & \vdots \\
\frac{\partial f_m(\boldsymbol{x})}{\partial x_1}, & \frac{\partial f_m(\boldsymbol{x})}{\partial x_2}, & \dots, & \frac{\partial f_m(\boldsymbol{x})}{\partial x_n} \\
\end{bmatrix} \in \mathbb{R}^{m \times n}.
\end{equation}
$$
:::

::: remark
$J(\boldsymbol{f})$ 的第 $i$ 行行向量是 $\nabla f_i$ 的转置.
:::

### 3.5 Hesse 矩阵

::: definition 1.16 Hesse 矩阵
设 $f: \mathbb{R}^n \rightarrow \mathbb{R}$，$\boldsymbol{x} = (x_1, \space x_2, \space \dots, \space x_n)$，若 $f \in C^2$，定义 $f$ 的 Hesse 矩阵（$f$ 的二阶梯度）为：
$$
\begin{equation}
H(f) = \begin{bmatrix}
\frac{\partial^2 f(\boldsymbol{x})}{\partial x_1^2}, & \frac{\partial^2 f(\boldsymbol{x})}{\partial x_1 \partial x_2}, & \dots, & \frac{\partial^2 f(\boldsymbol{x})}{\partial x_1 \partial x_n} \\
\frac{\partial^2 f(\boldsymbol{x})}{\partial x_2 \partial x_1}, & \frac{\partial^2 f(\boldsymbol{x})}{\partial x_2^2}, & \dots, & \frac{\partial^2 f(\boldsymbol{x})}{\partial x_2 \partial x_n} \\
\vdots, & \vdots, & \ddots, & \vdots \\
\frac{\partial^2 f(\boldsymbol{x})}{\partial x_n \partial x_1}, & \frac{\partial^2 f(\boldsymbol{x})}{\partial x_n \partial x_2}, & \dots, & \frac{\partial^2 f(\boldsymbol{x})}{\partial x_n^2} \\
\end{bmatrix} \in \mathbb{R}^{n \times n}.
\end{equation}
$$
:::

::: remark
$f$ 的梯度的 Jacobi 矩阵就是 $f$ 的 Hesse 矩阵，即：$J[\nabla f(\boldsymbol{x})] = H[f(\boldsymbol{x})]$.
:::

::: remark
记 $\nabla^2 = \nabla^{\mathrm{T}} \nabla$，则 $H(f) = \nabla^2 f$，下文中我们总是用 $\nabla^2 f$ 表示 $f$ 的 Hesse 矩阵.
:::

### 3.6 方向导数

::: definition 1.17 方向导数
设 $f: \mathbb{R}^n \rightarrow \mathbb{R}$，$\boldsymbol{x} \in \mathbb{R}^n$，若对 $\boldsymbol{h} \in \mathbb{R}^n, \space \parallel \boldsymbol{h} \parallel_2 = 1$，存在极限：
$$
\begin{equation}
\frac{\partial f}{\partial \boldsymbol{h}}(\boldsymbol{x}) = \lim\limits_{\alpha \rightarrow 0^+} \frac{f(\boldsymbol{x} + \alpha \boldsymbol{h}) - f(\boldsymbol{x})}{\alpha},
\end{equation}
$$
则称上式为 $f$ 在 $\boldsymbol{h}$ 方向上的方向导数.
:::

::: theorem 1.18 方向导数存在性
若 $f \in C^1$，则对于任意向量 $\boldsymbol{d}$，$f$ 在 $\boldsymbol{d}$ 方向上存在方向导数：
$$
\begin{equation}
\frac{\partial f}{\partial \boldsymbol{d}}(\boldsymbol{x}) = \frac{1}{\parallel \boldsymbol{d} \parallel_2} \nabla f(\boldsymbol{x})^{\mathrm{T}} \boldsymbol{d}.
\end{equation}
$$
:::
::: remark
在此基础上运用同样的方式，在 $f \in C^2$ 条件下可定义并证明 $f$ 的二阶方向导数（不作证明）：
$$
\begin{equation}
\frac{\partial^2 f}{\partial \boldsymbol{d}^2}(\boldsymbol{x}) = \frac{\partial}{\partial \boldsymbol{d}} \left(\frac{\partial}{\partial \boldsymbol{d}} f(\boldsymbol{x})\right) = \frac{1}{\parallel \boldsymbol{d} \parallel_2^2} \boldsymbol{d}^{\mathrm{T}} \nabla^2 f(\boldsymbol{x}) \boldsymbol{d}.
\end{equation}
$$
:::

### 3.7 多元函数 Taylor 展开

::: theorem 1.19 多元函数 Taylor 展开
设 $f: \mathbb{R}^n \rightarrow \mathbb{R}$，$\boldsymbol{x} \in \mathbb{R}^n$，若 $f \in C^{k + 1}$，则任意 $\boldsymbol{h} \in \mathbb{R}^n$：
$$
\begin{equation}
f(\boldsymbol{x} + \boldsymbol{h}) = \sum\limits_{i = 0}^{k} \frac{1}{k!} \left( \boldsymbol{h}^{\mathrm{T}} \nabla \right)^k f(\boldsymbol{x}) + R_k.
\end{equation}
$$
其中 $R_k = \frac{1}{(k + 1)!} \left( \boldsymbol{h}^{\mathrm{T}} \nabla \right)^{k + 1} f(\boldsymbol{x} + \theta \boldsymbol{h})$，$\theta \in (0, 1)$ 称为 **Lagrange 余项**. 若将条件减弱至 $f \in C^k$，则余项 $R_k$ 可替换为 $o\left( \parallel \boldsymbol{h} \parallel_2^k \right)$，称为 **Peano 余项**. 
:::

::: remark
特别地，当 $f \in C^1$ 时，有：
$$
\begin{equation}
f(\boldsymbol{x} + \boldsymbol{h}) = f(\boldsymbol{x}) + \nabla f(\boldsymbol{x})^{\mathrm{T}} \boldsymbol{h} + o\left( \parallel \boldsymbol{h} \parallel_2 \right).
\end{equation}
$$
当 $f \in C^2$ 时，有：
$$
\begin{equation}
f(\boldsymbol{x} + \boldsymbol{h}) = f(\boldsymbol{x}) + \nabla f(\boldsymbol{x})^{\mathrm{T}} \boldsymbol{h} + \frac{1}{2} \boldsymbol{h}^{\mathrm{T}} \nabla^2 f(\boldsymbol{x}) \boldsymbol{h} + o\left( \parallel \boldsymbol{h} \parallel_2^2 \right).
\end{equation}
$$
:::

### 3.8 凸集与极点、极方向

::: definition 1.20 凸集
设 $\Omega \subset \mathbb{R}^n$，若任意 $\boldsymbol{x}, \space \boldsymbol{y} \in \Omega$，对每个实数 $\lambda \in [0, 1]$，有：
$$
\begin{equation}
\lambda \boldsymbol{x} + (1 - \lambda)\boldsymbol{y} \in \Omega,
\end{equation}
$$
则称 $\Omega$ 为**凸集**，其中 $\lambda \boldsymbol{x} + (1 - \lambda)\boldsymbol{y}$ 称为 $\boldsymbol{x}$ 和 $\boldsymbol{y}$ 的**凸组合**，当 $\lambda \in (0, 1)$ 时称为**严格凸组合**.
:::

::: example
半空间 $H^- = \{ \boldsymbol{x} : \boldsymbol{p}^{\mathrm{T}} \boldsymbol{x} \leq \alpha \in \mathbb{R} \}$ 是凸集.
:::

::: definition 1.21 凸包
设 $S \subset \mathbb{R}^n$，记 $S$ 中所有的凸组合构成的集合称为 $S$ 的**凸包**，记作 $\mathrm{conv} S$.
:::

::: remark
$\mathrm{conv}S$ 是包含 $S$ 的最小凸集.
:::

::: example
$S = \{ 0, 1\}$ 不是凸集，其凸包为 $\mathrm{conv}(S) = [0, 1]$ 是包含 $S$ 的最小凸集.
:::

::: theorem 1.22 凸集的性质
设 $\Omega_1, \space \Omega_2$ 是 $\mathbb{R}^n$ 中两个凸集，$\beta \in \mathbb{R}$，则：

1. $\beta \cdot \Omega_1 = \{ \beta \cdot \boldsymbol{x} : \boldsymbol{x} \in \Omega_1 \}$ 是凸集；

2. $\Omega_1 \cap \Omega_2$ 是凸集；
3. $\Omega_1 + \Omega_2 = \{ \boldsymbol{x}_1 + \boldsymbol{x}_2 : \boldsymbol{x}_i \in \Omega_i, \space i = 1, \space 2 \}$ 是凸集；
4. $\Omega_1 - \Omega_2 = \{ \boldsymbol{x}_1 - \boldsymbol{x}_2 : \boldsymbol{x}_i \in \Omega_i, \space i = 1, \space 2 \}$ 是凸集.
:::

::: definition 1.23 锥、凸锥
设 $\Omega \subset \mathbb{R}^n$，若任意 $\boldsymbol{x} \in \Omega$，对每个实数 $\lambda > 0$，有 $\lambda \boldsymbol{x} \in \Omega$，则称 $\Omega$ 为**锥**. 若 $\Omega$ 为凸集，则称 $\Omega$ 为**凸锥**.
:::

::: definition 1.24 极点
设 $\Omega \subset \mathbb{R}^n$ 是非空凸集，若存在 $\boldsymbol{x} \in \Omega$ 不能表示出 $\Omega$ 中任意两点的严格凸组合，则称 $\boldsymbol{x}$ 是凸集 $\Omega$ 的**极点**.
:::

::: example
考虑 $C = \{ (x, \space y) : x^2 + y^2 \leq 1\}$，显然 $C$ 是凸集，任意 $(x, \space y) \in \partial C$ 是 $C$ 的极点.
:::

::: definition 1.25 方向、极方向
设 $\Omega \subset \mathbb{R}^n$ 是非空闭凸集，$\boldsymbol{d} \in \mathbb{R}^n$ 非零，若对任意 $\boldsymbol{x} \in \Omega$ 都有射线 $\{\boldsymbol{x} + \lambda \boldsymbol{d}: \lambda \geq 0\} \subset \Omega$，则称 $\boldsymbol{d}$ 为 $\Omega$ 的方向. 设 $\boldsymbol{d}_1, \space \boldsymbol{d}_2$ 是 $\Omega$ 的两个方向，若对任意 $\lambda > 0$，$\boldsymbol{d}_1 \not= \lambda \boldsymbol{d}_2$，则称 $\boldsymbol{d}_1, \space \boldsymbol{d}_2$ 是两个**不同的方向**. 若 $\Omega$ 的一个方向 $\boldsymbol{d}$ 不能表示成其它方向的正线性组合，则称 $\boldsymbol{d}$ 是 $\Omega$ 的**极方向**.
:::

::: example
对集合 $S = \{ (x, \space y) : y \geq \vert x \vert\}$，$(1, 1)^{\mathrm{T}}$ 和 $(-1, 1)^{\mathrm{T}}$ 是 $S$ 的两个极方向. 其它方向都能表示为这两个极方向的正线性组合.
:::

::: definition 1.26 多面集
有限个半空间 $\{ \boldsymbol{x} : \boldsymbol{Ax} \leq \boldsymbol{b} \}$ 的交称为**多面集**，其中 $\boldsymbol{A} \in \mathbb{R}^{m \times n}$，$\boldsymbol{x} \in \mathbb{R}^m$.
:::

::: theorem 1.27
设 $\Omega = \{ \boldsymbol{x} : \boldsymbol{Ax} = \boldsymbol{b}, \space \boldsymbol{x} \geq \boldsymbol{0} \}$ 为 $\mathbb{R}^n$ 中非空集合，$\boldsymbol{d}$ 是非零向量，则 $\boldsymbol{d}$ 是 $\Omega$ 的方向的充要条件是 $\boldsymbol{d} \geq \boldsymbol{0}$ 且 $\boldsymbol{Ad} = \boldsymbol{0}$.
:::

::: theorem 1.28
设 $\Omega = \{ \boldsymbol{x} : \boldsymbol{Ax} = \boldsymbol{b}, \space \boldsymbol{x} \geq \boldsymbol{0} \}$ 为 $\mathbb{R}^n$ 中非空多面集，则：

1. $\Omega$ 的极点集非空且有限，记为 $\boldsymbol{x}_1, \space \boldsymbol{x}_2, \space \dots, \space \boldsymbol{x}_k$；
2. 极方向集合为空集的充要条件是 $\Omega$ 有界；若 $\Omega$ 无界，则存在有限个极方向 $\boldsymbol{d}_1, \space \boldsymbol{d}_2, \space\dots, \space \boldsymbol{d}_l$；
3. $\boldsymbol{x} \in \Omega$ 的充要条件是 $\boldsymbol{x} = \sum\limits_{i = 1}^{k} \lambda_i \boldsymbol{x}_i + \sum\limits_{j = 1}^{l} \mu_j \boldsymbol{d}_j$，其中 $\sum\limits_{i = 1}^{k} \lambda_i = 1, \space \lambda_i \geq 0, \space \mu_j \geq 0\space (i = 1, 2, \dots, k, \space j = 1, 2, \dots, l)$.
:::

::: remark
$\text{Thm 1.29}$ 给出了约束问题的可行方向，$\text{Thm 1.30}$ 给出了迭代算法的基本原理.
:::

### 3.9 梯度 Lipschitz 连续（$L$-光滑）

::: definition 1.29 梯度 Lipschitz 连续、$L$-光滑
设 $f: \mathbb{R}^n \rightarrow \mathbb{R}$ 可微，若存在 $L > 0$，对任意 $\boldsymbol{x}, \space \boldsymbol{y} \in \mathbb{R}^n$，有：
$$
\begin{equation}
\parallel \nabla f(\boldsymbol{x}) - \nabla f(\boldsymbol{y}) \parallel_2 \leq L \parallel \boldsymbol{x} - \boldsymbol{y} \parallel_2,
\end{equation}
$$
则称 $f$ 是**梯度 Lipschitz 连续**的、**$L$-光滑**的，$L$ 为 Lipschitz 常数.
:::

::: remark
若 $f$ 是 $L$-光滑的，则 $f$ 的梯度变化可以被自变量的变化控制.
:::

::: theorem 1.30 二次上界
设 $f: \mathbb{R}^n \rightarrow \mathbb{R}$ 是 $L$-光滑函数， 则函数 $f$ 有二次上界：
$$
\begin{equation}
f(\boldsymbol{x} + \boldsymbol{h}) \leq f(\boldsymbol{x}) + \boldsymbol{h}^{\mathrm{T}} \nabla f(\boldsymbol{x}) + \frac{L}{2} \parallel \boldsymbol{h} \parallel_2^2.
\end{equation}
$$
:::
::: remark
若 $f$ 是 $L$-光滑的，则 $f$ 的变化可以被一个二次函数控制.
:::

::: corollary 1.31
设 $f: \mathbb{R}^n \rightarrow \mathbb{R}$ 是 $L$-光滑函数， 且存在一个全局极小值点 $\boldsymbol{x}^*$，则对任意 $\boldsymbol{x} \in \mathbb{R}^n$，有：
$$
\begin{equation}
\frac{1}{2L} \parallel \nabla f(\boldsymbol{x}) \parallel_2 \leq f(\boldsymbol{x}) - f(\boldsymbol{x}^*).
\end{equation}
$$
:::

### 3.11 凸函数与强凸函数

::: definition 1.32 （严格）凸函数
设 $\Omega \subset \mathbb{R}^n$ 为非空凸集，$f: \Omega \rightarrow \mathbb{R}$. 若对任意的 $\boldsymbol{x}_1, \space \boldsymbol{x}_2 \in \Omega$ 及每个 $\lambda \in (0, 1)$，都有：
$$
\begin{equation}
f(\lambda \boldsymbol{x}_1 + (1 - \lambda)\boldsymbol{x}_2) \leq \lambda f(\boldsymbol{x}_1) + (1 - \lambda) f(\boldsymbol{x}_2),
\end{equation}
$$
则称 $f$ 是 $\Omega$ 上的**下凸函数**，$-f$ 称为 $\Omega$ 上的**上凸函数**. 若不等号严格成立，则分别称为**严格下凸函数**和**严格上凸函数**.
:::

::: theorem 1.33
若 $f_1, \space f_2, \space \dots, \space f_k$ 是定义在非空凸集 $\Omega \subset \mathbb{R}^n$ 上的下凸函数，实数 $\lambda_1, \space \lambda_2, \space \dots, \space \lambda_k \geq 0$，则 $\sum\limits_{i = 1}^{k} \lambda_i f_i$ 是下凸函数.
:::

::: theorem 1.34
设 $\Omega \subset \mathbb{R}^n$ 为非空凸集，$f: \Omega \rightarrow \mathbb{R}$ 是凸函数，$\alpha \in \mathbb{R}$. 则 $\Omega_\alpha = \{ \boldsymbol{x} \in \Omega : f(\boldsymbol{x}) \leq \alpha \}$ 是凸集.
:::

::: theorem 1.35
设 $\Omega \subset \mathbb{R}^n$ 为非空凸集，$f: \Omega \rightarrow \mathbb{R}$. 则 $f$ 是一个凸函数当且仅当 $\mathrm{epi} f$ 是凸集.
:::

::: remark
$\mathrm{epi} f = \{ (\boldsymbol{x}, \space y) : y \geq f(\boldsymbol{x}) \}$ 称为 $f$ 的**上图**，同理定义 $f$ 的**下图**为 $\mathrm{hyp} f = \{ (\boldsymbol{x}, \space y) : y \leq f(\boldsymbol{x}) \}$.
:::

::: theorem 1.36
设 $\Omega \subset \mathbb{R}^n$ 为非空凸集，$f: \Omega \rightarrow \mathbb{R}$ 是凸函数. 则 $f$ 在 $\Omega$ 上的局部极小值点是全局极小值点，且极小值点的集合为凸集.
:::

::: theorem 1.37
设 $\Omega \subset \mathbb{R}^n$ 为非空凸集，$f: \Omega \rightarrow \mathbb{R}$. 则 $f$ 是 $\Omega$ 的凸函数的充要条件是对任意的 $\boldsymbol{x} \in \Omega$，方向 $\boldsymbol{v} \in \mathbb{R}^n$， 记 $T = \{t : \boldsymbol{x} + t\boldsymbol{v} \in \Omega\}$，则 $g(t) = f(\boldsymbol{x} + t\boldsymbol{v})$ 是 $T$ 上的凸函数.
:::

::: remark
这表明，对于多元凸函数，其从任意点出发沿任意方向切割该函数，得到的边缘是一元凸函数.
:::

::: theorem 1.38
设 $\Omega \subset \mathbb{R}^n$ 为非空开凸集，$f: \Omega \rightarrow \mathbb{R}$ 可微，则 $f$ 在 $\Omega$ 上为凸函数的充要条件是对任意 $\boldsymbol{x}_1, \space \boldsymbol{x}_2 \in \Omega$，有：
$$
\begin{equation}
f(\boldsymbol{x}_2) \geq f(\boldsymbol{x}_1) + \left( \boldsymbol{x}_2 - \boldsymbol{x}_1 \right)^{\mathrm{T}} \nabla f(\boldsymbol{x}_1).
\end{equation}
$$
$f$ 在 $\Omega$ 上为严格凸函数的充要条件是对任意互不相同的 $\boldsymbol{x}_1, \space \boldsymbol{x}_2 \in \Omega$，有：
$$
\begin{equation}
f(\boldsymbol{x}_2) > f(\boldsymbol{x}_1) + \left( \boldsymbol{x}_2 - \boldsymbol{x}_1 \right)^{\mathrm{T}} \nabla f(\boldsymbol{x}_1).
\end{equation}
$$
:::
::: definition 1.39 强凸函数
设 $\Omega \subset \mathbb{R}^n$ 为非空凸集，$f: \Omega \rightarrow \mathbb{R}$. 若存在常数 $m$ 使得 $g(\boldsymbol{x}) = f(\boldsymbol{x}) - \frac{m}{2} \parallel \boldsymbol{x} \parallel^2$ 为凸函数，则称 $f$ 为 $\Omega$ 上的 **$m$-强凸函数**，$m$ 为**强凸参数**.
:::

::: definition 1.39' 强凸函数等价定义
设 $\Omega \subset \mathbb{R}^n$ 为非空凸集，$f: \Omega \rightarrow \mathbb{R}$. 若存在常数 $m$ 使得对任意的 $\boldsymbol{x}_1, \space \boldsymbol{x}_2 \in \Omega$ 及每个 $\lambda \in (0, 1)$，都有：
$$
\begin{equation}
f(\lambda \boldsymbol{x}_1 + (1 - \lambda)\boldsymbol{x}_2) \leq \lambda f(\boldsymbol{x}_1) + (1 - \lambda) f(\boldsymbol{x}_2) - \frac{m}{2} \lambda (1 - \lambda) \parallel \boldsymbol{x} - \boldsymbol{y} \parallel^2,
\end{equation}
$$
则称 $f$ 为 $\Omega$ 上的 **$m$-强凸函数**.
:::

::: theorem 1.40
设 $\Omega \subset \mathbb{R}^n$ 为非空凸集，$f: \Omega \rightarrow \mathbb{R}$ 是凸函数且存在最小值，则 $f$ 在 $\Omega$ 上的最小值点唯一.
:::

## 附录：证明

::: theorem 1.5 范数的连续性
对于 $\forall \boldsymbol{x} \in \mathbb{R}^n$，$\boldsymbol{x} = \sum\limits_{i = 1}^{n} x_i \boldsymbol{e}_i$，记 $M = \max\limits_{1 \leq i \leq n} \parallel \boldsymbol{e}_i \parallel$，对 $\forall \varepsilon > 0$，$\exist \space \delta = \frac{\varepsilon}{2nM}$，使得 $\forall \parallel \boldsymbol{y} - \boldsymbol{x} \parallel < \delta$，成立：
$$
\begin{align}
\lvert \parallel \boldsymbol{x} \parallel - \parallel \boldsymbol{y} \parallel \rvert &\leq \parallel \boldsymbol{x} - \boldsymbol{y} \parallel = \parallel \sum\limits_{i=1}^{n} (x_i - y_i) \boldsymbol{e}_i \parallel \nonumber \\
&\leq \sum\limits_{i=1}^{n} \lvert x_i - y_i \rvert \parallel \boldsymbol{e}_i \parallel \leq M \sum\limits_{i=1}^{n}\lvert x_i - y_i\rvert \leq nM \delta < \varepsilon.
\end{align}
$$
因此，范数 $\parallel \cdot \parallel$ 是 $\mathbb{R}^n$ 上连续函数. $\square$ 
:::

::: theorem 1.6 范数的等价性
只需证 $\mathbb{R}^n$ 上任意范数 $\parallel \cdot \parallel^\prime$ 与 $\parallel \cdot \parallel_2$ 等价.

易知 $\parallel \cdot \parallel^\prime$ 在 $\mathbb{R}^n$ 上连续，考虑 $\mathbb{R}^n$ 上有界闭集 $\mathcal{D} = \{\boldsymbol{y} \in \mathbb{R}^n : \space  \parallel \boldsymbol{y} \parallel_2 = 1 \}$，$\parallel \cdot \parallel^\prime$ 在 $\mathcal{D}$ 上有最大值 $M$ 和最小值 $m$，再由 $\parallel \cdot \parallel^\prime$ 的正定性知 $m > 0$，即：
$$
\begin{equation}
0 < m \leq \parallel \boldsymbol{y} \parallel^\prime \leq M, \space \forall \boldsymbol{y} \in \mathcal{D}.
\end{equation}
$$
对于 $\forall \boldsymbol{x} \in \mathbb{R}^n$，$\frac{1}{\parallel \boldsymbol{x} \parallel_2} \boldsymbol{x} \in \mathcal{D}$，因而：
$$
\begin{align}
0 < m \leq \parallel \frac{1}{\parallel \boldsymbol{x} \parallel_2} \boldsymbol{x}\parallel^\prime& = \frac{1}{\parallel \boldsymbol{x} \parallel_2} \parallel \boldsymbol{x} \parallel^\prime \leq M, \space \forall x \in \mathbb{R}^n, \\
\text{i.e. } \space m\parallel \boldsymbol{x} \parallel_2 &\leq \parallel \boldsymbol{x} \parallel^\prime \leq M \parallel \boldsymbol{x} \parallel_2.
\end{align}
$$
从而 $\parallel \cdot \parallel^\prime$ 与 $\parallel \cdot \parallel_2$ 等价. $\square$ 
:::

::: theorem 1.7
设 $\parallel \cdot \parallel^\prime$ 是 $\mathbb{R}^n$ 上任意范数，则 $\exist \space m, \space M \in \mathbb{R}$，使得 $m\parallel \boldsymbol{x} \parallel_1 \leq \parallel \boldsymbol{x} \parallel' \leq M\parallel \boldsymbol{x} \parallel_1$，从而有：
$$
\begin{align}
& \parallel \boldsymbol{x}_k - \boldsymbol{x} \parallel \leq M\parallel \boldsymbol{x}_k - \boldsymbol{x} \parallel_1 = M(|x_i^{(k)} - x_i| + \dots + |x_i^{(k)} - x_i|), \\
& \parallel \boldsymbol{x}_k - \boldsymbol{x} \parallel \geq m\parallel \boldsymbol{x}_k - \boldsymbol{x} \parallel_1 = m(|x_i^{(k)} - x_i| + \dots + |x_i^{(k)} - x_i|) \geq m\lvert x_i^{(k)} - x_i \rvert, \space \forall i = 1, \dots, n.
\end{align}
$$
于是 $\lim\limits_{k \rightarrow \infty} \parallel \boldsymbol{x}_k - \boldsymbol{x} \parallel = 0 \space \Leftrightarrow \lim\limits_{k \rightarrow \infty} \lvert x_i^{(k)} - x_i \rvert = 0, \space \forall i = 1, \dots, n$. $\square$ 
:::

::: theorem 1.11 相容范数存在性
对于给定的向量范数 $\parallel \cdot \parallel_v$，从属于该向量范数的矩阵范数为：
$$
\begin{equation}
\parallel \boldsymbol{A} \parallel_M = \max\limits_{\parallel \boldsymbol{x} \parallel_v = 1} \parallel \boldsymbol{Ax} \parallel_v,
\end{equation}
$$
下证 $\parallel \cdot \parallel_M$ 是矩阵范数.

（1）存在性：$\mathcal{D} = \{\boldsymbol{x} \in \mathbb{R}^n : \parallel \boldsymbol{x} \parallel_v = 1\}$ 是 $\mathbb{R}^n$ 上有界闭集，$\parallel \cdot \parallel_v$ 是 $\mathbb{R}^n$ 上连续函数，因此 $\exist \space \boldsymbol{x}_0 \in \mathcal{D}$，使得：
$$
\begin{equation}
\parallel \boldsymbol{Ax}_0 \parallel_v = \max\limits_{\parallel \boldsymbol{x} \parallel_v = 1} \parallel \boldsymbol{Ax} \parallel_v,
\end{equation}
$$
这表明该定义是有意义的.

（2）与向量范数相容：$\forall \boldsymbol{x} \in \mathbb{R}^n \space (x \not= 0)$，有：
$$
\begin{equation}
\frac{\parallel \boldsymbol{Ax} \parallel_v}{\parallel \boldsymbol{x} \parallel_v} = \parallel \boldsymbol{A} \frac{\boldsymbol{x}}{\parallel \boldsymbol{x} \parallel_v}\parallel_v \leq \parallel \boldsymbol{A} \parallel_M,
\end{equation}
$$
从而有
$$
\begin{equation}
\parallel \boldsymbol{Ax} \parallel_v \leq \parallel \boldsymbol{A} \parallel_M \parallel \boldsymbol{x} \parallel_v, \space \forall x \in \mathbb{R}^n.
\end{equation}
$$
（3）正定性：设 $\boldsymbol{A} \not= 0$，不妨设 $\boldsymbol{A}$ 第 $i$ 列非零，记 $\boldsymbol{e}_i$ 表示第 $i$ 个分量为 $1$，其余分量为 $0$ 的向量，则 $\boldsymbol{Ae}_i \not= 0$，从而有：
$$
\begin{equation}
0 < \parallel \boldsymbol{Ae}_i \parallel_v \leq \parallel \boldsymbol{A} \parallel_M \parallel \boldsymbol{e}_i \parallel_v,
\end{equation}
$$
即 $\parallel \boldsymbol{A} \parallel_M > 0$.

（4）齐次性：$\forall \alpha \in \mathbb{R}$，有：
$$
\begin{equation}
\parallel \alpha \boldsymbol{A} \parallel_M = \max\limits_{\parallel \boldsymbol{x} \parallel_v = 1} \parallel \alpha \boldsymbol{Ax} \parallel_v = \lvert \alpha \rvert \max\limits_{\parallel \boldsymbol{x} \parallel_v = 1} \parallel \boldsymbol{Ax} \parallel_v = \lvert \alpha \rvert \parallel \boldsymbol{A} \parallel_M.
\end{equation}
$$
（5）三角不等式：设 $\boldsymbol{x}_0$ 满足 $\parallel \boldsymbol{x}_0 \parallel_v = 1$，且 $\parallel (\boldsymbol{A} + \boldsymbol{B}) \boldsymbol{x}_0 \parallel_v = \parallel \boldsymbol{A} + \boldsymbol{B}\parallel_M$，则：
$$
\begin{align}
\parallel \boldsymbol{A} + \boldsymbol{B}\parallel_M &= \parallel (\boldsymbol{A} + \boldsymbol{B}) \boldsymbol{x}_0 \parallel_v \leq \parallel \boldsymbol{Ax}_0 \parallel_v + \parallel \boldsymbol{Bx}_0 \parallel_v \nonumber \\ 
&\leq \parallel \boldsymbol{A} \parallel_M \parallel \boldsymbol{x}_0 \parallel_v + \parallel \boldsymbol{B} \parallel_M \parallel \boldsymbol{x}_0 \parallel_v = \parallel \boldsymbol{A} \parallel_M + \parallel \boldsymbol{B} \parallel_M.
\end{align}
$$
（6）相容性：设 $\boldsymbol{x}_0$ 满足 $\parallel \boldsymbol{x}_0 \parallel_v = 1$，且 $\parallel \boldsymbol{ABx}_0 \parallel_v = \parallel \boldsymbol{AB} \parallel_M$，则：
$$
\begin{align}
\parallel \boldsymbol{AB} \parallel_M &= \parallel \boldsymbol{ABx}_0 \parallel_v \leq \parallel \boldsymbol{A} \parallel_M \parallel \boldsymbol{Bx}_0 \parallel_v \nonumber \\
&\leq \parallel \boldsymbol{A} \parallel_M \parallel \boldsymbol{B} \parallel_M \parallel \boldsymbol{x}_0 \parallel_v = \parallel \boldsymbol{A} \parallel_M \parallel \boldsymbol{B} \parallel_M.
\end{align}
$$
综上，$\parallel \cdot \parallel_M$ 是矩阵范数，且与向量范数 $\parallel \cdot \parallel_v$ 相容. $\square$ 
:::

::: theorem 1.18 方向导数存在性
不妨设 $\boldsymbol{d} = (d_1, \space d_2, \space \dots, \space d_n)$ 是单位向量，对 $\boldsymbol{x}_0 = \left( x_1^{(0)}, \space x_2^{(0)}, \space \dots, \space x_n^{(0)} \right)$，有：
$$
\begin{align}
 \frac{\partial}{\partial \boldsymbol{d}} f(\boldsymbol{x}_0) &= \lim\limits_{h \rightarrow 0^+} \frac{1}{h} \left[ f\left( x_1^{(0)} + hd_1, \space x_2^{(0)} + hd_2, \space \dots, \space x_n^{(0)} + hd_n \right) - f\left( x_1^{(0)}, \space x_2^{(0)}, \space \dots, \space x_n^{(0)} \right) \right] \nonumber \\
&= \lim\limits_{h \rightarrow 0^+} \frac{1}{h} \left[ \sum\limits_{i = 1}^{n} \frac{\partial}{\partial x_i} f\left( x_i^{(0)} \right) hd_i + o(h) \right] \nonumber \\
&= \sum\limits_{i = 1}^{n} \frac{\partial}{\partial x_i} f\left( x_i^{(0)} \right) d_i \nonumber \\
&= \nabla f(\boldsymbol{x}_0)^{\mathrm{T}} \boldsymbol{d}.
\end{align}
$$
对一般的 $\boldsymbol{d}$，只需对 $\boldsymbol{d}$ 进行归一化：
$$
\begin{equation}
\frac{\partial f}{\partial \boldsymbol{d}}(\boldsymbol{x}) = \frac{1}{\parallel \boldsymbol{d} \parallel_2} \nabla f(\boldsymbol{x})^{\mathrm{T}} \boldsymbol{d}. \space \square
\end{equation}
$$
:::
::: theorem 1.19 多元函数 Taylor 展开
设 $\boldsymbol{x}_0 = \left( x_1^{(0)}, \space x_2^{(0)}, \space \dots, \space x_n^{(0)} \right)$ 及 $\boldsymbol{h} = (h_1, \space h_2, \space \dots, \space h_n)$，构造辅助函数：
$$
\begin{equation}
\varphi(t) = f(\boldsymbol{x}_0 + t\boldsymbol{h}) \in C^{k + 1},
\end{equation}
$$
由一元 Taylor 展开：
$$
\begin{equation}
\varphi(t) = \sum\limits_{k = 0}^{n} \frac{1}{k!} \varphi^{(k)}(0) t^k + \frac{1}{(k + 1)!} \varphi^{(k + 1)}(\theta t) t^{k + 1}
\end{equation}
$$
根据链式法则，得：
$$
\begin{align}
\varphi'(t) &= \sum\limits_{i = 1}^{n} \frac{\partial}{\partial x_i} \frac{\mathrm{d} x_i}{\mathrm{d}t}
 f(\boldsymbol{x}_0 + t\boldsymbol{h}) \nonumber \\
 &= \sum\limits_{i = 1}^{n} h_i \cdot\frac{\partial}{\partial x_i} 
 f(\boldsymbol{x}_0 + t\boldsymbol{h}) \nonumber \\
 &= \left( \boldsymbol{h}^{\mathrm{T}} \nabla \right) f(\boldsymbol{x}_0 + t\boldsymbol{h}).
 \end{align}
$$
进一步地，我们得到：
$$
\begin{equation}
\varphi^{(k)} (t) = \left( \boldsymbol{h}^{\mathrm{T}} \nabla \right)^k f(\boldsymbol{x}_0 + t\boldsymbol{h}).
\end{equation}
$$
令 $t = 1$，带入上式，得：
$$
\begin{equation}
f(\boldsymbol{x} + \boldsymbol{h}) = \sum\limits_{i = 0}^{k} \frac{1}{k!} \left( \boldsymbol{h}^{\mathrm{T}} \nabla \right)^k f(\boldsymbol{x}) + R_k.
\end{equation}
$$
其中 $R_k = \frac{1}{(k + 1)!} \left( \boldsymbol{h}^{\mathrm{T}} \nabla \right)^{k + 1} f(\boldsymbol{x} + \theta \boldsymbol{h})$，$\theta \in (0, 1)$. 若将条件减弱至 $f \in C^k$，则 $R_k$ 变为 $o(\parallel \boldsymbol{h} \parallel_2^k)$. $\square$ 
:::

::: theorem 1.22 凸集的性质
只需注意到原集合中凸组合经变换后仍是凸组合即证. $\square$ 
:::

::: theorem 1.27
$(\Rightarrow)$ 若 $\boldsymbol{d}$ 是 $\Omega$ 的方向，则任意 $\boldsymbol{x} \in \Omega$ 及 $\lambda \geq 0$，成立 $\boldsymbol{x} + \lambda \boldsymbol{d} \in \Omega$. 从而有 $\boldsymbol{A}(\boldsymbol{x} + \lambda \boldsymbol{d}) = \boldsymbol{b}$ 且 $\boldsymbol{x} + \lambda \boldsymbol{d} \geq \boldsymbol{0}$. 对前一个式子在等式两边同时减去 $\boldsymbol{Ax}$，得：$\lambda \boldsymbol{Ad} = 0$ 对任意 $\lambda \geq 0$ 成立，故 $\boldsymbol{Ad} = 0$；对后一个式子用反证法，若存在 $\boldsymbol{d}$ 的某个分量 $d_i < 0$，则当 $\lambda$ 充分大时，$\boldsymbol{x} + \lambda \boldsymbol{d}$ 对应的分量 $x_i + \lambda d_i < 0$，与 $\boldsymbol{x} + \lambda \boldsymbol{d} \geq \boldsymbol{0}$ 矛盾.

$(\Leftarrow)$ 若 $\boldsymbol{d} \geq \boldsymbol{0}$ 且 $\boldsymbol{Ad} = 0$，则对任意 $\lambda \geq 0$，成立 $\boldsymbol{A}(\boldsymbol{x} + \lambda \boldsymbol{d}) = \boldsymbol{b}$ 和 $\boldsymbol{x} + \lambda \boldsymbol{d} \geq \boldsymbol{0}$，故 $\boldsymbol{x} + \lambda \boldsymbol{d} \in \Omega$，从而 $\boldsymbol{d}$ 是 $\Omega$ 的方向. $\square$ 
:::

::: theorem 1.28

:::

::: theorem 1.30 二次上界
构造辅助函数 $\varphi(t) = f(\boldsymbol{x} + t\boldsymbol{h})$，有：
$$
\begin{align}
f(\boldsymbol{x} + \boldsymbol{h}) = \varphi(1) &= \varphi(0) + \int_{[0, 1]} \varphi'(t) \mathrm{d}t \nonumber \\
&= \varphi(0) + \varphi'(0) + \int_{[0, 1]} \left[ \varphi'(t) - \varphi'(0) \right] \mathrm{d}t.
\end{align}
$$
注意到 $\varphi(t) = \boldsymbol{h}^{\mathrm{T}} \nabla f(\boldsymbol{x} + t\boldsymbol{h})$，有：
$$
\begin{align}
f(\boldsymbol{x} + \boldsymbol{h}) - f(\boldsymbol{x}) - \boldsymbol{h}^{\mathrm{T}} \nabla f(\boldsymbol{x}) &= \int_{[0, 1]} \boldsymbol{h}^{\mathrm{T}} \left[ \nabla f(\boldsymbol{x} + t\boldsymbol{h}) - \nabla f(\boldsymbol{x}) \right] \mathrm{d}t \nonumber \\
&\leq \int_{[0, 1]} \parallel \boldsymbol{h} \parallel_2 \cdot \parallel \nabla f(\boldsymbol{x} + t\boldsymbol{h}) - \nabla f(\boldsymbol{x}) \parallel_2 \mathrm{d}t \nonumber \\
&\leq \parallel \boldsymbol{h} \parallel_2^2 \int_{[0, 1]} Lt \mathrm{d}t \nonumber \\
&= \frac{L}{2} \parallel \boldsymbol{h} \parallel_2^2
\end{align}
$$
整理得：
$$
\begin{equation}
f(\boldsymbol{x} + \boldsymbol{h}) \leq f(\boldsymbol{x}) + \boldsymbol{h}^{\mathrm{T}} \nabla f(\boldsymbol{x}) + \frac{L}{2} \parallel \boldsymbol{h} \parallel_2^2.
\end{equation}
$$
:::
::: corollary 1.31
只需注意到：
$$
\begin{align}
f(\boldsymbol{x}^*) &= \min\limits_{\boldsymbol{x}} f(\boldsymbol{x}) \nonumber \\
&\leq \min\limits_{\boldsymbol{x}} \left[ f(\boldsymbol{y}) + (\boldsymbol{x} - \boldsymbol{y})^{\mathrm{T}} \nabla f(\boldsymbol{y}) + \frac{L}{2} \parallel \boldsymbol{x} - \boldsymbol{y} \parallel_2^2 \right] \nonumber \\
&= f(\boldsymbol{y}) + \min\limits_{\parallel \boldsymbol{z} \parallel = 1} \min\limits_{t \geq 0} \left[ \boldsymbol{z}^{\mathrm{T}} \nabla f(\boldsymbol{y})t + \frac{L}{2} \parallel \boldsymbol{z} \parallel_2^2 t^2 \right] \nonumber \\
&= f(\boldsymbol{y}) + \min\limits_{\parallel \boldsymbol{z} \parallel = 1} \left( -\frac{\left[ \boldsymbol{z}^{\mathrm{T}} \nabla f(\boldsymbol{y}) \right]^2}{2L} \right) \nonumber \\
&= f(\boldsymbol{y}) - \frac{1}{2L} \parallel \nabla f(\boldsymbol{y}) \parallel_2^2.
\end{align}
$$
整理可得原式. $\square$ 
:::

::: theorem 1.33
根据定义验证即可. $\square$
:::

::: theorem 1.34
不妨设 $\Omega_{\alpha} \not= \emptyset$，$\forall \boldsymbol{x}_1, \space \boldsymbol{x}_2 \in \Omega_{\alpha}$ 及 $\forall \lambda \in (0, 1)$，有：
$$
\begin{equation}
f(\lambda \boldsymbol{x}_1 + (1 - \lambda)\boldsymbol{x}_2) \leq \lambda f(\boldsymbol{x}_1) + (1 - \lambda) f(\boldsymbol{x}_2) \leq \alpha
\end{equation}
$$
故 $\lambda \boldsymbol{x}_1 + (1 - \lambda)\boldsymbol{x}_2 \in \Omega_{\alpha}$. $\square$ 
:::

::: theorem 1.35
对任意 $(\boldsymbol{x}_i, \space y_i) \in \mathrm{eip} f$，成立 $f(\boldsymbol{x}_i) \leq y_i, \space i = 1, \space 2$. $\mathrm{eip} f$ 是凸集等价于对 $\forall \lambda \in (0, 1)$，有：
$$
\begin{equation}
(\lambda \boldsymbol{x}_1 + (1 - \lambda) \boldsymbol{x}_2, \space \lambda y_1 + (1 - \lambda) y_2) \in \mathrm{eip} f.
\end{equation}
$$
这等价于：
$$
\begin{equation}
f(\lambda \boldsymbol{x}_1 + (1 - \lambda)\boldsymbol{x}_2) \leq \lambda y_1 + (1 - \lambda) y_2.
\end{equation}
$$
注意到凸集的定义及 $f(\boldsymbol{x}_i) \leq y_i, \space i = 1, \space 2$，上述不等式恒成立. $\square$ 
:::

::: theorem 1.36
设 $\boldsymbol{x}^*$ 是 $f$ 的一个局部最小值点，则存在 $\boldsymbol{x}^*$ 的一个邻域，任意领域中点 $\boldsymbol{x}$ 满足 $f(\boldsymbol{x}) \geq f(\boldsymbol{x}^*)$. 任意 $\boldsymbol{y} \in \Omega$，取 $\lambda$ 充分小，使 $\lambda \boldsymbol{x}^* + (1 - \lambda) \boldsymbol{y}$ 进入该邻域，有：
$$
\begin{equation}
f(\boldsymbol{x}^*) \leq f(\lambda \boldsymbol{x}^* + (1 - \lambda) \boldsymbol{y}) \leq \lambda f(\boldsymbol{x}^*) + (1 - \lambda) f(\boldsymbol{y}),
\end{equation}
$$
两边同时减去 $\lambda f(\boldsymbol{x}^*)$，再同时除以 $(1 - \lambda)$，得到 $f(\boldsymbol{x}^*) \leq f(\boldsymbol{y})$. 由 $\boldsymbol{y}$ 任意性知 $\boldsymbol{x}^*$ 是全局极小值点. $\square$ 
:::

::: theorem 1.37

:::

::: theorem 1.38

:::

::: theorem 1.39

:::
