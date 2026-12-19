# 奇异值分解与 Moore-Penrose 广义逆

## 一、奇异值与奇异向量

### 1.1 从特征值到奇异值

在线性代数中，我们有特征值和特征向量的概念（仅在实数域内讨论）：

::: definition 1 特征值与特征向量

对于方阵 $\boldsymbol{B} \in \mathbb{R}^{n \times n}$，若存在实数 $\lambda$ 与非零向量 $\boldsymbol{v} \in \mathbb{R}^n$，使得：
$$
\begin{align}
\boldsymbol{Bv} = \lambda \boldsymbol{v},
\end{align}
$$

则称 $\lambda$ 为矩阵 $\boldsymbol{B}$ 的一个**特征值**；称 $\boldsymbol{v}$ 为矩阵 $\boldsymbol{B}$ 的从属于 $\lambda$ 的一个**特征向量**。

:::

::: remark

有关特征值与特征向量的内容此处不再赘述，一般的线性代数 / 高等代数教材中均有体现。

:::

::: remark

记矩阵 $\boldsymbol{A} \in \mathbb{R}^{m \times n}$ 所对应的线性变换为 $\mathscr{A}$，满足：
$$
\begin{align}
\mathscr{A} : \mathbb{R}^n \to \mathbb{R}^m, \qquad \boldsymbol{x} \mapsto \boldsymbol{Ax}, \qquad \boldsymbol{x} \in \mathbb{R}^n.
\end{align}
$$
若无特殊说明，下文将用同一大写字母的粗体和花体表示矩阵和矩阵对应的线性变换，两者在本文语境中可以相互替代。

:::

从几何角度来看，当 $m = n$ 时，特征值与特征向量描述了线性变换 $\mathscr{A}$ 在某些特殊方向上的性质：在特征向量方向上，线性变换 $\mathscr{A}$ 退化为数乘变换（伸缩变换），且特征值是其数乘因子。一个自然的问题是：能否通过选取一组适当的基，将整个线性变换转化为一系列数乘变换之和？

对于一般线性变换，答案是否定的。这是因为特征值在描述一般线性变换时存在一定的局限性：

1. 特征值与特征向量仅对方阵有定义，对一般 $m \neq n$ 的线性变换无意义；
2. 即便 $m = n$，线性变换 $\mathscr{A}$ 也不一定存在 $m$ 个线性无关的特征向量，因而无法保证通过选取一组由特征向量构成的基，将整个线性变换转化为各基向量方向上的数乘变换。

因此，我们希望寻找一种更具有普适性的数学工具，用以描述任意矩阵所对应的线性变换的伸缩性质。

我们先从变换后的向量范数入手，对于 $\boldsymbol{A} \in \mathbb{R}^{m \times n}$ 和 $\boldsymbol{x} \in \mathbb{R}^n$：

$$
\begin{align}
\| \boldsymbol{Ax} \|_2^2 = (\boldsymbol{Ax})^{\mathrm{T}} (\boldsymbol{Ax}) = \boldsymbol{x}^{\mathrm{T}} \boldsymbol{A}^{\mathrm{T}} \boldsymbol{Ax}.
\end{align}
$$

这表明：矩阵 $\boldsymbol{A}$ 对向量的伸缩性质可以通过矩阵 $\boldsymbol{A}^{\mathrm{T}}\boldsymbol{A}$ 进行研究。注意到 $\boldsymbol{A}^{\mathrm{T}}\boldsymbol{A} \in \mathbb{R}^{n \times n}$ 是实对称半正定矩阵，具有 $n$ 个非负实特征值 $\lambda_1 \geq \cdots \geq \lambda_n \geq 0$（按重数计），且存在一组标准正交的特征向量 $\boldsymbol{v}_1, \dots, \boldsymbol{v}_n$。因此：

$$
\begin{align}
\| \boldsymbol{Av}_i \|_2^2
&= \boldsymbol{v}_i^{\mathrm{T}} \boldsymbol{A}^{\mathrm{T}} \boldsymbol{Av}_i \nonumber \\
&= \lambda_i \boldsymbol{v}_i^{\mathrm{T}} \boldsymbol{v}_i \nonumber \\
&= \lambda_i.
\end{align}
$$

从而：

$$
\begin{align}
\| \boldsymbol{Av}_i \|_2 = \sqrt{\lambda_i}.
\end{align}
$$

这启发我们利用 $\boldsymbol{A}^{\mathrm{T}}\boldsymbol{A}$ 的特征值的平方根来描述矩阵 $\boldsymbol{A}$ 的伸缩性质。

::: definition 2 奇异值

设矩阵 $\boldsymbol{A} \in \mathbb{R}^{m \times n}$，记 $p = \min \{ m, n \}$，并记 $\boldsymbol{A}^{\mathrm{T}}\boldsymbol{A}$ 的特征值为 $\lambda_1 \geq \cdots \geq \lambda_n \geq 0$。定义：

$$
\begin{align}
\sigma_i = \sqrt{\lambda_i}, \qquad i = 1, \dots, p.
\end{align}
$$

称 $\sigma_i$ 为矩阵 $\boldsymbol{A}$ 的**奇异值**（singular value）。

:::

::: remark

之所以取 $p$ 个奇异值而非 $n$ 个奇异值，主要有以下两方面考量：

- 保证 $\boldsymbol{A}$ 与 $\boldsymbol{A}^{\mathrm{T}}$ 有相同的奇异值序列；
- 便于后续奇异值分解相关推导。

:::

::: remark

上述定义保证了任意矩阵 $\boldsymbol{A} \in \mathbb{R}^{m \times n}$，均存在 $p = \min \{ m, n \}$ 个奇异值（按重数计）。

:::

### 1.2 左奇异向量与右奇异向量

特征值推广到奇异值，相应地，特征向量需要推广到奇异向量。

::: definition 3 左奇异向量与右奇异向量

设 $\sigma$ 为矩阵 $\boldsymbol{A} \in \mathbb{R}^{m \times n}$ 的一个奇异值。

- 若单位向量 $\boldsymbol{v} \in \mathbb{R}^n$ 满足：

  $$
  \begin{align}
  \boldsymbol{A}^{\mathrm{T}}\boldsymbol{Av} = \sigma^2 \boldsymbol{v},
  \end{align}
  $$

  则称 $\boldsymbol{v}$ 为从属于 $\sigma$ 的**右奇异向量**（right singular vector）。

- 若单位向量 $\boldsymbol{u} \in \mathbb{R}^m$ 满足：

  $$
  \begin{align}
  \boldsymbol{AA}^{\mathrm{T}}\boldsymbol{u} = \sigma^2 \boldsymbol{u},
  \end{align}
  $$

  则称 $\boldsymbol{u}$ 为从属于 $\sigma$ 的**左奇异向量**（left singular vector）。

:::

::: remark

右奇异向量与左奇异向量分别是矩阵 $\boldsymbol{A}^{\mathrm{T}}\boldsymbol{A}$ 与 $\boldsymbol{AA}^{\mathrm{T}}$ 的单位特征向量。

:::

### 1.3 奇异值与奇异向量之间的关系

我们先讨论左奇异向量与右奇异向量的关系：

::: theorem 1

设 $\sigma > 0$ 为矩阵 $\boldsymbol{A}$ 的一个非零奇异值，则：

- 若 $\boldsymbol{v}$ 是矩阵 $\boldsymbol{A}$ 从属于 $\sigma$ 的一个右奇异向量，则 $\boldsymbol{u} = \dfrac{1}{\sigma} \boldsymbol{Av}$ 是矩阵 $\boldsymbol{A}$ 从属于 $\sigma$ 的一个左奇异向量；
- 若 $\boldsymbol{u}$ 是矩阵 $\boldsymbol{A}$ 从属于 $\sigma$ 的一个左奇异向量，则 $\boldsymbol{v} = \dfrac{1}{\sigma} \boldsymbol{A}^{\mathrm{T}} \boldsymbol{u}$ 是矩阵 $\boldsymbol{A}$ 从属于 $\sigma$ 的一个右奇异向量。

:::

::: proof

由右奇异向量的定义可知：

$$
\begin{align}
\| \boldsymbol{u} \|_2^2 = \dfrac{1}{\sigma^2} \boldsymbol{v}^{\mathrm{T}} \boldsymbol{A}^{\mathrm{T}}\boldsymbol{Av} = \boldsymbol{v}^{\mathrm{T}}\boldsymbol{v} = 1.
\end{align}
$$

进一步地：

$$
\begin{align}
\boldsymbol{AA}^{\mathrm{T}}\boldsymbol{u} = \dfrac{1}{\sigma} \boldsymbol{A}(\boldsymbol{A}^{\mathrm{T}}\boldsymbol{Av}) = \sigma \boldsymbol{Av} = \sigma^2 \boldsymbol{u}.
\end{align}
$$

因此，$\boldsymbol{u}$ 是从属于 $\sigma$ 的左奇异向量。

类似地，给定从属于非零奇异值 $\sigma$ 的左奇异向量 $\boldsymbol{u}$，可以验证 $\boldsymbol{v} = \dfrac{1}{\sigma}\boldsymbol{A}^{\mathrm{T}}\boldsymbol{u}$ 是矩阵 $\boldsymbol{A}$ 从属于 $\sigma$ 的一个右奇异向量。$\square$

:::

给定非零奇异值 $\sigma$，我们可以选取一对相互对应的左、右奇异向量，使其满足：

$$
\begin{align}
\boldsymbol{Av} = \sigma \boldsymbol{u}, \qquad \boldsymbol{A}^{\mathrm{T}} \boldsymbol{u} = \sigma \boldsymbol{v}.
\end{align}
$$

从几何角度来看，线性变换 $\mathscr{A}$ 将单位向量 $\boldsymbol{v}$ 映射至沿 $\boldsymbol{u}$ 方向、长度为 $\sigma$ 的向量。因此，右奇异向量描述了线性变换前的特定方向，左奇异向量描述了线性变换后的对应方向，而奇异值描述了伸缩比例。

![变换示意图](src/fig_001.png)

类似地，$\boldsymbol{A}^{\mathrm{T}}$ 所对应的线性变换 $\mathscr{A}^{\mathrm{T}}$ 将单位向量 $\boldsymbol{u}$ 映射至沿 $\boldsymbol{v}$ 方向、长度为 $\sigma$ 的向量，这体现了 $\mathscr{A}$ 与 $\mathscr{A}^{\mathrm{T}}$ 之间的伴随联系。

::: definition 4 伴随变换

设 $\mathscr{A} : \mathbb{R}^n \to \mathbb{R}^m$ 为线性变换，记 $\langle \cdot, \cdot \rangle$ 为欧氏内积。若存在一个线性变换 $\mathscr{A}^* : \mathbb{R}^m \to \mathbb{R}^n$，使得对于任意 $\boldsymbol{x} \in \mathbb{R}^n$ 和 $\boldsymbol{y} \in \mathbb{R}^m$，均有：

$$
\begin{align}
\langle \mathscr{A}\boldsymbol{x}, \boldsymbol{y} \rangle
= \langle \boldsymbol{x}, \mathscr{A}^*\boldsymbol{y} \rangle,
\end{align}
$$

则称 $\mathscr{A}^*$ 为 $\mathscr{A}$ 的**伴随变换**（adjoint transformation）。

:::

::: remark

对于任意 $\boldsymbol{x} \in \mathbb{R}^n$ 和 $\boldsymbol{y} \in \mathbb{R}^m$，均有：

$$
\begin{align}
\langle \boldsymbol{Ax}, \boldsymbol{y} \rangle = \boldsymbol{x}^{\mathrm{T}}\boldsymbol{A}^{\mathrm{T}}\boldsymbol{y} = \langle \boldsymbol{x}, \boldsymbol{A}^{\mathrm{T}}\boldsymbol{y} \rangle.
\end{align}
$$

故在欧氏内积下，$\mathscr{A}^{\mathrm{T}}$ 是 $\mathscr{A}$ 的伴随变换。左、右奇异向量之间的双向对应关系，正是原变换与其伴随变换之间的关系在相应奇异向量方向上的具体体现。

:::

## 二、奇异值分解

### 2.1 奇异值分解的定义

在上一章中，我们建立了奇异值与左、右奇异向量之间的关系。对于任意非零奇异值 $\sigma_i$，可以选取一对相互对应的左、右奇异向量 $\boldsymbol{u}_i$ 与 $\boldsymbol{v}_i$，使得：

$$
\begin{align}
\boldsymbol{Av}_i = \sigma_i \boldsymbol{u}_i.
\end{align}
$$

如果能够分别选取定义域与值域中的标准正交基，使矩阵 $\boldsymbol{A}$ 所对应的线性变换在这些基之间具有上述形式，那么我们便可以通过一系列简单的数乘关系描述整个线性变换。这正是奇异值分解的基本思想。

::: definition 奇异值分解

设矩阵 $\boldsymbol{A} \in \mathbb{R}^{m \times n}$，若存在正交矩阵 $\boldsymbol{U} \in \mathbb{R}^{m \times m}$、$\boldsymbol{V} \in \mathbb{R}^{n \times n}$ 及矩阵 $\boldsymbol{\Sigma} \in \mathbb{R}^{m \times n}$，使得：

$$
\begin{align}
\boldsymbol{A} = \boldsymbol{U \Sigma V}^{\mathrm{T}},
\end{align}
$$

其中记 $p = \min \{ m, n \}$，$\boldsymbol{\Sigma}$ 的元素满足：

$$
\begin{align}
\Sigma_{ij} =
\begin{cases}
\sigma_i, & i = j \leq p, \\
0, & \text{otherwise},
\end{cases}
\qquad \sigma_1 \geq \cdots \geq \sigma_p \geq 0,
\end{align}
$$

则称上述分解为矩阵 $\boldsymbol{A}$ 的**奇异值分解**（singular value decomposition, SVD）。

其中：

- $\sigma_1, \dots, \sigma_p$ 为矩阵 $\boldsymbol{A}$ 的奇异值；
- $\boldsymbol{U} = (\boldsymbol{u}_1, \dots, \boldsymbol{u}_m)$ 称为左奇异向量矩阵；
- $\boldsymbol{V} = (\boldsymbol{v}_1, \dots, \boldsymbol{v}_n)$ 称为右奇异向量矩阵；
- $\boldsymbol{\Sigma}$ 称为奇异值矩阵。

:::

### 2.2 奇异值分解的存在性

奇异值分解与特征值分解的一个重要区别在于：任意实矩阵均存在奇异值分解。

::: theorem 奇异值分解的存在性

对于任意矩阵 $\boldsymbol{A} \in \mathbb{R}^{m \times n}$，均存在奇异值分解。

:::

::: proof

由于矩阵 $\boldsymbol{A}^{\mathrm{T}}\boldsymbol{A}$ 实对称且半正定，由实对称矩阵的谱定理可知，存在一组标准正交的特征向量 $\boldsymbol{v}_1, \dots, \boldsymbol{v}_n$，其对应的特征值满足：

$$
\begin{align}
\lambda_1 \geq \cdots \geq \lambda_r > 0
= \lambda_{r+1} = \cdots = \lambda_n,
\end{align}
$$

其中 $r$ 为正特征值的个数（按重数计）。当 $r = 0$ 时，所有特征值均为零；当 $r = n$ 时，不存在零特征值。

对于 $i = 1, \dots, r$，记：

$$
\begin{align}
\sigma_i = \sqrt{\lambda_i}, \qquad
\boldsymbol{u}_i = \dfrac{1}{\sigma_i} \boldsymbol{Av}_i.
\end{align}
$$

由第一章的讨论可知，$\boldsymbol{u}_i$ 为对应于 $\sigma_i$ 的左奇异向量。下面进一步证明 $\boldsymbol{u}_1, \dots, \boldsymbol{u}_r$ 是一组标准正交向量。

对于任意 $i, j \in \{ 1, \dots, r \}$，有：

$$
\begin{align}
\boldsymbol{u}_i^{\mathrm{T}}\boldsymbol{u}_j
&= \dfrac{1}{\sigma_i \sigma_j}
\boldsymbol{v}_i^{\mathrm{T}}
\boldsymbol{A}^{\mathrm{T}}\boldsymbol{Av}_j \nonumber \\
&= \dfrac{\sigma_j}{\sigma_i}
\boldsymbol{v}_i^{\mathrm{T}}\boldsymbol{v}_j \nonumber \\
&=
\begin{cases}
1, & i = j, \\
0, & i \neq j.
\end{cases}
\end{align}
$$

因此，$\boldsymbol{u}_1, \dots, \boldsymbol{u}_r$ 是 $\mathbb{R}^m$ 中的一组标准正交向量，从而 $r \leq m$。又因为 $r \leq n$，故 $r \leq \min \{ m, n \}$。

将这组标准正交向量扩充为 $\mathbb{R}^m$ 的一组标准正交基 $\boldsymbol{u}_1, \dots, \boldsymbol{u}_m$，并记：

$$
\begin{align}
\boldsymbol{U} = (\boldsymbol{u}_1, \dots, \boldsymbol{u}_m), \qquad
\boldsymbol{V} = (\boldsymbol{v}_1, \dots, \boldsymbol{v}_n).
\end{align}
$$

显然，$\boldsymbol{U}$ 与 $\boldsymbol{V}$ 均为正交矩阵。

对于 $i = r + 1, \dots, n$，有：

$$
\begin{align}
\|\boldsymbol{Av}_i\|_2^2
= \boldsymbol{v}_i^{\mathrm{T}}
\boldsymbol{A}^{\mathrm{T}}\boldsymbol{Av}_i
= \lambda_i
= 0.
\end{align}
$$

从而 $\boldsymbol{Av}_i = \boldsymbol{0}$。

综上，对于矩阵 $\boldsymbol{V}$ 的全部列向量，有：

$$
\begin{align}
\boldsymbol{Av}_i =
\begin{cases}
\sigma_i \boldsymbol{u}_i, & 1 \leq i \leq r, \\
\boldsymbol{0}, & r < i \leq n.
\end{cases}
\end{align}
$$

将上述等式按列排列，得：

$$
\begin{align}
\boldsymbol{AV}
&= (\boldsymbol{Av}_1, \dots, \boldsymbol{Av}_n) \nonumber \\
&= (\sigma_1 \boldsymbol{u}_1, \dots,
\sigma_r \boldsymbol{u}_r, \boldsymbol{0}, \dots, \boldsymbol{0}) \nonumber \\
&= \boldsymbol{U \Sigma},
\end{align}
$$

其中 $\boldsymbol{\Sigma}$ 为奇异值矩阵。

等式两侧同时右乘 $\boldsymbol{V}^{\mathrm{T}}$，由 $\boldsymbol{VV}^{\mathrm{T}} = \boldsymbol{I}$，得：

$$
\begin{align}
\boldsymbol{A} = \boldsymbol{U \Sigma V}^{\mathrm{T}}.
\end{align}
$$

综上，任意实矩阵均存在奇异值分解。$\square$

:::

### 2.3 奇异值分解的唯一性

尽管任意实矩阵均存在奇异值分解，但其分解结果并不一定唯一。具体而言：

- **奇异值的唯一性：**奇异值由矩阵 $\boldsymbol{A}^{\mathrm{T}}\boldsymbol{A}$ 的特征值唯一确定。因此，在规定奇异值按非增序排列的条件下，奇异值矩阵 $\boldsymbol{\Sigma}$ 是唯一的。
- **单重非零奇异值对应的奇异向量：**对应的左、右奇异向量可以同时改变符号，因此仅具有符号意义下的唯一性。
- **重非零奇异值对应的奇异向量：**可以在对应的特征子空间中重新选取标准正交基，因此不具有唯一性。
- **零特征值对应的奇异向量：**可以分别在矩阵 $\boldsymbol{A}$ 与 $\boldsymbol{A}^{\mathrm{T}}$ 的零空间中选取不同的标准正交基，因此同样不具有唯一性。

由此可见，奇异值分解中的 $\boldsymbol{\Sigma}$ 是唯一的，而 $\boldsymbol{U}$ 与 $\boldsymbol{V}$ 一般不唯一。

### 2.4 奇异值分解的几何解释

设矩阵 $\boldsymbol{A} \in \mathbb{R}^{m \times n}$ 的奇异值分解为 $\boldsymbol{A} = \boldsymbol{U \Sigma V}^{\mathrm{T}}$，则对于任意向量 $\boldsymbol{x} \in \mathbb{R}^n$，有：

$$
\begin{align}
\boldsymbol{Ax} = \boldsymbol{U \Sigma V}^{\mathrm{T}}\boldsymbol{x}.
\end{align}
$$

从几何角度来看，线性变换 $\mathscr{A}$ 可以分解为三个连续的线性变换：

1. **正交变换：**矩阵 $\boldsymbol{V}^{\mathrm{T}}$ 对输入向量施加正交变换，改变向量的方向，但不改变向量的长度；
2. **尺度变换：**矩阵 $\boldsymbol{\Sigma}$ 沿各坐标轴方向分别进行伸缩，伸缩比例由奇异值决定，同时可能改变向量空间的维度；
3. **正交变换：**矩阵 $\boldsymbol{U}$ 将变换后的向量映射至最终的输出方向，同样不改变向量的长度。

进一步地，由于 $\boldsymbol{v}_1, \dots, \boldsymbol{v}_n$ 构成 $\mathbb{R}^n$ 的一组标准正交基，对于任意 $\boldsymbol{x} \in \mathbb{R}^n$，均可将其表示为：

$$
\begin{align}
\boldsymbol{x}
= \sum\limits_{i = 1}^{n}
(\boldsymbol{v}_i^{\mathrm{T}}\boldsymbol{x}) \boldsymbol{v}_i.
\end{align}
$$

对其施加线性变换 $\mathscr{A}$，得：

$$
\begin{align}
\boldsymbol{Ax}
&= \sum\limits_{i = 1}^{n}
(\boldsymbol{v}_i^{\mathrm{T}}\boldsymbol{x}) \boldsymbol{Av}_i \nonumber \\
&= \sum\limits_{i = 1}^{r}
\sigma_i (\boldsymbol{v}_i^{\mathrm{T}}\boldsymbol{x}) \boldsymbol{u}_i,
\end{align}
$$

其中 $r$ 为非零奇异值的个数。

这说明，任意线性变换都可以通过以下方式描述：首先将输入向量沿各右奇异向量方向进行分解，再按照对应的奇异值进行伸缩，并将各分量映射至对应的左奇异向量方向，最后将其叠加。

特别地，$\mathbb{R}^n$ 中的单位球体经过线性变换 $\mathscr{A}$ 后，将形成一个可能退化的椭球体。其非零半轴的方向由左奇异向量确定，半轴的长度由对应的奇异值确定。

### 2.5 奇异值分解与特征值分解的关系

设矩阵 $\boldsymbol{A} \in \mathbb{R}^{m \times n}$ 的奇异值分解为：

$$
\begin{align}
\boldsymbol{A} = \boldsymbol{U \Sigma V}^{\mathrm{T}}.
\end{align}
$$

由 $\boldsymbol{U}^{\mathrm{T}}\boldsymbol{U} = \boldsymbol{I}$ 与 $\boldsymbol{V}^{\mathrm{T}}\boldsymbol{V} = \boldsymbol{I}$，有：

$$
\begin{align}
\boldsymbol{A}^{\mathrm{T}}\boldsymbol{A}
&= \boldsymbol{V \Sigma}^{\mathrm{T}}
\boldsymbol{U}^{\mathrm{T}}\boldsymbol{U \Sigma V}^{\mathrm{T}} \nonumber \\
&= \boldsymbol{V}
(\boldsymbol{\Sigma}^{\mathrm{T}}\boldsymbol{\Sigma})
\boldsymbol{V}^{\mathrm{T}},
\end{align}
$$

以及：

$$
\begin{align}
\boldsymbol{AA}^{\mathrm{T}}
&= \boldsymbol{U \Sigma V}^{\mathrm{T}}
\boldsymbol{V \Sigma}^{\mathrm{T}}\boldsymbol{U}^{\mathrm{T}} \nonumber \\
&= \boldsymbol{U}
(\boldsymbol{\Sigma \Sigma}^{\mathrm{T}})
\boldsymbol{U}^{\mathrm{T}}.
\end{align}
$$

上述两式分别给出了矩阵 $\boldsymbol{A}^{\mathrm{T}}\boldsymbol{A}$ 与 $\boldsymbol{AA}^{\mathrm{T}}$ 的特征值分解。

特别地，若 $\boldsymbol{A} \in \mathbb{R}^{n \times n}$ 为实对称矩阵，由谱定理可知，其具有特征值分解：

$$
\begin{align}
\boldsymbol{A} = \boldsymbol{Q \Lambda Q}^{\mathrm{T}},
\end{align}
$$

其中 $\boldsymbol{Q}$ 为正交矩阵，$\boldsymbol{\Lambda} = \operatorname{diag}(\lambda_1, \dots, \lambda_n)$，不妨令 $|\lambda_1| \geq \cdots \geq |\lambda_n|$。

记：

$$
\begin{align}
\boldsymbol{\Sigma}
= \operatorname{diag}(|\lambda_1|, \dots, |\lambda_n|),
\qquad
\boldsymbol{D} = \operatorname{diag}(d_1, \dots, d_n),
\end{align}
$$

其中：

$$
\begin{align}
d_i =
\begin{cases}
1, & \lambda_i \geq 0, \\
-1, & \lambda_i < 0.
\end{cases}
\end{align}
$$

则 $\boldsymbol{\Lambda} = \boldsymbol{D \Sigma}$，从而：

$$
\begin{align}
\boldsymbol{A}
= (\boldsymbol{QD}) \boldsymbol{\Sigma} \boldsymbol{Q}^{\mathrm{T}}.
\end{align}
$$

由于 $\boldsymbol{QD}$ 与 $\boldsymbol{Q}$ 均为正交矩阵，上式即为矩阵 $\boldsymbol{A}$ 的一个奇异值分解。

因此：

- 对于实对称矩阵，其奇异值为特征值的绝对值；
- 对于实对称半正定矩阵，由于所有特征值均非负，其特征值分解本身就是一个奇异值分解（特征值按非增序排列）。

值得注意的是，上述关于奇异值与特征值绝对值的关系并不适用于一般方阵。