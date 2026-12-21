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

则称 $\lambda$ 为矩阵 $\boldsymbol{B}$ 的一个**特征值**；称 $\boldsymbol{v}$ 为矩阵 $\boldsymbol{B}$ 的从属于 $\lambda$ 的一个**特征向量**．

:::

::: remark

有关特征值与特征向量的内容此处不再赘述，一般的线性代数 / 高等代数教材中均有体现．

:::

::: remark

记矩阵 $\boldsymbol{A} \in \mathbb{R}^{m \times n}$ 所对应的线性变换为 $\mathscr{A}$，满足：
$$
\begin{align}
\mathscr{A} : \mathbb{R}^n \to \mathbb{R}^m, \qquad \boldsymbol{x} \mapsto \boldsymbol{Ax}, \qquad \boldsymbol{x} \in \mathbb{R}^n.
\end{align}
$$
若无特殊说明，下文将用同一大写字母的粗体和花体表示矩阵和矩阵对应的线性变换，两者在本文语境中可以相互替代．

:::

从几何角度来看，当 $m = n$ 时，特征值与特征向量描述了线性变换 $\mathscr{A}$ 在某些特殊方向上的性质：在特征向量方向上，线性变换 $\mathscr{A}$ 退化为数乘变换（伸缩变换），且特征值是其数乘因子．一个自然的问题是：能否通过选取一组适当的基，将整个线性变换转化为一系列数乘变换之和？

对于一般线性变换，答案是否定的．这是因为特征值在描述一般线性变换时存在一定的局限性：

1. 特征值与特征向量仅对方阵有定义，对一般 $m \neq n$ 的线性变换无意义；
2. 即便 $m = n$，线性变换 $\mathscr{A}$ 也不一定存在 $m$ 个线性无关的特征向量，因而无法保证通过选取一组由特征向量构成的基，将整个线性变换转化为各基向量方向上的数乘变换．

因此，我们希望寻找一种更具有普适性的数学工具，用以描述任意矩阵所对应的线性变换的伸缩性质．

我们先从变换后的向量范数入手，对于 $\boldsymbol{A} \in \mathbb{R}^{m \times n}$ 和 $\boldsymbol{x} \in \mathbb{R}^n$：

$$
\begin{align}
\| \boldsymbol{Ax} \|_2^2 = (\boldsymbol{Ax})^{\mathrm{T}} (\boldsymbol{Ax}) = \boldsymbol{x}^{\mathrm{T}} \boldsymbol{A}^{\mathrm{T}} \boldsymbol{Ax}.
\end{align}
$$

这表明：矩阵 $\boldsymbol{A}$ 对向量的伸缩性质可以通过矩阵 $\boldsymbol{A}^{\mathrm{T}}\boldsymbol{A}$ 进行研究．注意到 $\boldsymbol{A}^{\mathrm{T}}\boldsymbol{A} \in \mathbb{R}^{n \times n}$ 是实对称半正定矩阵，具有 $n$ 个非负实特征值 $\lambda_1 \geq \cdots \geq \lambda_n \geq 0$（按重数计），且存在一组标准正交的特征向量 $\boldsymbol{v}_1, \dots, \boldsymbol{v}_n$．因此：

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

这启发我们利用 $\boldsymbol{A}^{\mathrm{T}}\boldsymbol{A}$ 的特征值的平方根来描述矩阵 $\boldsymbol{A}$ 的伸缩性质．

::: definition 2 奇异值

设矩阵 $\boldsymbol{A} \in \mathbb{R}^{m \times n}$，记 $p = \min \{ m, n \}$，并记 $\boldsymbol{A}^{\mathrm{T}}\boldsymbol{A}$ 的特征值为 $\lambda_1 \geq \cdots \geq \lambda_n \geq 0$．定义：

$$
\begin{align}
\sigma_i = \sqrt{\lambda_i}, \qquad i = 1, \dots, p.
\end{align}
$$

称 $\sigma_i$ 为矩阵 $\boldsymbol{A}$ 的**奇异值**（singular value）．

:::

::: remark

之所以取 $p$ 个奇异值而非 $n$ 个奇异值，主要有以下两方面考量：

- 保证 $\boldsymbol{A}$ 与 $\boldsymbol{A}^{\mathrm{T}}$ 有相同的奇异值个数（事实上它们有相同的奇异值序列）；
- 便于后续奇异值分解相关推导．

:::

::: remark

上述定义保证了任意矩阵 $\boldsymbol{A} \in \mathbb{R}^{m \times n}$，均存在 $p = \min \{ m, n \}$ 个奇异值（按重数计）．

:::

::: remark

由线性代数相关定理可知：
$$
\begin{align}
\rank(\boldsymbol{A}^{\mathrm{T}}\boldsymbol{A}) = \rank(\boldsymbol{A}) = r \leq p.
\end{align}
$$
由于 $\boldsymbol{A}^{\mathrm{T}}\boldsymbol{A}$ 是实对称半正定矩阵，故其恰有 $r$ 个正特征值与 $n-r$ 个零特征值．因此，矩阵 $\boldsymbol{A}$ 恰有 $r$ 个非零奇异值与 $p-r$ 个零奇异值．

:::

### 1.2 左奇异向量与右奇异向量

特征值推广到奇异值，相应地，特征向量需要推广到奇异向量．

::: definition 3 左奇异向量与右奇异向量

设 $\sigma$ 为矩阵 $\boldsymbol{A} \in \mathbb{R}^{m \times n}$ 的一个奇异值．

- 若单位向量 $\boldsymbol{v} \in \mathbb{R}^n$ 满足：

  $$
  \begin{align}
  \boldsymbol{A}^{\mathrm{T}}\boldsymbol{Av} = \sigma^2 \boldsymbol{v},
  \end{align}
  $$

  则称 $\boldsymbol{v}$ 为从属于 $\sigma$ 的**右奇异向量**（right singular vector）．

- 若单位向量 $\boldsymbol{u} \in \mathbb{R}^m$ 满足：

  $$
  \begin{align}
  \boldsymbol{AA}^{\mathrm{T}}\boldsymbol{u} = \sigma^2 \boldsymbol{u},
  \end{align}
  $$

  则称 $\boldsymbol{u}$ 为从属于 $\sigma$ 的**左奇异向量**（left singular vector）．

:::

::: remark

右奇异向量与左奇异向量分别是矩阵 $\boldsymbol{A}^{\mathrm{T}}\boldsymbol{A}$ 与 $\boldsymbol{AA}^{\mathrm{T}}$ 的单位特征向量．

:::

### 1.3 奇异值与奇异向量之间的关系

我们先讨论左奇异向量与右奇异向量的关系：

::: theorem 1

设 $\sigma > 0$ 为矩阵 $\boldsymbol{A}$ 的一个非零奇异值，则：

- 若 $\boldsymbol{v}$ 是矩阵 $\boldsymbol{A}$ 从属于 $\sigma$ 的一个右奇异向量，则 $\boldsymbol{u} = \dfrac{1}{\sigma} \boldsymbol{Av}$ 是矩阵 $\boldsymbol{A}$ 从属于 $\sigma$ 的一个左奇异向量；
- 若 $\boldsymbol{u}$ 是矩阵 $\boldsymbol{A}$ 从属于 $\sigma$ 的一个左奇异向量，则 $\boldsymbol{v} = \dfrac{1}{\sigma} \boldsymbol{A}^{\mathrm{T}} \boldsymbol{u}$ 是矩阵 $\boldsymbol{A}$ 从属于 $\sigma$ 的一个右奇异向量．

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

因此，$\boldsymbol{u}$ 是从属于 $\sigma$ 的左奇异向量．

类似地，给定从属于非零奇异值 $\sigma$ 的左奇异向量 $\boldsymbol{u}$，可以验证 $\boldsymbol{v} = \dfrac{1}{\sigma}\boldsymbol{A}^{\mathrm{T}}\boldsymbol{u}$ 是矩阵 $\boldsymbol{A}$ 从属于 $\sigma$ 的一个右奇异向量．$\square$

:::

给定非零奇异值 $\sigma$，我们可以选取一对相互对应的左、右奇异向量，使其满足：

$$
\begin{align}
\boldsymbol{Av} = \sigma \boldsymbol{u}, \qquad \boldsymbol{A}^{\mathrm{T}} \boldsymbol{u} = \sigma \boldsymbol{v}.
\end{align}
$$

从几何角度来看，线性变换 $\mathscr{A}$ 将单位向量 $\boldsymbol{v}$ 映射至沿 $\boldsymbol{u}$ 方向、长度为 $\sigma$ 的向量．因此，右奇异向量描述了线性变换前的特定方向，左奇异向量描述了线性变换后的对应方向，而奇异值描述了伸缩比例．

![变换示意图](src/fig_001.png)

类似地，$\boldsymbol{A}^{\mathrm{T}}$ 所对应的线性变换 $\mathscr{A}^{\mathrm{T}}$ 将单位向量 $\boldsymbol{u}$ 映射至沿 $\boldsymbol{v}$ 方向、长度为 $\sigma$ 的向量，这体现了 $\mathscr{A}$ 与 $\mathscr{A}^{\mathrm{T}}$ 之间的伴随联系．

::: definition 4 伴随变换

设 $\mathscr{A} : \mathbb{R}^n \to \mathbb{R}^m$ 为线性变换，记 $\langle \cdot, \cdot \rangle$ 为欧氏内积．若存在一个线性变换 $\mathscr{A}^* : \mathbb{R}^m \to \mathbb{R}^n$，使得对于任意 $\boldsymbol{x} \in \mathbb{R}^n$ 和 $\boldsymbol{y} \in \mathbb{R}^m$，均有：

$$
\begin{align}
\langle \mathscr{A}\boldsymbol{x}, \boldsymbol{y} \rangle
= \langle \boldsymbol{x}, \mathscr{A}^*\boldsymbol{y} \rangle,
\end{align}
$$

则称 $\mathscr{A}^*$ 为 $\mathscr{A}$ 的**伴随变换**（adjoint transformation）．

:::

::: remark

对于任意 $\boldsymbol{x} \in \mathbb{R}^n$ 和 $\boldsymbol{y} \in \mathbb{R}^m$，均有：

$$
\begin{align}
\langle \boldsymbol{Ax}, \boldsymbol{y} \rangle = \boldsymbol{x}^{\mathrm{T}}\boldsymbol{A}^{\mathrm{T}}\boldsymbol{y} = \langle \boldsymbol{x}, \boldsymbol{A}^{\mathrm{T}}\boldsymbol{y} \rangle.
\end{align}
$$

故在欧氏内积下，$\mathscr{A}^{\mathrm{T}}$ 是 $\mathscr{A}$ 的伴随变换．左、右奇异向量之间的双向对应关系，正是原变换与其伴随变换之间的关系在相应奇异向量方向上的具体体现．

:::

## 二、奇异值分解

### 2.1 奇异值分解的定义

在介绍奇异值分解前，我们先补充一些工作，帮助读者更好地理解奇异值分解．记 $\ker\mathscr{A} = \{ \boldsymbol{x} \in \mathbb{R}^n : \mathscr{A} \boldsymbol{x} = \boldsymbol{0} \}$，$\operatorname{Im}\mathscr{A} = \{ \boldsymbol{y} \in \mathbb{R}^m : \boldsymbol{y} = \mathscr{A} \boldsymbol{x}, \space \exists \boldsymbol{x} \in \mathbb{R}^n \}$；设 $\rank(\boldsymbol{A}) = r$，由线性代数相关知识可知：
$$
\begin{align}
\dim(\ker \mathscr{A}) &= n - r, \qquad \dim((\ker \mathscr{A})^{\perp}) =  r, \nonumber \\
\dim(\operatorname{Im} \mathscr{A}) &= r, \qquad \dim((\operatorname{Im} \mathscr{A})^{\perp}) =  m - r.
\end{align}
$$
此外，有如下定理：

::: theorem 2
$$
\begin{align}
\ker \mathscr{A}^{\mathrm{T}} = (\operatorname{Im} \mathscr{A})^{\perp}, \qquad \operatorname{Im} \mathscr{A}^{\mathrm{T}} = (\ker \mathscr{A})^{\perp}.
\end{align}
$$
:::

::: proof

对于任意 $\boldsymbol{y} \in \mathbb{R}^m$，由正交补空间与伴随变换的定义可知：

$$
\begin{align}
\boldsymbol{y} \in (\operatorname{Im} \mathscr{A})^{\perp}
&\iff \langle \mathscr{A}\boldsymbol{x}, \boldsymbol{y} \rangle = 0 \quad (\forall \boldsymbol{x} \in \mathbb{R}^n) \nonumber \\
&\iff \langle \boldsymbol{x}, \mathscr{A}^{\mathrm{T}}\boldsymbol{y} \rangle = 0 \quad (\forall \boldsymbol{x} \in \mathbb{R}^n) \nonumber \\
&\iff \mathscr{A}^{\mathrm{T}}\boldsymbol{y} = \boldsymbol{0} \nonumber \\
&\iff \boldsymbol{y} \in \ker \mathscr{A}^{\mathrm{T}}.
\end{align}
$$

因此：

$$
\begin{align}
\ker \mathscr{A}^{\mathrm{T}} = (\operatorname{Im} \mathscr{A})^{\perp}.
\end{align}
$$

将上述结论中的 $\mathscr{A}$ 替换为 $\mathscr{A}^{\mathrm{T}}$，注意到 $(\mathscr{A}^{\mathrm{T}})^{\mathrm{T}} = \mathscr{A}$，则有：

$$
\begin{align}
\ker \mathscr{A} = (\operatorname{Im} \mathscr{A}^{\mathrm{T}})^{\perp}.
\end{align}
$$

对等式两侧分别取正交补，由有限维空间中正交补的性质可得：

$$
\begin{align}
(\ker \mathscr{A})^{\perp} = ((\operatorname{Im} \mathscr{A}^{\mathrm{T}})^{\perp})^{\perp} = \operatorname{Im} \mathscr{A}^{\mathrm{T}}. \space \square
\end{align}
$$

:::

![四个子空间示意图](src/fig_002.svg)

上述讨论表明：对于任意 $\boldsymbol{v} \in \ker \mathscr{A}$，均有 $\mathscr{A}\boldsymbol{v} = \boldsymbol{0}$；对于任意 $\boldsymbol{u} \in (\operatorname{Im} \mathscr{A})^{\perp}$，均有 $\mathscr{A}^{\mathrm{T}}\boldsymbol{u} = \boldsymbol{0}$．这意味着，$\ker \mathscr{A}$ 与 $(\operatorname{Im} \mathscr{A})^{\perp}$ 中的向量在相应的线性变换下均映射为零向量，而 $\mathscr{A}$ 与 $\mathscr{A}^{\mathrm{T}}$ 的非零映射关系则体现在 $(\ker \mathscr{A})^{\perp}$ 与 $\operatorname{Im} \mathscr{A}$ 之间．

因此，如果能够分别选取 $(\ker \mathscr{A})^{\perp}$ 与 $\operatorname{Im} \mathscr{A}$ 的标准正交基 $\{ \boldsymbol{v}_i \}_{i = 1}^{r}$ 和 $\{ \boldsymbol{u}_i \}_{i = 1}^{r}$，使相互对应的基向量满足：
$$
\begin{align}
\boldsymbol{Av}_i = s_i \boldsymbol{u}_i, \qquad \boldsymbol{A}^{\mathrm{T}} \boldsymbol{u}_i = s_i \boldsymbol{v}_i, \qquad s_1 \geq \cdots \geq s_r > 0.
\end{align}
$$
那么我们便可以通过一系列简单的数乘关系描述 $\mathscr{A}$ 的非零映射部分．进一步地，在 $\ker \mathscr{A}$ 与 $(\operatorname{Im} \mathscr{A})^{\perp}$ 中分别任取标准正交基，补全 $\mathbb{R}^n$ 与 $\mathbb{R}^m$ 的标准正交基，即可完整描述整个线性变换．这正是奇异值分解的基本思想．

具体而言，假设满足式 $(21)$ 的两组标准正交基 $\{ \boldsymbol{v}_i \}_{i = 1}^{r}$ 和 $\{ \boldsymbol{u}_i \}_{i = 1}^{r}$ 存在，任取 $\ker \mathscr{A}$ 和 $(\operatorname{Im} \mathscr{A})^{\perp}$ 中的标准正交基 $\{ \boldsymbol{v}_i \}_{i = r + 1}^{n}$ 和 $\{ \boldsymbol{u}_i \}_{i = r + 1}^{m}$，则 $\{ \boldsymbol{v}_i \}_{i = 1}^{n}$ 和 $\{ \boldsymbol{u}_i \}_{i = 1}^{m}$ 分别构成 $\mathbb{R}^n$ 和 $\mathbb{R}^m$ 的一组标准正交基．于是对任意 $\boldsymbol{x} = \sum\limits_{i = 1}^{n} c_i \boldsymbol{v}_i \in \mathbb{R}^n$，有：
$$
\begin{align}
\mathscr{A} \boldsymbol{x}&
= \mathscr{A} \sum\limits_{i = 1}^{n} c_i \boldsymbol{v}_i \nonumber \\
&= \sum\limits_{i = 1}^{r} c_i \mathscr{A} \boldsymbol{v}_i + \sum\limits_{i = r + 1}^{n} c_i \mathscr{A} \boldsymbol{v}_i \nonumber \\
&= \sum\limits_{i = 1}^{r} c_i s_i \boldsymbol{u}_i + \boldsymbol{0} \nonumber \\
&= \sum\limits_{i = 1}^{m} d_i \boldsymbol{u}_i.
\end{align}
$$
其中：
$$
\begin{align}
d_i = \begin{cases}
c_i s_i, & i = 1, \dots, r, \\
0, & i = r + 1, \dots, m.
\end{cases}
\end{align}
$$
注意到 $\boldsymbol{A}^{\mathrm{T}} \boldsymbol{Av}_i = s_i \boldsymbol{A}^{\mathrm{T}} \boldsymbol{u}_i = s_i^2\boldsymbol{v}_i$，故 $s_i$ 是矩阵 $\boldsymbol{A}$ 的非零奇异值，记作 $\sigma_i$．另记 $\boldsymbol{c} = (c_1, \dots, c_n)^{\mathrm{T}}$ 与 $\boldsymbol{d} = (d_1, \dots, d_m)^{\mathrm{T}}$，由于 $\boldsymbol{c}$ 与 $\boldsymbol{d}$ 之间仅存在对应分量之间的数乘关系，因此可以引入一个矩形对角矩阵 $\boldsymbol{\Sigma} \in \mathbb{R}^{m \times n}$：
$$
\begin{align}
\Sigma_{ij} = \begin{cases}
\sigma_i, & i = j \leq r, \\
0, & \text{otherwise},
\end{cases} \qquad \sigma_1 \geq \cdots \geq \sigma_r > 0,
\end{align}
$$
使得 $\boldsymbol{d} = \boldsymbol{\Sigma c}$．考虑到矩阵 $\boldsymbol{A}$ 存在零奇异值 $\sigma_{r + 1} = \dots = \sigma_{p} \space (p = \min \{ m, n\})$，故对角矩阵 $\boldsymbol{\Sigma}$ 亦可写为：
$$
\begin{align}
\Sigma_{ij} = \begin{cases}
\sigma_i, & i = j \leq p, \\
0, & \text{otherwise},
\end{cases} \qquad \sigma_1 \geq \cdots \geq \sigma_p \geq 0.
\end{align}
$$
将上述两组标准正交基分别按列排列，构成正交矩阵 $\boldsymbol{V} = (\boldsymbol{v}_1, \dots, \boldsymbol{v}_n)$ 与 $\boldsymbol{U} = (\boldsymbol{u}_1, \dots, \boldsymbol{u}_m)$，则有：
$$
\begin{align}
\boldsymbol{x} = \boldsymbol{Vc}, \qquad \boldsymbol{Ax} = \boldsymbol{Ud}.
\end{align}
$$

又由于 $\boldsymbol{V}$ 为正交矩阵，故 $\boldsymbol{c} = \boldsymbol{V}^{\mathrm{T}}\boldsymbol{x}$，因此：
$$
\begin{align}
\boldsymbol{Ax} = \boldsymbol{Ud} = \boldsymbol{U\Sigma c} = \boldsymbol{U\Sigma V}^{\mathrm{T}}\boldsymbol{x}.
\end{align}
$$

由于上述等式对任意 $\boldsymbol{x} \in \mathbb{R}^n$ 均成立，因此：

$$
\begin{align}
\boldsymbol{A} = \boldsymbol{U\Sigma V}^{\mathrm{T}}.
\end{align}
$$

这便引出了奇异值分解的定义：

::: definition 5 奇异值分解

设矩阵 $\boldsymbol{A} \in \mathbb{R}^{m \times n}$，奇异值序列为 $\sigma_1, \dots, \sigma_p$．若存在正交矩阵 $\boldsymbol{U} \in \mathbb{R}^{m \times m}$，$\boldsymbol{V} \in \mathbb{R}^{n \times n}$ 及矩阵 $\boldsymbol{\Sigma} \in \mathbb{R}^{m \times n}$，使得：

$$
\begin{align}
\boldsymbol{A} = \boldsymbol{U \Sigma V}^{\mathrm{T}},
\end{align}
$$

则称上述分解为矩阵 $\boldsymbol{A}$ 的**奇异值分解**（singular value decomposition, SVD）．其中：

- $\boldsymbol{U} = (\boldsymbol{u}_1, \dots, \boldsymbol{u}_m)$ 称为**左奇异向量矩阵**；
- $\boldsymbol{V} = (\boldsymbol{v}_1, \dots, \boldsymbol{v}_n)$ 称为**右奇异向量矩阵**；
- $\boldsymbol{\Sigma}$（定义见式 $(25)$）称为**奇异值矩阵**．

:::

### 2.2 存在性与唯一性

奇异值分解与特征值分解的一个重要区别在于：任意实矩阵均存在奇异值分解．

::: theorem 3 奇异值分解的存在性

对于任意矩阵 $\boldsymbol{A} \in \mathbb{R}^{m \times n}$，其奇异值分解均存在．

:::

根据前文的讨论，我们只需证明满足式 $(21)$ 的两组标准正交基存在即可．

::: proof

设 $r > 0$，易证实对称半正定矩阵 $\boldsymbol{A}^{\mathrm{T}} \boldsymbol{A}$ 具有 $r$ 个正特征值，由实对称矩阵的谱定理可知，可以选取一组标准正交的特征向量 $\boldsymbol{v}_1, \dots, \boldsymbol{v}_r$，使得：

$$
\begin{align}
\boldsymbol{A}^{\mathrm{T}}\boldsymbol{Av}_i = \sigma_i^2 \boldsymbol{v}_i, \qquad i = 1, \dots, r,
\end{align}
$$

其中 $\sigma_1, \dots, \sigma_r$ 为矩阵 $\boldsymbol{A}$ 的非零奇异值．

注意到 $\dim((\ker\mathscr{A})^{\perp}) = r$ 及：
$$
\begin{align}
\boldsymbol{v}_i = \dfrac{1}{\sigma_i^2}\boldsymbol{A}^{\mathrm{T}}\boldsymbol{Av}_i \in \operatorname{Im}\mathscr{A}^{\mathrm{T}} = (\ker\mathscr{A})^{\perp}
\end{align}
$$
故 $\{ \boldsymbol{v}_i \}_{i = 1}^{r}$ 构成 $(\ker\mathscr{A})^{\perp}$ 的一组标准正交基．进一步地，对 $i = 1, \dots, r$，构造：
$$
\begin{align}
\boldsymbol{u}_i = \dfrac{1}{\sigma_i}\boldsymbol{Av}_i.
\end{align}
$$

显然有 $\boldsymbol{u}_i \in \operatorname{Im}\mathscr{A}$．对于任意 $i, j \in \{1, \dots, r\}$，成立：

$$
\begin{align}
\boldsymbol{u}_i^{\mathrm{T}}\boldsymbol{u}_j
&= \dfrac{1}{\sigma_i \sigma_j}\boldsymbol{v}_i^{\mathrm{T}}\boldsymbol{A}^{\mathrm{T}}\boldsymbol{Av}_j \nonumber \\
&= \dfrac{\sigma_j}{\sigma_i}\boldsymbol{v}_i^{\mathrm{T}}\boldsymbol{v}_j \nonumber \\
&= \begin{cases}
1, & i = j, \\
0, & i \neq j.
\end{cases}
\end{align}
$$

因此，$\{ \boldsymbol{u}_i \}_{i = 1}^{r}$ 是一组标准正交向量．由 $\dim(\operatorname{Im}\mathscr{A}) = r$ 可知，其构成 $\operatorname{Im}\mathscr{A}$ 的一组标准正交基，且满足：
$$
\begin{align}
\boldsymbol{Av}_i = \sigma_i\boldsymbol{u}_i, \qquad
\boldsymbol{A}^{\mathrm{T}}\boldsymbol{u}_i = \sigma_i\boldsymbol{v}_i.
\end{align}
$$
从而矩阵 $\boldsymbol{A}$ 的奇异值分解存在．

特别地，当 $r = 0$ 时，$\boldsymbol{A}$ 为零矩阵，其奇异值矩阵 $\boldsymbol{\Sigma}$ 亦为零矩阵，任取正交矩阵 $\boldsymbol{U} \in \mathbb{R}^{m \times m}$ 与 $\boldsymbol{V} \in \mathbb{R}^{n \times n}$，均有 $\boldsymbol{A} = \boldsymbol{U\Sigma V}^{\mathrm{T}}$．$\square$

:::

下面我们讨论奇异值分解的唯一性．

::: theorem 4 奇异值矩阵的唯一性

对于任意矩阵 $\boldsymbol{A} \in \mathbb{R}^{m \times n}$，其奇异值分解中的奇异值矩阵 $\boldsymbol{\Sigma}$ 唯一．

:::

::: proof

由奇异值序列的定义可知，矩阵 $\boldsymbol{A}$ 的奇异值由 $\boldsymbol{A}^{\mathrm{T}}\boldsymbol{A}$ 的特征值唯一确定，且按照非增序排列，因此奇异值矩阵 $\boldsymbol{\Sigma}$ 唯一．$\square$

:::

但是，左奇异向量矩阵 $\boldsymbol{U}$ 与右奇异向量矩阵 $\boldsymbol{V}$ 一般不唯一．其多样性存在于以下三种情形：

1. **单重非零奇异值对应的奇异向量**：单重非零奇异值所对应的特征子空间是一维空间，存在两个互为相反向量的单位特征向量；
2. **多重非零奇异值对应的奇异向量**：多重非零奇异值所对应的特征子空间是 $d \space (d \geq 2)$ 维空间，存在无穷多组标准正交基（例如，可以通过连续旋转得到不同的标准正交基）；
3. **零空间中的基向量**：在补全定义域 $\mathbb{R}^n$ 与陪域 $\mathbb{R}^m$ 的标准正交基时，可以分别在 $\ker\mathscr{A}$ 与 $\ker\mathscr{A}^{\mathrm{T}}$ 中独立选取标准正交基，因此补充的基向量也不具有唯一性．

综上，奇异值分解中的奇异值矩阵 $\boldsymbol{\Sigma}$ 是唯一的，而左、右奇异向量矩阵 $\boldsymbol{U}$ 与 $\boldsymbol{V}$ 一般不唯一．

### 2.3 几何解释

设矩阵 $\boldsymbol{A} \in \mathbb{R}^{m \times n}$ 的奇异值分解为 $\boldsymbol{A} = \boldsymbol{U \Sigma V}^{\mathrm{T}}$，则对于任意向量 $\boldsymbol{x} \in \mathbb{R}^n$，有：

$$
\begin{align}
\boldsymbol{Ax} = \boldsymbol{U \Sigma V}^{\mathrm{T}}\boldsymbol{x}.
\end{align}
$$

从几何角度来看，线性变换 $\mathscr{A}$ 可以分解为三个连续的线性变换：

1. **正交变换**：矩阵 $\boldsymbol{V}^{\mathrm{T}}$ 对输入向量施加正交变换，改变向量的方向，但不改变向量的长度；
2. **尺度变换**：矩阵 $\boldsymbol{\Sigma}$ 沿各坐标轴方向分别进行伸缩，伸缩比例由奇异值决定；
3. **正交变换**：矩阵 $\boldsymbol{U}$ 将变换后的向量映射至最终的输出方向，同样不改变向量的长度．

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
\mathscr{A} \boldsymbol{x}
&= \sum\limits_{i = 1}^{n} (\boldsymbol{v}_i^{\mathrm{T}} \boldsymbol{x}) \mathscr{A} \boldsymbol{v}_i \nonumber \\
&= \sum\limits_{i = 1}^{r} \sigma_i (\boldsymbol{v}_i^{\mathrm{T}} \boldsymbol{x}) \boldsymbol{u}_i,
\end{align}
$$

其中 $r$ 为非零奇异值的个数．

这说明，任意线性变换都可以通过以下方式描述：

![奇异值分解视角下的线性变换](src/fig_003.svg)

特别地，$\mathbb{R}^n$ 中的单位球体经过线性变换 $\mathscr{A}$ 后，将形成一个可能退化的椭球体．其非零半轴的方向由左奇异向量确定，半轴的长度由对应的奇异值确定．1.3 节中的图 $1$ 便体现了这种关系．

### 2.4 与特征值分解的关系

设矩阵 $\boldsymbol{A} \in \mathbb{R}^{m \times n}$ 的奇异值分解为：

$$
\begin{align}
\boldsymbol{A} = \boldsymbol{U \Sigma V}^{\mathrm{T}}.
\end{align}
$$

由 $\boldsymbol{U}^{\mathrm{T}}\boldsymbol{U} = \boldsymbol{I}$ 与 $\boldsymbol{V}^{\mathrm{T}}\boldsymbol{V} = \boldsymbol{I}$，有：

$$
\begin{align}
\boldsymbol{A}^{\mathrm{T}} \boldsymbol{A} = \boldsymbol{V \Sigma}^{\mathrm{T}} \boldsymbol{U}^{\mathrm{T}} \boldsymbol{U \Sigma V}^{\mathrm{T}} = \boldsymbol{V} (\boldsymbol{\Sigma}^{\mathrm{T}} \boldsymbol{\Sigma}) \boldsymbol{V}^{\mathrm{T}},
\end{align}
$$

以及：

$$
\begin{align}
\boldsymbol{AA}^{\mathrm{T}} = \boldsymbol{U \Sigma V}^{\mathrm{T}} \boldsymbol{V \Sigma}^{\mathrm{T}} \boldsymbol{U}^{\mathrm{T}} = \boldsymbol{U}(\boldsymbol{\Sigma \Sigma}^{\mathrm{T}}) \boldsymbol{U}^{\mathrm{T}}.
\end{align}
$$

上述两式分别给出了矩阵 $\boldsymbol{A}^{\mathrm{T}}\boldsymbol{A}$ 与 $\boldsymbol{AA}^{\mathrm{T}}$ 的特征值分解．

特别地，若 $\boldsymbol{A} \in \mathbb{R}^{n \times n}$ 为实对称矩阵，由谱定理可知，其具有特征值分解：

$$
\begin{align}
\boldsymbol{A} = \boldsymbol{Q \Lambda Q}^{\mathrm{T}},
\end{align}
$$

其中 $\boldsymbol{Q}$ 为正交矩阵，$\boldsymbol{\Lambda} = \operatorname{diag}(\lambda_1, \dots, \lambda_n)$，不妨令 $|\lambda_1| \geq \cdots \geq |\lambda_n|$．记：

$$
\begin{align}
\boldsymbol{\Sigma} = \operatorname{diag}(|\lambda_1|, \dots, |\lambda_n|), \qquad \boldsymbol{D} = \operatorname{diag}(d_1, \dots, d_n),
\end{align}
$$

其中：

$$
\begin{align}
d_i = \begin{cases}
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

由于 $\boldsymbol{QD}$ 与 $\boldsymbol{Q}$ 均为正交矩阵，上式即为矩阵 $\boldsymbol{A}$ 的一个奇异值分解．

总而言之，上述讨论说明了如下关系：

- 对于实对称矩阵，其奇异值为特征值的绝对值；
- 对于实对称半正定矩阵，其所有特征值均非负，故其特征值分解本身就是一个奇异值分解（特征值需按非增序排列）．

## 三、矩阵范数与条件数

### 3.1 矩阵范数

在研究向量时，我们可以通过向量范数衡量向量的长短．类似地，在研究矩阵时，我们可以通过矩阵范数衡量矩阵的“大小”．本节主要讨论两种与奇异值密切相关的矩阵范数：谱范数与 Frobenius 范数．

::: definition 6 谱范数

设矩阵 $\boldsymbol{A} \in \mathbb{R}^{m \times n}$，定义其**谱范数**（spectral norm）为：

$$
\begin{align}
\|\boldsymbol{A}\|_2 = \max_{\boldsymbol{x} \in \mathbb{R}^n \setminus \{\boldsymbol{0}\}} \dfrac{\|\boldsymbol{Ax}\|_2}{\|\boldsymbol{x}\|_2} = \max_{\|\boldsymbol{x}\|_2 = 1}\|\boldsymbol{Ax}\|_2.
\end{align}
$$

:::

从几何角度来看，谱范数描述了线性变换 $\mathscr{A}$ 对向量的最大伸缩比例．结合 2.3 节关于奇异值分解几何意义的讨论，我们自然可以猜测：矩阵的谱范数等于其最大奇异值．

::: theorem 5

设矩阵 $\boldsymbol{A} \in \mathbb{R}^{m \times n}$ 的奇异值为 $\sigma_1 \geq \cdots \geq \sigma_p \geq 0$，其中 $p = \min \{m,n\}$，则：

$$
\begin{align}
\|\boldsymbol{A}\|_2 = \sigma_1.
\end{align}
$$

:::

::: proof

设矩阵 $\boldsymbol{A}$ 的奇异值分解为 $\boldsymbol{A} = \boldsymbol{U\Sigma V}^{\mathrm{T}}$．对于任意单位向量 $\boldsymbol{x} \in \mathbb{R}^n$，记 $\boldsymbol{c} = \boldsymbol{V}^{\mathrm{T}}\boldsymbol{x} = (c_1, \dots, c_n)^{\mathrm{T}}$．

由于 $\boldsymbol{V}$ 为正交矩阵，故 $\|\boldsymbol{c}\|_2 = \|\boldsymbol{x}\|_2 = 1$．又由于 $\boldsymbol{U}$ 为正交矩阵，故：

$$
\begin{align}
\|\boldsymbol{Ax}\|_2^2
&= \|\boldsymbol{U\Sigma V}^{\mathrm{T}}\boldsymbol{x}\|_2^2 \nonumber \\
&= \|\boldsymbol{\Sigma c}\|_2^2 \nonumber \\
&= \sum\limits_{i = 1}^{p}\sigma_i^2 c_i^2 \nonumber \\
&\leq \sigma_1^2 \sum\limits_{i = 1}^{p}c_i^2 \nonumber \\
&\leq \sigma_1^2 \sum\limits_{i = 1}^{n}c_i^2 \nonumber \\
&= \sigma_1^2.
\end{align}
$$

这说明对于任意单位向量 $\boldsymbol{x}$，均有 $\|\boldsymbol{Ax}\|_2 \leq \sigma_1$．

特别地，当取 $\boldsymbol{x} = \boldsymbol{v}_1$ 时，有：

$$
\begin{align}
\|\boldsymbol{Av}_1\|_2
= \|\sigma_1\boldsymbol{u}_1\|_2
= \sigma_1.
\end{align}
$$

因此，$\|\boldsymbol{A}\|_2 = \sigma_1$．$\square$

:::

另一种常用的矩阵范数，即 Frobenius 范数，则从矩阵全部元素的角度衡量矩阵的大小．

::: definition 7 Frobenius 范数

设矩阵 $\boldsymbol{A} = (a_{ij})_{m \times n} \in \mathbb{R}^{m \times n}$，定义其 **Frobenius 范数**为：

$$
\begin{align}
\|\boldsymbol{A}\|_{\mathrm{F}} = \sqrt{\sum\limits_{i = 1}^{m}\sum\limits_{j = 1}^{n}a_{ij}^2}.
\end{align}
$$

:::

Frobenius 范数可以理解为将矩阵的所有元素排列为一个向量后，该向量的 $2$ 范数．

类似地，Frobenius 范数也可以通过矩阵的奇异值计算．

::: theorem 6

设矩阵 $\boldsymbol{A} \in \mathbb{R}^{m \times n}$ 的奇异值为 $\sigma_1 \geq \cdots \geq \sigma_p \geq 0$，则：

$$
\begin{align}
\|\boldsymbol{A}\|_{\mathrm{F}} = \sqrt{\sum\limits_{i = 1}^{p}\sigma_i^2}.
\end{align}
$$

:::

::: proof

用 $\operatorname{tr}$ 表示矩阵的**迹**（trace），即方阵主对角线元素之和．由 Frobenius 范数的定义可知：

$$
\begin{align}
\| \boldsymbol{A} \|_{\mathrm{F}}^2 = \sum\limits_{i = 1}^{m} \sum\limits_{j = 1}^{n} a_{ij}^2 = \operatorname{tr}(\boldsymbol{A}^{\mathrm{T}} \boldsymbol{A}).
\end{align}
$$

利用矩阵 $\boldsymbol{A}$ 的奇异值分解，有：

$$
\begin{align}
\| \boldsymbol{A} \|_{\mathrm{F}}^2
&= \operatorname{tr}(\boldsymbol{V \Sigma}^{\mathrm{T}} \boldsymbol{U}^{\mathrm{T}} \boldsymbol{U \Sigma V}^{\mathrm{T}}) \nonumber \\
&= \operatorname{tr}(\boldsymbol{V\Sigma}^{\mathrm{T}} \boldsymbol{\Sigma V}^{\mathrm{T}}) \nonumber \\
&= \operatorname{tr}(\boldsymbol{\Sigma}^{\mathrm{T}} \boldsymbol{\Sigma V}^{\mathrm{T}}\boldsymbol{V}) \nonumber \\
&= \operatorname{tr}(\boldsymbol{\Sigma}^{\mathrm{T}} \boldsymbol{\Sigma}) \nonumber \\
&= \sum\limits_{i = 1}^{p} \sigma_i^2.
\end{align}
$$

其中第三个等号用到了如下性质：
$$
\begin{align}
\operatorname{tr}(\boldsymbol{XY}) = \operatorname{tr}(\boldsymbol{YX}), \qquad \forall \boldsymbol{X}, \boldsymbol{Y} \in \mathbb{R}^{n \times n}.
\end{align}
$$
综上，定理得证．$\square$

:::

最后，我们证明一个有趣的结论：

::: theorem 7

设 $\boldsymbol{P} \in \mathbb{R}^{m \times m}$ 与 $\boldsymbol{Q} \in \mathbb{R}^{n \times n}$ 均为正交矩阵，则矩阵 $\boldsymbol{PAQ}$ 与矩阵 $\boldsymbol{A}$ 具有相同的奇异值序列．

:::

::: corollary 8 谱范数与 Frobenius 范数的正交不变性

设 $\boldsymbol{P} \in \mathbb{R}^{m \times m}$ 与 $\boldsymbol{Q} \in \mathbb{R}^{n \times n}$ 均为正交矩阵，则：
$$
\begin{align}
\| \boldsymbol{PAQ} \|_2 = \| \boldsymbol{A} \|_2, \qquad \| \boldsymbol{PAQ} \|_{\mathrm{F}} = \| \boldsymbol{A} \|_{\mathrm{F}}.
\end{align}
$$
:::

::: proof

记 $\boldsymbol{A}$ 的奇异值分解为 $\boldsymbol{A} = \boldsymbol{U\Sigma V}^{\mathrm{T}}$，则：

$$
\begin{align}
\boldsymbol{PAQ}
= (\boldsymbol{PU})\boldsymbol{\Sigma}(\boldsymbol{Q}^{\mathrm{T}}\boldsymbol{V})^{\mathrm{T}},
\end{align}
$$

其中 $\boldsymbol{PU}$ 与 $\boldsymbol{Q}^{\mathrm{T}}\boldsymbol{V}$ 均为正交矩阵，故上式为矩阵 $\boldsymbol{PAQ}$ 的一个奇异值分解，从而矩阵 $\boldsymbol{PAQ}$ 与矩阵 $\boldsymbol{A}$ 具有相同的奇异值序列．

进一步地，由定理 $5$ 与定理 $6$ 可知推论 $8$ 成立．$\square$

:::

### 3.2 矩阵条件数

考虑线性方程组：

$$
\begin{align}
\boldsymbol{Ax} = \boldsymbol{b},
\end{align}
$$

其中 $\boldsymbol{A} \in \mathbb{R}^{n \times n}$ 为非奇异矩阵，$\boldsymbol{b} \in \mathbb{R}^n \setminus \{\boldsymbol{0}\}$．显然，该方程组存在唯一解 $\boldsymbol{x} = \boldsymbol{A}^{-1}\boldsymbol{b}$．

在实际应用中，$\boldsymbol{b}$ 往往来自数值计算或实际观测，不可避免地存在一定误差．假设 $\boldsymbol{b}$ 受到的扰动为 $\delta \boldsymbol{b}$，方程组的解会产生相应的扰动 $\delta \boldsymbol{x}$，即：

$$
\begin{align}
\boldsymbol{A}(\boldsymbol{x} + \delta \boldsymbol{x}) = \boldsymbol{b} + \delta \boldsymbol{b}.
\end{align}
$$

一个自然的问题是：即使 $\delta \boldsymbol{b}$ 足够微小，方程组的解是否会产生较大的 $\delta \boldsymbol{x}$？

将上述两个方程相减，得：

$$
\begin{align}
\boldsymbol{A} \delta \boldsymbol{x} = \delta \boldsymbol{b},
\end{align}
$$

从而 $\delta\boldsymbol{x} = \boldsymbol{A}^{-1} \delta \boldsymbol{b}$．由谱范数的定义可知：

$$
\begin{align}
\| \delta \boldsymbol{x} \|_2 \leq \| \boldsymbol{A}^{-1} \|_2 \| \delta \boldsymbol{b} \|_2.
\end{align}
$$

又因为 $\boldsymbol{Ax} = \boldsymbol{b}$，故：

$$
\begin{align}
\|\boldsymbol{b}\|_2
\leq \|\boldsymbol{A}\|_2 \|\boldsymbol{x}\|_2.
\end{align}
$$

综合上述两个不等式，得到相对扰动关系：

$$
\begin{align}
\dfrac{\| \delta \boldsymbol{x} \|_2}{\| \boldsymbol{x} \|_2} \leq \| \boldsymbol{A} \|_2 \| \boldsymbol{A}^{-1} \|_2 \dfrac{\| \delta \boldsymbol{b} \|_2}{\| \boldsymbol{b} \|_2}.
\end{align}
$$

这表明，方程组的解对扰动的敏感程度与 $\| \boldsymbol{A} \|_2 \| \boldsymbol{A}^{-1} \|_2$ 密切相关．由此引出矩阵条件数的概念：

::: definition 8 矩阵条件数

设矩阵 $\boldsymbol{A} \in \mathbb{R}^{n \times n}$ 为非奇异矩阵，定义其关于谱范数的**条件数**（condition number）为：

$$
\begin{align}
\kappa_2(\boldsymbol{A}) = \| \boldsymbol{A} \|_2 \| \boldsymbol{A}^{-1} \|_2.
\end{align}
$$

对于奇异方阵，约定 $\kappa_2(\boldsymbol{A}) = +\infty$．

:::

将条件数 $\kappa_2(\boldsymbol{A})$ 代入式 $(61)$，得：

$$
\begin{align}
\dfrac{\| \delta \boldsymbol{x} \|_2}{\| \boldsymbol{x} \|_2} \leq \kappa_2 (\boldsymbol{A})
\dfrac{\| \delta \boldsymbol{b} \|_2}{\| \boldsymbol{b} \|_2}.
\end{align}
$$

这说明，条件数给出了上述线性方程组中相对误差放大倍数的上界．条件数越大，输入的微小误差就越有可能导致求解结果产生较大的相对误差．

下面建立矩阵条件数与奇异值之间的关系．

::: lemma 9

设矩阵 $\boldsymbol{A} \in \mathbb{R}^{n \times n}$ 为非奇异矩阵，其奇异值序列为 $\sigma_1 \geq \cdots \geq \sigma_n > 0$，则其逆矩阵 $\boldsymbol{A}^{-1}$ 的奇异值序列为：

$$
\begin{align}
\sigma_n^{-1} \geq \cdots \geq \sigma_1^{-1} > 0.
\end{align}
$$

:::

::: proof

设矩阵 $\boldsymbol{A}$ 的奇异值分解为 $\boldsymbol{A} = \boldsymbol{U\Sigma V}^{\mathrm{T}}$．由于 $\boldsymbol{A}$ 非奇异，故所有奇异值均非零，从而奇异值矩阵可逆：

$$
\begin{align}
\boldsymbol{A}^{-1} = (\boldsymbol{U \Sigma V}^{\mathrm{T}})^{-1} = \boldsymbol{V \Sigma}^{-1} \boldsymbol{U}^{\mathrm{T}},
\end{align}
$$

其中：

$$
\begin{align}
\boldsymbol{\Sigma}^{-1} = \operatorname{diag}\left(\sigma_1^{-1}, \dots, \sigma_n^{-1}\right).
\end{align}
$$

引入反序置换矩阵 $\boldsymbol{J} \in \mathbb{R}^{n \times n}$：

$$
\begin{align}
\boldsymbol{J} = \begin{pmatrix}
0 & 0 & \cdots & 0 & 1 \\
0 & 0 & \cdots & 1 & 0 \\
\vdots & \vdots & \ddots & \vdots & \vdots \\
0 & 1 & \cdots & 0 & 0 \\
1 & 0 & \cdots & 0 & 0
\end{pmatrix} \in \mathbb{R}^{n \times n}.
\end{align}
$$

显然，$\boldsymbol{J}$ 为正交矩阵，且：

$$
\begin{align}
\boldsymbol{J\Sigma}^{-1}\boldsymbol{J}^{\mathrm{T}}
= \operatorname{diag}\left(\sigma_n^{-1}, \dots, \sigma_1^{-1}\right).
\end{align}
$$

利用 $\boldsymbol{J}^{\mathrm{T}}\boldsymbol{J} = \boldsymbol{I}$，可将 $\boldsymbol{A}^{-1}$ 改写为：

$$
\begin{align}
\boldsymbol{A}^{-1}
&= \boldsymbol{V\Sigma}^{-1}\boldsymbol{U}^{\mathrm{T}} \nonumber \\
&= (\boldsymbol{VJ}^{\mathrm{T}}) (\boldsymbol{J \Sigma}^{-1}\boldsymbol{J}^{\mathrm{T}}) (\boldsymbol{UJ}^{\mathrm{T}})^{\mathrm{T}}.
\end{align}
$$

由于 $\boldsymbol{VJ}^{\mathrm{T}}$ 与 $\boldsymbol{UJ}^{\mathrm{T}}$ 均为正交矩阵，$\boldsymbol{J\Sigma}^{-1}\boldsymbol{J}^{\mathrm{T}}$ 的对角线元素非负且按非增序排列，故上式为 $\boldsymbol{A}^{-1}$ 的一个奇异值分解．

因此，$\boldsymbol{A}^{-1}$ 的奇异值序列为 $\sigma_n^{-1} \geq \cdots \geq \sigma_1^{-1} > 0$．$\square$

:::

::: theorem 10

设矩阵 $\boldsymbol{A} \in \mathbb{R}^{n \times n}$ 为非奇异矩阵，其奇异值序列为 $\sigma_1 \geq \cdots \geq \sigma_n > 0$，则：

$$
\begin{align}
\kappa_2(\boldsymbol{A}) = \dfrac{\sigma_1}{\sigma_n}.
\end{align}
$$

:::

::: proof

由引理 $9$ 可知，矩阵 $\boldsymbol{A}^{-1}$ 的最大奇异值为 $\sigma_n^{-1}$．进一步地，由定理 $5$ 可知：

$$
\begin{align}
\| \boldsymbol{A} \|_2 = \sigma_1, \qquad \| \boldsymbol{A}^{-1} \|_2 = \sigma_n^{-1}.
\end{align}
$$

由矩阵条件数的定义可知：

$$
\begin{align}
\kappa_2(\boldsymbol{A}) = \|\boldsymbol{A}\|_2 \|\boldsymbol{A}^{-1}\|_2 = \dfrac{\sigma_1}{\sigma_n}. \space \square
\end{align}
$$

:::

从几何角度来看，矩阵的条件数等于线性变换最大伸缩比例与最小伸缩比例之比，亦即单位球体经过线性变换后形成的椭球体的最长半轴与最短半轴之比：

1. 当 $\kappa_2(\boldsymbol{A}) = 1$ 时，线性变换在各个方向上的伸缩比例均相同；
2. 当 $\kappa_2(\boldsymbol{A})$ 较大时，说明线性变换在不同方向上的伸缩比例存在较大的差异．

特别地，当最小奇异值趋近于零而最大奇异值保持不变时，线性变换将逐渐接近奇异变换，其条件数趋近于 $+\infty$，方程组的求解对扰动将变得极为敏感．

::: example 矩阵条件数与误差放大

考虑两个线性方程组 $\boldsymbol{A}_1\boldsymbol{x}_1 = \boldsymbol{b}$ 与 $\boldsymbol{A}_2\boldsymbol{x}_2 = \boldsymbol{b}$，其中：

$$
\begin{align}
\boldsymbol{A}_1 = \begin{pmatrix}
1 & 0 & 0 \\
0 & 1 & 0 \\
0 & 0 & 1
\end{pmatrix}, \qquad \boldsymbol{A}_2 = \begin{pmatrix}
1 & 0 & 0 \\
0 & 1 & 0 \\
0 & 0 & 0.01
\end{pmatrix}, \qquad \boldsymbol{b} = \begin{pmatrix}
1 \\ 0 \\ 0
\end{pmatrix}.
\end{align}
$$

两个方程组具有相同的解：

$$
\begin{align}
\boldsymbol{x}_1 = \boldsymbol{x}_2 = \begin{pmatrix}
1 \\ 0 \\ 0
\end{pmatrix}.
\end{align}
$$

但两个系数矩阵的条件数不同：

$$
\begin{align}
\kappa_2(\boldsymbol{A}_1) = 1, \qquad \kappa_2(\boldsymbol{A}_2) = 100.
\end{align}
$$

现对两个方程组的右端项施加相同的扰动：

$$
\begin{align}
\delta\boldsymbol{b} = \begin{pmatrix}
0 \\ 0 \\ 0.001
\end{pmatrix}.
\end{align}
$$

由 $\delta \boldsymbol{x}_i = \boldsymbol{A}_i^{-1} \delta\boldsymbol{b}$ 可知，两个方程组的解分别产生如下扰动：

$$
\begin{align}
\delta\boldsymbol{x}_1 = \begin{pmatrix}
0 \\ 0 \\ 0.001
\end{pmatrix}, \qquad \delta\boldsymbol{x}_2 = \begin{pmatrix}
0 \\ 0 \\ 0.1
\end{pmatrix}.
\end{align}
$$

对比两个方程组的扰动情况：

| 指标             | 方程组 1 | 方程组 2 |
| ---------------- | -------: | -------: |
| 条件数           |      $1$ |    $100$ |
| 右端项相对误差   |  $0.1\%$ |  $0.1\%$ |
| 解的相对误差     |  $0.1\%$ |   $10\%$ |
| 相对误差放大倍数 |      $1$ |    $100$ |

可以看出，即使两个方程组具有相同的原始解，并受到完全相同的扰动，其解的相对误差也可能存在显著差异．

:::

## 四、矩阵的低秩表示与近似

### 4.1 紧致奇异值分解

设矩阵 $\boldsymbol{A} \in \mathbb{R}^{m \times n}$ 的秩为 $r > 0$，奇异值分解为 $\boldsymbol{A} = \boldsymbol{U \Sigma V}^{\mathrm{T}}$．将左、右奇异向量矩阵分别按列分块：

$$
\begin{align}
\boldsymbol{U} = (\boldsymbol{U}_r, \boldsymbol{U}_0), \qquad \boldsymbol{V} = (\boldsymbol{V}_r, \boldsymbol{V}_0),
\end{align}
$$

其中：

$$
\begin{align}
\boldsymbol{U}_r = (\boldsymbol{u}_1, \dots, \boldsymbol{u}_r) \in \mathbb{R}^{m \times r}, \qquad \boldsymbol{U}_0 = (\boldsymbol{u}_{r+1}, \dots, \boldsymbol{u}_m) \in \mathbb{R}^{m \times (m-r)}, \\
\boldsymbol{V}_r = (\boldsymbol{v}_1, \dots, \boldsymbol{v}_r) \in \mathbb{R}^{n \times r}, \qquad \boldsymbol{V}_0 = (\boldsymbol{v}_{r+1}, \dots, \boldsymbol{v}_n) \in \mathbb{R}^{n \times (n-r)}.
\end{align}
$$

相应地，奇异值矩阵可以写为：

$$
\begin{align}
\boldsymbol{\Sigma} = \begin{pmatrix}
\boldsymbol{\Sigma}_r & \boldsymbol{0} \\
\boldsymbol{0} & \boldsymbol{0}
\end{pmatrix} \in \mathbb{R}^{m \times n},
\end{align}
$$

其中 $\boldsymbol{\Sigma}_r = \operatorname{diag}(\sigma_1, \dots, \sigma_r) \in \mathbb{R}^{r \times r}$．

将上述分块矩阵代入奇异值分解，有：

$$
\begin{align}
\boldsymbol{A}
&= \boldsymbol{U \Sigma V}^{\mathrm{T}} \nonumber \\
&= (\boldsymbol{U}_r, \boldsymbol{U}_0)
\begin{pmatrix}
\boldsymbol{\Sigma}_r & \boldsymbol{0} \\
\boldsymbol{0} & \boldsymbol{0}
\end{pmatrix}
\begin{pmatrix}
\boldsymbol{V}_r^{\mathrm{T}} \\
\boldsymbol{V}_0^{\mathrm{T}}
\end{pmatrix} \nonumber \\
&= \boldsymbol{U}_r \boldsymbol{\Sigma}_r \boldsymbol{V}_r^{\mathrm{T}}.
\end{align}
$$

这表明，在奇异值分解中，$\boldsymbol{U}_0$ 与 $\boldsymbol{V}_0$ 并不参与矩阵 $\boldsymbol{A}$ 的构成．因此，如果我们仅仅希望通过奇异值与奇异向量表示矩阵 $\boldsymbol{A}$，则只需保留全部非零奇异值及其对应的左、右奇异向量：

::: definition 9 紧致奇异值分解

设矩阵 $\boldsymbol{A} \in \mathbb{R}^{m \times n}$ 的秩为 $r > 0$，称如下分解为矩阵 $\boldsymbol{A}$ 的**紧致奇异值分解**（compact singular value decomposition, CSVD）：

$$
\begin{align}
\boldsymbol{A} = \boldsymbol{U}_r \boldsymbol{\Sigma}_r \boldsymbol{V}_r^{\mathrm{T}},
\end{align}
$$

其中 $\boldsymbol{U}_r \in \mathbb{R}^{m \times r}$ 与 $\boldsymbol{V}_r \in \mathbb{R}^{n \times r}$ 均具有标准正交的列向量，$\boldsymbol{\Sigma}_r = \operatorname{diag}(\sigma_1, \dots, \sigma_r)$，且 $\sigma_1 \geq \cdots \geq \sigma_r > 0$ 为矩阵 $\boldsymbol{A}$ 的非零奇异值．

:::

::: remark

由 $\boldsymbol{U}_r$ 与 $\boldsymbol{V}_r$ 的列向量的标准正交性可知：

$$
\begin{align}
\boldsymbol{U}_r^{\mathrm{T}}\boldsymbol{U}_r = \boldsymbol{V}_r^{\mathrm{T}}\boldsymbol{V}_r = \boldsymbol{I}_r,
\end{align}
$$

其中 $\boldsymbol{I}_r$ 为 $r$ 阶单位矩阵．但一般而言，$\boldsymbol{U}_r\boldsymbol{U}_r^{\mathrm{T}}$ 与 $\boldsymbol{V}_r\boldsymbol{V}_r^{\mathrm{T}}$ 并非单位矩阵．

:::

::: remark

将紧致奇异值分解展开，有：
$$
\begin{align}
\boldsymbol{A} = \boldsymbol{U}_r \boldsymbol{\Sigma}_r \boldsymbol{V}_r^{\mathrm{T}} = \sum\limits_{i = 1}^{r} \sigma_i \boldsymbol{u}_i \boldsymbol{v}_i^{\mathrm{T}}.
\end{align}
$$

注意到对于任意 $i \in \{1, \dots, r\}$，矩阵 $\sigma_i \boldsymbol{u}_i \boldsymbol{v}_i^{\mathrm{T}}$ 的秩均为 $1$．因此，奇异值分解也可以理解为将一个秩为 $r$ 的矩阵表示为 $r$ 个秩为 $1$ 的矩阵之和．

:::

与完整奇异值分解相比，在 $r$ 远小于 $m$ 与 $n$ 的情况下，紧致奇异值分解能够显著减少矩阵表示所需的存储空间，且不产生任何近似误差．

### 4.2 截断奇异值分解

在紧致奇异值分解的基础上，如果进一步舍弃部分非零奇异值，能否以较小的误差获得一个秩更低的矩阵？

考虑紧致奇异值分解的展开形式：

$$
\begin{align}
\boldsymbol{A} = \sum\limits_{i = 1}^{r} \sigma_i \boldsymbol{u}_i \boldsymbol{v}_i^{\mathrm{T}}.
\end{align}
$$

由谱范数与 Frobenius 范数的定义及性质可知：

$$
\begin{align}
\| \sigma_i \boldsymbol{u}_i \boldsymbol{v}_i^{\mathrm{T}} \|_2 = \| \sigma_i \boldsymbol{u}_i \boldsymbol{v}_i^{\mathrm{T}} \|_{\mathrm{F}} = \sigma_i.
\end{align}
$$

因此，奇异值越小，其对应的秩为 $1$ 的矩阵的范数也越小．这启发我们仅保留较大的奇异值及其对应的左、右奇异向量，从而实现对原矩阵的近似表示．

::: definition 10 截断奇异值分解

设矩阵 $\boldsymbol{A} \in \mathbb{R}^{m \times n}$ 的秩为 $r$，取正整数 $k < r$，记：

$$
\begin{align}
\boldsymbol{U}_k = (\boldsymbol{u}_1, \dots, \boldsymbol{u}_k), \qquad \boldsymbol{V}_k = (\boldsymbol{v}_1, \dots, \boldsymbol{v}_k), \qquad \boldsymbol{\Sigma}_k = \operatorname{diag}(\sigma_1, \dots, \sigma_k).
\end{align}
$$

称如下近似分解为矩阵 $\boldsymbol{A}$ 的**截断奇异值分解**（truncated singular value decomposition, TSVD）：

$$
\begin{align}
\boldsymbol{A}_k = \boldsymbol{U}_k \boldsymbol{\Sigma}_k \boldsymbol{V}_k^{\mathrm{T}} = \sum\limits_{i = 1}^{k} \sigma_i \boldsymbol{u}_i \boldsymbol{v}_i^{\mathrm{T}}.
\end{align}
$$

其中 $\boldsymbol{A}_k \in \mathbb{R}^{m \times n}$，且 $\rank(\boldsymbol{A}_k) = k$．

:::

截断奇异值分解舍弃了部分非零奇异值，因而不再是对原矩阵的精确表示．下面利用 3.1 节介绍的矩阵范数衡量这种近似所产生的误差．

::: theorem 11

设矩阵 $\boldsymbol{A}$ 的秩为 $r$，$\boldsymbol{A}_k$ 为其截断奇异值分解所得的秩为 $k$ 的矩阵，其中 $1 \leq k < r$，则：

$$
\begin{align}
\|\boldsymbol{A} - \boldsymbol{A}_k\|_2 &= \sigma_{k+1}, \\
\|\boldsymbol{A} - \boldsymbol{A}_k\|_{\mathrm{F}} &= \sqrt{\sum\limits_{i = k+1}^{r}\sigma_i^2}.
\end{align}
$$

:::

::: proof

由截断奇异值分解的定义可知：

$$
\begin{align}
\boldsymbol{A} - \boldsymbol{A}_k = \sum\limits_{i = k+1}^{r} \sigma_i \boldsymbol{u}_i \boldsymbol{v}_i^{\mathrm{T}}.
\end{align}
$$

由于 $\{\boldsymbol{u}_i\}_{i = k+1}^{r}$ 与 $\{\boldsymbol{v}_i\}_{i = k+1}^{r}$ 分别为一组标准正交向量，且 $\sigma_{k+1} \geq \cdots \geq \sigma_r > 0$，故上式为矩阵 $\boldsymbol{A} - \boldsymbol{A}_k$ 的紧致奇异值分解．因此，矩阵 $\boldsymbol{A} - \boldsymbol{A}_k$ 的非零奇异值序列为 $\sigma_{k+1} \geq \cdots \geq \sigma_r > 0$．由定理 $5$ 与定理 $6$ 可知：

$$
\begin{align}
\|\boldsymbol{A} - \boldsymbol{A}_k\|_2 = \sigma_{k+1}, \qquad \|\boldsymbol{A} - \boldsymbol{A}_k\|_{\mathrm{F}} = \sqrt{\sum\limits_{i = k+1}^{r}\sigma_i^2}. \space \square
\end{align}
$$

:::

上述定理表明，截断奇异值分解所产生的近似误差完全由被舍弃的奇异值决定：

- 对于谱范数，近似误差等于被舍弃的奇异值中的最大值；
- 对于 Frobenius 范数，近似误差等于被舍弃的奇异值的平方和的平方根．

### 4.3 最优低秩近似

截断奇异值分解提供了构造低秩近似矩阵的一种方法．但是，满足秩不超过 $k$ 的矩阵有无穷多个，为什么我们要选择保留前 $k$ 个较大的奇异值及其对应的奇异向量？这种构造方式是否具有某种最优性？Eckart–Young–Mirsky 定理回答了这一问题．

::: theorem 12 Eckart–Young–Mirsky 定理

设矩阵 $\boldsymbol{A} \in \mathbb{R}^{m \times n}$ 的秩为 $r$，$\boldsymbol{A}_k$ 为其截断奇异值分解所得的秩为 $k$ 的矩阵，其中 $1 \leq k < r$，则：

$$
\begin{align}
\min_{\substack{\boldsymbol{B} \in \mathbb{R}^{m \times n} \\ \rank(\boldsymbol{B}) \leq k}} \|\boldsymbol{A} - \boldsymbol{B}\|_2 &= \|\boldsymbol{A} - \boldsymbol{A}_k\|_2 = \sigma_{k+1}, \\
\min_{\substack{\boldsymbol{B} \in \mathbb{R}^{m \times n} \\ \rank(\boldsymbol{B}) \leq k}} \|\boldsymbol{A} - \boldsymbol{B}\|_{\mathrm{F}} &= \|\boldsymbol{A} - \boldsymbol{A}_k\|_{\mathrm{F}} = \sqrt{\sum\limits_{i = k+1}^{r}\sigma_i^2}.
\end{align}
$$

:::

::: proof

任取矩阵 $\boldsymbol{B} \in \mathbb{R}^{m \times n}$，满足 $\rank(\boldsymbol{B}) \leq k$，记其对应的线性变换为 $\mathscr{B}$．

**（1）谱范数意义下的最优性．**

构造线性子空间：

$$
\begin{align}
\mathcal{S} = \operatorname{span}\{\boldsymbol{v}_1, \dots, \boldsymbol{v}_{k+1}\} \subseteq \mathbb{R}^n.
\end{align}
$$

由右奇异向量的线性无关性及矩阵的秩与零空间维数之间的关系可知：

$$
\begin{align}
\dim(\mathcal{S}) = k + 1, \qquad \dim(\ker\mathscr{B}) \geq n - k.
\end{align}
$$

从而：

$$
\begin{align}
\dim(\mathcal{S} \cap \ker\mathscr{B})
&= \dim(\mathcal{S}) + \dim(\ker\mathscr{B}) - \dim(\mathcal{S} + \ker\mathscr{B}) \nonumber \\
&\geq (k + 1) + (n - k) - n \nonumber \\
&= 1.
\end{align}
$$

因此，$\mathcal{S} \cap \ker\mathscr{B}$ 中至少存在一个单位向量 $\boldsymbol{x}$．由于 $\boldsymbol{x} \in \ker\mathscr{B}$，故 $\boldsymbol{Bx} = \boldsymbol{0}$；又由于 $\boldsymbol{x} \in \mathcal{S}$，故存在实数 $c_1, \dots, c_{k+1}$，使得：

$$
\begin{align}
\boldsymbol{x} = \sum\limits_{i = 1}^{k + 1} c_i \boldsymbol{v}_i, \qquad \sum\limits_{i = 1}^{k + 1} c_i^2 = 1.
\end{align}
$$

由谱范数的定义可知：

$$
\begin{align}
\| \boldsymbol{A} - \boldsymbol{B} \|_2^2
&\geq \| (\boldsymbol{A} - \boldsymbol{B}) \boldsymbol{x} \|_2^2 \nonumber \\
&= \| \boldsymbol{Ax} \|_2^2 \nonumber \\
&= \left\| \sum\limits_{i = 1}^{k + 1} c_i \sigma_i \boldsymbol{u}_i\right \|_2^2 \nonumber \\
&= \sum\limits_{i = 1}^{k + 1} c_i^2 \sigma_i^2 \nonumber \\
&\geq \sigma_{k + 1}^2 \sum\limits_{i = 1}^{k + 1} c_i^2 \nonumber \\
&= \sigma_{k + 1}^2.
\end{align}
$$

这说明，对于任意秩不超过 $k$ 的矩阵 $\boldsymbol{B}$，均有：

$$
\begin{align}
\|\boldsymbol{A} - \boldsymbol{B}\|_2 \geq \sigma_{k+1}.
\end{align}
$$

而由定理 $11$ 可知，$\|\boldsymbol{A} - \boldsymbol{A}_k\|_2 = \sigma_{k+1}$，故 $\boldsymbol{A}_k$ 是谱范数意义下的最优低秩近似矩阵．

**（2）Frobenius 范数意义下的最优性．**

由于 $\dim(\ker\mathscr{B}) \geq n-k$，故可以从 $\ker\mathscr{B}$ 中选取 $n-k$ 个标准正交向量 $\{ \boldsymbol{q}_i \}_{i = k+1}^{n}$，并将其扩充为 $\mathbb{R}^n$ 的一组标准正交基 $\{ \boldsymbol{q}_i \}_{i = 1}^{n}$．

记正交矩阵 $\boldsymbol{Q} = (\boldsymbol{q}_1, \dots, \boldsymbol{q}_n)$，由 Frobenius 范数的正交不变性可知：

$$
\begin{align}
\|\boldsymbol{A} - \boldsymbol{B}\|_{\mathrm{F}}^2
&= \|(\boldsymbol{A} - \boldsymbol{B})\boldsymbol{Q}\|_{\mathrm{F}}^2 \nonumber \\
&= \sum\limits_{j = 1}^{n} \|(\boldsymbol{A} - \boldsymbol{B})\boldsymbol{q}_j\|_2^2 \nonumber \\
&\geq \sum\limits_{j = k+1}^{n} \|(\boldsymbol{A} - \boldsymbol{B})\boldsymbol{q}_j\|_2^2 \nonumber \\
&= \sum\limits_{j = k+1}^{n} \|\boldsymbol{Aq}_j\|_2^2.
\end{align}
$$

利用矩阵 $\boldsymbol{A}$ 的紧致奇异值分解，有：

$$
\begin{align}
\sum\limits_{j = k+1}^{n} \|\boldsymbol{Aq}_j\|_2^2
&= \sum\limits_{j = k+1}^{n} \left\|\sum\limits_{i = 1}^{r} \sigma_i (\boldsymbol{v}_i^{\mathrm{T}}\boldsymbol{q}_j)\boldsymbol{u}_i\right\|_2^2 \nonumber \\
&= \sum\limits_{j = k+1}^{n} \sum\limits_{i = 1}^{r} \sigma_i^2 (\boldsymbol{v}_i^{\mathrm{T}}\boldsymbol{q}_j)^2 \nonumber \\
&= \sum\limits_{i = 1}^{r} \sigma_i^2 \sum\limits_{j = k+1}^{n} (\boldsymbol{v}_i^{\mathrm{T}}\boldsymbol{q}_j)^2.
\end{align}
$$

简单起见，对 $i = 1, \dots, n$，记：

$$
\begin{align}
\alpha_i = \sum\limits_{j = 1}^{k} (\boldsymbol{v}_i^{\mathrm{T}}\boldsymbol{q}_j)^2.
\end{align}
$$

由 $\{\boldsymbol{q}_j\}_{j = 1}^{n}$ 的标准正交性可知：

$$
\begin{align}
0 \leq \alpha_i
&= \sum\limits_{j = 1}^{k} (\boldsymbol{v}_i^{\mathrm{T}}\boldsymbol{q}_j)^2 \nonumber \\
&\leq \sum\limits_{j = 1}^{n} (\boldsymbol{v}_i^{\mathrm{T}}\boldsymbol{q}_j)^2 \nonumber \\
&= \|\boldsymbol{v}_i\|_2^2 = 1.
\end{align}
$$

类似地，由 $\{\boldsymbol{v}_i\}_{i = 1}^{n}$ 的标准正交性可知：
$$
\begin{align}
\sum\limits_{i = 1}^{n} \alpha_i
&= \sum\limits_{i = 1}^{n} \sum\limits_{j = 1}^{k} (\boldsymbol{v}_i^{\mathrm{T}}\boldsymbol{q}_j)^2 \nonumber \\
&= \sum\limits_{j = 1}^{k} \sum\limits_{i = 1}^{n} (\boldsymbol{v}_i^{\mathrm{T}}\boldsymbol{q}_j)^2 \nonumber \\
&= \sum\limits_{j = 1}^{k} \|\boldsymbol{q}_j\|_2^2 \nonumber \\
&= k.
\end{align}
$$

因此，$\sum\limits_{i = 1}^{r}\alpha_i \leq k$，且：

$$
\begin{align}
\|\boldsymbol{A} - \boldsymbol{B}\|_{\mathrm{F}}^2 \geq \sum\limits_{i = 1}^{r} \sigma_i^2 (1-\alpha_i).
\end{align}
$$

注意到奇异值按非增序排列，故：

$$
\begin{align}
&\quad \sum\limits_{i = 1}^{r} \sigma_i^2 (1-\alpha_i) - \sum\limits_{i = k+1}^{r} \sigma_i^2 \nonumber \\
&= \sum\limits_{i = 1}^{k} \sigma_i^2 (1-\alpha_i) - \sum\limits_{i = k+1}^{r} \sigma_i^2 \alpha_i \nonumber \\
&\geq \sigma_k^2 \sum\limits_{i = 1}^{k} (1-\alpha_i) - \sigma_k^2 \sum\limits_{i = k+1}^{r} \alpha_i \nonumber \\
&= \sigma_k^2 \left(k-\sum\limits_{i = 1}^{r}\alpha_i\right) \nonumber \\
&\geq 0.
\end{align}
$$

因此：

$$
\begin{align}
\|\boldsymbol{A} - \boldsymbol{B}\|_{\mathrm{F}}^2 \geq \sum\limits_{i = k+1}^{r} \sigma_i^2.
\end{align}
$$

而由定理 $11$ 可知：

$$
\begin{align}
\|\boldsymbol{A} - \boldsymbol{A}_k\|_{\mathrm{F}}^2 = \sum\limits_{i = k+1}^{r} \sigma_i^2.
\end{align}
$$

故 $\boldsymbol{A}_k$ 是 Frobenius 范数意义下的最优低秩近似矩阵．

综上，定理得证．$\square$

:::

Eckart–Young–Mirsky 定理表明：截断奇异值分解不仅降低了矩阵的秩，而且在给定秩约束的条件下，使近似矩阵与原矩阵之间的谱范数误差及 Frobenius 范数误差均达到最小值．这也是奇异值分解广泛应用于数据压缩、降维与去噪等任务的理论基础．

![截断奇异值分解与图片压缩](src/fig_004.png)

## 五、Moore-Penrose 广义逆

### 5.1 将逆矩阵推广至一般矩阵

对于非奇异方阵 $\boldsymbol{A} \in \mathbb{R}^{n \times n}$，其逆矩阵 $\boldsymbol{A}^{-1}$ 满足：

$$
\begin{align}
\boldsymbol{AA}^{-1} = \boldsymbol{A}^{-1}\boldsymbol{A} = \boldsymbol{I}.
\end{align}
$$

从线性变换的角度来看，$\boldsymbol{A}^{-1}$ 所对应的线性变换 $\mathscr{A}^{-1}$ 可以将经过 $\mathscr{A}$ 变换后的向量恢复为原来的向量．

对于一般矩阵 $\boldsymbol{A} \in \mathbb{R}^{m \times n}$，其对应的线性变换 $\mathscr{A}$ 不一定是双射，因而不一定存在逆变换．但是，由 2.1 节的讨论可知，$\mathscr{A}$ 在子空间 $(\ker\mathscr{A})^{\perp}$ 与 $\operatorname{Im}\mathscr{A}$ 之间建立了一一对应关系．因此，我们仍然可以在这两个子空间之间构造逆变换：
$$
\begin{align}
\left(\mathscr{A}\mid_{(\ker\mathscr{A})^\perp}\right)^{-1}: \operatorname{Im}\mathscr{A} \to (\ker\mathscr{A})^\perp, \qquad \boldsymbol{u} \mapsto \boldsymbol{v} \quad (\mathscr{A}\boldsymbol{v} = \boldsymbol{u}).
\end{align}
$$
接下来的问题是：如何将这一逆变换推广至整个陪域 $\mathbb{R}^m$？

我们先考察线性变换 $\mathscr{A}$ 的结构．任意向量 $\boldsymbol{x} \in \mathbb{R}^n$ 均可唯一地分解为：

$$
\begin{align}
\boldsymbol{x} = \boldsymbol{x}_{\parallel} + \boldsymbol{x}_{\perp}, \qquad \boldsymbol{x}_{\parallel} \in (\ker\mathscr{A})^\perp, \quad \boldsymbol{x}_{\perp} \in \ker\mathscr{A}.
\end{align}
$$

对其施加线性变换 $\mathscr{A}$，有：

$$
\begin{align}
\mathscr{A}\boldsymbol{x} = \mathscr{A}\boldsymbol{x}_{\parallel} + \mathscr{A}\boldsymbol{x}_{\perp} = \mathscr{A}\boldsymbol{x}_{\parallel}.
\end{align}
$$

从这一角度来看，线性变换 $\mathscr{A}$ 实际上对定义域中的两个正交分量采取了不同的处理方式：

1. 对于 $(\ker\mathscr{A})^{\perp}$ 中的分量，$\mathscr{A}$ 将其一一对应地映射至 $\operatorname{Im}\mathscr{A}$，这一过程是可逆的；
2. 对于 $\ker\mathscr{A}$ 中的分量，$\mathscr{A}$ 将其映射为零向量，这一过程造成的信息丢失是不可恢复的．

我们不妨仿照 $\mathscr{A}$ 的结构来构造广义逆变换．将任意向量 $\boldsymbol{y} \in \mathbb{R}^m$ 唯一地分解为两个正交分量：
$$
\begin{align}
\boldsymbol{y} = \boldsymbol{y}_{\parallel} + \boldsymbol{y}_{\perp}, \qquad \boldsymbol{y}_{\parallel} \in \operatorname{Im}\mathscr{A}, \quad \boldsymbol{y}_{\perp} \in (\operatorname{Im}\mathscr{A})^\perp.
\end{align}
$$

其中，$\boldsymbol{y}_{\parallel}$ 可以通过上述一一对应关系逆向映射至 $(\ker\mathscr{A})^{\perp}$；而非零的 $\boldsymbol{y}_{\perp}$ 在原变换下不存在原像，可以将其映射为零向量．据此构造的线性变换 $\mathscr{B} : \mathbb{R}^m \to \mathbb{R}^n$ 称为**广义逆变换**．

| 变换结构   | 原变换 $\mathscr{A}$                                         | 广义逆变换 $\mathscr{B}$                                     |
| ---------- | ------------------------------------------------------------ | ------------------------------------------------------------ |
| 定义域     | $\mathbb{R}^n$                                               | $\mathbb{R}^m$                                               |
| 陪域       | $\mathbb{R}^m$                                               | $\mathbb{R}^n$                                               |
| 双射部分   | $(\ker\mathscr{A})^{\perp} \to \operatorname{Im}\mathscr{A}$ | $\operatorname{Im}\mathscr{A} \to (\ker\mathscr{A})^{\perp}$ |
| 零映射部分 | $\ker\mathscr{A} \to \{ \boldsymbol{0} \}$                   | $(\operatorname{Im}\mathscr{A})^{\perp}  \to \{ \boldsymbol{0} \}$ |

记线性变换 $\mathscr{B}$ 所对应的矩阵为 $\boldsymbol{B} \in \mathbb{R}^{n \times m}$，下面讨论矩阵 $\boldsymbol{B}$ 应当满足的条件．对于任意 $\boldsymbol{x} \in \mathbb{R}^n$，由 $\mathscr{B}$ 的构造方式可知：

$$
\begin{align}
\mathscr{B}\mathscr{A}\boldsymbol{x} = \boldsymbol{x}_{\parallel}.
\end{align}
$$

一方面：
$$
\begin{align}
\mathscr{A}\mathscr{B}\mathscr{A}\boldsymbol{x} &= \mathscr{A}\boldsymbol{x}_{\parallel} = \mathscr{A}\boldsymbol{x},
\end{align}
$$
对于任意 $\boldsymbol{x} \in \mathbb{R}^n$ 均成立，故：
$$
\begin{align}
\boldsymbol{ABA} = \boldsymbol{A}.
\end{align}
$$
另一方面，任取向量 $\boldsymbol{z} \in \mathbb{R}^n$，同样将其唯一地分解为：

$$
\begin{align}
\boldsymbol{z} = \boldsymbol{z}_{\parallel} + \boldsymbol{z}_{\perp}, \qquad \boldsymbol{z}_{\parallel} \in (\ker\mathscr{A})^\perp, \quad \boldsymbol{z}_{\perp} \in \ker\mathscr{A}.
\end{align}
$$

由 $(\ker\mathscr{A})^{\perp}$ 与 $\ker\mathscr{A}$ 的正交性可知：

$$
\begin{align}
\langle \mathscr{B}\mathscr{A}\boldsymbol{x}, \boldsymbol{z} \rangle
&= \langle \boldsymbol{x}_{\parallel}, \boldsymbol{z}_{\parallel} + \boldsymbol{z}_{\perp} \rangle \nonumber \\
&= \langle \boldsymbol{x}_{\parallel}, \boldsymbol{z}_{\parallel} \rangle \nonumber \\
&= \langle \boldsymbol{x}_{\parallel} + \boldsymbol{x}_{\perp}, \boldsymbol{z}_{\parallel} \rangle \nonumber \\
&= \langle \boldsymbol{x}, \mathscr{B}\mathscr{A}\boldsymbol{z} \rangle.
\end{align}
$$

这说明，$\mathscr{B}\mathscr{A}$ 的伴随变换为其自身．因此，其对应的矩阵 $\boldsymbol{BA}$ 为实对称矩阵，即：

$$
\begin{align}
(\boldsymbol{BA})^{\mathrm{T}} = \boldsymbol{BA}.
\end{align}
$$
类似地，互换 $\mathscr{A}$ 和 $\mathscr{B}$ 的位置，用同样的方式可以得到：
$$
\begin{align}
\boldsymbol{BAB} = \boldsymbol{B}, \qquad (\boldsymbol{AB})^{\mathrm{T}} = \boldsymbol{AB}.
\end{align}
$$
根据上述性质，我们给出 Moore-Penrose 广义逆的定义：

::: definition 11 Moore-Penrose 广义逆

设矩阵 $\boldsymbol{A} \in \mathbb{R}^{m \times n}$，若矩阵 $\boldsymbol{B} \in \mathbb{R}^{n \times m}$ 满足以下四个条件：

$$
\begin{align}
\boldsymbol{ABA} &= \boldsymbol{A}, \tag{MP.1} \\
\boldsymbol{BAB} &= \boldsymbol{B}, \tag{MP.2} \\
(\boldsymbol{AB})^{\mathrm{T}} &= \boldsymbol{AB}, \tag{MP.3} \\
(\boldsymbol{BA})^{\mathrm{T}} &= \boldsymbol{BA}, \tag{MP.4}
\end{align}
$$

则称 $\boldsymbol{B}$ 为矩阵 $\boldsymbol{A}$ 的 **Moore-Penrose 广义逆**（Moore-Penrose pseudoinverse），记作 $\boldsymbol{A}^{\dagger}$；$(\text{MP}.1) \sim (\text{MP}.4)$ 称为 **Penrose 条件**（Penrose conditions）．

:::

::: remark

若矩阵 $\boldsymbol{A}$ 为非奇异方阵，则其逆矩阵 $\boldsymbol{A}^{-1}$ 显然满足 $(\text{MP}.1) \sim (\text{MP}.4)$，故普通逆矩阵是 Moore-Penrose 广义逆的一种特殊情形．

:::

### 5.2 存在性与唯一性

本小节利用紧致奇异值分解构造 Moore-Penrose 广义逆，并证明其存在性与唯一性．

::: theorem 13 Moore-Penrose 广义逆的存在性与唯一性

对于任意矩阵 $\boldsymbol{A} \in \mathbb{R}^{m \times n}$，其 Moore-Penrose 广义逆存在且唯一．

特别地，若 $\rank(\boldsymbol{A}) = r > 0$，且 $\boldsymbol{A}$ 的紧致奇异值分解为 $\boldsymbol{A} = \boldsymbol{U}_r \boldsymbol{\Sigma}_r \boldsymbol{V}_r^{\mathrm{T}}$，则：

$$
\begin{align}
\boldsymbol{A}^{\dagger} = \boldsymbol{V}_r \boldsymbol{\Sigma}_r^{-1} \boldsymbol{U}_r^{\mathrm{T}}.
\end{align}
$$

:::

::: proof

**存在性：**设 $\rank(\boldsymbol{A}) = r > 0$，由于紧致奇异值分解中的奇异值矩阵 $\boldsymbol{\Sigma}_r$ 可逆，故可构造矩阵：
$$
\begin{align}
\boldsymbol{B} = \boldsymbol{V}_r \boldsymbol{\Sigma}_r^{-1} \boldsymbol{U}_r^{\mathrm{T}} \in \mathbb{R}^{n \times m}.
\end{align}
$$

由 $\boldsymbol{U}_r$ 与 $\boldsymbol{V}_r$ 的列向量的标准正交性可知：

$$
\begin{align}
\boldsymbol{AB} &= \boldsymbol{U}_r \boldsymbol{\Sigma}_r \boldsymbol{V}_r^{\mathrm{T}} \boldsymbol{V}_r \boldsymbol{\Sigma}_r^{-1} \boldsymbol{U}_r^{\mathrm{T}} = \boldsymbol{U}_r \boldsymbol{U}_r^{\mathrm{T}}, \nonumber \\
\boldsymbol{BA} &= \boldsymbol{V}_r \boldsymbol{\Sigma}_r^{-1} \boldsymbol{U}_r^{\mathrm{T}} \boldsymbol{U}_r \boldsymbol{\Sigma}_r \boldsymbol{V}_r^{\mathrm{T}} = \boldsymbol{V}_r \boldsymbol{V}_r^{\mathrm{T}}.
\end{align}
$$

下面逐一验证 Penrose 条件：

$$
\begin{align}
\boldsymbol{ABA} &= \boldsymbol{U}_r \boldsymbol{U}_r^{\mathrm{T}} \boldsymbol{U}_r \boldsymbol{\Sigma}_r \boldsymbol{V}_r^{\mathrm{T}} = \boldsymbol{A}, \\
\boldsymbol{BAB} &= \boldsymbol{V}_r \boldsymbol{V}_r^{\mathrm{T}} \boldsymbol{V}_r \boldsymbol{\Sigma}_r^{-1} \boldsymbol{U}_r^{\mathrm{T}} = \boldsymbol{B}, \\
(\boldsymbol{AB})^{\mathrm{T}} &= (\boldsymbol{U}_r \boldsymbol{U}_r^{\mathrm{T}})^{\mathrm{T}} = \boldsymbol{AB}, \\
(\boldsymbol{BA})^{\mathrm{T}} &= (\boldsymbol{V}_r \boldsymbol{V}_r^{\mathrm{T}})^{\mathrm{T}} = \boldsymbol{BA}.
\end{align}
$$

因此，$\boldsymbol{B} = \boldsymbol{V}_r \boldsymbol{\Sigma}_r^{-1} \boldsymbol{U}_r^{\mathrm{T}}$ 为矩阵 $\boldsymbol{A}$ 的一个 Moore-Penrose 广义逆．

特别地，当 $r = 0$ 时，$\boldsymbol{A}$ 为零矩阵，易证 $\boldsymbol{B}$ 取为零矩阵时满足全部 Penrose 条件．

**唯一性：**设矩阵 $\boldsymbol{B}, \boldsymbol{C} \in \mathbb{R}^{n \times m}$ 均为矩阵 $\boldsymbol{A}$ 的 Moore-Penrose 广义逆．

利用第一、第三个 Penrose 条件，有：

$$
\begin{align}
\boldsymbol{AB}
&= \boldsymbol{ACAB} \nonumber \\
&= (\boldsymbol{ACAB})^{\mathrm{T}} \nonumber \\
&= (\boldsymbol{AB})^{\mathrm{T}} (\boldsymbol{AC})^{\mathrm{T}} \nonumber \\
&= \boldsymbol{ABAC} \nonumber \\
&= \boldsymbol{AC}.
\end{align}
$$

类似地，利用第一、第四个 Penrose 条件，有：

$$
\begin{align}
\boldsymbol{BA} = \boldsymbol{CA}.
\end{align}
$$

联立两式，得：

$$
\begin{align}
\boldsymbol{B} = \boldsymbol{BAB} = \boldsymbol{BAC} = \boldsymbol{CAC} = \boldsymbol{C}.
\end{align}
$$

因此，矩阵 $\boldsymbol{A}$ 的 Moore-Penrose 广义逆唯一．

综上，定理得证．$\square$

:::

由上述定理及其证明可直接得到 Moore-Penrose 广义逆的若干性质．

::: theorem 14

设矩阵 $\boldsymbol{A} \in \mathbb{R}^{m \times n}$ 的秩为 $r > 0$，其紧致奇异值分解为 $\boldsymbol{A} = \boldsymbol{U}_r \boldsymbol{\Sigma}_r \boldsymbol{V}_r^{\mathrm{T}}$，则：

$$
\begin{align}
\boldsymbol{AA}^{\dagger} = \boldsymbol{U}_r \boldsymbol{U}_r^{\mathrm{T}}, \qquad \boldsymbol{A}^{\dagger}\boldsymbol{A} = \boldsymbol{V}_r \boldsymbol{V}_r^{\mathrm{T}}.
\end{align}
$$

:::

证明略．

记 $\boldsymbol{A}^{\dagger}$ 所对应的线性变换为 $\mathscr{A}^{\dagger}$．由于 $\boldsymbol{U}_r$ 与 $\boldsymbol{V}_r$ 的列向量分别构成 $\operatorname{Im}\mathscr{A}$ 与 $(\ker\mathscr{A})^{\perp}$ 的一组标准正交基，对于任意 $\boldsymbol{x} \in \mathbb{R}^n$ 与 $\boldsymbol{y} \in \mathbb{R}^m$，有：

$$
\begin{align}
\mathscr{A}^{\dagger}\mathscr{A}\boldsymbol{x} &= \boldsymbol{V}_r\boldsymbol{V}_r^{\mathrm{T}}\boldsymbol{x} = \boldsymbol{x}_{\parallel}, \\
\mathscr{A}\mathscr{A}^{\dagger}\boldsymbol{y} &= \boldsymbol{U}_r\boldsymbol{U}_r^{\mathrm{T}}\boldsymbol{y} = \boldsymbol{y}_{\parallel}.
\end{align}
$$

进一步地，由 $\boldsymbol{U}_r^{\mathrm{T}}\boldsymbol{y}_{\perp} = \boldsymbol{0}$ 可知：

$$
\begin{align}
\mathscr{A}^{\dagger}\boldsymbol{y} = \boldsymbol{V}_r\boldsymbol{\Sigma}_r^{-1}\boldsymbol{U}_r^{\mathrm{T}}\boldsymbol{y}_{\parallel} = \mathscr{A}^{\dagger}\boldsymbol{y}_{\parallel}.
\end{align}
$$

这种保留向量在指定子空间中的分量，并将其余正交分量映射为零的线性变换称为**正交投影映射**（orthogonal projection）．因此，$\mathscr{A}^{\dagger}\mathscr{A}$ 与 $\mathscr{A}\mathscr{A}^{\dagger}$ 分别为到 $(\ker\mathscr{A})^\perp$ 与 $\operatorname{Im}\mathscr{A}$ 的正交投影映射．

### 5.3 最小二乘问题中的应用

考虑一般的线性方程组：

$$
\begin{align}
\boldsymbol{Ax} = \boldsymbol{b},
\end{align}
$$

其中 $\boldsymbol{A} \in \mathbb{R}^{m \times n}$，$\boldsymbol{x} \in \mathbb{R}^n$ 为待求解向量，$\boldsymbol{b} \in \mathbb{R}^m$ 为给定向量．由线性代数相关知识可知：

- 当 $\boldsymbol{b} \notin \operatorname{Im}\mathscr{A}$ 时，方程组无解；
- 当 $\boldsymbol{b} \in \operatorname{Im}\mathscr{A}$ 且 $\rank(\boldsymbol{A}) < n$ 时，方程组有无穷多个解；
- 当 $\boldsymbol{b} \in \operatorname{Im}\mathscr{A}$ 且 $\rank(\boldsymbol{A}) = n$ 时，方程组有唯一解．

对于无解的情况，我们希望找到一个向量 $\boldsymbol{x}$，使得 $\boldsymbol{Ax}$ 尽可能接近 $\boldsymbol{b}$．于是线性方程组的求解问题被推广为如下最小二乘问题：

$$
\begin{align}
\min_{\boldsymbol{x} \in \mathbb{R}^n} \|\boldsymbol{Ax} - \boldsymbol{b}\|_2^2.
\end{align}
$$

::: remark

当原线性方程组有解时，其解集与上述最小二乘问题的解集相同．

:::

::: theorem 15 最小二乘解

设矩阵 $\boldsymbol{A} \in \mathbb{R}^{m \times n}$，向量 $\boldsymbol{b} \in \mathbb{R}^m$，则最小二乘问题：

$$
\begin{align}
\min\limits_{\boldsymbol{x} \in \mathbb{R}^n} \|\boldsymbol{Ax} - \boldsymbol{b}\|_2^2
\end{align}
$$

的全部解可以表示为：

$$
\begin{align}
\boldsymbol{x} = \boldsymbol{A}^{\dagger}\boldsymbol{b} + \boldsymbol{z}, \qquad \boldsymbol{z} \in \ker\mathscr{A}.
\end{align}
$$

:::

::: proof

由于 $\boldsymbol{AA}^{\dagger}$ 为从 $\mathbb{R}^m$ 到 $\operatorname{Im}\mathscr{A}$ 的正交投影矩阵，故对于任意向量 $\boldsymbol{x} \in \mathbb{R}^n$，有：

$$
\begin{align}
\boldsymbol{Ax} - \boldsymbol{AA}^{\dagger}\boldsymbol{b} \in \operatorname{Im}\mathscr{A}, \qquad \boldsymbol{AA}^{\dagger}\boldsymbol{b} - \boldsymbol{b} \in (\operatorname{Im}\mathscr{A})^\perp.
\end{align}
$$

因此，由勾股定理可知：

$$
\begin{align}
\|\boldsymbol{Ax} - \boldsymbol{b}\|_2^2
&= \|(\boldsymbol{Ax} - \boldsymbol{AA}^{\dagger}\boldsymbol{b}) + (\boldsymbol{AA}^{\dagger}\boldsymbol{b} - \boldsymbol{b})\|_2^2 \nonumber \\
&= \|\boldsymbol{Ax} - \boldsymbol{AA}^{\dagger}\boldsymbol{b}\|_2^2 + \|\boldsymbol{AA}^{\dagger}\boldsymbol{b} - \boldsymbol{b}\|_2^2.
\end{align}
$$

注意到第二项与 $\boldsymbol{x}$ 无关，故当且仅当第一项等于零时，$\|\boldsymbol{Ax} - \boldsymbol{b}\|_2^2$ 取得最小值，即：

$$
\begin{align}
\boldsymbol{Ax} = \boldsymbol{AA}^{\dagger}\boldsymbol{b}.
\end{align}
$$

等价地：

$$
\begin{align}
\boldsymbol{A}(\boldsymbol{x} - \boldsymbol{A}^{\dagger}\boldsymbol{b}) = \boldsymbol{0}.
\end{align}
$$

因此 $\boldsymbol{x} - \boldsymbol{A}^{\dagger}\boldsymbol{b} \in \ker\mathscr{A}$，即：

$$
\begin{align}
\boldsymbol{x} = \boldsymbol{A}^{\dagger}\boldsymbol{b} + \boldsymbol{z}, \qquad \boldsymbol{z} \in \ker\mathscr{A}. \space \square
\end{align}
$$

:::

上述定理表明，无论原线性方程组是否有解，其对应的最小二乘问题总是存在解，因此最小二乘解可以看作线性方程组的解的推广．

当 $\ker\mathscr{A} \neq \{\boldsymbol{0}\}$ 时，最小二乘解并不唯一．下面进一步探讨 Moore-Penrose 广义逆给出的解在全部最小二乘解中所具有的特殊性质．

::: theorem 16 最小范数解

设矩阵 $\boldsymbol{A} \in \mathbb{R}^{m \times n}$，向量 $\boldsymbol{b} \in \mathbb{R}^m$，则：

$$
\begin{align}
\boldsymbol{x}^* = \boldsymbol{A}^{\dagger}\boldsymbol{b}
\end{align}
$$

是最小二乘问题 $\min\limits_{\boldsymbol{x} \in \mathbb{R}^n}\|\boldsymbol{Ax} - \boldsymbol{b}\|_2^2$ 的全部解中 $2$ 范数最小的唯一解，称为**最小范数解**（minimum-norm solution）．

:::

::: proof

由定理 $15$ 可知，任意最小二乘解 $\boldsymbol{x}$ 均可表示为：

$$
\begin{align}
\boldsymbol{x} = \boldsymbol{x}^* + \boldsymbol{z}, \qquad \boldsymbol{z} \in \ker\mathscr{A}.
\end{align}
$$

注意到 $\boldsymbol{x}^* \in (\ker\mathscr{A})^{\perp}$，$\boldsymbol{x}^*$ 与 $\boldsymbol{z}$ 相互正交，由勾股定理可知：

$$
\begin{align}
\|\boldsymbol{x}\|_2^2 = \|\boldsymbol{x}^* + \boldsymbol{z}\|_2^2 = \|\boldsymbol{x}^*\|_2^2 + \|\boldsymbol{z}\|_2^2 \geq \|\boldsymbol{x}^*\|_2^2.
\end{align}
$$

上式中，等号成立当且仅当 $\boldsymbol{z} = \boldsymbol{0}$，亦即 $\boldsymbol{x} = \boldsymbol{x}^*$．$\square$

:::

![最小二乘解与其最小范数解](src/fig_005.png)

特别地，当矩阵 $\boldsymbol{A}$ 列满秩时，其紧致奇异值分解中的 $\boldsymbol{V}_r$ 为正交矩阵，且 $\boldsymbol{A}^{\mathrm{T}}\boldsymbol{A}$ 非奇异．此时：

$$
\begin{align}
(\boldsymbol{A}^{\mathrm{T}}\boldsymbol{A})^{-1}\boldsymbol{A}^{\mathrm{T}}
&= (\boldsymbol{V}_r \boldsymbol{\Sigma}_r^2 \boldsymbol{V}_r^{\mathrm{T}})^{-1} \boldsymbol{V}_r \boldsymbol{\Sigma}_r \boldsymbol{U}_r^{\mathrm{T}} \nonumber \\
&= \boldsymbol{V}_r \boldsymbol{\Sigma}_r^{-2} \boldsymbol{V}_r^{\mathrm{T}} \boldsymbol{V}_r \boldsymbol{\Sigma}_r \boldsymbol{U}_r^{\mathrm{T}} \nonumber \\
&= \boldsymbol{V}_r \boldsymbol{\Sigma}_r^{-1} \boldsymbol{U}_r^{\mathrm{T}} \nonumber \\
&= \boldsymbol{A}^{\dagger}.
\end{align}
$$

因此，对于列满秩的矩阵 $\boldsymbol{A}$，有：

$$
\begin{align}
\boldsymbol{A}^{\dagger} = (\boldsymbol{A}^{\mathrm{T}}\boldsymbol{A})^{-1}\boldsymbol{A}^{\mathrm{T}}.
\end{align}
$$

相应地，最小二乘问题的最小范数解为：

$$
\begin{align}
\boldsymbol{x}^* = (\boldsymbol{A}^{\mathrm{T}}\boldsymbol{A})^{-1}\boldsymbol{A}^{\mathrm{T}}\boldsymbol{b}.
\end{align}
$$

