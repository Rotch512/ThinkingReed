# 卷积

## 1. 卷积

卷积最早由 Euler 提出，用于研究微分方程. 其完整定义如下：

::: definition 1.1 卷积（Convolution）
设 $f, \space g \in L(\mathbb{R})$ 是两个（Lebesgue）可积函数，定义它们的**卷积**为：
$$
\begin{equation}
(f \ast g)(x) = \int_{-\infty}^{+\infty} f(y) g(x - y) \mathrm{d}y, \space x \in \mathbb{R}.
\end{equation}
$$
:::
对于卷积函数的存在性，有如下定理：

::: theorem 1.2
若 $f \in L^p(\mathbb{R}), \space g \in L^q(\mathbb{R})$，且 $\frac{1}{p} + \frac{1}{q} = 1$，则积分 $\int_{-\infty}^{+\infty} f(y) g(x - y) \mathrm{d}y$ 收敛.
:::

::: proof
由 Hölder 不等式，得：
$$
\begin{equation}
\int_{-\infty}^{+\infty} | f(y) g(x - y) | \mathrm{d}y \leq \left(\int_{-\infty}^{+\infty} | f(y) |^p \mathrm{d}y \right)^\frac{1}{p} \cdot \left(\int_{-\infty}^{+\infty} | g(x - y) |^q \mathrm{d}y \right)^\frac{1}{q}
\end{equation}
$$
由积分的平移不变性得：
$$
\begin{equation}
\int_{-\infty}^{+\infty} | g(x - y) |^q \mathrm{d}y = \int_{-\infty}^{+\infty} | g(y) |^q \mathrm{d}y.
\end{equation}
$$
综上所述，可知当式 $(2)$ 右侧收敛，故 $f(y) g(x - y)$ 关于 $y$ 绝对可积，从而可积. $\square$ 
:::

对于高维的情况，卷积可推广为：

::: definition 1.1' 卷积（Convolution）
设 $f, \space g \in L(\mathbb{R}^d)$ 是两个 $d$ 元（Lebesgue）可积函数，定义它们的卷积为：
$$
\begin{equation}
(f \ast g)(\boldsymbol{x}) = \int_{\mathbb{R}^d} f(\boldsymbol{y}) g(\boldsymbol{x} - \boldsymbol{y}) \mathrm{d}\boldsymbol{y}, \space \boldsymbol{x} \in \mathbb{R}^d
\end{equation}
$$
:::
在 1778 年，卷积的应用被进一步推广，Laplace 将卷积应用至概率论研究中，并进一步推导出了中心极限定理. Laplace 的研究可简述为：设 $X$ 和 $Y$ 是两个独立的随机变量，它们的概率密度函数分别为 $f(x), \space g(x)$，则它们的和 $Z = X + Y$ 的概率密度函数为：
$$
\begin{equation}
h(z) = \int_{-\infty}^{+\infty} f(x) g(z - x) \mathrm{d}x.
\end{equation}
$$
在 1882 年，Fourier 在《热的解析理论》中提出了著名的 Fourier 变换及卷积定理：

::: theorem 1.3
设 $f, \space g \in L(\mathbb{R})$ 是两个（Lebesgue）可积函数，用 $\mathcal{F}( \cdot )$ 表示函数的 Fourier 变换，则：
$$
\begin{equation}
\mathcal{F}(f \ast g) = \mathcal{F}(f) \cdot \mathcal{F}(g).
\end{equation}
$$
:::

## 2. 离散卷积

在 19 世纪末至 20 世纪初，数学家开始将卷积应用到离散情况，至 20 世纪 30 年代，卷积一词才被明确分为连续和离散两种情况. 其中第一节提到的卷积称为**连续卷积**；离散卷积的定义如下：

::: definition 2.1 离散卷积（Discrete Convolution）
设 $f, \space g: \mathbb{Z} \rightarrow \mathbb{R}$，定义它们的**离散卷积**为：
$$
\begin{equation}
(f \ast g)(n) = \sum\limits_{i = -\infty}^{+\infty} f(i) \cdot g(n - i) = \sum\limits_{i + j = n} f(i) \cdot g(j), \space n \in \mathbb{N}_+.
\end{equation}
$$
:::
::: remark
对于任意的数列 $A = \{ a_k \}_{k = 1}^{+\infty}$ 和 $B = \{ b_k \}_{k = 1}^{+\infty}$，它们可以看作 $\mathbb{Z}$ 上的离散函数：
$$
\begin{equation}
A(k) = \begin{cases}
a_k, & k \geq 1 \\
0, & k < 1
\end{cases}, \quad
B(k) = \begin{cases}
b_k, & k \geq 1 \\
0, & k < 1
\end{cases}.
\end{equation}
$$
于是可以定义**数列上的卷积**为：
$$
\begin{equation}
(A \ast B)(n) = \sum\limits_{i + j = n} a_i b_j = \sum\limits_{i = 1}^{n - 1} a_i b_{n - i}, \space n \in \mathbb{N}_+.
\end{equation}
$$
:::
::: remark
对于任意的 $d \space (d \in \mathbb{N}_+)$ 维向量 $\boldsymbol{a} = (a_1, \space \dots, \space a_d), \space \boldsymbol{b} = (b_1, \space \dots, \space b_d)$，它们可以看作从第 $(d + 1)$ 项开始恒为 $0$ 的数列. 利用数列的卷积可以定义**向量上的卷积**为：
$$
\begin{equation}
(\boldsymbol{a} \ast \boldsymbol{b})(n) = \sum\limits_{i + j = n} a_i b_j = \sum\limits_{i = 1}^{n - 1} a_i b_{n - i}, \space n = 1, \space \dots, \space d.
\end{equation}
$$
:::
下面我们将离散卷积扩展到更高维：

::: definition 2.1' 离散卷积（Discrete Convolution）
设 $f, \space g: \mathbb{Z}^d \rightarrow \mathbb{R}$，定义它们的**离散卷积**为：
$$
\begin{equation}
(f \ast g)(\boldsymbol{n}) = \sum\limits_{\boldsymbol{i} + \boldsymbol{j} = \boldsymbol{n}} f(\boldsymbol{i}) \cdot g(\boldsymbol{j}), \space \boldsymbol{n}, \space \boldsymbol{i}, \space \boldsymbol{j} \in \mathbb{Z}^d.
\end{equation}
$$
:::
::: remark
类似前文的讨论，对于矩阵 $\boldsymbol{A} \in \mathbb{R}^{M \times N}, \space \boldsymbol{B} \in \mathbb{R}^{m \times n}$，它们可看作 $\mathbb{Z}^2$ 上的离散函数：
$$
\begin{equation}
A(i, \space j) = \begin{cases}
a_{ij}, & 1 \leq i \leq M, \space 1 \leq j \leq N \\
0, & \text{otherwise}
\end{cases}, \quad
B(i, \space j) = \begin{cases}
b_{ij}, & 1 \leq i \leq m, \space 1 \leq j \leq n \\
0, & \text{otherwise}
\end{cases}.
\end{equation}
$$
于是可定义**矩阵上的卷积**：
$$
\begin{equation}
(\boldsymbol{A} \ast \boldsymbol{B})(i, \space j) = \sum\limits_{\substack{k + s = i \\ l + t = j}} a_{kl} b_{st}.
\end{equation}
$$
:::
注意，这里我们并未要求 $\boldsymbol{A}$ 与 $\boldsymbol{B}$ 的阶数相同，对于向量上的卷积，也可不作此要求. 此外，我们补充膨胀卷积的定义：

::: definition 2.2 膨胀卷积（Dilated Convolution）
设 $f, \space g: \mathbb{Z} \rightarrow \mathbb{R}$，定义它们的 **$m$-膨胀卷积**为：
$$
\begin{equation}
(f \ast_m g)(n) = \sum\limits_{i = -\infty}^{+\infty} f(i) \cdot g(n - mi) = \sum\limits_{i + mj = n} f(i) \cdot g(j), \space n, \space m \in \mathbb{N}_+.
\end{equation}
$$
:::
对于数列、向量、矩阵以及多元情况，我们同样可以定义其离散卷积. 我们以矩阵为例说明：

设 $$\boldsymbol{A} \in \mathbb{R}^{M \times N}, \space \boldsymbol{B} \in \mathbb{R}^{m \times n}$$，则它们的 $m$-膨胀卷积为：
$$
\begin{equation}
(\boldsymbol{A} \ast_m \boldsymbol{B})(i, \space j) = \sum\limits_{\substack{k + ms = i \\ l + mt = j}} a_{kl} b_{st}.
\end{equation}
$$

## 3. 矩阵的内外卷积

下面我们对矩阵上的卷积进行进一步讨论，我们给出矩阵的内卷积的定义：

::: definition 3.1 内卷积（Inner Convolution）
矩阵 $\boldsymbol{A} \in \mathbb{R}^{M \times N}, \space \boldsymbol{B} \in \mathbb{R}^{m \times n}$，其中 $M \geq m, \space N \geq n$. 定义它们的**内卷积**为：
$$
\begin{equation}
\boldsymbol{A} \overset{\smile}{\ast} \boldsymbol{B} = \Big[ (\boldsymbol{A} \ast \boldsymbol{B}) (i + m, \space j + n) \Big]_{i, j} \in \mathbb{R}^{(M - m + 1) \times (N - n + 1)}.
\end{equation}
$$
:::
容易证明，对于每对 $(i, \space j)$，$(\boldsymbol{A} \ast \boldsymbol{B}) (i + m, \space j + n)$ 是 $mn$ 个项的和，即：
$$
\begin{equation}
(\boldsymbol{A} \ast \boldsymbol{B}) (i + m, \space j + n) = \sum\limits_{s = 1}^{m} \sum\limits_{t = 1}^{n} a_{i + m - s, j + n - t} b_{st}.
\end{equation}
$$
我们使用 3D 图来对内卷积运算进行直观解读，设：
$$
\begin{equation}
\boldsymbol{A} = \begin{bmatrix}
1 & 2 & 3\\
4 & 5 & 6 \\
7 & 8 & 9
\end{bmatrix}, \space 
\boldsymbol{B} = \begin{bmatrix}
2 & 3\\
4 & 5
\end{bmatrix}.
\end{equation}
$$
则 $\boldsymbol{A} \overset{\smile}{\ast} \boldsymbol{B} \in \mathbb{R}^{2 \times 2}$. 考察 $(i, \space j) = (1, \space 1)$，则 $(\boldsymbol{A} \ast \boldsymbol{B}) (i + m, \space j + n)$ 相当于 $\boldsymbol{A}(1,2; \space 1,2)$ 旋转 $180 \degree$ 后（简记为 $\mathrm{rot180} [\boldsymbol{A}(1,2; \space 1,2)]$）与 $\boldsymbol{B}$ 的 Hadamard 积，故：
$$
\begin{align}
(\boldsymbol{A} \ast \boldsymbol{B}) (1 + 2, \space 1 + 2) &= \sum\limits_{s = 1}^{2} \sum\limits_{t = 1}^{2} a_{3 - s, 3 - t} b_{st} \nonumber \\
&= a_{22} b_{11} + a_{21} b_{12} + a_{12} b_{21} + a_{11} b_{22} \nonumber \\
&= (5 \times 2) + (4 \times 3) + (2 \times 4) + (1 \times 5) \nonumber \\
&= 35.
\end{align}
$$
![1](src/1.png)

对于 $(i, \space j) = (1, \space 2)$、$(i, \space j) = (2, \space 1)$ 及 $(i, \space j) = (2, \space 2)$，它们分别相当于 $\mathrm{rot180} [\boldsymbol{A}(1,2; \space 2,3)]$、$\mathrm{rot180} [\boldsymbol{A}(2,3; \space 1,2)]$ 及 $\mathrm{rot180} [\boldsymbol{A}(2,3; \space 2,3)]$ 与 $\boldsymbol{B}$ 的 Hadamard 积，即：
$$
\begin{equation}
\boldsymbol{A} \overset{\smile}{\ast} \boldsymbol{B} = \begin{bmatrix}
35 & 49 \\
77 & 91
\end{bmatrix}.
\end{equation}
$$
我们同样可以定义内卷积的膨胀卷积：

::: definition 3.2 膨胀内卷积（Dilated Inner Convolution）
矩阵 $\boldsymbol{A} \in \mathbb{R}^{M \times N}, \space \boldsymbol{B} \in \mathbb{R}^{m \times n}$，其中 $M \geq m, \space N \geq n$. 定义它们的**$(u, \space v)$-内卷积**为：
$$
\begin{equation}
\boldsymbol{A} \overset{\smile}{\ast}_{(u, v)} \boldsymbol{B} = \Big[ (\boldsymbol{A} \ast \boldsymbol{B}) (u(i - 1) + 1 + m, \space v(j - 1) + 1 + n) \Big]_{i, j} \in \mathbb{R}^{\lfloor \frac{M - m + u}{u} \rfloor \times \lfloor \frac{N - n + v}{v} \rfloor}, \space u, \space v \in \mathbb{N}_+.
\end{equation}
$$
:::
同样地，我们使用 3D 图来对膨胀内卷积运算进行直观解读，设：
$$
\begin{equation}
\boldsymbol{A} = \begin{bmatrix}
1.1 & 1.2 & 1.3 & 1.4 & 1.5 & 1.6 \\
2.1 & 2.2 & 2.3 & 2.4 & 2.5 & 2.6 \\
3.1 & 3.2 & 3.3 & 3.4 & 3.5 & 3.6 \\
4.1 & 4.2 & 4.3 & 4.4 & 4.5 & 4.6 \\
5.1 & 5.2 & 5.3 & 5.4 & 5.5 & 5.6 \\
6.1 & 6.2 & 6.3 & 6.4 & 6.5 & 6.6
\end{bmatrix}, \space 
\boldsymbol{B} = \begin{bmatrix}
1 & 2 & 3 \\
4 & 5 & 6 \\
7 & 8 & 9
\end{bmatrix}.
\end{equation}
$$
由考虑膨胀系数 $(u, \space v) = (2, \space 2)$，由 $\lfloor \frac{6 - 3 + 2}{2} \rfloor = 2$ 知 $\boldsymbol{A} \overset{\smile}{\ast}_{(2, 2)} \boldsymbol{B} \in \mathbb{R}^{2 \times 2}$. 考察膨胀内卷积的 $(i, \space j) = (1, \space 2)$ 元，其值为：$(\boldsymbol{A} \ast \boldsymbol{B}) (4, \space 6)$，即：
$$
\begin{align}
\left( \boldsymbol{A} \ast \boldsymbol{B} \right)(4, \space 6) &= \sum_{s = 1}^{3} \sum_{t = 1}^{3} a_{4 - s,\ 6 - t} b_{s, t} \nonumber \\
&= \left( 3.5 \times 1 \right) + \left( 3.4 \times 2 \right) + \left( 3.3 \times 3 \right) \nonumber \\
&\quad + \left( 2.5 \times 4 \right) + \left( 2.4 \times 5 \right) + \left( 2.3 \times 6 \right) \nonumber \\
&\quad + \left( 1.5 \times 7 \right) + \left( 1.4 \times 8 \right) + \left( 1.3 \times 9 \right) \nonumber \\
&= 3.5 + 6.8 + 9.9 + 10.0 + 12.0 + 13.8 + 10.5 + 11.2 + 11.7 \nonumber \\
&= 89.4
\end{align}
$$
![2](src/2.png)

对于膨胀内卷积的 $(i, \space j) = (1, \space 1)$、$(i, \space j) = (2, \space 1)$ 及 $(i, \space j) = (2, \space 2)$ 元，它们分别为 $(\boldsymbol{A} \ast \boldsymbol{B}) (4, \space 4)$、$(\boldsymbol{A} \ast \boldsymbol{B}) (6, \space 4)$ 和 $(\boldsymbol{A} \ast \boldsymbol{B}) (6, \space 6)$，即：
$$
\begin{equation}
\boldsymbol{A} \overset{\smile}{\ast}_{(2, 2)} \boldsymbol{B} = \begin{bmatrix}
80.4 & 89.4 \\
170.4 & 179.4
\end{bmatrix}.
\end{equation}
$$
我们发现，在内卷积计算中，位于边缘的元素参与计算次数少于位于中心的元素，为避免这种情况，我们定义了外卷积：

::: definition 3.3 外卷积（Outer Convolution）
矩阵 $\boldsymbol{A} \in \mathbb{R}^{M \times N}, \space \boldsymbol{B} \in \mathbb{R}^{m \times n}$，其中 $M \geq m, \space N \geq n$. 定义它们的 **$(w, z, u, v)$-外卷积**为：
$$
\begin{equation}
\boldsymbol{A} \overset{\frown}{\ast}_{(w, z, u, v)} \boldsymbol{B} = \widetilde{\boldsymbol{A}}_{(w, z)} \overset{\smile}{\ast}_{u, v} \boldsymbol{B} \in \mathbb{R}^{\lfloor \frac{M - m + 2w + u}{u} \rfloor \times \lfloor \frac{N - n + 2z + v}{v} \rfloor}, \space w, \space z, \space u, \space v \in \mathbb{N}_+
\end{equation}
$$
其中：
$$
\begin{equation}
\widetilde{\boldsymbol{A}}_{(w, z)}(i, \space j) = \begin{cases}
a_{i - w, j - z}, & w + 1 \leq i \leq M + w, \space z + 1 \leq j \leq N + z \\
0, & \text{otherwise}
\end{cases} \in \mathbb{R}^{(M + 2w) \times (N + 2z)}
\end{equation}.
$$
特别地，当 $w = m - 1$，$z = n - 1$ 时，$(m - 1, n - 1, u, v)$-外卷积又称为 **$(u, v)-$标准外卷积**，记为 $\boldsymbol{A} \overset{\frown}{\ast}_{(u, v)} \boldsymbol{B}$.
:::

实际上，$\widetilde{\boldsymbol{A}}_{(w, z)}$ 相当于以 $\boldsymbol{A}$ 为中心，周围添加 $w$ 行、$z$ 列 $0$ 而成的矩阵. 仍以式 $(18)$ 中的 $\boldsymbol{A}, \space \boldsymbol{B}$ 为例，当 $w = z = 1$ 时，有：
$$
\begin{equation}

\widetilde{\boldsymbol{A}}_{(1, 1)} = \begin{bmatrix}
0 & 0 & 0 & 0 & 0 \\
0 & 1 & 2 & 3 & 0 \\
0 & 4 & 5 & 6 & 0 \\
0 & 7 & 8 & 9 & 0 \\
0 & 0 & 0 & 0 & 0
\end{bmatrix}.
\end{equation}
$$
容易得到它们的 $(w, z, u, v)$-外卷积（这也是它们的 $(u, v)$-标准外卷积）：

$$
\begin{equation}
\boldsymbol{A} \overset{\frown}{\ast}_{(1, 1, 1, 1)} \boldsymbol{B} = \begin{bmatrix}
2 & 7 & 12 & 9 \\
12 & 35 & 49 & 33 \\
30 & 77 & 91 & 57 \\
28 & 67 & 76 & 45
\end{bmatrix}.
\end{equation}
$$
结合上述定义，显然有：
$$
\begin{equation}
\boldsymbol{A} \overset{\smile}{\ast} \boldsymbol{B}_{(1, 1)} = \boldsymbol{A} \overset{\smile}{\ast} \boldsymbol{B}, \space \boldsymbol{A} \overset{\frown}{\ast}_{(0, 0, u, v)} \boldsymbol{B} = \boldsymbol{A} \overset{\smile}{\ast}_{(u, v)} \boldsymbol{B}, \space u, \space v \in \mathbb{N}_+.
\end{equation}
$$

接下来，我们讨论内卷积运算下的偏导数计算.

::: theorem 3.3
令 $\boldsymbol{C} = \boldsymbol{A} \overset{\smile}{\ast} \boldsymbol{B}$，$E(\boldsymbol{C})$ 是关于 $\boldsymbol{C}$ 的可微函数，则下列链式法则成立：
$$
\begin{align}
\frac{\partial E}{\partial \boldsymbol{B}} &= \frac{\partial E}{\partial \boldsymbol{C}} \cdot \frac{\partial \boldsymbol{C}}{\partial \boldsymbol{B}} = \mathrm{rot180}(\boldsymbol{A}) \overset{\smile}{\ast} \frac{\partial E}{\partial \boldsymbol{C}}, \\
\frac{\partial E}{\partial \boldsymbol{A}} &= \frac{\partial E}{\partial \boldsymbol{C}} \cdot \frac{\partial \boldsymbol{C}}{\partial \boldsymbol{A}} = \frac{\partial E}{\partial \boldsymbol{C}} \overset{\frown}{\ast} \mathrm{rot180}(\boldsymbol{B}).
\end{align}
$$
:::
::: proof
对于式 $(39)$，有：
$$
\begin{equation}
\mathrm{LHS} = \left[ \frac{\partial E}{\partial b_{st}} \right]_{s, t = 1}^{m, n} = \left[ \sum\limits_{i = 1}^{M - m + 1} \sum\limits_{j = 1}^{N - n + 1} \frac{\partial E}{\partial c_{ij}} \cdot \frac{\partial c_{ij}}{\partial b_{st}} \right].
\end{equation}
$$
其中 $c_{ij} = (\boldsymbol{A} \ast \boldsymbol{B}) (i + m, \space j + n) = \sum\limits_{s = 1}^{m} \sum\limits_{t = 1}^{n} a_{i + m - s, j + n - t} b_{st}$，故：
$$
\begin{equation}
\frac{\partial c_{ij}}{\partial b_{st}} = a_{i + m - s, j + n - t}.
\end{equation}
$$
于是有：
$$
\begin{equation}
\mathrm{LHS} = \left[ \sum\limits_{i = 1}^{M - m + 1} \sum\limits_{j = 1}^{N - n + 1} \frac{\partial E}{\partial c_{ij}} \cdot a_{i + m - s, j + n - t} \right].
\end{equation}
$$
又因为：
$$
\begin{align}
\mathrm{RHS} &= \left[ \left( \mathrm{rot180} (\boldsymbol{A}) \ast \frac{\partial E}{\partial \boldsymbol{C}} \right) (s + (M - m + 1), \space t + (N - n + 1)) \right]_{s, t = 1}^{m, n} \nonumber \\
&= \left[ \sum\limits_{i = 1}^{M - m + 1} \sum\limits_{j = 1}^{N - n + 1} \frac{\partial E}{\partial c_{ij}} \cdot a_{M - [s + (M - m + 1) - i] + 1, N - [t + (N - n + 1) - j] + 1} \right] \nonumber \\
&= \left[ \sum\limits_{i = 1}^{M - m + 1} \sum\limits_{j = 1}^{N - n + 1} \frac{\partial E}{\partial c_{ij}} \cdot a_{i + m - s, j + n - t} \right] \nonumber \\
&= \mathrm{LHS}.
\end{align}
$$
于是式 $(39)$ 成立. 下面证明式 $(40)$：
$$
\begin{equation}
\mathrm{LHS} = \left[ \frac{\partial E}{\partial a_{kl}} \right]_{k, l = 1}^{M, N} = \left[ \sum\limits_{i = 1}^{M - m + 1} \sum\limits_{j = 1}^{N - n + 1} \frac{\partial E}{\partial c_{ij}} \cdot \frac{\partial c_{ij}}{\partial a_{kl}} \right].
\end{equation}
$$
其中：
$$
\begin{align}
c_{ij} &= (\boldsymbol{A} \ast \boldsymbol{B}) (i + m, \space j + n) = \sum\limits_{s = 1}^{m} \sum\limits_{t = 1}^{n} a_{i + m - s, j + n - t} b_{st} \nonumber \\
&\xlongequal{(k, l) = (i + m - s, j + n - t)} \sum\limits_{k = i}^{i + m - 1}\sum\limits_{l = j}^{j + n - 1} a_{kl} b_{i + m - k, j + n - l}.
\end{align}
$$
于是 $\frac{\partial c_{ij}}{\partial a_{kl}}$ 在 $i \leq k \leq i + m - 1$ 且 $j \leq l \leq j + n - 1$ 时为 $b_{i + m - k, j + n - t}$，在其余情况下为 $0$. 故式 $(36)$ 可化为：
$$
\begin{equation}
\mathrm{LHS} = \left[ \sum\limits_{i = \max\{1, k - m + 1\}}^{\min\{m, k\}} \sum\limits_{j = \max\{1, l - n + 1\}}^{\min\{n, l\}} \frac{\partial E}{\partial c_{ij}} \cdot b_{i + m - k, j + n - l} \right].
\end{equation}
$$
将 $\frac{\partial E}{\partial \boldsymbol{C}}$ 替换为 $\boldsymbol{D} = \widetilde{ \left[ \frac{\partial E}{\partial \boldsymbol{C}} \right]}_{(m - 1, n - 1)} \in \mathbb{R}^{(M + m - 1) \times (N + n - 1)}$，令 $i' = i + m - 1$，$j' = j + n - 1$，仍记为 $i, \space j$，得：
$$
\begin{align}
\mathrm{LHS} &= \left[ \sum\limits_{i = k}^{k + m - 1} \sum\limits_{j = l}^{l + n - 1} \boldsymbol{D}(i, j) \cdot b_{i - k + 1, j - l + 1} \right] \nonumber \\
&= \left[ \sum\limits_{i = k}^{k + m - 1} \sum\limits_{j = l}^{l + n - 1} \boldsymbol{D}(i, j) \cdot b_{m - (m - i + k) + 1, n - (n - j + l) + 1} \right] \nonumber \\
&= \left[ \sum\limits_{i = k}^{k + m - 1} \sum\limits_{j = l}^{l + n - 1} \boldsymbol{D}(i, j) \cdot \mathrm{rot180}\boldsymbol{B}(m - i + k, n - j + l) \right] \nonumber \\
&= \left[ \left( \boldsymbol{D} \ast \mathrm{rot180}\boldsymbol{B} \right)(m + k, n + l) \right].
\end{align}
$$
由内卷积定义，得：
$$
\begin{align}
\mathrm{LHS} = \boldsymbol{D} \overset{\smile}{\ast} \mathrm{rot180}\boldsymbol{B} = \frac{\partial E}{\partial \boldsymbol{C}} \overset{\frown}{\ast} \mathrm{rot180}\boldsymbol{B} = \mathrm{RHS}
\end{align}
$$
于是式 $(40)$ 成立. $\square$ 
:::

::: corollary 3.4
令 $\boldsymbol{C} = \boldsymbol{A} \overset{\smile}{\ast}_{(u, v)} \boldsymbol{B}$，$E(\boldsymbol{C})$ 是关于 $\boldsymbol{C}$ 的可微函数，则下列链式法则成立：
$$
\begin{align}
\frac{\partial E}{\partial \boldsymbol{B}} &= \frac{\partial E}{\partial \boldsymbol{C}} \cdot \frac{\partial \boldsymbol{C}}{\partial \boldsymbol{B}} = \mathrm{rot180}(\boldsymbol{A}) \overset{\smile}{\ast}_{(u, v)} \frac{\partial E}{\partial \boldsymbol{C}}, \\
\frac{\partial E}{\partial \boldsymbol{A}} &= \frac{\partial E}{\partial \boldsymbol{C}} \cdot \frac{\partial \boldsymbol{C}}{\partial \boldsymbol{A}} = \frac{\partial E}{\partial \boldsymbol{C}} \overset{\frown}{\ast}_{(u, v)} \mathrm{rot180}(\boldsymbol{B}).
\end{align}
$$
:::
证明略.
