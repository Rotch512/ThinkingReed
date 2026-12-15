# 第二章 无约束最优化方法的基本结构

## 1. 最优化问题

### 1.1 无约束最优化问题与约束最优化问题

最优化问题可以分为**无约束最优化问题**与**约束最优化问题**两类：

1. **无约束最优化问题**：该问题是求一个函数的极值问题，即：
   $$
   \begin{equation}
   \min f(\boldsymbol{x}), \tag{*}
   \end{equation}
   $$
   其中 $\boldsymbol{x} \in \mathbb{R}^n$ 称为**决策变量**，$f: \mathbb{R}^n \rightarrow \mathbb{R}$ 称为**目标函数**. 称 $\boldsymbol{x}^* = \arg\min\limits_{\boldsymbol{x}} f(\boldsymbol{x})$ 为问题 $(*)$ 的**最优解**，$f(\boldsymbol{x})$ 称为**最优值**.

2. **约束最优化问题**：若极值问题受到某些条件约束，则该极值问题就成为约束最优化问题：
   $$
   \begin{align}
   &\min f(\boldsymbol{x}), \text{ s.t. } \tag{**.a} \\
   &c_i(\boldsymbol{x}) = 0, \space i \in \mathcal{E}, \tag{**.b} \\
   &c_i(\boldsymbol{x}) \geq 0, \space i \in \mathcal{I}, \tag{**.c}
   \end{align}
   $$
   其中 $c_i: \mathbb{R}^n \rightarrow \mathbb{R} \space (i \in \mathcal{E} \cup \mathcal{I})$ 称为**约束函数**，$c_i(\boldsymbol{x}) = 0$ 和 $c_i(\boldsymbol{x}) \geq 0$ 分别称为等式约束和不等式约束；$\mathcal{E} = \{1, \dots, m_e \}$ 和 $\mathcal{I} = \{ m_{\mathrm{e}} + 1, \dots, m\}$ 分别是等式约束和不等式约束的**约束指标集**，其中 $m_{\mathrm{e}} \in \mathbb{N}_+, \space m \in \mathbb{N}_+$，且 $m_{\mathrm{e}} \leq m$. 式 $(**.b)$ 和 $(**.c)$ 统称为**约束条件**. 称满足约束条件的点为**可行点**，可行点的全体称为**可行域**.

::: example
考虑 $f(x) = (x - 1)^2$，$\min f(x)$ 是无约束最优化问题，且最优解 $x^* = 1$. 若为其加入 $x \geq 2$ 的约束，则 $\min f(x), \text{ s.t. } x \geq 2$ 变为约束最优化问题，其最优解为 $x^* = 2$.
:::

问题 $(*)$ 和 $(**)$ 是最优化问题的一般形式，其它形式的最优化问题均可以变换为此种形式. 如 $\max f(\boldsymbol{x})$ 等价于 $\min \left[ -f(\boldsymbol{x}) \right]$，约束 $c_i(\boldsymbol{x}) \leq 0$ 等价于 $-c_i(\boldsymbol{x}) \geq 0$ 等.

### 1.2 最优化条件的其它分类

最优化问题根据决策变量 $\boldsymbol{x} \in \mathbb{R}^n$ 的取值是否连续，可分为**连续最优化问题**和**离散最优化问题**. 在连续最优化问题中，根据目标函数 $f(\boldsymbol{x})$ 的性质（连续性、可微性）可进一步划分为**光滑最优化问题**和**非光滑最优化问题**；前者要求目标函数及约束函数均连续可微，后者则不作要求.

此外，根据决策变量 $\boldsymbol{x}$ 是否具有线性性，最优化问题可分为**线性最优化问题**和**非线性最优化问题**，其中前者要求目标函数及约束函数关于决策变量 $\boldsymbol{x}$ 均为线性的.

## 2. 无约束最优化问题的最优性条件

我们从无约束最优化问题入手，逐步建立优化问题的相关理论. 设有无约束最优化问题：
$$
\begin{equation}
\min f(\boldsymbol{x}), \space \boldsymbol{x} \in \mathbb{R}^n.
\end{equation}
$$
::: definition 2.1 全局最优解
$\boldsymbol{x}^* \in \mathbb{R}^n$：若对任意 $\boldsymbol{x} \in \mathbb{R}^n$，$f(\boldsymbol{x}) \geq f(\boldsymbol{x}^*)$，则称 $\boldsymbol{x}^*$ 为问题 $(*)$ 的**全局最优解**；若对任意 $\boldsymbol{x} \not = \boldsymbol{x}^*$，不等号严格成立，则称 $\boldsymbol{x}^*$ 为问题 $(*)$ 的**严格全局最优解**.
:::

::: definition 2.2 局部最优解
$\boldsymbol{x}^* \in \mathbb{R}^n$：若存在 $\varepsilon > 0$，使得任意 $\boldsymbol{x} \in \mathbb{R}^n, \space \| \boldsymbol{x} - \boldsymbol{x}^* \|_2 < \varepsilon$，有 $f(\boldsymbol{x}) \geq f(\boldsymbol{x}^*)$，则称 $\boldsymbol{x}^*$ 为问题 $(*)$ 的**局部最优解**；若对任意 $\| \boldsymbol{x} - \boldsymbol{x}^* \|_2 < \varepsilon, \space \boldsymbol{x} \not= \boldsymbol{x}^*$，不等号严格成立，则称 $\boldsymbol{x}^*$ 为问题 $(*)$ 的**严格局部最优解**.
:::

对于问题 $(*)$，我们的求解目标是最优解（极小值点） $\boldsymbol{x}^*$，即：
$$
\begin{equation}
\boldsymbol{x}^* = \arg\min\limits_{\boldsymbol{x} \in \mathbb{R}^n} f(\boldsymbol{x}).
\end{equation}
$$
下面给出 $\boldsymbol{x}^*$ 是问题 $(*)$ 的局部最优解的充分和必要条件：

::: theorem 2.3 一阶必要条件
$f(\boldsymbol{x}) \in C^1$，$\boldsymbol{x}^*$ 为 $f$ 的一个局部极小值点，则 $\nabla f(\boldsymbol{x}^*) = \boldsymbol{0}$.
:::

::: proof
由 $\boldsymbol{x}^*$ 是 $f$ 的局部极小值知，存在 $\varepsilon > 0$，使得对任意 $\| \boldsymbol{x} - \boldsymbol{x}^* \|_2 < \varepsilon$，成立 $f(\boldsymbol{x}^*) \leq f(\boldsymbol{x})$. 反设 $\nabla f(\boldsymbol{x}^*) \not= 0$，则存在 $\boldsymbol{d} \in \mathbb{R}^n$，使得 $\boldsymbol{d}^{\mathrm{T}} \nabla f(\boldsymbol{x}^*) < 0$，例如可取 $\boldsymbol{d} = -\nabla f(\boldsymbol{x}^*)$. 由 $\nabla f$ 连续性可知，存在 $0 < \delta < \varepsilon$，使得：
$$
\begin{equation}
\boldsymbol{d}^{\mathrm{T}} \nabla f(\boldsymbol{x}^* + \alpha \boldsymbol{d}) < 0, \space \alpha \in (0, \delta).
\end{equation}
$$
由 $f$ 在 $\boldsymbol{x}^*$ 处一阶 Taylor公式可知，对于任意 $\alpha_1 \in (0, \delta)$，存在 $\alpha \in (0, \alpha_1)$，使得：
$$
\begin{equation}
f(\boldsymbol{x}^* + \alpha_1 \boldsymbol{d}) = f(\boldsymbol{x}^*) + \alpha_1 \boldsymbol{d}^{\mathrm{T}} \nabla f(\boldsymbol{x}^* + \alpha \boldsymbol{d}).
\end{equation}
$$
因而 $f(\boldsymbol{x}^* + \alpha_1 \boldsymbol{d}) < f(\boldsymbol{x}^*)$，矛盾. $\square$ 
:::

::: theorem 2.4 二阶必要条件
$f(\boldsymbol{x}) \in C^2$，$\boldsymbol{x}^*$ 为 $f$ 的一个局部极小值点，则：$\nabla^2 f(\boldsymbol{x}^*)$ 半正定.
:::

::: proof
存在 $\varepsilon > 0$，使得对任意 $\| \boldsymbol{x} - \boldsymbol{x}^* \|_2 < \varepsilon$，成立 $f(\boldsymbol{x}^*) \leq f(\boldsymbol{x})$. 假设在 $\boldsymbol{x}^*$ 处，存在 $\boldsymbol{d} \in \mathbb{R}^n$，使得 $\boldsymbol{d}^{\mathrm{T}} \nabla^2 f(\boldsymbol{x}^*) \boldsymbol{d} < 0$，则由 $\nabla^2 f$ 连续性可知，存在 $0 < \delta < \varepsilon$，使得：
$$
\begin{equation}
\boldsymbol{d}^{\mathrm{T}} \nabla^2 f(\boldsymbol{x}^* + \alpha \boldsymbol{d}) \boldsymbol{d} < 0, \space \alpha \in (0, \delta).
\end{equation}
$$
由 $f$ 在 $\boldsymbol{x}^*$ 处二阶 Taylor 公式及 $\text{Thm 2.3}$ 可知，对于任意 $\alpha_1 \in (0, \delta)$，存在 $\alpha \in (0, \alpha_1)$，使得：
$$
\begin{equation}
f(\boldsymbol{x}^* + \alpha_1 \boldsymbol{d}) = f(\boldsymbol{x}^*) + \frac{1}{2}\alpha_1^2 \boldsymbol{d}^{\mathrm{T}} \nabla^2 f(\boldsymbol{x}^* + \alpha \boldsymbol{d}) \boldsymbol{d}.
\end{equation}
$$
因而 $f(\boldsymbol{x}^* + \alpha_1 \boldsymbol{d}) < f(\boldsymbol{x}^*)$，矛盾. $\square$ 
:::

上述条件不是充分的. 考虑 $f(x) = x^3$，在 $x = 0$ 处有 $\nabla f(0) = 0$ 及 $\nabla^2 f(0) = 0$，但 $x = 0$ 不是 $f$ 局部极小值点.

::: theorem 2.5 二阶充分条件
$f(\boldsymbol{x}) \in C^2$，$\nabla f(\boldsymbol{x}^*) = \boldsymbol{0}$， 则当 $\nabla^2 f(\boldsymbol{x}^*)$ 正定时，$\boldsymbol{x}^*$ 是 $f$ 的严格局部最小值点.
:::

::: proof
对任意单位向量 $\boldsymbol{d} \in \mathbb{R}^n$，$f(\boldsymbol{x})$ 在 $\boldsymbol{x}^*$ 的 Taylor 公式为：
$$
\begin{equation}
f(\boldsymbol{x}^* + \alpha \boldsymbol{d}) = f(\boldsymbol{x}^*) + \frac{1}{2} \alpha^2 \boldsymbol{d}^{\mathrm{T}} \nabla^2 f(\boldsymbol{x}^*) \boldsymbol{d} + o(\alpha^2).
\end{equation}
$$
由 $\nabla^2 f(\boldsymbol{x}^*)$ 正定性知，关于 $\boldsymbol{d}$ 的连续函数 $\boldsymbol{d}^{\mathrm{T}} \nabla^2 f(\boldsymbol{x}^*) \boldsymbol{d}$ 在有界闭集 $\{ \boldsymbol{d} : \| \boldsymbol{d} \|_2 = 1\}$ 上有正最小值，即存在 $\gamma > 0$，对任意单位向量 $\boldsymbol{d}$，有：
$$
\begin{equation}
\boldsymbol{d}^{\mathrm{T}} \nabla^2 f(\boldsymbol{x}^*) \boldsymbol{d} \geq \gamma.
\end{equation}
$$
因而有：
$$
\begin{equation}
f(\boldsymbol{x}^* + \alpha_1 \boldsymbol{d}) \geq f(\boldsymbol{x}^*) + \frac{1}{2} \gamma \alpha^2 + o(\alpha^2).
\end{equation}
$$
由此可知，存在 $\varepsilon > 0$，当 $\alpha \in (0, \varepsilon)$ 时，有：
$$
\begin{equation}
f(\boldsymbol{x}^* + \alpha_1 \boldsymbol{d}) > f(\boldsymbol{x}^*).
\end{equation}
$$
即：$\boldsymbol{x}^*$ 是 $f$ 的严格局部最小值. $\square$ 
:::

当我们引入方向导数后，有如下推论：

::: corollary 2.6 一阶必要条件
$f(\boldsymbol{x}) \in C^1$，$\boldsymbol{x}^*$ 为 $f$ 的一个局部极小值点，则 $f$ 在 $\boldsymbol{x}^*$ 处沿任意方向一阶方向导数为 $0$.
:::

::: corollary 2.7 二阶充分条件
$f(\boldsymbol{x}) \in C^2$，$f$ 在 $\boldsymbol{x}^*$ 处沿任意方向一阶方向导数为 $0$， 则当 $f$ 在 $\boldsymbol{x}^*$ 处沿任意方向二阶方向导数为正值时，$\boldsymbol{x}^*$ 是 $f$ 的严格局部最小值.
:::

::: example
考虑最优化问题：
$$
\begin{equation}
\min f(x_1, x_2) = \frac{3}{2} x_1^2 + \frac{3}{2}x_1 x_2 + x_2^2 - x_1 - 2x_2.
\end{equation}
$$
在点 $\boldsymbol{x} = \left( -\frac{4}{15}, \frac{6}{5} \right)^{\mathrm{T}}$ 处，$\nabla f(\boldsymbol{x}) = (0, 0)^{\mathrm{T}}$，$\nabla^2 f(\boldsymbol{x}) = \begin{bmatrix} 3 & \frac{3}{2} \\ \frac{3}{2} & 2 \end{bmatrix}$ 正定，则 $\boldsymbol{x}$ 是问题的最优解.
:::

## 3. 算法的属性

### 3.1 稳定点

满足 $\nabla f(\boldsymbol{x}) = 0$ 的点称为**稳定点**. 由最优性条件可知，函数的极小值点一定是稳定点，反之不然. 既非极大值点又非极小值点的稳定点称为**鞍点**.

::: example
考虑二元函数 $f(x, y) = x^2 - y^2$，$f$ 在 $(0, 0)$ 处关于维度 $x$ 取极小值，关于维度 $y$ 取极大值，显然 $\nabla f(0, 0) = 0$，但 $(0, 0)$ 既非 $f$ 的极大值点，亦非 $f$ 的极小值点. 其 $3\text{D}$ 图像及等高线图如下图所示：

![鞍点示意图](src/2-1.png)
:::

### 3.2 算法的基本结构

对于极小化问题，在一个算法中，我们先选定一个初始点 $\boldsymbol{x}_0 \in \mathbb{R}^n$，在该迭代点处，确定一个使函数下降的**下降方向**和下降的**步长**，从而求得下一个迭代点. 以此类推，我们得到迭代点列 $\{ \boldsymbol{x}_k \}$，方向列 $\{ \boldsymbol{d}_k \}$ 和步长列 $\{ \alpha_k \}$. 其中 $\{ \boldsymbol{x}_k \}$ 应收敛于问题的最优解，当给定的某种**终止准则**满足时，或者 $\boldsymbol{x}_k$ 已满足我们要求的近似最优解的精度，或者算法已经无力进一步改善迭代点，迭代结束.

对于第 $k$ 步，有：
$$
\begin{equation}
\boldsymbol{x}_{k + 1} = \boldsymbol{x}_k + \alpha_k \boldsymbol{d}_k.
\end{equation}
$$
其满足 $f(\boldsymbol{x}_{k + 1}) < f(\boldsymbol{x}_k)$. 其中，下降方向 $\boldsymbol{d}_k$ 满足 $\boldsymbol{d}_k^{\mathrm{T}} \nabla f(\boldsymbol{x}_k) < 0$（运用 Taylor 公式可证）.

在上述讨论中，我们未指明下降方向和步长的确定顺序. 事实上，根据确定顺序的不同，可将模型分为两类：

1. **线搜索法**：先确定下降方向 $\boldsymbol{d}$，再沿 $\boldsymbol{d}$ 确定步长 $\alpha$（第 $4$ 节）；
2. **信赖域法**：先限定步长 $\alpha$ 的范围，再同时确定下降方向 $\boldsymbol{d}$ 和步长 $\alpha$（第 $5$ 节）.

### 3.3 算法的终止准则

因为局部极小值点 $\boldsymbol{x}^*$ 是稳定点，因此可以使用如下式子作为终止准则：
$$
\begin{equation}
\parallel \nabla f(\boldsymbol{x}_k) \parallel \leq \varepsilon.
\end{equation}
$$
式 $(5)$ 有其局限性：当极小值点邻域内非常陡峭时，尽管该邻域中点已经相当接近极小值点，但其梯度仍可能较大，从而难以收敛. 我们可以考虑其它终止准则：
$$
\begin{equation}
\parallel \boldsymbol{x}_k - \boldsymbol{x}_{k + 1} \parallel \leq \varepsilon,
\end{equation}
$$
或者：
$$
\begin{equation}
f(\boldsymbol{x}_k) - f(\boldsymbol{x}_{k + 1}) \leq \varepsilon,
\end{equation}
$$
式 $(6)$ 和式 $(7)$ 也有其局限性：当满足条件时，只能说明算法很难再改进迭代点或迭代点处的目标函数值，并不能保证 $\| \boldsymbol{x}_k - \boldsymbol{x}^* \|$ 或 $f(\boldsymbol{x}_k) - f(\boldsymbol{x}^*)$ 很小.

### 3.4 算法的收敛性与收敛速度

若算法产生的迭代点列 $\{ \boldsymbol{x}_k \}$ 在某种范数 $\| \cdot \|$ 下满足：
$$
\begin{equation}
\lim\limits_{k \rightarrow \infty} \parallel \boldsymbol{x}_k - \boldsymbol{x}^* \parallel = 0,
\end{equation}
$$
则称算法是**收敛**的. 进一步地，若任选 $\boldsymbol{x}_0$ 都能使 $\{ \boldsymbol{x}_k \}$ 收敛到 $\boldsymbol{x}^*$，则称算法具有**全局收敛性**；若仅当 $\boldsymbol{x}_0$ 充分接近 $\boldsymbol{x}^*$ 时  $\{ \boldsymbol{x}_k \}$ 才能收敛到 $\boldsymbol{x}^*$，则称算法具有**局部收敛性**.

以下给出几种收敛速度：

1. **线性收敛**：$\lim\limits_{k \rightarrow \infty} \frac{\| \boldsymbol{x}_{k + 1} - \boldsymbol{x}^* \|}{\| \boldsymbol{x}_k - \boldsymbol{x}^* \|} = a, \space a \in (0, 1)$.

2. **超线性收敛**：$\lim\limits_{k \rightarrow \infty} \frac{\| \boldsymbol{x}_{k + 1} - \boldsymbol{x}^* \|}{\| \boldsymbol{x}_k - \boldsymbol{x}^* \|} = 0$.
3. **二阶收敛**：$\lim\limits_{k \rightarrow \infty} \frac{\| \boldsymbol{x}_{k + 1} - \boldsymbol{x}^* \|}{\| \boldsymbol{x}_k - \boldsymbol{x}^* \|^2} = a, \space a \in \mathbb{R}$.

一般来讲，超线性收敛和二阶收敛的收敛速度较快，在建立一般算法时，我们希望算法的收敛速度较快.

### 3.5 算法的二次终止性

在非线性目标函数中，正定二次函数具有相当好的性质（简单、光滑、具有唯一极小值点）. 在极小值点附近，一般函数也可以局部使用正定二次函数近似. 因此**能否有效地求得正定二次函数的极小值点，是检验一个算法好坏的标准之一**. 

如果一个算法，对于任意给定的正定二次函数，从任意初始点出发，可以经过有限次迭代求得极小值点，则称该算法具有**二次终止性**.

## 4. 线搜索法

我们使用线搜索法进行迭代，设当前迭代点为 $\boldsymbol{x}_k$，假定已求得下降方向 $\boldsymbol{d}_k$，我们的问题是选取合适的步长 $\alpha$. 本节主要探索两个问题：

1. 满足什么样的准则，步长可接受？
2. 有了合适的准则，满足该准则的步长该如何计算？

### 4.1 精确线搜索准则

对于步长的选择，一个自然的想法是取：
$$
\begin{equation}
\alpha_k = \arg\min\limits_{\alpha} f(\boldsymbol{x}_k + \alpha \boldsymbol{d}_k).
\end{equation}
$$
该方法称为**精确线搜索**. 对 $f(\boldsymbol{x}_k + \alpha \boldsymbol{d}_k)$ 关于 $\alpha$ 求导，并令其等于 $0$，则：
$$
\begin{align}
\frac{\partial}{\partial{\alpha}} f(\boldsymbol{x}_k + \alpha \boldsymbol{d}_k) = \boldsymbol{d}_k^{\mathrm{T}} \nabla f(\boldsymbol{x}_k + \alpha \boldsymbol{d}_k) = 0.
\end{align}
$$
通过求解方程 $(18)$ 即可得出精确步长 $\alpha$.

然而，精确线搜索要求精确的步长因子，当 $n$ 非常大或 $f$ 非常复杂时，精确线搜索计算量十分巨大. 因此我们需要考虑使用精确线搜索的必要性，事实上，当迭代点离最优解尚远时，是没有必要进行精确线搜索的. 此外，对一般问题而言，进行精确线搜索也是十分困难的.

### 4.2 非精确线搜索准则

既然难以选取精确步长 $\alpha$，我们将对 $\alpha$ 的要求简化为：
$$
\begin{equation}
f(\boldsymbol{x}_k + \alpha_k \boldsymbol{d}_k) < f(\boldsymbol{x}_k).
\end{equation}
$$
![下降示意图](src/2-2.png)

如上图，非精确步长 $\alpha$ 的可选择区间为 $(0, \beta_1)$ 和 $(\beta_2, \beta_3)$. 这样选取步长十分容易，然而当步长 $\alpha$ 仅满足式 $(19)$ 时，其不一定适合迭代. 例如，图中靠近 $0$ 的点“下降不充分”；靠近 $\beta_3$ 的点“过分下降”. 具体地，我们给出如下例子：

::: example
考虑问题 $\min f(x) = x^2$，选取初始点 $x_0 = 2$，则如下两种迭代方法均不能收敛到最优解：

1. 迭代点为 $x_k = (-1)^{k + 1} \left( 1 + \frac{1}{k} \right)$，即选取下降方向 $d_k = (-1)^k$，步长 $\alpha_k = 2 + \frac{2k + 1}{k(k + 1)}$，则聚点为 $1$ 和 $-1$；
2. 迭代点为 $x_k = 1 + \frac{1}{k}$，即选取下降方向 $d_k = -1$，步长 $\alpha_k = \frac{1}{k(k + 1)}$，则聚点为 $1$.

显然，这两种迭代方法不能收敛的原因分别为步长选取过大和过小. 就一般问题而言，我们提出了若干准则，从而限制步长 $\alpha_k$ 的选取不会过大或过小.
:::

**Armijo 准则**：
$$
\begin{equation}
f(\boldsymbol{x}_k + \alpha_k \boldsymbol{d}_k) \leq f(\boldsymbol{x}_k) + \rho \boldsymbol{d}_k^{\mathrm{T}} \nabla f(\boldsymbol{x}_k) \alpha, \space \rho \in (0, 1).
\end{equation}
$$
Armijo 准则的可视化图像如下图所示：

![Armijo 准则示意图](src/2-3.png)

可以发现，非精确步长 $\alpha$ 的可选择区间变为 $(0, \beta_4)$ 和 $(\beta_5, \beta_6)$，从而过滤掉靠近 $\beta_3$ 的点. 这说明 Armijo 准则能避免步长 $\alpha$ 的取值过大（一般可取 $\rho = 0.003$ 或更小的值）；但是，Armijo 准则不能避免对较小步长的选取. 

**Goldstein 准则**：
$$
\begin{align}
f(\boldsymbol{x}_k + \alpha_k \boldsymbol{d}_k) &\leq f(\boldsymbol{x}_k) + \rho \boldsymbol{d}_k^{\mathrm{T}} \nabla f(\boldsymbol{x}_k) \alpha, \\
f(\boldsymbol{x}_k + \alpha_k \boldsymbol{d}_k) &\geq f(\boldsymbol{x}_k) + (1 - \rho) \boldsymbol{d}_k^{\mathrm{T}} \nabla f(\boldsymbol{x}_k) \alpha, \space \rho \in \left(0, \frac{1}{2} \right).
\end{align}
$$
Goldstein 准则在 Armijo 准则的基础上进一步添加了下界限制，从而避免步长 $\alpha$ 的取值过小：

![Goldstein 准则示意图](src/2-4.png)

非精确步长 $\alpha$ 的可选择区间变为 $(\beta_7, \beta_4)$ 和 $(\beta_5, \beta_6)$，从而过滤靠近 $0$ 的点. 实际运算中，Goldstein 准则可能过滤掉最优步长，因此提出更合适的准则是十分重要的.

**Wolfe 准则**：
$$
\begin{align}
f(\boldsymbol{x}_k + \alpha_k \boldsymbol{d}_k) \leq f(\boldsymbol{x}_k) + \rho \boldsymbol{d}_k^{\mathrm{T}} \nabla f(\boldsymbol{x}_k) \alpha, \\
\nabla f(\boldsymbol{x}_k + \alpha_k \boldsymbol{d}_k)^{\mathrm{T}} \boldsymbol{d}_k \geq \sigma \boldsymbol{d}_k^{\mathrm{T}} \nabla f(\boldsymbol{x}_k).
\end{align}
$$
其中 $1 > \sigma > \rho > 0$，其可视化图如下：

![Wolfe 准则示意图](src/2-5.png)

非精确步长 $\alpha$ 的可选择区间变为 $(\beta_7, \beta_4)$，$(\beta_8, \beta_9)$ 和 $(\beta_{10}, \beta_6)$. 但是，即使 $\sigma$ 取为 $0$，也无法保证满足准则的点接近精确线搜索的结果.

**强 Wolfe 准则**：
$$
\begin{align}
f(\boldsymbol{x}_k + \alpha_k \boldsymbol{d}_k) \leq f(\boldsymbol{x}_k) + \rho \boldsymbol{d}_k^{\mathrm{T}} \nabla f(\boldsymbol{x}_k) \alpha, \\
| \nabla f(\boldsymbol{x}_k + \alpha_k \boldsymbol{d}_k)^{\mathrm{T}} \boldsymbol{d}_k | \leq -\sigma \boldsymbol{d}_k^{\mathrm{T}} \nabla f(\boldsymbol{x}_k).
\end{align}
$$
其中 $1 > \sigma > \rho > 0$.

在实际应用中，控制步长 $\alpha$ 不要太小的准则可以不用，只需为 $\alpha$ 置定一个下界即可.

### 4.3 非精确线搜索的可行性

对于上述准则，我们需要考虑两个问题：

1. 满足非精确线搜索准则的 $\alpha_k$ 存在吗？
2. 采用非精确线搜索准则的方法是否收敛？

为此，我们给出如下定理：



## 5. 信赖域法



