# 第七章 约束最优化问题的最优性理论

## 1. 一般约束最优化问题

### 1.1 约束最优化问题

一个**约束最优化问题**是指：
$$
\begin{align}
&\min f(\boldsymbol{x}), \text{ s.t. } \tag{*.a} \\
&c_i(\boldsymbol{x}) = 0, \space i \in \mathcal{E}, \tag{*.b} \\
&c_i(\boldsymbol{x}) \geq 0, \space i \in \mathcal{I} \tag{*.c},
\end{align}
$$
其中 $\boldsymbol{x} \in \mathbb{R}^n$，$f: \mathbb{R}^n \rightarrow \mathbb{R}$ 为**目标函数**，$c_i: \mathbb{R}^n \rightarrow \mathbb{R} \space (i \in \mathcal{E} \cup \mathcal{I})$ 为**约束函数**，$c_i(\boldsymbol{x}) = 0$ 和 $c_i(\boldsymbol{x}) \geq 0$ 分别称为**等式约束**和**不等式约束**；$\mathcal{E} = \{1, \dots, m_e \}$ 和 $\mathcal{I} = \{ m_{\mathrm{e}} + 1, \dots, m\}$ 分别是等式约束和不等式约束的**约束指标集**，其中 $m_{\mathrm{e}} \in \mathbb{N}, \space m \in \mathbb{N}_+$，且 $m_{\mathrm{e}} \leq m$. 式 $(*.b), \space (*.c)$ 统称为**约束条件**.

本文称仅含等式约束的问题 $(*)$ 为**等式约束最优化问题**，仅含不等式约束的问题 $(*)$ 为**不等式约束最优化问题**. 若无特殊说明，我们总假定问题 $(*)$ 中 $f(\boldsymbol{x}), \space c_i(\boldsymbol{x}) \in C^1(\mathbb{R}^n) \space (i \in \mathcal{E} \cup \mathcal{I})$. 对任意约束最优化问题，记：
$$
\begin{equation}
\boldsymbol{A}(\boldsymbol{x}) = \begin{bmatrix}
\boldsymbol{a}_1(\boldsymbol{x}), \dots, \boldsymbol{a}_m(\boldsymbol{x})
\end{bmatrix}, \space \boldsymbol{a}_i(\boldsymbol{x}) = \nabla c_i(\boldsymbol{x}). 
\end{equation}
$$

### 1.2 可行域

对约束问题 $(*)$，称满足约束条件的点为**可行点**，所有可行点的集合称为**可行域**，记为：
$$
\begin{equation}
\mathcal{D} = \{ \boldsymbol{x} : c_i(\boldsymbol{x}) = 0, \space i \in \mathcal{E}, \quad c_i(\boldsymbol{x}) \geq 0, \space i \in \mathcal{I} \}.
\end{equation}
$$
约束最优化问题即为在可行域上求解目标函数极值的问题，可以记为：
$$
\begin{equation}
\min\limits_{\boldsymbol{x} \in \mathcal{D}} f(\boldsymbol{x}).
\end{equation}
$$
在约束最优化问题中，可行域的概念十分重要. 一方面，最优解是在可行域上得到的；另一方面，许多方法都是由在可行域上产生的下降方向得到的.

::: example
约束最优化问题：
$$
\begin{align}
&\min f(x_1, x_2) = x_1^2 + x_2^2, \text{ s.t. } \tag{A.a} \\
&c_1(x_1, x_2) = 1 - (x_1 - 1)^2 - x_2^2 \geq 0, \tag{A.b} \\
&c_2(x_1, x_2) = x_1 - x_2^2 - 1 \geq 0, \tag{A.c}.
\end{align}
$$
其中 $\mathcal{I} = {1, 2}$. 其可行域 $\mathcal{D}$ 如图所示：

![7-1](src/7-1.png)
:::

### 1.3 局部解与全局解

对于约束最优化问题 $(*)$，记其可行域为 $\mathcal{D}$，定义：

::: definition 7.1 全局最优解
$\boldsymbol{x}^* \in \mathcal{D}$：若对任意 $\boldsymbol{x} \in \mathcal{D}$，$f(\boldsymbol{x}) \geq f(\boldsymbol{x}^*)$，则称 $\boldsymbol{x}^*$ 为问题 $(*)$ 的**全局最优解**；若对任意 $\boldsymbol{x} \not = \boldsymbol{x}^*$，不等号严格成立，则称 $\boldsymbol{x}^*$ 为问题 $(*)$ 的**严格全局最优解**.
:::

::: definition 7.2 局部最优解
$\boldsymbol{x}^* \in \mathcal{D}$：若存在 $\varepsilon > 0$，使得任意 $\boldsymbol{x} \in \mathcal{D}, \space \| \boldsymbol{x} - \boldsymbol{x}^* \|_2 < \varepsilon$，有 $f(\boldsymbol{x}) \geq f(\boldsymbol{x}^*)$，则称 $\boldsymbol{x}^*$ 为问题 $(*)$ 的**局部最优解**；若对任意 $\| \boldsymbol{x} - \boldsymbol{x}^* \|_2 < \varepsilon, \space \boldsymbol{x} \not= \boldsymbol{x}^*$，不等号严格成立，则称 $\boldsymbol{x}^*$ 为问题 $(*)$ 的**严格局部最优解**.
:::

::: example
约束最优化问题：
$$
\begin{align}
&\min f(x_1, x_2) = x_1^2 + x_2^2, \text{ s.t. } \tag{B.a} \\
&\frac{(x_2 - 1)^2}{4} - x_1^2 = 1, \tag{B.b}
\end{align}
$$
有全局最优解 $(0, -1)^{\mathrm{T}}$ 和局部最优解 $(0, 3)^{\mathrm{T}}$. 其可视化如下图所示：

![7-2](src/7-2.png)
:::

### 1.4 积极约束

对于点 $\boldsymbol{x} \in \mathcal{D}$，若 $c_i(\boldsymbol{x}) = 0$，则称约束 $c_i$ 是点 $\boldsymbol{x}$ 处的**积极约束**；若 $c_i(\boldsymbol{x}) > 0$，则称约束 $c_i$ 是点 $\boldsymbol{x}$ 处的**非积极约束**. 显然，约束的积极性与点 $\boldsymbol{x}$ 有关，用 $\mathcal{I}(\boldsymbol{x})$ 表示 $\boldsymbol{x}$ 处的积极不等式约束的指标集合（称为**积极不等式约束指标集**），则：
$$
\begin{equation}
\mathcal{I}(\boldsymbol{x}) = \{ i : c_i(\boldsymbol{x}) = 0, \space i \in \mathcal{I} \}.
\end{equation}
$$
显然，等式约束都是积极约束. 在点 $\boldsymbol{x}$ 处的积极约束的指标集合（称为**积极约束指标集**）定义为：
$$
\begin{equation}
\mathcal{A}(\boldsymbol{x}) = \{ i : c_i(\boldsymbol{x}) = 0, \space i \in \mathcal{I} \cup \mathcal{E} \} = \mathcal{I}(\boldsymbol{x}) \cup \mathcal{E}.
\end{equation}
$$
积极约束是约束最优化问题中的重要概念，这是因为在局部最优解 $\boldsymbol{x}^*$ 处，若 $\mathcal{A}(\boldsymbol{x}^*)$ 已知，则全部非积极约束都可以忽略. 即问题 $(*)$ 可以简写为：
$$
\begin{align}
&\min f(\boldsymbol{x}), \tag{*.a'} \\
&c_i(\boldsymbol{x}) = 0, \space i \in \mathcal{A}(\boldsymbol{x}^*). \tag{*.b'}
\end{align}
$$
我们对上述简写作进一步说明. 由 $c_i \space (i \in \mathcal{E} \cup \mathcal{I})$ 的连续性可知，若 $c_i(\boldsymbol{x^*}) > 0$，则存在 $\boldsymbol{x}^*$ 的一个邻域 $U$，使得 $c_i(\boldsymbol{x})$ 在 $U$ 上恒正，即：约束自然成立. 当去掉该约束后，$U$ 仍然包含于新的可行域内，有下式成立：
$$
\begin{align}
&\min\limits_{\boldsymbol{x} \in U} f(\boldsymbol{x}), \text{ s.t.} &\min\limits_{\boldsymbol{x} \in U} f(\boldsymbol{x}), \text{ s.t.} \\
&c_i(\boldsymbol{x}) = 0, \space i \in \mathcal{E}, &\stackrel{\text{equiv.}}{\iff} \quad c_i(\boldsymbol{x}) = 0, \space i \in \mathcal{A}(\boldsymbol{x}^*). \\
&c_i(\boldsymbol{x}) \geq 0, \space i \in \mathcal{I} &
\end{align}
$$
这表明去掉非积极约束后，$\boldsymbol{x}^*$ 仍然是原问题在 $U$ 内的局部极小值点；这也说明了积极/非积极的含义.

::: example
继续考察约束最优化问题 $(\text{A})$，在 $\boldsymbol{x}^* = (1, 0)^{\mathrm{T}}$ 处，显然 $\mathcal{I}(\boldsymbol{x}^*) = \{2\}$，因此去掉约束 $(\text{A}.b)$ 后问题的解不变. 这一过程可以很容易地从优化问题 $(\text{A})$ 的可视化图中得到.
:::

### 1.5 凸规划问题

一个**凸规划问题**是指：
$$
\begin{align}
&\min f(\boldsymbol{x}), \text{ s.t. } \tag{**.a} \\
&c_i(\boldsymbol{x}) \geq 0, \space i \in \mathcal{I} \tag{**.b},
\end{align}
$$
其中 $f(\boldsymbol{x})$ 为凸函数，$c_i(\boldsymbol{x}) \space (i \in \mathcal{I})$ 为凹函数. 对于等式约束 $c_i(\boldsymbol{x}) = 0$，其可看作两个不等式约束 $c_i(\boldsymbol{x}) \geq 0$ 及 $c_i(\boldsymbol{x}) \leq 0$. 若使问题为凸规划问题，则显然 $c_i(\boldsymbol{x})$ 为线性函数. 一般地，若 $f(\boldsymbol{x})$ 为凸函数，$c_i(\boldsymbol{x}) \space (i \in \mathcal{I})$ 为凹函数，$c_i(\boldsymbol{x}) \space (i \in \mathcal{E})$ 为线性函数，则问题称为**凸规划问题**.

可以证明，凸规划问题的可行域是凸集（易证，证明略），亦即凸规划问题是求凸函数在凸集上的极值问题.

::: theorem 7.3 凸规划问题的最优解
凸规划问题的局部最优解必是全局最优解.
:::

证明略.

## 2. 约束规范条件

### 2.1 两种可行方向及其关系

对于约束最优化问题 $(*)$，设 $\boldsymbol{x} \in \mathcal{D}$，定义：

::: definition 7.4 序列可行方向
若存在可行点序列 $\{\boldsymbol{x}_k\}$ 满足 $\boldsymbol{x}_k \rightarrow \boldsymbol{x}$，$\boldsymbol{x}_k \not= \boldsymbol{x}$. 记 $\boldsymbol{x}_k = \boldsymbol{x} + \alpha_k \boldsymbol{d}_k$，其中 $\| \boldsymbol{d}_k \| = 1$，$\alpha_k > 0$（显然有 $\alpha_k \rightarrow 0$）. 若存在 $\boldsymbol{d} \in \mathbb{R}^n$，使得 $\boldsymbol{d}_k \rightarrow \boldsymbol{d}$，则称 $\{\boldsymbol{d}_k\}$ 为**可行方向序列**，$\boldsymbol{d}$ 为 $\boldsymbol{x}$ 处的一个**序列可行方向**. 记 $\mathscr{F}_{\mathrm{s}}(\boldsymbol{\boldsymbol{x}})$ 为 $\boldsymbol{x}$ 处的全体序列可行方向组成的集合.
:::

我们通过例子来加强对序列可行方向的认识：

::: example
约束最优化问题：
$$
\begin{align}
&\min f(x_1, x_2) = x_1^2 + x_2^2, \text{ s.t. } \tag{C.a} \\
&1 - (x_1 - 1)^2 - (x_2 - 1)^2 = 0. \tag{C.b}
\end{align}
$$
对于 $\theta = \frac{\pi}{4}$，讨论问题 $(\text{C})$ 在点 $(1 - \cos \theta, 1 - \sin \theta)^{\mathrm{T}}$ 处的序列可行方向. 令 $\boldsymbol{x}_k = (1 - \cos \theta_k, 1 - \sin \theta_k)^{\mathrm{T}}$，其中 $\theta_k = \theta + \frac{1}{k}$. 易知 $\boldsymbol{x}_k$ 是可行点，且 $\theta_k \rightarrow \theta$，于是：
$$
\begin{align}
\| \boldsymbol{x}_k - \boldsymbol{x} \|^2 &= (\cos \theta - \cos \theta_k)^2 + (\sin \theta - \sin \theta_k)^2 \nonumber \\
&= 2 - 2(\cos \theta \cos \theta_k + \sin \theta \sin \theta_k) \nonumber \\
&= 2 - 2\cos (\theta - \theta_k) = 4 \sin^2 \frac{\theta - \theta_k}{2}.
\end{align}
$$
进一步，有：
$$
\begin{align}
\boldsymbol{d}_k = \frac{\boldsymbol{x}_k - \boldsymbol{x}}{\| \boldsymbol{x}_k - \boldsymbol{x} \|} &= \frac{1}{-2 \sin \frac{\theta - \theta_k}{2}}(\cos \theta - \cos \theta_k, \sin \theta - \sin \theta_k)^{\mathrm{T}} \nonumber \\
&= \frac{1}{-2 \sin \frac{\theta - \theta_k}{2}} \left(-2 \sin \frac{\theta + \theta_k}{2} \sin \frac{\theta - \theta_k}{2}, 2 \cos \frac{\theta + \theta_k}{2} \sin \frac{\theta - \theta_k}{2} \right)^{\mathrm{T}} \nonumber \\
&= \left( \sin \frac{\theta + \theta_k}{2}, -\cos \frac{\theta + \theta_k}{2} \right)^{\mathrm{T}}.
\end{align}
$$
当 $k \rightarrow +\infty$ 时，有 $\boldsymbol{d}_k \rightarrow \boldsymbol{d} = (\sin \theta, -\cos \theta)^{\mathrm{T}}$，从而有 $\boldsymbol{d} \in \mathscr{F}_{\mathrm{s}}(\boldsymbol{x})$.
:::

::: definition 7.5 线性化可行方向
记 $\mathscr{F}_{\mathrm{l}}(\boldsymbol{x}) = \{ \boldsymbol{d} : \|\boldsymbol{d}\| = 1, \space \boldsymbol{a}_i^{\mathrm{T}} \boldsymbol{d} = 0, \space i \in \mathcal{E}, \quad \boldsymbol{a}_i^{\mathrm{T}} \boldsymbol{d} \geq 0, \space i \in \mathcal{I}(\boldsymbol{x})\}$，称其为 $\boldsymbol{x}$ 处的**线性化可行方向集合**，元素 $\boldsymbol{d}$ 称为线性化可行方向.
:::

我们使用 Taylor 展开式介绍线性化可行方向概念的由来：

考虑问题 $(*)$，假定 $\boldsymbol{x} \in \mathcal{D}$，$\boldsymbol{d}$ 是 $\boldsymbol{x}$ 处的可行增量，且 $\boldsymbol{x} + \boldsymbol{d} \in \mathcal{D}$. 由约束函数 $c_i(\boldsymbol{x})$ 在 $\boldsymbol{x}$ 处的一阶 Taylor 展开式得：
$$
\begin{equation}
c_i(\boldsymbol{x} + \boldsymbol{d}) \approx c_i(\boldsymbol{x}) + \boldsymbol{a}_i(\boldsymbol{x})^{\mathrm{T}} \boldsymbol{d}, \space i \in \mathcal{E} \cup \mathcal{I}.
\end{equation}
$$
对于 $i \in \mathcal{E}$，由 $\boldsymbol{x}$ 与 $\boldsymbol{x} + \boldsymbol{d}$ 的可行性 $c_i(\boldsymbol{x}) = c_i(\boldsymbol{x} + \boldsymbol{d}) = 0$ 得：
$$
\begin{equation}
\boldsymbol{a}_i(\boldsymbol{x})^{\mathrm{T}} \boldsymbol{d} = 0, \space i \in \mathcal{E}.
\end{equation}
$$
对于 $i \in \mathcal{I}$，由 $\boldsymbol{x}$ 与 $\boldsymbol{x} + \boldsymbol{d}$ 的可行性 $c_i(\boldsymbol{x}) = 0$ 和 $c_i(\boldsymbol{x} + \boldsymbol{d}) \geq 0$ 得：
$$
\begin{equation}
\boldsymbol{a}_i(\boldsymbol{x})^{\mathrm{T}} \boldsymbol{d} \geq 0, \space i \in \mathcal{I}.
\end{equation}
$$
式 $(12)$ 和 $(13)$ 即为线性化可行方向要满足的条件.

接下来，我们通过例子考察 $\mathscr{F}_{\mathrm{s}}$ 与 $\mathscr{F}_{\mathrm{l}}$ 的关系.

::: example
给定约束条件（Kuhn-Tucker 约束）：$x_1^3 \geq x_2, \space x_2 \geq 0$. 设 $\boldsymbol{x} = (0, 0)^{\mathrm{T}}$ 及 $\{\boldsymbol{x}_k = \left( \frac{1}{k}, \frac{1}{k^3} \right)\}$，显然 $\boldsymbol{x}_k \rightarrow \boldsymbol{x}$，则：
$$
\begin{equation}
\boldsymbol{d}_k = \frac{\boldsymbol{x}_k - \boldsymbol{x}}{\| \boldsymbol{x}_k - \boldsymbol{x} \|} = \frac{(1, \frac{1}{k^2})}{\sqrt{1 + \frac{1}{k^4}}} \rightarrow (1, 0)^{\mathrm{T}} = \boldsymbol{d} \in \mathscr{F}_{\mathrm{s}}.
\end{equation}
$$
但在 $\boldsymbol{x} = (0, 0)^{\mathrm{T}}$ 处，有 $\boldsymbol{a}_1 = (0, -1)^{\mathrm{T}}$ 和 $\boldsymbol{a}_2 = (0, 1)^{\mathrm{T}}$，则：
$$
\begin{equation}
\mathscr{F}_{\mathrm{l}} = \{ \boldsymbol{d} : \boldsymbol{a}_1 \boldsymbol{d}^{\mathrm{T}} \geq 0, \space \boldsymbol{a}_2^{\mathrm{T}} \boldsymbol{d} \geq 0, \space \| \boldsymbol{d} \| = 1 \} = \{ (d_1, 0) : d_1 = \pm 1 \}.
\end{equation}
$$
:::
通过上述例子，我们可以猜测 $\mathscr{F}_{\mathrm{s}} \subset \mathscr{F}_{\mathrm{l}}$. 下面的引理证明了该关系.

::: theorem 7.6
$\boldsymbol{x} \in \mathcal{D}$ 处的序列可行方向集合与线性化可行方向集合有关系：$\mathscr{F}_{\mathrm{s}} \subset \mathscr{F}_{\mathrm{l}}$.
:::

::: proof
设 $\boldsymbol{d} \in \mathscr{F}_{\mathrm{s}}$，则有可行点列 $\{ \boldsymbol{x}_k \}$ 满足 $\boldsymbol{x}_k = \boldsymbol{x} + \alpha_k \boldsymbol{d}_k$ 使得 $\alpha_k \rightarrow 0$，$\boldsymbol{d}_k \rightarrow \boldsymbol{d}$. 只需证 $\boldsymbol{d} \in \mathscr{F}_{\mathrm{l}}$.

由 Taylor 展开式，得：
$$
\begin{equation}
c_i(\boldsymbol{x}_k) = c_i(\boldsymbol{x}) + \alpha_k \boldsymbol{a}_i^{\mathrm{T}} \boldsymbol{d}_k + o(\alpha_k).
\end{equation}
$$
因为 $c_i(\boldsymbol{x}_k) = 0 = c_i(\boldsymbol{x}) \space (i \in \mathcal{E})$，$c_i(\boldsymbol{x}_k) \geq 0 = c_i(\boldsymbol{x}) \space (i \in \mathcal{I}(\boldsymbol{x}))$，于是有：
$$
\begin{align}
\boldsymbol{a}_i^{\mathrm{T}} \boldsymbol{d}_k + o(1) &= 0, \space i \in \mathcal{E}, \\
\boldsymbol{a}_i^{\mathrm{T}} \boldsymbol{d}_k + o(1) &\geq 0, \space i \in \mathcal{I}(\boldsymbol{x}). \\
\end{align}
$$
令 $k \rightarrow +\infty$，则 $\boldsymbol{d}_k \rightarrow \boldsymbol{d}$，得：
$$
\begin{align}
\boldsymbol{a}_i^{\mathrm{T}} \boldsymbol{d} &= 0, \space i \in \mathcal{E}, \\
\boldsymbol{a}_i^{\mathrm{T}} \boldsymbol{d} &\geq 0, \space i \in \mathcal{I}(\boldsymbol{x}), \\
\end{align}
$$
即 $\boldsymbol{d} \in \mathscr{F}_{\mathrm{l}}$. $\square$ 
:::

由 Kuhn-Tucker 约束的例子可知，$\mathscr{F}_{\mathrm{s}} = \mathscr{F}_{\mathrm{l}}$ 不一定成立.

### 2.2 约束规范条件

引入两种可行方向是为了引出约束规范条件. 我们通过例子给出约束规范条件的意义.

::: example
继续考察约束最优化问题 $(\text{C})$，在最优解 $\boldsymbol{x}^* = \left( 1 - \frac{\sqrt{2}}{2}, 1 - \frac{\sqrt{2}}{2} \right)^{\mathrm{T}}$ 处，$\nabla f(\boldsymbol{x}^*) = (2 - \sqrt{2}, 2 - \sqrt{2})^{\mathrm{T}}$，$\boldsymbol{a}(\boldsymbol{x}^*) = (\sqrt{2}, \sqrt{2})^{\mathrm{T}}$. 显然 $\nabla f(\boldsymbol{x}^*)$ 与 $\boldsymbol{a}(\boldsymbol{x}^*)$ 共线，有 $\nabla f(\boldsymbol{x}^*) = \lambda^* \boldsymbol{a}(\boldsymbol{x}^*)$，其中 $\lambda^* = \sqrt{2} - 1$. 此外，在极大值点 $\widetilde{\boldsymbol{x}} = \left( 1 + \frac{\sqrt{2}}{2}, 1 + \frac{\sqrt{2}}{2} \right)^{\mathrm{T}}$ 处， $\nabla f(\widetilde{\boldsymbol{x}})$ 与 $\boldsymbol{a}(\widetilde{\boldsymbol{x}})$ 共线；在其它点处 $\nabla f$ 与 $\boldsymbol{a}$ 不共线.
:::

上述例子说明 $\nabla \boldsymbol{f} = \lambda \boldsymbol{a}$ 只是最优解的一个必要条件. 同无约束最优化问题稳定点的条件一样，稳定点的类型还需要利用二阶条件做进一步判断.

::: example
在最优化问题 $(\text{C})$ 中，把等式约束替换为不等式约束，则在最优解处仍有 $\nabla f(\boldsymbol{x}^*) = \lambda^* \boldsymbol{a}(\boldsymbol{x}^*), \space \lambda^* > 0$；而在极大值点处有 $\nabla f(\widetilde{\boldsymbol{x}}) = \widetilde{\lambda} \boldsymbol{a}(\widetilde{\boldsymbol{x}}), \space \widetilde{\lambda} < 0$. 这引导我们思考 $\lambda$ 的正负性对最优点判定的作用：事实上，满足 $\boldsymbol{a}^{\mathrm{T}} \boldsymbol{d} > 0$ 的 $\boldsymbol{d}$ 指向可行域内部. 若 $\lambda < 0$，则 $\nabla f^{\mathrm{T}} \boldsymbol{d} < 0$. 这表明 $\boldsymbol{d}$ 是下降方向，$f$ 可以沿此方向下降，故 $\boldsymbol{x}$ 不是最优点.
:::

注意，对于等式约束，$\lambda > 0$ 的约束不一定成立. 例如在最优化问题 $(\text{C})$ 中，当等式两边同时乘以 $-1$，则求解得到的 $\lambda^* < 0$.

通过上述讨论，对于一般性约束最优化问题，我们猜测其最优化条件为：
$$
\begin{equation}
\nabla f(\boldsymbol{x}^*) = \sum\limits_{i \in \mathcal{A}(\boldsymbol{x}^*)} \lambda_i^* \boldsymbol{a}_i^*, \quad \lambda_i^* \geq 0, i \in \mathcal{I}(\boldsymbol{x}).
\end{equation}
$$
下面的例子说明，并非对任意约束最优化问题，最优化条件 $(21)$ 都成立：

::: example
约束最优化问题：
$$
\begin{align}
&\min f(x_1, x_2) = x_2, \text{ s.t. } \tag{D.a} \\
&c_1(\boldsymbol{x}) = -x_1 - x_2^2 \geq 0. \tag{D.b} \\
&c_2(\boldsymbol{x}) = x_1 = 0. \tag{D.c}
\end{align}
$$
在最优解 $\boldsymbol{x} = (0, 0)^{\mathrm{T}}$ 处，$\nabla f(\boldsymbol{x}^*) = (0, 1)^{\mathrm{T}}$，$\boldsymbol{a}_1(\boldsymbol{x}^*) = (-1, 0)^{\mathrm{T}}$，$\boldsymbol{a}_2(\boldsymbol{x}) = (1, 0)^{\mathrm{T}}$. 显然在该点处，条件 $(21)$ 不成立.
:::

上述例子表明，在最优解处，若要最优性条件 $(21)$ 满足，约束函数需要满足某些条件. 我们称这些条件为**约束规范条件**.

约束规范条件有很多种，常用的一种为 **Kuhn-Tucker 约束规范条件**：
$$
\begin{equation}
\mathscr{F}_{\mathrm{s}} = \mathscr{F}_{\mathrm{l}}.
\end{equation}
$$
该约束条件不容易检验，我们给出如下定理：

::: theorem 7.7
若下面条件之一成立，则 KT 约束规范条件成立.

1. $\mathcal{A}$ 中所有约束为线性约束（**线性约束规范条件**）；
2. $\{ \boldsymbol{a}_i : i \in \mathcal{A} \}$ 线性无关（**线性无关约束规范**）.
:::

::: proof
只需证明 $\mathscr{F}_{\mathrm{l}} \subset \mathscr{F}_{\mathrm{s}}$. 对任意 $\boldsymbol{d} \in \mathscr{F}_{\mathrm{l}}$，$\boldsymbol{a}_i^{\mathrm{T}}\boldsymbol{d} = 0 \space (i \in \mathcal{E})$，$\boldsymbol{a}_i^{\mathrm{T}}\boldsymbol{d} \geq 0 \space (i \in \mathcal{I}(\boldsymbol{x}))$，于是有：

1. 若 $\mathcal{A}$ 中所有约束为线性约束，则 $c_i(\boldsymbol{x}) = \boldsymbol{a}_i^{\mathrm{T}} \boldsymbol{x} + b_i = 0, \space i \in \mathcal{A}$. 记 $\alpha_k = \frac{1}{k + t}$，$\boldsymbol{d}_k = \boldsymbol{d}$，$\boldsymbol{x}_k = \boldsymbol{x} + \alpha_k \boldsymbol{d}_k$，则显然有 $\boldsymbol{x}_k \rightarrow \boldsymbol{x}$. 于是：
   $$
   \begin{align}
   c_i(\boldsymbol{x}_k) &= \boldsymbol{a}_i^{\mathrm{T}} \left( \boldsymbol{x} + \frac{1}{k + t}\boldsymbol{d} \right) + b_i = (\boldsymbol{a}_i^{\mathrm{T}}\boldsymbol{x} + b_i) + \frac{1}{k + t}\boldsymbol{a}_i^{\mathrm{T}}\boldsymbol{d} = 0, \space i \in \mathcal{E}, \\
   c_i(\boldsymbol{x}_k) &= \boldsymbol{a}_i^{\mathrm{T}} \left( \boldsymbol{x} + \frac{1}{k + t}\boldsymbol{d} \right) + b_i = (\boldsymbol{a}_i^{\mathrm{T}}\boldsymbol{x} + b_i) + \frac{1}{k + t}\boldsymbol{a}_i^{\mathrm{T}}\boldsymbol{d} \geq 0, \space i \in \mathcal{I}(\boldsymbol{x}). \\
   \end{align}
   $$
   而对于 $i \in \mathcal{I} \setminus \mathcal{I}(\boldsymbol{x})$，当 $t$ 足够大时，由连续性知 $c_i(\boldsymbol{x}_k) > 0$. 因此 $\boldsymbol{x}_k$ 是可行点，从而 $\boldsymbol{d} \in \mathscr{F}_{\mathrm{s}}$.

2. 设 $m_0 = | \mathcal{A}(\boldsymbol{x}) |$，令 $\boldsymbol{A} = [\boldsymbol{a}_i(\boldsymbol{x})]^{\mathrm{T}}, \space i \in \mathcal{A}$，由条件可知 $\boldsymbol{A}$ 行满秩，从而 $\boldsymbol{AA}^{\mathrm{T}}$ 非奇异. 构造函数 $\boldsymbol{R} : \mathbb{R}^{m_0} \times \mathbb{R} \rightarrow \mathbb{R}^{m_0}$，其中第 $i$ 个分量定义为 $R_i(\boldsymbol{u}, t) = c_i(\boldsymbol{x} + t\boldsymbol{d} + \boldsymbol{A}^{\mathrm{T}}\boldsymbol{u}) - t\boldsymbol{a}_i^{\mathrm{T}} \boldsymbol{d}, \space i \in \mathcal{A}$. 易知 $\boldsymbol{R}(\boldsymbol{0}, 0) = c_i(\boldsymbol{x}) = 0$，且 $\nabla_{\boldsymbol{u}} \boldsymbol{R}(\boldsymbol{0}, 0) = \boldsymbol{AA}^{\mathrm{T}}$ 非奇异，由隐函数存在定理，存在 $0$ 的邻域 $U$ 及唯一的函数 $\boldsymbol{u}(t) \in C^1$，满足 $\boldsymbol{u}(0) = 0$ 且 $\boldsymbol{R}(\boldsymbol{u}(t), t) \equiv 0$.

   在邻域 $U$ 内定义 $\boldsymbol{x}(t) = \boldsymbol{x} + t\boldsymbol{d} +\boldsymbol{A}^{\mathrm{T}}\boldsymbol{u}(t)$，由恒等式得 $c_i(\boldsymbol{x}(t)) = t\boldsymbol{a}_i^{\mathrm{T}} \boldsymbol{d}$. 由线性化可行方向定义知 $c_i(\boldsymbol{x}(t)) = 0, \space i \in \mathcal{E}$ 及 $c_i(\boldsymbol{x}(t)) \geq 0, \space i \in \mathcal{I}(\boldsymbol{x})$；对于 $i \in \mathcal{I} \setminus \mathcal{I}(\boldsymbol{x})$，只需使 $t$ 充分小，则 $c_i(\boldsymbol{x}(t)) > 0$ 成立. 综上所述，当 $t$ 充分小时，$\boldsymbol{x}(t) \in \mathcal{D}$. 下面验证 $\boldsymbol{x}(t)$ 生成的方向为 $\boldsymbol{d}$.

   对恒等式 $\boldsymbol{R}(\boldsymbol{u}(t), t) = 0$ 两边关于 $t$ 求导，并令 $t = 0$，得 $\boldsymbol{AA}^{\mathrm{T}}\boldsymbol{u}'(0) + \boldsymbol{Ad} - \boldsymbol{Ad} = \boldsymbol{AA}^{\mathrm{T}}\boldsymbol{u}'(0) = \boldsymbol{0}$. 又 $\boldsymbol{AA}^{\mathrm{T}}$ 非奇异，故必然有 $\boldsymbol{u}'(0) = \boldsymbol{0}$. 由 Taylor 展开式可知 $\boldsymbol{u}(t) = \boldsymbol{u}(0) + t \boldsymbol{u}'(0) + o(t)$，取 $t_k \rightarrow 0^+$ 充分小，令 $\boldsymbol{x}_k = \boldsymbol{x}(t_k)$，则：
   $$
   \begin{equation}
   \boldsymbol{d}_k = \frac{\boldsymbol{x}_k - \boldsymbol{x}}{\| \boldsymbol{x}_k - \boldsymbol{x} \|} = \frac{t_k\boldsymbol{d} + \boldsymbol{A}^{\mathrm{T}} \boldsymbol{u}(t_k)}{\| t_k\boldsymbol{d} + \boldsymbol{A}^{\mathrm{T}} \boldsymbol{u}(t_k) \|} = \frac{\boldsymbol{d} + \boldsymbol{A}^{\mathrm{T}} \frac{\boldsymbol{u}(t_k)}{t_k}}{\| \boldsymbol{d} + \boldsymbol{A}^{\mathrm{T}} \frac{\boldsymbol{u}(t_k)}{t_k} \|}.
   \end{equation}
   $$
   令 $k \rightarrow +\infty$，则 $\frac{\boldsymbol{u}(t_k)}{t_k} \rightarrow \boldsymbol{u}'(0) = \boldsymbol{0}$，故 $\boldsymbol{d}_k \rightarrow \boldsymbol{d}$. 这表明 $\boldsymbol{d} \in \mathscr{F}_{\mathrm{s}}$，即 $\mathscr{F}_{\mathrm{l}} \subset \mathscr{F}_{\mathrm{s}}$. $\square$ 
:::

在问题 $(\text{D})$ 中，$\boldsymbol{a}_1$ 和 $\boldsymbol{a}_2$ 线性相关，因此 KT 约束规范条件不一定成立（事实上也确实不成立）.

另一个常用的约束规范条件为**正则性假设**：
$$
\begin{equation}
\mathscr{F}_{\mathrm{s}} \cap \mathscr{D} = \mathscr{F}_{\mathrm{l}} \cap \mathscr{D},
\end{equation}
$$
其中 $\mathscr{D}(\boldsymbol{x}) = \{ \boldsymbol{d} : \boldsymbol{d}^{\mathrm{T}} \nabla f(\boldsymbol{x}) < 0, \space \boldsymbol{d} \in \mathbb{R}^n \}$ 是 $\boldsymbol{x}$ 处的**下降方向集合**，元素 $\boldsymbol{d}$ 称为**下降方向**.

通过集合的运算性质可知：**正则性假设比 KT 约束规范条件更弱**，即当 KT 约束规范条件满足时，正则性假设自然成立；反之则不然，有如下反例：

::: example
约束最优化问题：

$$
\begin{align}
&\min f(x_1, x_2) = x_1^2 + x_2, \text{ s.t. } \tag{E.a} \\
&x_1^3 \geq x_2. \tag{E.b} \\
&x_2 \geq 0. \tag{E.c}
\end{align}
$$
易知问题 $(\text{E})$ 的最优解为 $(x_1, x_2) = (0, 0)$，在该点处由 KT 约束性质知 $\mathscr{F}_{\mathrm{l}} = \{ (\pm 1, 0)^{\mathrm{T}} \}$；另外 $\nabla f = (0, 1)^{\mathrm{T}}$，由 $\nabla f^{\mathrm{T}}\boldsymbol{d} < 0$ 得：
$$
\begin{equation}
\mathscr{D} = \{ \boldsymbol{d} : \boldsymbol{d} = (d_1, d_2)^{\mathrm{T}}, d_2 < 0 \}.
\end{equation}
$$
:::
这说明 $\mathscr{F}_{\mathrm{l}} \cap \mathscr{D} = \emptyset$，从而 $\mathscr{F}_{\mathrm{s}} \cap \mathscr{D} = \emptyset$，即正则性假设成立；但 $\mathscr{F}_{\mathrm{s}} \not= \mathscr{F}_{\mathrm{l}}$，故 KT 约束规范条件不成立.

### 2.3 Farkas 引理及其推论

为引入约束最优化问题的一阶最优性条件，我们需要介绍 Farkas 引理及其推论.

::: theorem 7.8 分离定理
设 $C = \{ \boldsymbol{v} : \boldsymbol{v} = \sum\limits_{i = 1}^m \lambda_i \boldsymbol{a}_i, \space \lambda_i \geq 0, \space i = 1, 2, \dots, m \}$. 如果 $\boldsymbol{g} \in \mathbb{R}^n \setminus C$，则存在一个法向量为 $\boldsymbol{d}$ 的超平面 $\Pi$ 分离 $\boldsymbol{g}$ 与 $C$，使得：
$$
\begin{equation}
\boldsymbol{g}^{\mathrm{T}} \boldsymbol{d} < 0, \space \boldsymbol{a}_i^{\mathrm{T}} \boldsymbol{d} \geq 0, \space i = 1, 2, \dots, m.
\end{equation}
$$
:::
::: proof
容易证明 $C$ 是闭凸集. 设 $\boldsymbol{g} \in \mathbb{R}^n \setminus C$，记 $C$ 中距离 $\boldsymbol{g}$ 最近的点为 $\boldsymbol{v}^*$，即 $\| \boldsymbol{v}^* - \boldsymbol{g} \| = \min\limits_{\boldsymbol{v} \in C} \| \boldsymbol{v} - \boldsymbol{g} \|$，由 $C$ 的闭集性和范数的连续性知 $\boldsymbol{v}^*$ 存在. 对任意 $\boldsymbol{v} \in C$，定义函数：
$$
h(t) = \| t\boldsymbol{v} + (1 - t)\boldsymbol{v}^* - \boldsymbol{g} \|^2, \space t \in [0, 1],
$$
易知 $h(t)$ 在 $t = 0$ 处取极小值，故 $h'(0) \geq 0$. 展开 $h(t)$ 得：
$$
\begin{equation}
h(t) = \| (\boldsymbol{v}^* - \boldsymbol{g}) + t(\boldsymbol{v} - \boldsymbol{v}^*) \|^2 = \|\boldsymbol{v}^* - \boldsymbol{g}\|^2 + 2t(\boldsymbol{v}^* - \boldsymbol{g})^\mathrm{T}(\boldsymbol{v} - \boldsymbol{v}^*) + t^2\|\boldsymbol{v} - \boldsymbol{v}^*\|^2.
\end{equation}
$$
对函数求导，得：
$$
\begin{equation}
h'(t) = 2(\boldsymbol{v}^* - \boldsymbol{g})^\mathrm{T}(\boldsymbol{v} - \boldsymbol{v}^*) + 2t\|\boldsymbol{v} - \boldsymbol{v}^*\|^2,
\end{equation}
$$
带入 $h'(0) \geq 0$，得：
$$
\begin{equation}
(\boldsymbol{v}^* - \boldsymbol{g})^\mathrm{T}(\boldsymbol{v} - \boldsymbol{v}^*) \geq 0.
\end{equation}
$$
令 $\boldsymbol{d} = \boldsymbol{v}^* - \boldsymbol{g}$，一方面，代入 $\boldsymbol{v} = \boldsymbol{v}^* + t\boldsymbol{a}_i, \space t \geq 0$，得：$t \boldsymbol{a}_i^{\mathrm{T}} \boldsymbol{d} \geq 0$，即 $\boldsymbol{a}_i^{\mathrm{T}} \boldsymbol{d} \geq 0$，从而得到 $\boldsymbol{v}^{*\mathrm{T}} \boldsymbol{d} \geq 0$. 另一方面，代入 $\boldsymbol{v} = 0$ 得：$-\boldsymbol{v}^{*\mathrm{T}} \boldsymbol{d} \geq 0$，即 $\boldsymbol{v}^{*\mathrm{T}} \boldsymbol{d} \leq 0$，故 $\boldsymbol{v}^{*\mathrm{T}} \boldsymbol{d} = 0$.

最后，又 $\boldsymbol{g} = \boldsymbol{v}^* - \boldsymbol{d}$，故 $\boldsymbol{g}^{\mathrm{T}}\boldsymbol{d} = \boldsymbol{v}^{*\mathrm{T}}\boldsymbol{d} - \| \boldsymbol{d} \|^2 = -\| \boldsymbol{d} \|^2 < 0$，从而命题得证. $\square$ 
:::

由分离定理可以得到如下 Farkas 引理：

::: theorem 7.9 Farkas 引理
任意给定 $\boldsymbol{a}_1, \boldsymbol{a}_2, \dots, \boldsymbol{a}_m, \boldsymbol{g} \in \mathbb{R}^n$，则集合 $\mathscr{D}_1 = \{ \boldsymbol{d} : \boldsymbol{g}^{\mathrm{T}} \boldsymbol{d} < 0, \boldsymbol{a}_i^{\mathrm{T}} \boldsymbol{d} \geq 0, i = 1, 2, \dots, m \}$ 为空集的充分必要条件是存在 $\lambda_i \geq 0 \space (i = 1, 2, \dots, m)$，使得 $\boldsymbol{g} = \sum\limits_{i = 1}^{m} \lambda_i \boldsymbol{a}_i$.
:::

::: proof
$(\Leftarrow)$ 设 $\lambda_i \geq 0 \space (i = 1, \dots, \space, m)$，对满足 $\boldsymbol{a}_i^{\mathrm{T}} \boldsymbol{d} \geq 0$ 的 $\boldsymbol{d}$，有：
$$
\begin{equation}
\boldsymbol{g}^{\mathrm{T}} \boldsymbol{d} = \sum\limits_{i = 1}^{m} \lambda_i \boldsymbol{a}_i^{\mathrm{T}} \boldsymbol{d} \geq 0.
\end{equation}
$$
故 $\mathscr{D}_1 = \emptyset$.

$(\Rightarrow)$ 假设 $\boldsymbol{g} \not\in C = \{ \boldsymbol{v} : \boldsymbol{v} = \sum\limits_{i = 1}^m \lambda_i \boldsymbol{a}_i, \space \lambda_i \geq 0, \space i = 1, 2, \dots, m \}$，由分离定理，存在以 $\boldsymbol{d}$ 为法向量的超平面，使得：
$$
\begin{equation}
\boldsymbol{g}^{\mathrm{T}} \boldsymbol{d} < 0, \space \boldsymbol{a}_i^{\mathrm{T}} \boldsymbol{d} \geq 0, \space i = 1. \dots, m.
\end{equation}
$$
故 $\boldsymbol{d} \in \mathscr{D}_1$， 即 $\mathscr{D}_1$ 非空，矛盾. 故 $\boldsymbol{g} \in C$. $\square$ 
:::

Farkas 引理有许多种叙述形式，例如：

::: theorem 7.9' 择一定理
$\boldsymbol{A} = (\boldsymbol{a}_1, \dots, \boldsymbol{a}_m) \in \mathbb{R}^{n \times m}$，$\boldsymbol{g} \in \mathbb{R}^n$，则下列结论有且只有一个成立：

1. 线性系统 $\boldsymbol{g} = \boldsymbol{A\lambda}, \space \boldsymbol{\lambda} \geq 0$ 有解 $\boldsymbol{\lambda} \in \mathbb{R}^m$；
2. 线性系统 $\boldsymbol{g}^{\mathrm{T}}\boldsymbol{d} < 0, \space \boldsymbol{A}^{\mathrm{T}} \boldsymbol{d} \geq 0$ 有解 $\boldsymbol{d} \in \mathbb{R}^n$.
:::

在 Farkas 引理中，$\mathscr{D}_1$ 是不等式约束最优化问题中的线性化可行下降方向集合. 下面的引理将该集合推广至一般约束最优化问题的**线性化可行下降方向集合**：

::: theorem 7.10 Farkas 引理的推论
对一般最优化问题，符号定义同上，则线性化可行下降方向集合：
$$
\begin{equation}
\mathscr{D}_2 = \{ \boldsymbol{d} : \nabla f(\boldsymbol{x})^{\mathrm{T}} \boldsymbol{d} < 0, \quad \boldsymbol{a}_i^{\mathrm{T}} \boldsymbol{d} = 0, \space i \in \mathcal{E}, \quad \boldsymbol{a}_i^{\mathrm{T}} \boldsymbol{d} \geq 0, \space i \in \mathcal{I}(\boldsymbol{x}) \}
\end{equation}
$$
 为空集的充分必要条件是存在 $\lambda_i \space (i \in \mathcal{A})$，使得 $\nabla f(\boldsymbol{x}) = \sum\limits_{i \in \mathcal{A}} \lambda_i \boldsymbol{a}_i, \quad \lambda_i \geq 0, \space i \in \mathcal{I}(\boldsymbol{x})$.
:::

::: proof
$\boldsymbol{a}_i^{\mathrm{T}} \boldsymbol{d} = 0  \space (i \in \mathcal{E})$ 可写为 $\boldsymbol{a}_i^{\mathrm{T}} \boldsymbol{d} \geq 0, -\boldsymbol{a}_i^{\mathrm{T}} \boldsymbol{d} \geq 0$. 由 Farkas 引理，$\mathscr{D}_2 = \emptyset$ 的充要条件是存在 $\lambda_i^+ \geq 0, \lambda_i^- \geq 0 \space (i \in \mathcal{E})$，$\lambda_i \geq 0 \space (i \in \mathcal{I}(\boldsymbol{x}))$，使得（记 $\lambda_i = \lambda_i^+ - \lambda_i^-, \space i \in \mathcal{E}$）：
$$
\begin{align}
\nabla f(\boldsymbol{x}) &= \sum\limits_{i \in \mathcal{E}} \lambda_i^+ \boldsymbol{a}_i - \sum\limits_{i \in \mathcal{E}} \lambda_i^- \boldsymbol{a}_i + \sum\limits_{i \in \mathcal{I}(\boldsymbol{x})} \lambda_i \boldsymbol{a}_i \nonumber \\
&= \sum\limits_{i \in \mathcal{E}} (\lambda_i^+ - \lambda_i^-) \boldsymbol{a}_i + \sum\limits_{i \in \mathcal{I}(\boldsymbol{x})} \lambda_i \boldsymbol{a}_i \nonumber \\
&= \sum\limits_{i \in \mathcal{A}} \lambda_i \boldsymbol{a}_i. \space \square
\end{align}
$$
:::

### 2.4 一阶最优性条件

::: theorem 7.11 一阶必要条件引理
若 $\boldsymbol{x}^*$ 为问题 $(*)$ 的局部最优解，则 $\mathscr{F}_{\mathrm{s}}(\boldsymbol{x}^*) \cap \mathscr{D}(\boldsymbol{x}^*) = \emptyset$.
:::

::: proof
对任意 $\boldsymbol{d} \in \mathscr{F}_{\mathrm{s}}(\boldsymbol{x}^*)$，存在序列可行点列 $\{ \boldsymbol{x}_k \}$，$\boldsymbol{x}_k = \boldsymbol{x}^* + \alpha_k \boldsymbol{d}_k$，使得 $\alpha_k \rightarrow 0$，$\boldsymbol{d}_k \rightarrow \boldsymbol{d}$. 由 Taylor 公式得：
$$
\begin{equation}
f(\boldsymbol{x}_k) = f(\boldsymbol{x}^*) + \alpha_k \nabla f(\boldsymbol{x}^*)^{\mathrm{T}} \boldsymbol{d}_k + o(\alpha_k).
\end{equation}
$$
由于 $\boldsymbol{x}^*$ 是局部最优解，当 $k$ 充分大时，有 $f(\boldsymbol{x}_k) \geq f(\boldsymbol{x}^*)$，故 $\nabla f(\boldsymbol{x}^*)^{\mathrm{T}} \boldsymbol{d}_k + o(1) \geq 0$. 令 $k \rightarrow +\infty$，得 $\nabla f(\boldsymbol{x}^*)^{\mathrm{T}} \boldsymbol{d} \geq 0$，所以 $\boldsymbol{d} \not\in \mathscr{D}(\boldsymbol{x}^*)$，于是 $\mathscr{F}_{\mathrm{s}}(\boldsymbol{x}^*) \cap \mathscr{D}(\boldsymbol{x}^*) = \emptyset$. $\square$ 
:::

该定理说明了在最优解 $\boldsymbol{x}^*$ 处不存在可行的下降方向.

::: theorem 7.12 一阶必要条件
若 $\boldsymbol{x}^*$ 为问题 $(*)$ 的局部最优解，且在 $\boldsymbol{x}^*$ 处正则性假设成立，则存在 Lagrange 乘子 $\boldsymbol{\lambda}^* \in \mathbb{R}^m$，使得 $\boldsymbol{x}^*, \boldsymbol{\lambda}^*$ 满足：
$$
\begin{align}
\nabla_{\boldsymbol{x}} L(\boldsymbol{x}^*, \boldsymbol{\lambda}^*) &= \boldsymbol{0} \Rightarrow \nabla f(\boldsymbol{x}^*) = \sum\limits_{i = 1}^m \lambda_i^* \boldsymbol{a}_i^*(\boldsymbol{x}^*), \nonumber \\
c_i(\boldsymbol{x}^*) &= 0, \space i \in \mathcal{E}, \nonumber \\
c_i(\boldsymbol{x}^*) &\geq 0, \space i \in \mathcal{I}, \nonumber \\
\lambda_i^* &\geq 0, \space i \in \mathcal{I}, \nonumber \\
\lambda_i^* c_i(\boldsymbol{x}^*) &= 0, \space i \in \mathcal{E} \cup \mathcal{I}.
\end{align}
$$
其中 $L(\boldsymbol{x}, \boldsymbol{\lambda}) = f(\boldsymbol{x}) - \sum\limits_{i = 1}^m \lambda_i c_i(\boldsymbol{x})$ 为 **Lagrange 函数**.
:::

::: proof
由一阶必要条件引理及正则性假设知，在最优解 $\boldsymbol{x}^*$ 处，$\mathscr{F}_{\mathrm{l}}(\boldsymbol{x}^*) \cap \mathscr{D}(\boldsymbol{x}^*) = \mathscr{F}_{\mathrm{s}}(\boldsymbol{x}^*) \cap \mathscr{D}(\boldsymbol{x}^*) = \emptyset$，即无线性化可行下降方向. 由 Farkas 引理的推论可知，在 $\boldsymbol{x}^*$ 处成立：
$$
\begin{equation}
\nabla f(\boldsymbol{x}^*) = \sum\limits_{i \in \mathcal{A}(\boldsymbol{x}^*)} \lambda_i^* \boldsymbol{a}_i^*, \quad \lambda_i \geq 0, \space i \in \mathcal{I}(\boldsymbol{x}^*).
\end{equation}
$$
令 $\lambda_i^* = 0, \space i \in \mathcal{I} \setminus \mathcal{I}(\boldsymbol{x}^*)$，得：
$$
\begin{equation}
\nabla f(\boldsymbol{x}^*) = \sum\limits_{i \in \mathcal{E} \cup \mathcal{I}} \lambda_i^* \boldsymbol{a}_i^*, \quad \lambda_i c_i(\boldsymbol{x}^*) = 0, \space i \in \mathcal{E} \cup \mathcal{I}.
\end{equation}
$$
从而式 $(37)$ 成立. $\square$ 
:::

条件 $(37)$ 称为 **Karush-Kuhn-Tucker 条件**，简称为 **KKT 条件**. 满足 KKT 条件的点 $\boldsymbol{x}^*$ 称为 **KKT 点**，相应的 $\boldsymbol{\lambda}^*$ 称为 **Lagrange 乘子**，$\boldsymbol{x}^*$ 和 $\boldsymbol{\lambda}^*$ 统称为 **KKT 对**. 此外，$\lambda_i^* c_i(\boldsymbol{x}^*) = 0, \space i \in \mathcal{E} \cup \mathcal{I}$ 称为**互补条件**，其说明 $\lambda_i$ 和 $c_i$ 不可能同时非零.

::: theorem 7.13
若 $\{ \boldsymbol{a}_i(\boldsymbol{x}^*) : i \in \mathcal{A}(\boldsymbol{x}^*) \}$ 线性无关，则 $\boldsymbol{\lambda}^*$ 唯一.
:::

线性无关向量组的线性表示唯一即证，证明略.

::: theorem 7.14 一阶充分条件
在问题 $(*)$ 中，设 $\boldsymbol{x}^* \in \mathcal{D}$，若对任意 $\boldsymbol{d} \in \mathscr{F}_{\mathrm{s}}(\boldsymbol{x}^*)$，$\nabla f(\boldsymbol{x}^*)^{\mathrm{T}} \boldsymbol{d} > 0$，则 $\boldsymbol{x}^*$ 是严格局部最优解.
:::

::: proof
反设 $\boldsymbol{x}^*$ 不是严格局部最优解，则存在点列 $\{ \boldsymbol{x}_k \}$ 满足：
$$
\begin{equation}
f(\boldsymbol{x}_k) \leq f(\boldsymbol{x}^*), \space \boldsymbol{x}_k \in \mathcal{D}, \quad \boldsymbol{x}_k \rightarrow \boldsymbol{x}^*, \space \boldsymbol{x}_k \not= \boldsymbol{x}^*.
\end{equation}
$$
定义 $\boldsymbol{d}_k = \frac{\boldsymbol{x}_k - \boldsymbol{x}^*}{\| \boldsymbol{x}_k - \boldsymbol{x}^* \|}$，由于 $\| \boldsymbol{d} \|$ 有界，故 $\{ \boldsymbol{d}_k \}$ 有收敛子列，不妨仍记为 $\{\boldsymbol{d}_k\}$，则 $\boldsymbol{d}_k \rightarrow \boldsymbol{d}$. 由序列化可行方向定义知 $\boldsymbol{d} \in \mathscr{F}_{\mathrm{s}}$. 又：
$$
\begin{equation}
f(\boldsymbol{x}_k) - f(\boldsymbol{x}^*) = \nabla f(\boldsymbol{x}^*)^{\mathrm{T}} (\boldsymbol{x}_k - \boldsymbol{x}^*) + o(\| \boldsymbol{x}_k - \boldsymbol{x}^* \|) \leq 0,
\end{equation}
$$
从而有 $\nabla f(\boldsymbol{x}^*)^{\mathrm{T}} \boldsymbol{d}_k + o(1) \leq 0$. 令 $k \rightarrow +\infty$，则 $\nabla f(\boldsymbol{x}^*) \boldsymbol{d} \leq 0$，矛盾. 因此 $\boldsymbol{x}^*$ 是严格局部最优解.
:::

::: theorem 7.15 一阶充分条件的扩展
在问题 $(*)$ 中，设 $\boldsymbol{x}^* \in \mathcal{D}$，若对任意 $\boldsymbol{d} \in \mathscr{F}_{\mathrm{l}}(\boldsymbol{x}^*)$，$\nabla f(\boldsymbol{x}^*)^{\mathrm{T}} \boldsymbol{d} > 0$，则 $\boldsymbol{x}^*$ 是严格局部最优解.
:::

由 $\text{Thm 7.6}$ 即证，证明略.

### 2.5 二阶最优性条件

在一阶最优性条件中，我们实际上说明了如下几种情况：

1. 若 $\nabla f(\boldsymbol{x}^*)^{\mathrm{T}} \boldsymbol{d} > 0, \space \forall \boldsymbol{d} \in \mathscr{F}_{\mathrm{s}}$，则 $\boldsymbol{x}^*$ 是严格局部最优解（一阶充分条件）；
2. 若 $\nabla f(\boldsymbol{x}^*)^{\mathrm{T}} \boldsymbol{d} < 0, \space \exist \boldsymbol{d} \in \mathscr{F}_{\mathrm{s}}$，则 $\boldsymbol{x}^*$ 不是局部最优解（一阶必要条件引理的逆否命题）.

但若存在序列化可行方向 $\boldsymbol{d}$ 满足 $\nabla f(\boldsymbol{x}^*)^{\mathrm{T}} \boldsymbol{d} = 0$，我们便无法判断 $\boldsymbol{x}^*$ 是否为局部最优解，因此需要引入二阶最优性条件.

注意到在 KKT 点 $\boldsymbol{x}^*$ 处有：
$$
\begin{equation}
\nabla f(\boldsymbol{x}^*)^{\mathrm{T}} \boldsymbol{d} = \sum\limits_{i \in \mathcal{E} \cup \mathcal{I}} \lambda_i^* \boldsymbol{a}_i^{\mathrm{T}} \boldsymbol{d} \geq 0, \space \forall \boldsymbol{d} \in \mathscr{F}_{\mathrm{l}},
\end{equation}
$$
基于上述讨论，只需在 $\boldsymbol{x}^*$ 处对满足 $\nabla f(\boldsymbol{x}^*)^{\mathrm{T}} \boldsymbol{d} = 0$ 的 $\boldsymbol{d} \in \mathscr{F}_{\mathrm{l}}$，利用 Lagrange 函数的二阶信息进一步讨论 $\boldsymbol{x}^*$ 的最优性问题.

首先，我们定义：
$$
\begin{align}
\mathcal{F}_{\mathrm{l}}(\boldsymbol{x}^*) = \{ \boldsymbol{d} : &\| \boldsymbol{d} \| = 1, \quad \boldsymbol{a}_i^{\mathrm{T}} \boldsymbol{d} \geq 0, \space \lambda_i = 0, \space i \in \mathcal{I}(\boldsymbol{x}^*); \\
&\quad \boldsymbol{a}_i^{\mathrm{T}} \boldsymbol{d} = 0, \space \lambda_i > 0, \space i \in \mathcal{I}(\boldsymbol{x}^*); \quad \boldsymbol{a}_i^{\mathrm{T}} \boldsymbol{d} = 0, \space i \in \mathcal{E} \} \subset \mathscr{F}_{\mathrm{l}}(\boldsymbol{x}^*).
\end{align}
$$
注意到对任意 $i \in \mathcal{I} \setminus \mathcal{I}(\boldsymbol{x}^*)$，成立 $\lambda_i = 0$. 由 KKT 条件，对于任意 $\boldsymbol{d} \in \mathcal{F}_{\mathrm{l}}(\boldsymbol{x}^*)$，有：
$$
\begin{equation}
\nabla f(\boldsymbol{x}^*)^{\mathrm{T}} \boldsymbol{d} = \sum\limits_{i \in \mathcal{E} \cup \mathcal{I}} \lambda_i^* \boldsymbol{a}_i(\boldsymbol{x}^*)^{\mathrm{T}} \boldsymbol{d} = 0.
\end{equation}
$$
对应于 $\mathcal{F}_{\mathrm{l}}(\boldsymbol{x}^*)$，我们可以定义任意 $\boldsymbol{d} \in \mathcal{F}_{\mathrm{s}}(\boldsymbol{x}^*) \subset \mathscr{F}_{\mathrm{s}}(\boldsymbol{x}^*)$，存在可行点列 $\{ \boldsymbol{x}_k \}$，$\boldsymbol{x}_k \rightarrow \boldsymbol{x}$，$\boldsymbol{x}_k \not= \boldsymbol{x}$，满足：
$$
\begin{equation}
c_i(\boldsymbol{x}_k) \begin{cases}
\geq 0, & \lambda_i^* = 0, \space i \in \mathcal{I}(\boldsymbol{x}^*) \\
= 0, & \lambda_i^* > 0, \space i \in \mathcal{I}(\boldsymbol{x}^*) \\
= 0, & i \in \mathcal{E}
\end{cases}.
\end{equation}
$$
这样定义的好处是，类似于 $\text{Thm }7.6$，成立 $\mathcal{F}_{\mathrm{s}}(\boldsymbol{x}^*) \subset \mathcal{F}_{\mathrm{l}}(\boldsymbol{x}^*)$.

**二阶约束规范条件**定义为：$\mathcal{F}_{\mathrm{s}}(\boldsymbol{x}^*) = \mathcal{F}_{\mathrm{l}}(\boldsymbol{x}^*)$. 基于此，我们给出二阶最优性条件：

::: theorem 7.16 二阶必要条件
若 $\boldsymbol{x}^*$ 为问题 $(*)$ 的局部最优解，且在 $\boldsymbol{x}^*$ 处正则性假设成立，则存在 Lagrange 乘子 $\boldsymbol{\lambda}^* \in \mathbb{R}^m$，使得  KKT 条件满足. 若对该乘子 $\boldsymbol{\lambda}^*$，满足二阶约束规范条件，则有：
$$
\begin{equation}
\boldsymbol{d}^{\mathrm{T}} \boldsymbol{W}^* \boldsymbol{d} \geq 0, \space \boldsymbol{d} \in \mathcal{F}_{\mathrm{l}}(\boldsymbol{x}^*),
\end{equation}
$$
其中 $\boldsymbol{W}^* = \nabla^2_{\boldsymbol{x}} L(\boldsymbol{x}^*, \boldsymbol{\lambda}^*) = \nabla^2 f(\boldsymbol{x}^*) - \sum\limits_{i = 1}^{m} \lambda_i^* \nabla^2 c_i(\boldsymbol{x}^*)$.
:::

::: proof
设 $\boldsymbol{d} \in \mathcal{F}_{\mathrm{l}}(\boldsymbol{x}^*)$，则 $\boldsymbol{d} \in \mathcal{F}_{\mathrm{s}}(\boldsymbol{x}^*)$，存在可行点列 $\{ \boldsymbol{x}_k \}$，其中 $\boldsymbol{x}_k = \boldsymbol{x}^* + \alpha_k \boldsymbol{d}_k$，$\alpha_k \rightarrow 0$，$\boldsymbol{d}_k \rightarrow \boldsymbol{d}$. 一方面，由 $\mathcal{F}_{\mathrm{s}}$ 的定义得：
$$
\begin{equation}
L(\boldsymbol{x}_k, \boldsymbol{\lambda}^*) = f(\boldsymbol{x}_k) - \boldsymbol{\lambda}^{*\mathrm{T}} \boldsymbol{c}(\boldsymbol{x}_k) = f(\boldsymbol{x}_k),
\end{equation}
$$
 另一方面，由 KKT 条件得：
$$
\begin{align}
L(\boldsymbol{x}_k, \boldsymbol{\lambda}^*) &= L(\boldsymbol{x}^*, \boldsymbol{\lambda}^*) + \alpha_k \nabla_{\boldsymbol{x}} L(\boldsymbol{x}^*, \boldsymbol{\lambda}^*)^{\mathrm{T}} \boldsymbol{d}_k + \frac{1}{2} \alpha_k^2 \boldsymbol{d}_k^{\mathrm{T}} \boldsymbol{W}^* \boldsymbol{d}_k + o(\alpha_k^2) \nonumber \\
&= f(\boldsymbol{x}^*) + \frac{1}{2} \alpha_k^2 \boldsymbol{d}_k^{\mathrm{T}} \boldsymbol{W}^* \boldsymbol{d}_k + o(\alpha_k^2).
\end{align}
$$
因为 $\boldsymbol{x}^*$ 是局部最优解，当 $k$ 充分大时，有 $f(\boldsymbol{x}_k) \geq f(\boldsymbol{x}^*)$，对比上述两式，有：
$$
\begin{equation}
\frac{1}{2} \boldsymbol{d}_k^{\mathrm{T}} \boldsymbol{W}^* \boldsymbol{d}_k + o(1) \geq 0.
\end{equation}
$$
令 $k \rightarrow +\infty$，则 $\boldsymbol{d}^{\mathrm{T}} \boldsymbol{W}^* \boldsymbol{d} \geq 0 \space (\boldsymbol{d} \in \mathcal{F}_{\mathrm{l}}(\boldsymbol{x}^*)).$ $\square$ 
:::

::: theorem 7.17 二阶充分条件
设 $\boldsymbol{x}^*, \boldsymbol{\lambda}^*$ 为问题 $(*)$ 的 KKT 对，若对任意 $\boldsymbol{d} \in \mathcal{F}_{\mathrm{l}}(\boldsymbol{x}^*)$，成立 $\boldsymbol{d}^{\mathrm{T}} \boldsymbol{W}^* \boldsymbol{d} > 0$，则 $\boldsymbol{x}^*$ 是问题 $(*)$ 的严格局部最优解.
:::

::: proof
反设 $\boldsymbol{x}^*$ 不是严格局部最优解，则存在点列 $\{ \boldsymbol{x}_k \}$ 满足：
$$
\begin{equation}
f(\boldsymbol{x}_k) \leq f(\boldsymbol{x}^*), \space \boldsymbol{x}_k \in \mathcal{D}, \quad \boldsymbol{x}_k \rightarrow \boldsymbol{x}^*, \space \boldsymbol{x}_k \not= \boldsymbol{x}^*.
\end{equation}
$$
定义 $\boldsymbol{d}_k = \frac{\boldsymbol{x}_k - \boldsymbol{x}^*}{\| \boldsymbol{x}_k - \boldsymbol{x}^* \|}$，由于 $\| \boldsymbol{d} \|$ 有界，故 $\{ \boldsymbol{d}_k \}$ 有收敛子列，不妨仍记为 $\{\boldsymbol{d}_k\}$，则 $\boldsymbol{d}_k \rightarrow \boldsymbol{d}$. 由序列化可行方向定义知 $\boldsymbol{d} \in \mathscr{F}_{\mathrm{s}}$. 又：
$$
\begin{equation}
f(\boldsymbol{x}_k) - f(\boldsymbol{x}^*) = \nabla f(\boldsymbol{x}^*)^{\mathrm{T}} (\boldsymbol{x}_k - \boldsymbol{x}^*) + o(\| \boldsymbol{x}_k - \boldsymbol{x}^* \|) \leq 0,
\end{equation}
$$
从而有 $\nabla f(\boldsymbol{x}^*)^{\mathrm{T}} \boldsymbol{d}_k + o(1) \leq 0$. 令 $k \rightarrow +\infty$，则 $\nabla f(\boldsymbol{x}^*) \boldsymbol{d} \leq 0$. 下面就 $\boldsymbol{d}$ 的两种情况进行讨论：

1. 若 $\boldsymbol{d} \not\in \mathcal{F}_{\mathrm{l}}$，则存在 $i \in \mathcal{I}(\boldsymbol{x}^*)$，使得 $\lambda_i^* > 0$，$\boldsymbol{a}_i^{*\mathrm{T}} \boldsymbol{d} > 0$，则：
   $$
   \begin{equation}
   \nabla f(\boldsymbol{x}^*)^{\mathrm{T}} \boldsymbol{d} = \sum\limits_{i = 1}^{m} \lambda_i^* \boldsymbol{a}_i^{*\mathrm{T}} \boldsymbol{d} > 0,
   \end{equation}
   $$
   矛盾；

2. 若 $\boldsymbol{d} \in \mathcal{F}_{\mathrm{l}}$，由 $\boldsymbol{x}_k$ 的可行性得：
   $$
   \begin{equation}
   L(\boldsymbol{x}_k, \boldsymbol{\lambda}^*) = f(\boldsymbol{x}_k) - \sum\limits_{i = 1}^{m} \lambda_i^* c_i(\boldsymbol{x}^*) \leq f(\boldsymbol{x}_k).
   \end{equation}
   $$
   由 KKT 条件得：
   $$
   \begin{equation}
   L(\boldsymbol{x}_k, \boldsymbol{\lambda}^*) = f(\boldsymbol{x}^*) + \frac{1}{2} \alpha_k^2 \boldsymbol{d}_k^{\mathrm{T}} \boldsymbol{W}^* \boldsymbol{d}_k + o(\alpha_k^2).
   \end{equation}
   $$
   令 $k \rightarrow +\infty$，则 $\boldsymbol{d}^{\mathrm{T}} \boldsymbol{W}^* \boldsymbol{d} \leq 0$，矛盾.

综上所述，$\boldsymbol{x}^*$ 是严格局部最优解. $\square$ 
:::

在上述讨论中可以发现，若 $\mathcal{F}_{\mathrm{l}}(\boldsymbol{x}^*) = \emptyset$，则 KKT 点 $\boldsymbol{x}^*$ 是最优解. 事实上，$\mathcal{F}_{\mathrm{l}}(\boldsymbol{x}^*) \subset \mathcal{S} = \{\boldsymbol{d} \in \mathscr{F}_{\mathrm{l}} : \nabla f(\boldsymbol{x}^*)^{\mathrm{T}} \boldsymbol{d} = 0 \}$，但不一定有 $\mathcal{F}_{\mathrm{l}}(\boldsymbol{x}^*) = \mathcal{S}$. 上述讨论说明了 $\mathcal{S} \setminus \mathcal{F}_{\mathrm{l}}(\boldsymbol{x}^*)$ 中的方向对 $\boldsymbol{x}^*$ 的最优性无影响.

### 2.6 最优性条件的集合意义

以下仅考虑 $n = 2, \space m = 1$ 的等式最优化问题，即 $\min f(\boldsymbol{x}) \text{ s.t. } c(\boldsymbol{x}) = 0$.

假定 $\lambda^*$ 已知，该问题的 Lagrange 函数为 $L(\boldsymbol{x}, \lambda^*) = f(\boldsymbol{x}) - \lambda^* c(\boldsymbol{x})$，一阶最优性条件为 $\nabla_{\boldsymbol{x}} L(\boldsymbol{x}^*, \lambda^*) = 0$. 这说明函数 $L(\boldsymbol{x}, \lambda^*)$ 在 $\boldsymbol{x}^*$ 处的切平面水平，下图的四种情况均满足这个条件：

![最优性条件](src/7-3.png)

而二阶条件要求 $c(\boldsymbol{x}) = 0$ 在 $\boldsymbol{x}^*$ 处的切线方向 $\boldsymbol{d}$，满足 $\boldsymbol{a}(\boldsymbol{x}^*)^{\mathrm{T}} \boldsymbol{d} = 0$，且 $L(\boldsymbol{x}, \lambda^*)$ 在 $\boldsymbol{x}^*$ 处的二阶方向导数取正值，即：
$$
\begin{equation}
\boldsymbol{d}^{\mathrm{T}} \nabla_{\boldsymbol{xx}}^2 L(\boldsymbol{x}, \lambda^*) \boldsymbol{d} > 0, \space \boldsymbol{a}(\boldsymbol{x}^*)^{\mathrm{T}} \boldsymbol{d} = 0.
\end{equation}
$$
在上图中，仅有情形 $(a)$ 和 $(b)$ 满足该条件. 这说明上述四种情况均为 KKT 点，但只有情形 $(a)$ 和 $(b)$ 是最优解. 值得注意的是，在情形 $(b)$ 中，若无限制条件，则 $\boldsymbol{x}^*$ 是鞍点；但约束条件使得该鞍点变为最优解. 这体现了约束最优化和无约束最优化的不同之处.

### 2.7 最优性理论的应用

本节使用前文建立的最优性理论，通过多个例子，加深对最优性理论的应用与认知.

::: example
约束最优化问题：
$$
\begin{align}
&\min f(x_1, x_2) = 4x_1 - 3x_2, \text{ s.t. } \tag{F.a} \\
&4 - x_1 - x_2 \geq 0, \tag{F.b} \\
&x_2 + 7 \geq 0, \tag{F.c} \\
&-(x_1 - 3)^2 + x_2 + 1 \geq 0. \tag{F.d}
\end{align}
$$
该问题的 Lagrange 函数为：
$$
\begin{equation}
L(x_1, x_2, \lambda_1, \lambda_2, \lambda_3) = 4x_1 - 3x_2 - \lambda_1(4 - x_1 - x_2) - \lambda_2(x_2 + 7) - \lambda_3[-(x_1 - 3)^2 + x_2 + 1],
\end{equation}
$$
KKT 条件为：
$$
\begin{equation}
\begin{cases}
\dfrac{\partial L}{\partial x_1} = 4 - \lambda_1 + 2\lambda_3(x_1 - 3) = 0, \\
\dfrac{\partial L}{\partial x_2} = -3 + \lambda_1 - \lambda_2 -\lambda_3 = 0, \\
4 - x_1 - x_2 \geq 0, \\
x_2 + 7 \geq 0, \\
-(x_1 - 3)^2 + x_2 + 1 \geq 0, \\
\lambda_1(4 - x_1 - x_2) = 0, \\
\lambda_2(x_2 + 7) = 0, \\
\lambda_3[-(x_1 - 3)^2 + x_2 + 1] = 0, \\
\lambda_1, \lambda_2, \lambda_3 \geq 0.
\end{cases}
\end{equation}
$$
解得 $\boldsymbol{x}^* = (1, 3)^{\mathrm{T}}$，$\boldsymbol{\lambda}^* = (\frac{16}{3}, 0, \frac{7}{3})^{\mathrm{T}}$. 在 $\boldsymbol{x}^*$ 处，$\mathcal{I}(\boldsymbol{x}^*) = \{1, 3\}$，$\boldsymbol{a}_1(\boldsymbol{x}^*) = (-1, -1)^{\mathrm{T}}$，$\boldsymbol{a}_3(\boldsymbol{x}^*) = (4, 1)^{\mathrm{T}}$. 由：
$$
\begin{equation}
\mathcal{F}_{\mathrm{l}}(\boldsymbol{x}^*) = \{ \boldsymbol{d} : \|\boldsymbol{d}\| = 1, \space \boldsymbol{a}_i^* \boldsymbol{d} = 0, \space i = 1, 3 \}
\end{equation}
$$
可知 $\mathcal{F}_{\mathrm{l}}(\boldsymbol{x}^*) = \emptyset$，故 $\boldsymbol{x}^*$ 为严格局部最优解.
:::

::: example
约束最优化问题：
$$
\begin{align}
&\min f(x_1, x_2) = c_1 x_1 + c_2 x_2, \text{ s.t. } \tag{G.a} \\
&x_1 x_2 = b, \tag{G.b} \\
&x_1 \geq 0, \tag{G.c} \\
&x_2 \geq 0, \tag{G.d} \\
\end{align}
$$
其中 $c_1, c_2, b > 0$. 该问题的 Lagrange 函数为：
$$
\begin{equation}
L(x_1, x_2, \lambda_1, \lambda_2, \lambda_3) = c_1 x_1 + c_2 x_2 - \lambda_1(x_1 x_2 - b) - \lambda_2 x_1 - \lambda_3 x_2,
\end{equation}
$$
KKT 条件为：
$$
\begin{equation}
\begin{cases}
\dfrac{\partial L}{\partial x_1} = c_1 - \lambda_1 x_2 - \lambda_2 = 0, \\
\dfrac{\partial L}{\partial x_2} = c_2 - \lambda_1 x_1 - \lambda_3 = 0, \\
x_1 x_2 = b, \\
x_1 \geq 0, \\
x_2 \geq 0, \\
\lambda_2 x_1 = 0, \\
\lambda_3 x_2 = 0, \\
\lambda_2, \lambda_3 \geq 0.
\end{cases}
\end{equation}
$$
解得 $\boldsymbol{x}^* = \left( \sqrt{\frac{c_2 b}{c_1}}, \sqrt{\frac{c_1 b}{c_2}} \right)^{\mathrm{T}}$，$\boldsymbol{\lambda}^* = \left( \sqrt{\frac{c_1 c_2}{b}}, 0, 0 \right)^{\mathrm{T}}$. 在 $\boldsymbol{x}^*$ 处，$\mathcal{I}(\boldsymbol{x}^*) = \{1\}$，$\boldsymbol{a}_1(\boldsymbol{x}^*) = \left(\sqrt{\frac{c_1 b}{c_2}}, \sqrt{\frac{c_2 b}{c_1}} \right)^{\mathrm{T}}$. 由：
$$
\begin{equation}
\mathcal{F}_{\mathrm{l}}(\boldsymbol{x}^*) = \{ \boldsymbol{d} : \|\boldsymbol{d}\| = 1, \space \boldsymbol{a}_1^* \boldsymbol{d} = 0 \}
\end{equation}
$$
可知 $\mathcal{F}_{\mathrm{l}}(\boldsymbol{x}^*) = \left\{ \left( -\frac{c_2}{c_1} d_2, d_2 \right)^{\mathrm{T}} : d_2 = \frac{c_1}{\sqrt{c_1^2 + c_2^2}} \right\}$. 又因为：
$$
\begin{equation}
\boldsymbol{W}^* = \begin{bmatrix}
0 & -\lambda_1^* \\
-\lambda_1^* & 0
\end{bmatrix},
\end{equation}
$$
故对任意 $\boldsymbol{d} \in \mathcal{F}_{\mathrm{l}}(\boldsymbol{x}^*)$，$\boldsymbol{d}^{\mathrm{T}} \boldsymbol{W}^* \boldsymbol{d} = 2 c_2 \sqrt{\frac{c_2}{b c_1}} d_2^2 > 0$，于是 $\boldsymbol{x}^*$ 是严格局部最优解.
:::

事实上，问题 $(\text{G})$ 中的 $(\text{G}.b)$ 式是 Cobb-Douglas 生产函数 $h(\boldsymbol{x}) = \prod\limits_{i = 1}^{n} x_i^{a_i} \space (a_i > 0, \space i = 1, 2, \dots, n)$ 在 $n = 2$ 及 $a_1 = a_2 = 1$ 下的特殊情况.

## 3. 补充理论

### 3.1 问题构造

考虑问题 $\min f(\boldsymbol{x}) = \max\limits_{i = 1, \dots, m} r_i(\boldsymbol{x})$，其中 $r_i(\boldsymbol{x}) \in C^1$. 重新构造此问题，使得其成为光滑问题.

构造 $f(\boldsymbol{x}; t) = \frac{1}{t} \ln \left( \sum\limits_{i = 1}^m \mathrm{e}^{t r_i(\boldsymbol{x})} \right)$，易知 $f(\boldsymbol{x}; t) \in C^1$，且 $f(\boldsymbol{x}; +\infty) = f(\boldsymbol{x})$. 因此原问题可重新构造为 $\min f(\boldsymbol{x}) = f(\boldsymbol{x}; t)$，从而成为光滑问题. 当 $t$ 充分大时，$\boldsymbol{x}^*$ 逼近原问题的真实解.

类似地，考虑问题 $\min f(\boldsymbol{x}) = \min\limits_{i = 1, \dots, m} r_i(\boldsymbol{x})$，类似地可构造 $f(\boldsymbol{x}; t) = -\frac{1}{t} \ln\left( \sum\limits_{i=1}^m \mathrm{e}^{-t r_i(\boldsymbol{x})} \right)$，同样有 $f(\boldsymbol{x}; t) \in C^1$ 及 $f(\boldsymbol{x}; +\infty) = f(\boldsymbol{x})$.

对于问题 $\min f(\boldsymbol{x}) = \| \boldsymbol{r}(\boldsymbol{x}) \|_1$，其中 $\boldsymbol{r} = (r_1, \dots, r_m)$，只需在 $r_i(\boldsymbol{x}) = 0$ 处用光滑函数逼近即可. 构造：
$$
\begin{equation}
\phi(s; t) = \frac{1}{t} \ln \left( \mathrm{e}^{ts} + \mathrm{e}^{-ts} \right),
\end{equation}
$$
易知 $\phi(s; t) \in C^1$，且当 $t$ 充分大时，$\phi(s; t)$ 在 $|s|$ 充分小时接近 $0$，在其他地方接近 $s$，因此 $\phi(s;t)$ 是绝对值函数的光滑逼近. 于是问题可转化为 $\min f(\boldsymbol{x}) = F(\boldsymbol{x}; t) = \sum\limits_{i = 1}^m \phi(r_i(\boldsymbol{x}); t)$.

对于绝对值问题，类似地还有 Huber 函数（常用分段光滑逼近）：
$$
\begin{equation}
\psi(s; \varepsilon) = \begin{cases}
\frac{1}{2 \varepsilon} s^2, & |s| \leq \varepsilon, \\
|s| - \frac{\varepsilon}{2}, & |s| > \varepsilon.
\end{cases}
\end{equation}
$$

### 3.2 MF 约束规范

**MF 约束规范**（Mangasarian-Fromovitz）定义为：在 $\boldsymbol{x}^*$ 处，若存在 $\boldsymbol{d}$ 满足 $\boldsymbol{a}_i^{*\mathrm{T}} \boldsymbol{d} = 0 \space (i \in \mathcal{E})$ 及 $\boldsymbol{a}_i^{*\mathrm{T}} \boldsymbol{d} > 0 \space (i \in \mathcal{I}(\boldsymbol{x}^*))$，且 $\{ \boldsymbol{a}_i : i \in \mathcal{E} \}$ 线性无关，则称 $\boldsymbol{x}^*$ 处满足 MF 约束规范.

容易证明，在问题 $(\text{E})$ 中，MF 约束规范条件不满足.

### 3.3 凸规划问题

::: theorem 7.18
对于凸规划问题，KKT 点必为全局最优解.
:::

::: proof
对于凸规划问题，设 KKT 点为 $\boldsymbol{x}^*$，一方面，由凸函数性质得 $f(\boldsymbol{x}) \geq f(\boldsymbol{x}^*) + \nabla f(\boldsymbol{x}^*)^{\mathrm{T}} (\boldsymbol{x} - \boldsymbol{x}^*)$；另一方面，由KKT 条件得 $\nabla f(\boldsymbol{x}^*) = \sum\limits_{i \in \mathcal{E}} \lambda_i \boldsymbol{a}_i(\boldsymbol{x}^*) + \sum\limits_{i \in \mathcal{I}} \lambda_i \boldsymbol{a}_i(\boldsymbol{x}^*)$. 于是：
$$
\begin{align}
f(\boldsymbol{x}) &\geq f(\boldsymbol{x}^*) + \nabla f(\boldsymbol{x}^*)^{\mathrm{T}} (\boldsymbol{x} - \boldsymbol{x}^*) \nonumber \\
&= f(\boldsymbol{x}^*) + \sum\limits_{i \in \mathcal{E}} \lambda_i \boldsymbol{a}_i(\boldsymbol{x}^*)^{\mathrm{T}} (\boldsymbol{x} - \boldsymbol{x}^*) + \sum\limits_{i \in \mathcal{I}} \lambda_i \boldsymbol{a}_i(\boldsymbol{x}^*)^{\mathrm{T}} (\boldsymbol{x} - \boldsymbol{x}^*).
\end{align}
$$
在凸规划问题中，对 $i \in \mathcal{E}$，$c_i(\boldsymbol{x})$ 为线性函数，故 $c_i(\boldsymbol{x}) - c_i(\boldsymbol{x}^*) = \boldsymbol{a}_i(\boldsymbol{x}^*)^{\mathrm{T}} (\boldsymbol{x} - \boldsymbol{x}^*) = 0$；对 $i \in \mathcal{I}$，分两种情况讨论：

1. 若 $\lambda_i = 0$，则该项为 $0$；
2. 若 $\lambda_i > 0$，则 $c_i(\boldsymbol{x}^*) = 0$. 又 $c_i(\boldsymbol{x})$ 是凹函数，故 $0 \leq c_i(\boldsymbol{x}) \leq c_i(\boldsymbol{x}^*) + \boldsymbol{a}_i(\boldsymbol{x}^*)^{\mathrm{T}} (\boldsymbol{x} - \boldsymbol{x}^*)$，于是 $\boldsymbol{a}_i(\boldsymbol{x}^*)^{\mathrm{T}} (\boldsymbol{x} - \boldsymbol{x}^*) \geq 0$.

综上所述，有：
$$
\begin{equation}
f(\boldsymbol{x}) \geq f(\boldsymbol{x}^*)+ \sum\limits_{i \in \mathcal{I}, \lambda_i > 0} \lambda_i \boldsymbol{a}_i(\boldsymbol{x}^*)^{\mathrm{T}} (\boldsymbol{x} - \boldsymbol{x}^*) \geq f(\boldsymbol{x}^*).
\end{equation}
$$
从而 $\boldsymbol{x}^*$ 是全局最优解. $\square$ 
:::

该定理说明，对于凸规划问题，KKT 条件是充分最优性条件.

在前文中，我们同样说明了，在正则性假设成立的情况下，KKT 条件是必要最优性条件. 故当正则性假设成立时，KKT 条件是凸规划问题的充分必要最优性条件.

接下来，我们将正则性假设放宽，提出 **Slater 约束规范**：存在 $\widetilde{\boldsymbol{x}} \in \mathcal{D}$，使得对任意 $i \in \mathcal{I}$，成立 $c_i(\widetilde{\boldsymbol{x}}) > 0$.

::: theorem 7.19
对于满足 Slater 约束规范的凸规划问题，则可行点 $\boldsymbol{x}^* \in \mathcal{D}$ 为最优解的充分必要条件是 $\boldsymbol{x}^*$ 是 KKT 点.
:::

::: proof
$\text{Thm } 7.18$ 已经证明了对于凸规划问题，KKT 点必为全局最优解，只需证明 $\boldsymbol{x}^* \in \mathcal{D}$ 为最优解且满足 Slater 约束规范时，$\boldsymbol{x}^*$ 是 KKT 点.
:::



