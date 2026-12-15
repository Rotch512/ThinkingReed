# 第四章 Newton 型方法

## 1. Newton 方法

## 1.1 Newton 方法简介

Newton 方法是数值分析领域用于求解非线性方程根与无约束优化问题的经典迭代算法，由 Newton 提出，是解决非线性数值问题的基础工具之一. 其核心理论支撑为微积分中的泰勒展开，通过将目标函数在迭代点处进行局部线性化处理，把复杂的非线性求解问题转化为可直接计算的线性问题，从而通过迭代逐步靠近真实解.

Newton 方法在多个领域具有重要应用价值，例如工程设计中的参数优化、科学计算中的数值模拟，以及机器学习中模型参数的迭代更新等，凭借其核心逻辑的简洁性与求解方向的针对性，成为数值计算领域长期沿用的经典算法. 在发展过程中，人们逐渐对 Newton 算法进行了优化和改进. 这些基于 Newton 方法的算法统称为拟 Newton 方法. 

### 1.2 基本 Newton 方法

Newton 方法是 Newton 型方法的基础，其核心仍为“下降”的思想. 设 $f(\boldsymbol{x}) \in C^2$，对于当前迭代点 $\boldsymbol{x}_k$，$f(\boldsymbol{x})$ 在 $\boldsymbol{x}_k$ 处的二阶 Taylor 展开式为：
$$
\begin{equation}
f(\boldsymbol{x}_k + \boldsymbol{d}) = f(\boldsymbol{x}_k) + \boldsymbol{g}_k^{\mathrm{T}}\boldsymbol{d} + \frac{1}{2}\boldsymbol{d}^{\mathrm{T}}\boldsymbol{G}_k\boldsymbol{d} + o(\| \boldsymbol{d} \|^2),
\end{equation}
$$
其中 $\boldsymbol{g}_k = \nabla f(\boldsymbol{x}_k)$ 是 $f(\boldsymbol{x})$ 在 $\boldsymbol{x}_k$ 处的梯度，$\boldsymbol{G}_k = \nabla^2 f(\boldsymbol{x}_k)$ 是 $f(\boldsymbol{x})$ 在 $\boldsymbol{x}_k$ 处的 Hessian 矩阵. 在 $\boldsymbol{x}_k$ 的邻域内，用二次函数：
$$
\begin{equation}
q_k(\boldsymbol{d}) \xlongequal{\text{def}} f(\boldsymbol{x}_k) + \boldsymbol{g}_k^{\mathrm{T}} \boldsymbol{d} + \frac{1}{2} \boldsymbol{d}^{\mathrm{T}} \boldsymbol{G}_k \boldsymbol{d}
\end{equation}
$$
来近似 $f(\boldsymbol{x}_k + \boldsymbol{d})$，于是求解问题 $\min f(\boldsymbol{x})$ 可以用求解如下问题来近似：
$$
\begin{equation}
\min q_k(\boldsymbol{d}) = f(\boldsymbol{x}_k) + \boldsymbol{g}_k^{\mathrm{T}} \boldsymbol{d} + \frac{1}{2} \boldsymbol{d}^{\mathrm{T}} \boldsymbol{G}_k \boldsymbol{d}.
\end{equation}
$$
容易证明，当 $\boldsymbol{G}_k$ 正定时，方程组 $\boldsymbol{G}_k\boldsymbol{d} = -\boldsymbol{g}_k$ 的解 $\boldsymbol{d}_k = -\boldsymbol{G}_k^{-1} \boldsymbol{g}_k$ 为问题的唯一解. 我们称方程组 $\boldsymbol{G}_k\boldsymbol{d} = -\boldsymbol{g}_k$ 为 **Newton 方程**，称方程组的解 $\boldsymbol{d}_k$ 为 **Newton 方向**，用 Newton 方向作为迭代方向的优化方法称为 **Newton 方法**.

我们可以绘制如下图像来对 Newton 方法进行进一步可视化：

![基本 Newton 方法可视化](src/4-1.png)

如图所示，对于每一步迭代，其近似函数 $q_k$ 的等高线与 $f$ 相似，Newton 型方法通过对 $q_k$ 进行最小化，逐步实现对函数 $f$ 的极小值点的逼近.

在上述 Newton 方法中，我们总是直接使用 $\boldsymbol{d}_k$ 作为下降方向，而未指定步长（或认为步长 $\alpha \equiv 1$），这样的方法称为**基本 Newton 方法**. 在基本 Newton 方法中，只要 $\boldsymbol{G}_k$ 正定，Newton 方向一定是下降方向，这是因为：
$$
\begin{equation}
\boldsymbol{g}_k^{\mathrm{T}} \boldsymbol{d}_k = -\boldsymbol{g}_k^{\mathrm{T}} \boldsymbol{G}_k^{-1} \boldsymbol{g}_k < 0.
\end{equation}
$$

### 1.3 基本 Newton 方法的实现

基本 Newton 方法的实现见 `alg_func/newton_basic.m`，测试示例见 `demo/demo_newton_basic.mlx`. 下面对测试示例进行分析.

在测试示例中，我们考察问题 $\min f(x_1, \space x_2) = 3x_1^2 + 3x_2^2 - x_1^2 x_2$，容易计算：

$$
\begin{align}
\nabla f(x_1, \space x_2) &= (6x_1 - 2x_1 x_2, \space 6x_2 - x_1^2)^{\mathrm{T}}, \nonumber \\
\nabla^2 f(x_1, \space x_2) &= \begin{bmatrix}
6 - 2x_2 & -2x_1 \\
-2 x_1 & 6
\end{bmatrix}.
\end{align}
$$
根据最优性条件，$f(\boldsymbol{x})$ 有三个稳定点：极小点 $\boldsymbol{x}^{(1)} = (0, \space 0)^{\mathrm{T}}$，鞍点 $\boldsymbol{x}^{(2)} = (3\sqrt{2}, \space 3)^{\mathrm{T}}$ 和 $\boldsymbol{x}^{(3)} = (-3\sqrt{2}, \space 3)^{\mathrm{T}}$. 选择终止准则 $\| \nabla f(\boldsymbol{x}_k) \|_2 < 10^{-6}$，使用三个不同的初始点进行迭代：

1. 初始点 $\boldsymbol{x}_0 = (1.5, \space 1.5)^{\mathrm{T}}$，迭代信息如下表所示，迭代轨迹见图 `4-4.png` 中红色轨迹. 结果表明从该初始点出发，基本 Newton 方法收敛到了极小值点 $\boldsymbol{x}^{(1)}$；

   ```matlab
   Iteration table for Initial point (1.5,1.5):
       k                x_k                   f_k        norm(g_k)     cond(G_k)
       _    ___________________________    __________    __________    _________
   
       0    {[          1.5000 1.5000]}        10.125        8.1125     6.8541  
       1    {[        -3.7500 -2.2500]}        89.016        8.1125     6.8541  
       2    {[         0.6250 -3.1250]}        31.689        48.063     38.307  
       3    {[          0.3190 0.0014]}       0.30518        20.615     2.1688  
       4    {[        -0.0020 -0.0172]}     0.0008963        1.9155      1.238  
       5    {[-1.1218e-05 -6.4026e-07]}    3.7879e-10       0.10372     1.0059  
       6    {[-2.3942e-12 -2.0976e-11]}    1.3371e-21     6.742e-05          1  
       7    {[-1.6740e-23 -9.5320e-25]}     8.434e-46    1.2667e-10          1  
   ```

2. 初始点 $\boldsymbol{x}_0 = (-2, \space 4)^{\mathrm{T}}$，迭代信息如下表所示，迭代轨迹见图 `4-4.png` 中蓝色轨迹. 结果表明从该初始点出发，基本 Newton 方法收敛到了鞍点 $\boldsymbol{x}^{(2)}$；

   ```matlab
   Iteration table for Initial point (-2,4):
       k           x_k             f_k      norm(g_k)     cond(G_k)
       _    __________________    ______    __________    _________
   
       0    {[          -2 4]}        44        20.396     2.0938  
       1    {[          -4 2]}        28        20.396     2.0938  
       2    {[-4.3077 3.0769]}    26.975        8.9443      2.884  
       3    {[-4.2439 3.0011]}        27       0.66945     1.9391  
       4    {[-4.2426 3.0000]}        27      0.010486      1.999  
       5    {[-4.2426 3.0000]}        27    3.3554e-06          2  
       6    {[     -4.2426 3]}        27    3.6163e-13          2  
   ```

3. 初始点 $\boldsymbol{x}_0 = (0, \space 3)^{\mathrm{T}}$，此时 Hessian 矩阵 $\nabla^2 f(\boldsymbol{x}_0)$ 奇异，基本 Newton 方法失败.

   ```matlab
   警告: Hessian matrix is singular at iteration 1, stopping iteration.
       k        x_k        f_k    norm(g_k)    cond(G_k)
       _    ___________    ___    _________    _________
   
       0    {[    0 3]}     27       18           Inf   
       1    {[NaN NaN]}    NaN       18           Inf   
   ```

![迭代路径](src/4-2.png)

这说明，基本 Newton 方法的收敛性依赖于初始点的选择. 当初始点距离极小值点较近时，基本 Newton 法能以较快的速度收敛到极小值点；否则会陷入极大值点或鞍点，甚至在迭代过程中出现 Hessian 矩阵奇异或病态的情况，导致基本 Newton 方法不能很好地求解问题. 在下一节，我们将给出基本 Newton 方法的收敛性.

### 1.4 基本 Newton 方法的收敛性

::: theorem 4.1 基本 Newton 方法的收敛性
设 $f(\boldsymbol{x}) \in C^2$，$f(\boldsymbol{x})$ 的 Hessian 矩阵 $\boldsymbol{G}(\boldsymbol{x})$ 满足 Lipschitz 条件，即存在 $\beta > 0$，对任意的 $\boldsymbol{x}$ 和 $\boldsymbol{y}$，成立 $\|\boldsymbol{G}(\boldsymbol{x}) - \boldsymbol{G}(\boldsymbol{y}) \| \leq \beta \| \boldsymbol{x} - \boldsymbol{y} \|$. 若 $\boldsymbol{x}_0$ 充分接近 $f(\boldsymbol{x})$ 的局部极小值点 $\boldsymbol{x}^*$，且 $\boldsymbol{G}(\boldsymbol{x}^*)$ 正定，则基本 Newton 方法对所有的 $k$ 有定义，并以二阶速度收敛.
:::

::: proof
记 $\boldsymbol{g}(\boldsymbol{x}) = \nabla f(\boldsymbol{x})$，则 $\boldsymbol{g}(\boldsymbol{x})$ 是向量值函数. 设 $\boldsymbol{g}(\boldsymbol{x})$ 的分量为 $g_i(\boldsymbol{x})$，$\boldsymbol{G}(\boldsymbol{x})$ 的分量为 $G_{ij}(\boldsymbol{x})$，则 $g_i(\boldsymbol{x})$ 在 $\boldsymbol{x}_k$ 处的 Taylor 展开式为：
$$
\begin{equation}
g_i(\boldsymbol{x}_k + \boldsymbol{d}) = g_i(\boldsymbol{x}_k) + \sum\limits_{j = 1}^{n} G_{ij} (\boldsymbol{x}_k + \theta_i \boldsymbol{d})d_j, \space \theta_i \in (0, \space 1).
\end{equation}
$$
其中 $d_j$ 为 $\boldsymbol{d}$ 的分量. 从而有：
$$
\begin{equation}
g_i(\boldsymbol{x}_k + \boldsymbol{d}) - g_i(\boldsymbol{x}_k) - \sum\limits_{j = 1}^{n} G_{ij}(\boldsymbol{x}_k)d_j = \sum\limits_{j = 1}^{n} [G_{ij}(\boldsymbol{x}_k + \theta_i \boldsymbol{d}) - G_{ij}(\boldsymbol{x}_k)] d_j.
\end{equation}
$$
由于 $\boldsymbol{G}(\boldsymbol{x})$ 是 $\beta$-Lipschitz 连续的，故对任给的 $i, \space j$，成立：
$$
\begin{equation}
| G_{ij}(\boldsymbol{x}) - G_{ij}(\boldsymbol{y}) | \leq \beta \| \boldsymbol{x} - \boldsymbol{y} \|, \forall \boldsymbol{x}, \space \boldsymbol{y}.
\end{equation}
$$
另外，$\| \theta_i \boldsymbol{d} \| \leq \| \boldsymbol{d} \|$，$|d_j| \leq \| \boldsymbol{d} \|$，故：
$$
\begin{equation}
\Big| g_i(\boldsymbol{x}_k + \boldsymbol{d}) - g_i(\boldsymbol{x}_k) - \sum\limits_{j = 1}^{n} G_{ij}(\boldsymbol{x}_k)d_j \Big| \leq \beta n \| \boldsymbol{d} \|^2,
\end{equation}
$$
从而有：
$$
\begin{equation}
g_i(\boldsymbol{x} + \boldsymbol{d}) = g_i(\boldsymbol{x}) + \sum\limits_{j = 1}^{n} G_{ij}(\boldsymbol{x}_k) d_j + O(\| \boldsymbol{d} \|^2),
\end{equation}
$$
联立所有的 $i$ 可得 $\boldsymbol{g}(\boldsymbol{x}_k + \boldsymbol{d})$ 在点 $\boldsymbol{x}_k$ 处的 Taylor 展开式：
$$
\begin{equation}
\boldsymbol{g}(\boldsymbol{x}_k + \boldsymbol{d}) = \boldsymbol{g}(\boldsymbol{x}_k) + \boldsymbol{G}(\boldsymbol{x}_k) \boldsymbol{d} + O(\| \boldsymbol{d} \|^2).
\end{equation}
$$
取 $\boldsymbol{d} = -\boldsymbol{h}_k = \boldsymbol{x}^* - \boldsymbol{x}_k$，则有：
$$
\begin{equation}
\boldsymbol{g}(\boldsymbol{x}^*) = \boldsymbol{g}(\boldsymbol{x}_k) - \boldsymbol{G}(\boldsymbol{x}_k) \boldsymbol{h}_k + O(\| \boldsymbol{h}_k \|^2) = \boldsymbol{0}.
\end{equation}
$$
由 $\boldsymbol{G}(\boldsymbol{x})$ 的连续性可知，存在 $\boldsymbol{x}^*$ 的一个邻域，当 $\boldsymbol{x}_k$ 在此邻域内时（以下假定该邻域为 $\| \boldsymbol{x}_k - \boldsymbol{x}^* \| \leq \delta$），$\boldsymbol{G}_k$ 正定，$\boldsymbol{G}_k^{-1}$ 有上界，故第 $k$ 次迭代存在. 将上式两侧同乘 $\boldsymbol{G}_k^{-1}$，得：
$$
\begin{align}
\boldsymbol{G}_k^{-1}\boldsymbol{g}_k - \boldsymbol{h}_k + O(\| \boldsymbol{h}_k \|^2) &= -\boldsymbol{d}_k - \boldsymbol{h}_k + O(\| \boldsymbol{h}_k \|^2) \nonumber \\
&= -\boldsymbol{h}_{k + 1} + O(\| \boldsymbol{h}_k \|^2) \nonumber \\
&= \boldsymbol{0}.
\end{align}
$$
因此存在 $\gamma > 0$，使得：
$$
\begin{equation}
\|\boldsymbol{h}_{k + 1} \| \leq \gamma \| \boldsymbol{h}_k \|^2.
\end{equation}
$$
下面证明当 $\boldsymbol{x}_k$ 满足 $\| \boldsymbol{x}_k - \boldsymbol{x}^* \| \leq \delta$ 时，$\boldsymbol{x}_{k + 1}$ 也满足 $\| \boldsymbol{x}_{k + 1} - \boldsymbol{x}^* \| \leq \delta$. 事实上：
$$
\begin{equation}
\|\boldsymbol{h}_{k + 1} \| \leq \gamma \| \boldsymbol{h}_k \|^2 \leq \gamma \delta \| \boldsymbol{h}_k \|.
\end{equation}
$$
当 $\boldsymbol{x}_k$ 充分接近 $\boldsymbol{x}^*$ 时，有 $\gamma \delta < 1$，故：
$$
\begin{equation}
\| \boldsymbol{x}_{k + 1} - \boldsymbol{x}^* \| = \|\boldsymbol{h}_{k + 1} \| < \|\boldsymbol{h}_k \| \leq \delta,
\end{equation}
$$
即 $\boldsymbol{x}_{k + 1}$ 也在 $\boldsymbol{x}^*$ 的邻域内，第 $(k + 1)$ 次迭代有意义. 由数学归纳法知，基本 Newton 方法对所有的 $k$ 有定义，且：
$$
\begin{equation}
(\gamma \delta)^{k} \|\boldsymbol{h}_0 \| \geq \|\boldsymbol{h}_k \| \rightarrow 0.
\end{equation}
$$
于是基本 Newton 方法收敛，且由式 $(14)$ 可知方法二阶收敛. $\square$ 
:::

本节的最后，我们整理基本 Newton 方法的优缺点如下：

1. **优点**：
   - 当初始点 $\boldsymbol{x}_0$ 充分接近问题的极小值点 $\boldsymbol{x}^*$ 时，方法以二阶收敛速度收敛；
   - 方法具有二次终止性.
2. **缺点**：
   - 当 $\boldsymbol{x}_0$ 没有接近问题的极小值点 $\boldsymbol{x}^*$ 时，$\boldsymbol{G}_k$ 会出现非正定或非奇异的情况，或者使迭代序列 $\{ \boldsymbol{x}_k \}$ 不能收敛到 $\boldsymbol{x}^*$，或者使迭代无法进行；即使 $\boldsymbol{G}_k$ 正定，也不能保证 $\{ f(\boldsymbol{x}_k) \}$ 单调下降（见 1.3 节测试示例）；
   - 每次迭代均需计算 Hessian 矩阵，即计算 $\frac{n(n + 1)}{2}$ 个二阶偏导数；
   - 每步迭代均需求解一个线性方程组，计算量为 $O(n^3)$.

### 1.5 阻尼 Newton 方法

为改善基本 Newton 方法的局部收敛性，我们可以为其添加步长：
$$
\begin{equation}
\boldsymbol{x}_{k + 1} = \boldsymbol{x}_k + \alpha_k \boldsymbol{d}_k,
\end{equation}
$$
其中 $\alpha_k$ 是一维线搜索的结果. 我们称带一维线搜索的 Newton 方法为**阻尼 Newton 方法**. 这一方法可以保证对正定的 $\boldsymbol{G}_k$，$\{ f(\boldsymbol{x}_k) \}$ 一定是单调下降的；且即使 $\boldsymbol{x}_k$ 远离 $\boldsymbol{x}^*$，该方法产生的迭代序列 $\{ \boldsymbol{x}_k \}$ 也可能收敛至 $\boldsymbol{x}^*$.

对于严格凸函数，采用 Wolfe 准则（或 Goldstein 准则、精确线搜索准则）的阻尼 Newton 方法具有全局收敛性. 形式上，我们给出如下定理：

::: theorem 4.2 阻尼 Newton 方法的收敛性
设 $f(\boldsymbol{x}) \in C^2$，且对任给的 $\boldsymbol{x}_0 \in \mathbb{R}^n$，存在 $\beta > 0$，使得 $f(\boldsymbol{x})$ 在水平集 $L(\boldsymbol{x}_0) = \{ \boldsymbol{x} : f(\boldsymbol{x}) \leq f(\boldsymbol{x}_0) \}$ 上满足：
$$
\begin{equation}
\boldsymbol{u}^{\mathrm{T}} \boldsymbol{G}(\boldsymbol{x})\boldsymbol{u} \geq \beta \| \boldsymbol{u} \|^2, \space \boldsymbol{u} \in \mathbb{R}^n, \space \boldsymbol{x} \in L(\boldsymbol{x}_0),
\end{equation}
$$
则采用 Wolfe 准则（或 Goldstein 准则、精确线搜索准则）的阻尼 Newton 方法产生的迭代序列 $\{ \boldsymbol{x}_k \}$ 满足下列二者之一：

1. $\{ \boldsymbol{x}_k \}$ 为有穷点列，即存在 $N$，使得 $\boldsymbol{g}(\boldsymbol{x}_N) = 0$；
2. $\{ \boldsymbol{x}_k \}$ 为无穷点列，且 $\{ \boldsymbol{x}_k \}$ 收敛到 $f$ 的唯一极小值点 $\boldsymbol{x}^*$.
:::

::: proof
只需证明当 $\{ \boldsymbol{x}_k \}$ 为无穷点列时，$\{ \boldsymbol{x}_k \}$ 收敛到 $f$ 的唯一极小值点 $\boldsymbol{x}^*$. 首先我们证明 $L(\boldsymbol{x}_0)$ 是有界闭凸集：

设 $\boldsymbol{x}_1, \space \boldsymbol{x}_2 \in L(\boldsymbol{x}_0)$，则：
$$
\begin{equation}
f(\boldsymbol{x}_1) \leq f(\boldsymbol{x}_0), \space f(\boldsymbol{x}_2) \leq f(\boldsymbol{x}_0).
\end{equation}
$$
任给 $\boldsymbol{x} = \lambda \boldsymbol{x}_1 + (1 - \lambda) \boldsymbol{x}_2, \space \lambda \in [0, \space 1]$，因为 $f$ 是凸函数，故：
$$
\begin{equation}
f(\boldsymbol{x}) = f(\lambda \boldsymbol{x}_1 + (1 - \lambda) \boldsymbol{x}_2) \leq \lambda f(\boldsymbol{x}_1) + (1 - \lambda) f(\boldsymbol{x}_2) \leq f(\boldsymbol{x}_0).
\end{equation}
$$
于是 $\boldsymbol{x} \in L(\boldsymbol{x}_0)$，$L(\boldsymbol{x}_0)$ 是凸集. $L(\boldsymbol{x}_0)$ 是闭集可由其定义及 $f$ 的连续性推出. 下面证明 $L(\boldsymbol{x}_0)$ 有界：

任给 $\boldsymbol{x}, \space \boldsymbol{y} \in L(\boldsymbol{x}_0)$，由 Taylor 公式：
$$
\begin{equation}
f(\boldsymbol{y}) = f(\boldsymbol{x}) + \boldsymbol{g}(\boldsymbol{x})^{\mathrm{T}}(\boldsymbol{y} - \boldsymbol{x}) + \frac{1}{2}(\boldsymbol{y} - \boldsymbol{x})^{\mathrm{T}} \boldsymbol{G}(\boldsymbol{x} + \theta (\boldsymbol{y} - \boldsymbol{x})) (\boldsymbol{y} - \boldsymbol{x}), \space \theta \in (0, \space 1)
\end{equation}
$$
及式 $(19)$ 得：
$$
\begin{equation}
f(\boldsymbol{y}) \geq f(\boldsymbol{x}) + \boldsymbol{g}(\boldsymbol{x})^{\mathrm{T}} (\boldsymbol{y} - \boldsymbol{x}) + \frac{1}{2} \beta \| \boldsymbol{y} - \boldsymbol{x} \|^2.
\end{equation}
$$
特别地，若 $\boldsymbol{y} \not= \boldsymbol{x}_0$，则：
$$
\begin{align}
0 \geq f(\boldsymbol{y}) - f(\boldsymbol{x}_0) &\geq \boldsymbol{g}_0^{\mathrm{T}} (\boldsymbol{y} - \boldsymbol{x}_0) + \frac{1}{2} \beta \| \boldsymbol{y} - \boldsymbol{x}_0 \|^2 \nonumber \\
&\geq -\| \boldsymbol{g}_0 \| \| \boldsymbol{y} - \boldsymbol{x}_0 \| + \frac{1}{2}\beta  \| \boldsymbol{y} - \boldsymbol{x}_0 \|^2.
\end{align}
$$
整理得：
$$
\begin{equation}
\| \boldsymbol{y} - \boldsymbol{x}_0 \| \leq \frac{2}{\beta} \| \boldsymbol{g}_0 \|.
\end{equation}
$$
由 $\boldsymbol{y}$ 选择的任意性知 $L(\boldsymbol{x}_0)$ 有界. 因此 $f$ 在 $L(\boldsymbol{x}_0)$ 上的稳定点为唯一全局极小点. 若 $\{ \boldsymbol{x}_k \}$ 为无穷点列，由 $\{ \boldsymbol{x}_0 \} \subset L(\boldsymbol{x}_0)$ 可知 $\{ \boldsymbol{x}_0 \}$ 为有界点列，从而存在极限点 $\widetilde{\boldsymbol{x}} \in L(\boldsymbol{x}_0)$ 及子列 $\{ \boldsymbol{x}_k \}_{\mathcal{K}}$，使得 $\boldsymbol{x}_k \rightarrow \widetilde{\boldsymbol{x}} \space (k \in \mathcal{K})$. 不妨设该子列即为 $\{ \boldsymbol{x}_k \}$，因为阻尼 Newton 方法产生的 $\{ f(\boldsymbol{x}_k) \}$ 单调下降且有下界，故 $f(\boldsymbol{x}_k) \rightarrow f(\widetilde{\boldsymbol{x}})$. 由 $\text{Thm 2.X}$，只要 $\theta_k \leq \frac{\pi}{2} - \mu \space (\mu > 0)$，即可得 $\boldsymbol{g}_k \rightarrow \boldsymbol{g}(\widetilde{\boldsymbol{x}}) = 0$. 由稳定点的唯一性知 $\widetilde{\boldsymbol{x}} = \boldsymbol{x}^*$. 下证存在 $\mu > 0$，使得 $\theta_k \leq \frac{\pi}{2} - \mu$：

由 $\boldsymbol{G}(\boldsymbol{x})$ 的连续性和 $L(\boldsymbol{x}_0)$ 是有界闭集可知，存在 $\gamma > 0$，对任给的 $\boldsymbol{x} \in L(\boldsymbol{x}_0)$，有 $\|\boldsymbol{G}(\boldsymbol{x}) \| \leq \gamma$，则 $\| \boldsymbol{g}_k \| = \| \boldsymbol{G}_k \boldsymbol{d}_k \| \leq \gamma \| \boldsymbol{d}_k \|$. 由式 $(19)$ 可得：
$$
\begin{equation}
\frac{\pi}{2} - \theta_k  \geq \sin(\frac{\pi}{2} - \theta_k) = \cos\theta_k = \frac{-\boldsymbol{g}_k^{\mathrm{T}} \boldsymbol{d}_k}{\| \boldsymbol{g}_k \| \| \boldsymbol{d}_k \|} = \frac{\boldsymbol{d}_k^{\mathrm{T}}\boldsymbol{G}_k\boldsymbol{d}_k}{\| \boldsymbol{g}_k \| \| \boldsymbol{d}_k \|} \geq \frac{\beta}{\gamma},
\end{equation}
$$
即 $\theta_k \leq \frac{\pi}{2} - \frac{\beta}{\gamma}$，取 $\mu = \frac{\pi}{2} - \frac{\beta}{\gamma}$ 即可. $\square$ 
:::

阻尼 Newton 方法的实现见 `alg_func/newton_damp.m`，测试示例见 `demo/demo_newton_damp.mlx`. 实现细节上，阻尼 Newton 方法仅比基本 Newton 方法多添加了一个 `alpha_func` 参数，用于步长计算. 在测试示例中，我们使用函数：

$$
\begin{equation}
f(x_1, \space x_2) = x_1^4 - 2x_1^2 + x_2^4 - 2x_2^2 + \frac{1}{2} x_1 x_2
\end{equation}
$$
及初值点 $\boldsymbol{x}_0 = (0.1, \space 0.1)$ 进行迭代，比较基本 Newton 方法和阻尼 Newton 方法. 测试结果如下：

```matlab
Iteration history for basic Newton's method:
    k                x_k                    f_k        norm(g_k)     cond(G_k)
    _    ___________________________    ___________    __________    _________

    0    {[          0.1000 0.1000]}        -0.0348       0.48932     1.2959  
    1    {[        -0.0024 -0.0024]}    -1.9607e-05       0.48932     1.2959  
    2    {[  3.0308e-08 3.0308e-08]}    -3.2149e-15      0.011715     1.2857  
    3    {[-6.6174e-23 -6.6174e-23]}    -1.5327e-44    1.5001e-07     1.2857  
    4    {[                    0 0]}              0    3.2755e-22     1.2857  
    
Iteration history for damped Newton's method:
    k            x_k              f_k       alpha     norm(g_k)     cond(G_k)
    _    ___________________    _______    _______    __________    _________

    0    {[  0.1000 0.1000]}    -0.0348          0       0.48932     1.2959  
    1    {[-0.9354 -0.9354]}    -1.5312     10.115       0.48932     1.2959  
    2    {[-0.9354 -0.9354]}    -1.5313    0.66311    1.7109e-09     1.1667  
    3    {[-0.9354 -0.9354]}    -1.5313    0.62461    5.7637e-10     1.1667  
    4    {[-0.9354 -0.9354]}    -1.5313    0.76393    2.1636e-10     1.1667  
    5    {[-0.9354 -0.9354]}    -1.5313    0.85292    5.1077e-11     1.1667  
```

迭代路径图：

![迭代路径比较](src/4-3.png)

可以发现，使用基本 Newton 方法进行迭代时，迭代序列陷入鞍点 $(0, \space 0)$；使用阻尼 Newton 方法进行迭代时，迭代序列可以绕过鞍点，收敛到局部极小值点 $(-1, \space -1)$ 附近. 这说明阻尼 Newton 方法比 Newton 方法拥有更好的数值稳定性.

### 1.6 混合 Newton 方法

阻尼 Newton 方法缓解了基本 Newton 方法的局部收敛的限制，下面我们缓解 Hessian 矩阵奇异或非正定、Newton 方向与梯度方向几乎正交的情况.

最简单的修正方法是针对 $\boldsymbol{G}_k$ 可逆但不正定的情形的，即当 $\boldsymbol{g}_k^{\mathrm{T}} \boldsymbol{G}_k \boldsymbol{g}_k < 0$ 时，取 $\boldsymbol{d}_k = \boldsymbol{G}_k^{-1} \boldsymbol{g}_k$. 显然这种方式不能解决全部的问题，如 $1.3$ 节测试示例中的情况 $3$ 中，由于 $\boldsymbol{G}_0$ 奇异，Newton 迭代不能进行下去. 下面，我们引入**混合 Newton 方法**，从而处理 Newton 方法可能遇到的各种情况.

混合方法的核心思路是将 Newton 方法与负梯度方法混合起来，当 Newton 迭代无法进行下去时，转而使用负梯度方向作为新的下降方向. 具体地，我们有如下几种情况：

1. $\boldsymbol{G}_k$ 正定，选取 Newton 方向作为下降方向；
2. $\boldsymbol{G}_k$ 负定但非奇异时，选取 $\boldsymbol{d}_k = \boldsymbol{G}_k^{-1} \boldsymbol{g}_k$ 作为下降方向；
3. $\boldsymbol{G}_k$ 奇异或 Newton 方向与梯度方向几乎正交时，选取负梯度方向作为下降方向.

混合 Newton 方法的缺点在于，当迭代过程中出现多步负梯度方向下降，则收敛速度会趋于负梯度方法的线性收敛速度. 尽管混合 Newton 方法不是非常有效的算法，但其缓解了迭代失败的问题.

混合 Newton 方法的实现见 `alg_func/newton_hybrid.m`，测试示例见 `demo/demo_newton_hybrid.mlx`. 其中测试示例为 $1.2$ 节测试示例中的情况 $3$，测试结果为：

```
Iteration table for initial point (0,3):
    k           x_k              f_k        norm(g_k)     cond(G_k)     alpha     direction_type
    _    _________________    __________    __________    _________    _______    ______________

    0    {[          0 3]}            27            18       Inf             0      "initial"   
    1    {[0 -1.3323e-15]}    5.3248e-30            18       Inf       0.16667      "gradient"  
    2    {[ 0 5.9165e-31]}    1.0501e-60    7.9936e-15         1       0.16667      "gradient"  
```

迭代路径为：

![迭代路径](src/4-4.png)

显然，运用混合 Newton 方法，迭代可以顺利地进行下去. 分析迭代信息可知，从 $(0, \space 3)$ 到极小值点间的迭代方向均为负梯度方向，即算法退化为了梯度下降法.

### 1.7 LM 方法

在 $1.6$ 节我们分析了混合 Newton 方法的缺点，在本节，我们针对 $\boldsymbol{G}_k$ 奇异、非正定的情况提出一个最简单且有效的方法，称为 **LM 方法**（Levenberg-Marquardt 方法）. 对于矩阵 $\boldsymbol{G}_k$，当 $\nu_k \in \mathbb{R}$ 充分大时，$(\boldsymbol{G}_k + \nu_k \boldsymbol{I})$ 正定，这一命题的证明是显然的. 我们可以通过求解：
$$
\begin{equation}
(\boldsymbol{G}(\boldsymbol{x}_k) + \nu_k \boldsymbol{I}) \boldsymbol{d} = -\boldsymbol{g}_k
\end{equation}
$$
来确定迭代方向. 当 $\nu_k$ 较小时，线性方程组 $(28)$ 的解偏向于 Newton 方向；随着 $\nu_k$ 的增大，方程组 $(28)$ 的解向负梯度方向偏移. 这一方法的思想来源于解最小二乘问题的 LM 方法，我们将在最小二乘法的章节中讨论对 $\nu_k$ 的修正方法. 在本节，若 $(\boldsymbol{G}_k + \nu_k \boldsymbol{I})$ 非正定，我们采取简单的修正 $\nu_k := 2\nu_k$.

带 LM 方法修正的 Newton 方法的实现见 `alg_func/newton_lm.m`，测试示例见 `demo/demo_newton_lm.mlx`. 其中测试示例为 $1.2$ 节测试示例，测试结果为：

```matlab
Iteration table for Initial point (1.5,1.5):
    k               x_k                   f_k        norm(g_k)     cond(G_k)     alpha      nu  
    _    __________________________    __________    __________    _________    _______    _____

    0    {[         1.5000 1.5000]}        10.125        8.1125     6.8541            0        0
    1    {[        -0.2121 0.2770]}       0.35259        8.1125     6.8541       0.3264    0.001
    2    {[         0.0089 0.0073]}    0.00039473         1.987     1.1942      0.94303    0.001
    3    {[-2.1956e-06 2.6831e-06]}    3.6059e-11      0.068725     1.0064      0.99799    0.001
    4    {[ 8.0012e-13 6.1795e-13]}    3.0662e-24    2.0802e-05          1       1.0002    0.001
    5    {[-7.1692e-27 1.5146e-26]}    8.4241e-52    6.0658e-12          1       1.0002    0.001
    
Iteration table for Initial point (-2,4):
    k               x_k                   f_k        norm(g_k)     cond(G_k)     alpha      nu  
    _    __________________________    __________    __________    _________    _______    _____

    0    {[                  -2 4]}            44        20.396     2.0938            0        0
    1    {[         1.6464 1.6142]}        11.574        20.396     2.0938      0.47506    4.096
    2    {[        -0.2418 0.3255]}       0.47421        8.3347     11.207      0.21733    0.001
    3    {[         0.0125 0.0101]}    0.00077634        2.2939      1.229      0.93413    0.001
    4    {[-3.8125e-06 4.7363e-06]}     1.109e-10      0.096323     1.0091      0.99709    0.001
    5    {[ 2.4717e-12 1.9827e-12]}    3.0121e-23     3.648e-05          1       1.0002    0.001
    6    {[-1.1511e-25 1.9993e-25]}    1.5967e-49    1.9012e-11          1       1.0002    0.001
 
 Iteration table for Initial point (0,3):
    k      x_k      f_k    norm(g_k)    cond(G_k)    alpha      nu  
    _    _______    ___    _________    _________    ______    _____

    0    {[0 3]}    27        18           Inf            0        0
    1    {[0 0]}     0        18           Inf       1.0002    0.001
    2    {[0 0]}     0         0             1            1    0.001
```

迭代路径为：

![迭代路径](src/4-5.png)

可以发现，加入 LM 方法修正后，Newton 方法从该示例中的三个初始点出发，均能收敛到极小值点.

## 2. 拟 Newton 方法

### 2.1 拟 Newton 方法的提出

在上一节中，我们介绍了 Newton 方法、列举了基本 Newton 方法的缺点，并通过对基本 Newton 方法的修正，缓解了一部分问题. 在本节中，我们聚焦于 Newton 方法的核心问题——计算复杂度高的问题. 具体来说，Newton 方法在每步迭代中要计算 $\frac{n(n + 1)}{2}$ 个二阶偏导数，且需要求解一个 $n$ 阶线性方程组. 这使得每次迭代的计算复杂度均为 $O(n^3)$.

首先，我们采取一个简单的思路，可以使用差商的思想构造 Hessian 矩阵 $\boldsymbol{G}$ 的近似矩阵 $\boldsymbol{B}$. 我们先构造矩阵：
$$
\begin{equation}
\widetilde{\boldsymbol{B}} = [\widetilde{b}_{ij}], \space \widetilde{b}_{ij} = \frac{1}{r_i} \left[ \frac{\partial f(\boldsymbol{x} + r_i \boldsymbol{e}_i)}{\partial x_j} - \frac{\partial f(\boldsymbol{x})}{\partial x_j} \right].
\end{equation}
$$
其中 $r_i$ 为 $\boldsymbol{x}$ 在第 $i$ 个坐标轴方向 $\boldsymbol{e}_i$ 上的增量；再取 $\boldsymbol{B} = \frac{1}{2}(\widetilde{\boldsymbol{B}} + \widetilde{\boldsymbol{B}}^{\mathrm{T}})$. 然而，这种方法既需要额外计算 $n$ 个梯度向量，又不能保证 $\boldsymbol{B}$ 的正定性.

在下一节中，我们将采取新的方式构建 Hessian 矩阵 $\boldsymbol{G}$ 的近似矩阵 $\boldsymbol{B}$，称为**拟 Newton 方法**. 作为本章的结束，我们给出一个引理，其将在后面章节中被多次应用.

::: theorem 4.3 Shermann-Morrison-Woodbury（SMW）公式
设矩阵 $\boldsymbol{A} \in \mathbb{R}^{n \times n}$ 可逆，经过一个秩 $m \space (m \leq n)$ 修正后为 $\boldsymbol{A} + \boldsymbol{RST}^{\mathrm{T}}$，其中 $\boldsymbol{R}, \space \boldsymbol{T} \in \mathbb{R}^{n \times m}$，$\boldsymbol{S} \in \mathbb{R}^{m \times m}$. 则当 $\boldsymbol{U} = \boldsymbol{S}^{-1} + \boldsymbol{T}^{\mathrm{T}} \boldsymbol{A}^{-1} \boldsymbol{R}$ 可逆时，$\boldsymbol{A} + \boldsymbol{RST}^{\mathrm{T}}$ 也可逆，且满足：
$$
\begin{equation}
\left(\boldsymbol{A} + \boldsymbol{RST}^{\mathrm{T}} \right)^{-1} = \boldsymbol{A}^{-1} - \boldsymbol{A}^{-1} \boldsymbol{RU}^{-1} \boldsymbol{T}^{\mathrm{T}} \boldsymbol{A}^{-1}.
\end{equation}
$$
:::
::: proof
直接带入：
$$
\begin{align}
& \quad \left(\boldsymbol{A} + \boldsymbol{RST}^{\mathrm{T}} \right)(\boldsymbol{A}^{-1} - \boldsymbol{A}^{-1} \boldsymbol{RU}^{-1} \boldsymbol{T}^{\mathrm{T}} \boldsymbol{A}^{-1}) \nonumber \\
&= \boldsymbol{I} + \boldsymbol{RST}^{\mathrm{T}}\boldsymbol{A}^{-1} - \boldsymbol{RU}^{-1} \boldsymbol{T}^{\mathrm{T}} \boldsymbol{A}^{-1} - \boldsymbol{RST}^{\mathrm{T}} \boldsymbol{A}^{-1} \boldsymbol{RU}^{-1} \boldsymbol{T}^{\mathrm{T}} \boldsymbol{A}^{-1} \nonumber \\
&= \boldsymbol{I} + \boldsymbol{R} \left( \boldsymbol{S} - \boldsymbol{U}^{-1} - \boldsymbol{ST}^{\mathrm{T}} \boldsymbol{A}^{-1} \boldsymbol{RU}^{-1} \right) \boldsymbol{T}^{\mathrm{T}}\boldsymbol{A}^{-1}.
\end{align}
$$
下证 $\boldsymbol{S} - \boldsymbol{U}^{-1} - \boldsymbol{ST}^{\mathrm{T}} \boldsymbol{A}^{-1} \boldsymbol{RU}^{-1} = \boldsymbol{0}$. 注意到：
$$
\begin{align}
\boldsymbol{S} = \boldsymbol{SU} \boldsymbol{U}^{-1} &= \boldsymbol{S} (\boldsymbol{S}^{-1} + \boldsymbol{T}^{\mathrm{T}} \boldsymbol{A}^{-1} \boldsymbol{R}) \boldsymbol{U}^{-1} \nonumber \\
&= \boldsymbol{U}^{-1} - \boldsymbol{ST}^{\mathrm{T}} \boldsymbol{A}^{-1} \boldsymbol{RU}^{-1},
\end{align}
$$
于是 $\boldsymbol{S} - \boldsymbol{U}^{-1} - \boldsymbol{ST}^{\mathrm{T}} \boldsymbol{A}^{-1} \boldsymbol{RU}^{-1} = \boldsymbol{0}$. 从而 $\left(\boldsymbol{A} + \boldsymbol{RST}^{\mathrm{T}} \right)(\boldsymbol{A}^{-1} - \boldsymbol{A}^{-1} \boldsymbol{RU}^{-1} \boldsymbol{T}^{\mathrm{T}} \boldsymbol{A}^{-1}) = \boldsymbol{I}$. $\square$ 
:::

### 2.2 拟 Newton 条件

假定当前迭代点为 $\boldsymbol{x}_{k + 1}$，我们试图利用已有的信息 $\boldsymbol{x}_{k + 1}, \space \boldsymbol{x}_k, \space \boldsymbol{g}_{k + 1}, \space \boldsymbol{g}_k$ 构造一个正定矩阵 $\boldsymbol{B}_{k + 1}$ 来近似 $\boldsymbol{G}_{k + 1}$，于是下降方向可以由以下方程组得出：
$$
\begin{equation}
\boldsymbol{B}_{k + 1} \boldsymbol{d} = -\boldsymbol{g}_{k + 1}.
\end{equation}
$$
然而通过式 $(30)$ 求解下降方向仍需要求解一个线性方程组. 我们可以考虑构造 $\boldsymbol{G}_{k + 1}^{-1}$ 的近似，即：使用相同的信息，构造一个矩阵 $\boldsymbol{H}_{k + 1}$ 作为 $\boldsymbol{G}_{k + 1}^{-1}$ 的近似. 于是下降方向可以由以下方程组得到：
$$
\begin{equation}
\boldsymbol{d} = -\boldsymbol{H}_{k + 1} \boldsymbol{g}_{k + 1}.
\end{equation}
$$
近似矩阵的构造应该是简单且有效的，需要具备以下条件：

1. 只需要 $f$ 的一阶导数信息；
2. $\boldsymbol{B}_{k + 1}$（$\boldsymbol{H}_{k + 1}$）正定，从而保证方向的下降性；
3. 方法要具备较快的收敛性.

对 $\boldsymbol{g}(\boldsymbol{x})$ 在点 $\boldsymbol{x}_{k + 1}$ 处作 Taylor 展开，得：
$$
\begin{equation}
\boldsymbol{g}(\boldsymbol{x}) = \boldsymbol{g}(\boldsymbol{x}_{k + 1}) + \boldsymbol{G}_{k + 1}(\boldsymbol{x} - \boldsymbol{x}_{k + 1}) + O(\| \boldsymbol{x} - \boldsymbol{x}_{k + 1} \|^2).
\end{equation}
$$
令 $\boldsymbol{x} = \boldsymbol{x}_k$，记 $\boldsymbol{s}_k = \boldsymbol{x}_{k + 1} - \boldsymbol{x}_k$，$\boldsymbol{y}_k = \boldsymbol{g}_{k + 1} - \boldsymbol{g}_k$，则：
$$
\begin{equation}
\boldsymbol{G}_{k + 1} \boldsymbol{s}_k = \boldsymbol{y}_k + O(\| \boldsymbol{s}_k \|^2).
\end{equation}
$$
因此，若要使 $\boldsymbol{B}_{k + 1}$（$\boldsymbol{H}_{k + 1}$）作为 $\boldsymbol{G}_{k + 1}$（$\boldsymbol{G}_{k + 1}^{-1}$）的近似，需要满足条件：
$$
\begin{align}
\boldsymbol{B}_{k + 1} \boldsymbol{s}_k = \boldsymbol{y}_k. \\
\boldsymbol{H}_{k + 1} \boldsymbol{y}_k = \boldsymbol{s}_k.
\end{align}
$$
该方程称为**拟 Newton 方程**或**拟 Newton 条件**. **拟 Newton 方法**是指由式 $(30), \space (31)$ 确定的迭代方向，其中 $\boldsymbol{B}_{k + 1}, \space \boldsymbol{H}_{k + 1}$ 需满足拟 Newton 条件.

在实际应用中，我们往往采用对 $\space \boldsymbol{H}_k$ 修正的方式得到 $\space \boldsymbol{H}_{k + 1}$，形式上有：
$$
\begin{equation}
\space \boldsymbol{H}_{k + 1} = \space \boldsymbol{H}_k + \Delta \space \boldsymbol{H}_k.
\end{equation}
$$
一般地，$\space \boldsymbol{H}_0$ 可以取单位阵 $\space \boldsymbol{I}$，初始下降方向即为负梯度方向 $-\space \boldsymbol{g}_0$. 同时，对 $\Delta \space \boldsymbol{H}_k$ 的计算应该是简单的、计算量小且有效的. 我们将在下一节给出若干种修正公式.

最后，我们揭示最速下降法、Newton 方法和拟 Newton 方法的关联. 在最速下降法中，我们选取的下降方向 $\boldsymbol{d}_k^{\mathrm{SD}}$ 是 $\| \cdot \|_2$ 意义下的最需下降方向；在 Newton 方法中，由 $\| \cdot \|_{\boldsymbol{G}}$ 意义下的 Cauchy-Schwarz 不等式有：
$$
\begin{equation}
| \boldsymbol{g}_k^{\mathrm{T}} \boldsymbol{d}_k | = | \boldsymbol{g}_k^{\mathrm{T}} \boldsymbol{G}_k^{-1} \boldsymbol{G}_k \boldsymbol{d}_k | \leq \| \boldsymbol{G}_k^{-1} \boldsymbol{g}_k \|_{\boldsymbol{G}_k} \| \boldsymbol{d}_k \|_{\boldsymbol{G}_k},
\end{equation}
$$
且等号成立当且仅当 $\boldsymbol{d}_k$ 与 $-\boldsymbol{G}_k^{-1} \boldsymbol{g}_k$ 共线. 这说明，Newton 方法是 $\| \cdot \|_{\boldsymbol{G}_k}$ 意义下的最速下降方向；同样地，对拟 Newton 方法，成立：
$$
\begin{equation}
| \boldsymbol{g}_k^{\mathrm{T}} \boldsymbol{d}_k | = | \boldsymbol{g}_k^{\mathrm{T}} \boldsymbol{H}_k \boldsymbol{H}_k^{-1} \boldsymbol{d}_k | \leq \| \boldsymbol{H}_k \boldsymbol{g}_k \|_{\boldsymbol{H}_k^{-1}} \| \boldsymbol{d}_k \|_{\boldsymbol{H}_k^{-1}},
\end{equation}
$$
且等号成立当且仅当 $\boldsymbol{d}_k$ 与 $-\boldsymbol{H}_k \boldsymbol{g}_k$ 共线. 这说明，拟 Newton 方法是 $\| \cdot \|_{\boldsymbol{H}_k^{-1}}$ 意义下的最速下降方向.

综上所述，我们可以发现最速下降法、Newton 方法和拟 Newton 方法都是在某种意义下的最速下降法，不同的度量决定了不同的下降方向. 此外，对于 Newton 方法和拟 Newton 方法，由于每次迭代的度量意义不同，故这两种方法也成为**变度量方法**.

### 2.3 对称秩 $1$ 修正公式

对称秩 $1$ 公式（Symmetric Rank 1, SR1）是由 Broyden, Davidon 等人独立提出的.  取 $\Delta \boldsymbol{H}_k$ 为对称秩 $1$ 矩阵，即：
$$
\begin{equation}
\boldsymbol{H}_{k + 1} = \boldsymbol{H}_k + \beta \boldsymbol{u}\boldsymbol{u}^{\mathrm{T}}, \space \boldsymbol{u} \in \mathbb{R}^n, \space \beta \in \mathbb{R}.
\end{equation}
$$

将式 $(42)$ 带入式 $(38)$，得：
$$
\begin{equation}
\boldsymbol{H}_k \boldsymbol{y}_k + \beta \boldsymbol{u}\boldsymbol{u}^{\mathrm{T}} \boldsymbol{y}_k = \boldsymbol{s}_k \implies \boldsymbol{s}_k - \boldsymbol{H}_k \boldsymbol{y}_k = \beta \boldsymbol{u}\boldsymbol{u}^{\mathrm{T}} \boldsymbol{y}_k.
\end{equation}
$$
这表明 $\boldsymbol{u}$ 与 $\boldsymbol{s}_k - \boldsymbol{H}_k \boldsymbol{y}_k$ 共线，从而存在 $\gamma \in \mathbb{R}$，使得：
$$
\begin{equation}
\boldsymbol{u} = \gamma (\boldsymbol{s}_k - \boldsymbol{H}_k \boldsymbol{y}_k).
\end{equation}
$$
将式 $(44)$ 带入式 $(43)$，得：
$$
\begin{equation}
\boldsymbol{s}_k - \boldsymbol{H}_k \boldsymbol{y}_k = \beta \gamma^2 (\boldsymbol{s}_k - \boldsymbol{H}_k \boldsymbol{y}_k) (\boldsymbol{s}_k - \boldsymbol{H}_k \boldsymbol{y}_k)^{\mathrm{T}} \boldsymbol{y}_k.
\end{equation}
$$
比较等式两边可得：
$$
\begin{equation}
\beta \gamma^2 (\boldsymbol{s}_k - \boldsymbol{H}_k \boldsymbol{y}_k)^{\mathrm{T}} \boldsymbol{y}_k = 1 \implies \beta \gamma^2 = \frac{1}{(\boldsymbol{s}_k - \boldsymbol{H}_k \boldsymbol{y}_k)^{\mathrm{T}} \boldsymbol{y}_k}.
\end{equation}
$$
于是有：
$$
\begin{equation}
\Delta \boldsymbol{H} = \beta \boldsymbol{u}\boldsymbol{u}^{\mathrm{T}} = \beta \gamma^2 (\boldsymbol{s}_k - \boldsymbol{H}_k \boldsymbol{y}_k)(\boldsymbol{s}_k - \boldsymbol{H}_k \boldsymbol{y}_k)^{\mathrm{T}} = \frac{(\boldsymbol{s}_k - \boldsymbol{H}_k \boldsymbol{y}_k)(\boldsymbol{s}_k - \boldsymbol{H}_k \boldsymbol{y}_k)^{\mathrm{T}}}{(\boldsymbol{s}_k - \boldsymbol{H}_k \boldsymbol{y}_k)^{\mathrm{T}} \boldsymbol{y}_k}.
\end{equation}
$$
综上所述，我们给出**对称秩 $1$ 修正公式**：
$$
\begin{equation}
\boldsymbol{H}_{k + 1}^{\mathrm{SR1}} = \boldsymbol{H}_k + \frac{(\boldsymbol{s}_k - \boldsymbol{H}_k \boldsymbol{y}_k)(\boldsymbol{s}_k - \boldsymbol{H}_k \boldsymbol{y}_k)^{\mathrm{T}}}{(\boldsymbol{s}_k - \boldsymbol{H}_k \boldsymbol{y}_k)^{\mathrm{T}} \boldsymbol{y}_k}.
\end{equation}
$$
欲由 $\boldsymbol{H}_{k + 1}^{\mathrm{SR1}}$ 得到其逆矩阵 $\boldsymbol{B}_{k + 1}^{\mathrm{SR1}}$ 的表达式，可以使用 SMW 公式. 假定 $\boldsymbol{H}_k^{\mathrm{SR1}}, \space \boldsymbol{H}_{k + 1}^{\mathrm{SR1}}$ 可逆，令 $\boldsymbol{v} = \boldsymbol{s}_k - \boldsymbol{H}_k \boldsymbol{y}_k$，$\xi = \frac{1}{\boldsymbol{v}_k^{\mathrm{T}} \boldsymbol{y}_k}$. 由 $\boldsymbol{H}_k^{-1} = \boldsymbol{B}_k$ 及 $\boldsymbol{H}_k^{-1}$ 的对称性可得：
$$
\begin{align}
\boldsymbol{B}_{k + 1}^{\mathrm{SR1}} = \left( \boldsymbol{H}_{k + 1}^{\mathrm{SR1}} \right)^{-1} &= \left( \boldsymbol{H}_k + \xi \boldsymbol{v}\boldsymbol{v}^{\mathrm{T}} \right)^{-1} \nonumber \\
&= \boldsymbol{H}_k^{-1} - \boldsymbol{H}_k^{-1} \boldsymbol{v} \left( \frac{1}{\xi} + \boldsymbol{v}^{\mathrm{T}} \boldsymbol{H}_k^{-1} \boldsymbol{v} \right)^{-1} \boldsymbol{v}^{\mathrm{T}} \boldsymbol{H}_k^{-1} \nonumber \\
&= \boldsymbol{B}_k - \frac{\boldsymbol{B}_k \boldsymbol{v} (\boldsymbol{B}_k \boldsymbol{v})^{\mathrm{T}}}{\boldsymbol{v}^{\mathrm{T}} \boldsymbol{y}_k + \boldsymbol{v}^{\mathrm{T}} (\boldsymbol{B}_k \boldsymbol{v})} \nonumber \\
&= \boldsymbol{B}_k - \frac{(\boldsymbol{y}_k - \boldsymbol{B}_k \boldsymbol{s}_k)(\boldsymbol{y}_k - \boldsymbol{B}_k \boldsymbol{s}_k)^{\mathrm{T}}}{(\boldsymbol{s}_k - \boldsymbol{H}_k \boldsymbol{y}_k)^{\mathrm{T}} [\boldsymbol{y}_k - (\boldsymbol{y}_k - \boldsymbol{B}_k \boldsymbol{s}_k)]} \nonumber \\
&= \boldsymbol{B}_k + \frac{(\boldsymbol{y}_k - \boldsymbol{B}_k \boldsymbol{s}_k)(\boldsymbol{y}_k - \boldsymbol{B}_k \boldsymbol{s}_k)^{\mathrm{T}}}{(\boldsymbol{y}_k - \boldsymbol{B}_k \boldsymbol{s}_k)^{\mathrm{T}} \boldsymbol{s}_k}.
\end{align}
$$

下面我们讨论对称秩 1 修正方法的收敛性. 

::: theorem 4.4 对称秩$\mathbf{1}$方法的二次终止性
在对称秩 $1$ 方法中，若对任意初始点 $\boldsymbol{x}_0 \in \mathbb{R}^n$ 和任意对称正定矩阵 $\boldsymbol{B}_0 \in \mathbb{R}^{n \times n}$，对称秩 $1$ 公式有定义，且 $\boldsymbol{s}_0, \space \boldsymbol{s}_1, \space \dots, \space \boldsymbol{s}_{n - 1}$ 线性无关，则至多经过 $n + 1$ 次迭代，可求得二次函数 $f(\boldsymbol{x}) = \frac{1}{2}\boldsymbol{x}^{\mathrm{T}}\boldsymbol{Gx} + \boldsymbol{b}^{\mathrm{T}}\boldsymbol{x}$ 的极小值点，其中 $\boldsymbol{G} \in \mathbb{R}^{n \times n}$ 对称正定，且 $\boldsymbol{B}_n = \boldsymbol{G}$.
:::

::: proof


$\square$ 
:::

### 2.4 DFP 修正公式

本节介绍的 DFP 修正公式和下一节介绍的 BFGS 公式均为拟 Newton 方法的核心修正公式. 其核心思想是针对 $\boldsymbol{H}_k$（$\boldsymbol{B}_k$）进行对称秩 $2$ 修正.

DFP 修正公式由 Davidon 于 $1959$ 年提出，经 Fletcher 和 Powell 发展得到，是第一个被提出的拟 Newton 方法. 考虑修正项：
$$
\begin{equation}
\boldsymbol{H}_{k + 1} = \boldsymbol{H}_k + \beta \boldsymbol{u}\boldsymbol{u}^{\mathrm{T}} + \gamma \boldsymbol{v}\boldsymbol{v}^{\mathrm{T}}, \space \boldsymbol{u}, \space \boldsymbol{v} \in \mathbb{R}^n, \space \beta, \space \gamma \in \mathbb{R}.
\end{equation}
$$
将式 $(48)$ 带入 $(38)$，得：
$$
\begin{equation}
\boldsymbol{s}_k = \boldsymbol{H}_k \boldsymbol{y}_k + \beta \boldsymbol{u}\boldsymbol{u}^{\mathrm{T}} \boldsymbol{y}_k + \gamma \boldsymbol{v}\boldsymbol{v}^{\mathrm{T}} \boldsymbol{y}_k.
\end{equation}
$$
简单地，取 $\boldsymbol{u} = \boldsymbol{s}_k, \space \boldsymbol{v} = \boldsymbol{H}_k \boldsymbol{y}_k, \space \beta \boldsymbol{u}^{\mathrm{T}} \boldsymbol{y}_k = 1, \space \gamma \boldsymbol{v}^{\mathrm{T}} \boldsymbol{y}_k = -1$，则：
$$
\begin{equation}
\boldsymbol{H}_{k + 1}^{\mathrm{DFP}} = \boldsymbol{H}_k + \frac{\boldsymbol{s}_k \boldsymbol{s}_k^{\mathrm{T}}}{\boldsymbol{s}_k^{\mathrm{T}} \boldsymbol{y}_k} - \frac{\boldsymbol{H}_k \boldsymbol{y}_k \boldsymbol{y}_k^{\mathrm{T}} \boldsymbol{H}_k}{\boldsymbol{y}_k^{\mathrm{T}} \boldsymbol{H}_k \boldsymbol{y}_k}.
\end{equation}
$$
我们称采用 DFP 修正公式的拟 Newton 方法为 **DFP 方法**.

假定 $\boldsymbol{H}_k^{\mathrm{DFP}}, \space \boldsymbol{H}_{k + 1}^{\mathrm{DFP}}$ 可逆，根据 SMW 公式，可以推导出：
$$
\begin{equation}
\boldsymbol{B}_{k + 1}^{\mathrm{DFP}} = \boldsymbol{B}_k + \left( 1 + \frac{\boldsymbol{s}_k^{\mathrm{T}} \boldsymbol{B}_k \boldsymbol{s}_k}{\boldsymbol{s}_k^{\mathrm{T}}\boldsymbol{y}_k} \right) \frac{\boldsymbol{y}_k \boldsymbol{y}_k^{\mathrm{T}}}{\boldsymbol{s}_k^{\mathrm{T}} \boldsymbol{y}_k} - \left( \frac{\boldsymbol{y}_k \boldsymbol{s}_k^{\mathrm{T}} \boldsymbol{B}_k + \boldsymbol{B}_k \boldsymbol{s}_k \boldsymbol{y}_k^{\mathrm{T}}}{\boldsymbol{s}_k^{\mathrm{T}} \boldsymbol{y}_k} \right).
\end{equation}
$$
推导过程略.                                               

### 2.5 BFGS 修正公式

BFGS 修正公式由 Broyden, Fletcher, Goldfarb 和 Shanno 分别独立提出的. 考虑修正项：
$$
\begin{equation}
\boldsymbol{B}_{k + 1} = \boldsymbol{B}_k + \beta \boldsymbol{u}\boldsymbol{u}^{\mathrm{T}} + \gamma \boldsymbol{v}\boldsymbol{v}^{\mathrm{T}}, \space \boldsymbol{u}, \space \boldsymbol{v} \in \mathbb{R}^n, \space \beta, \space \gamma \in \mathbb{R}.
\end{equation}
$$
类似 DFP 公式，简单地，取：$\boldsymbol{u} = \boldsymbol{y}_k, \space \boldsymbol{v} = \boldsymbol{B}_k \boldsymbol{s}_k, \space \beta \boldsymbol{u}^{\mathrm{T}} \boldsymbol{s}_k = 1, \space \gamma \boldsymbol{v}^{\mathrm{T}} \boldsymbol{s}_k = -1$，则：
$$
\begin{equation}
\boldsymbol{B}_{k + 1}^{\mathrm{BFGS}} = \boldsymbol{B}_k + \frac{\boldsymbol{y}_k \boldsymbol{y}_k^{\mathrm{T}}}{\boldsymbol{y}_k^{\mathrm{T}} \boldsymbol{s}_k} - \frac{\boldsymbol{B}_k \boldsymbol{s}_k \boldsymbol{s}_k^{\mathrm{T}} \boldsymbol{B}_k}{\boldsymbol{s}_k^{\mathrm{T}} \boldsymbol{B}_k \boldsymbol{s}_k}.
\end{equation}
$$
假定 $\boldsymbol{B}_k^{\mathrm{BFGS}}, \space \boldsymbol{B}_{k + 1}^{\mathrm{BFGS}}$ 可逆，根据 SMW 公式，可以推导出：
$$
\begin{equation}
\boldsymbol{H}_{k + 1}^{\mathrm{BFGS}} = \boldsymbol{H}_k + \left( 1 + \frac{\boldsymbol{y}_k^{\mathrm{T}} \boldsymbol{H}_k \boldsymbol{y}_k}{\boldsymbol{y}_k^{\mathrm{T}}\boldsymbol{s}_k} \right) \frac{\boldsymbol{s}_k \boldsymbol{s}_k^{\mathrm{T}}}{\boldsymbol{y}_k^{\mathrm{T}} \boldsymbol{s}_k} - \left( \frac{\boldsymbol{s}_k \boldsymbol{y}_k^{\mathrm{T}} \boldsymbol{H}_k + \boldsymbol{H}_k \boldsymbol{y}_k \boldsymbol{s}_k^{\mathrm{T}}}{\boldsymbol{y}_k^{\mathrm{T}} \boldsymbol{s}_k} \right).
\end{equation}
$$
可以发现，DFP 修正公式和 BFGS 修正公式的区别在于互相调换了 $\boldsymbol{H}$ 和 $\boldsymbol{B}$ 及 $\boldsymbol{s}$ 和 $\boldsymbol{y}$，这使得两个函数具有相似的形式. 我们称 DFP 公式和 BFGS 公式**互为对偶公式**；称 DFP 方法和 BFGS 方法是**互为对偶的方法**. 对于 SR1 方法，其称为**自对偶方法**.

### 2.6 Broyden 族公式



### 2.7 



## 3. 数值试验





## 5. 补充定理



## 附录

### A. 可视化代码

`4-1.png`：

```matlab
clear; clc; close all;

x = [2, 1]';
max_iter = 4;

figure; hold on; grid on;
x1_range = linspace(-2, 4, 100);
x2_range = linspace(-2, 4, 100);
[X1, X2] = meshgrid(x1_range, x2_range);
F = zeros(size(X1));
for i = 1:size(X1, 1)
  for j = 1:size(X1, 2)
    F(i, j) = fun([X1(i, j); X2(i, j)]);
  end
end
min_F = min(F(:));
max_F = quantile(F(:), 0.8);
levels = linspace(min_F, max_F, 40);
contour(X1, X2, F, levels);

iter_points = zeros(2, max_iter+1);
iter_points(:,1) = x;

colors = ["r", "g"];
legend_entries = {"Contour of $f(x)$"};

point_plotted = [false, false, false];

for iter = 1:max_iter
  g_k = grad_fun(x);
  G_k = hess_fun(x);
  d_k = G_k \ (-g_k);
  f_k = fun(x);

  if mod(iter - 1, 2) == 0
    color_idx = (iter - 1) / 2 + 1;
    
    q_fun = @(d) f_k + g_k' * d + 0.5 * d' * G_k * d;
    
    step_norm = norm(d_k);
    range_scale = max(1.0, min(1.5, step_norm * 1.2));
    
    d1_range = linspace(-range_scale, range_scale, 150);
    d2_range = linspace(-range_scale, range_scale, 150);
    [D1, D2] = meshgrid(d1_range, d2_range);

    Q = zeros(size(D1));
    for i = 1:size(D1, 1)
      for j = 1:size(D1, 2)
        Q(i,j) = q_fun([D1(i, j); D2(i, j)]);
      end
    end

    q_min = min(Q(:));
    q_max = max(Q(:));
    q_levels = linspace(q_min, q_min + 0.1 * (q_max - q_min), 4);
    
    contour(D1 + x(1), D2 + x(2), Q, q_levels, ...
            "LineStyle", ":", "Color", colors(color_idx), "LineWidth", 1.0);
    
    legend_entries{end + 1} = sprintf("Contour of iteration %d", iter);
    
    plot(x(1), x(2), "o", "MarkerSize", 6, "MarkerFaceColor", colors(color_idx), ...
         "MarkerEdgeColor", "k", "LineWidth", 1.0);
    legend_entries{end + 1} = sprintf("Iteration %d", iter);
    
    point_plotted(color_idx) = true;
  end
  
  x = x + d_k;
  iter_points(:, iter + 1) = x;
end

plot(iter_points(1,:), iter_points(2,:), "k--", "LineWidth", 1);
legend_entries{end+1} = "Iteration path";

xlabel("$x_1$", "Interpreter", "Latex");
ylabel("$x_2$", "Interpreter", "Latex");
title("Newton method");
legend(legend_entries, "Location", "best", "Interpreter", "Latex");
hold off;

function f = fun(x)
  f = (x(1) - 1) ^ 4 + (x(1) - 2 * x(2)) ^ 2;
end

function g = grad_fun(x)
  g = zeros(2, 1);
  g(1) = 4 * (x(1) - 1) ^ 3 + 2 * (x(1) - 2 * x(2));
  g(2) = -4 * (x(1) - 2 * x(2));
end

function G = hess_fun(x)
  G = zeros(2, 2);
  G(1, 1) = 12 * (x(1) - 1) ^ 2 + 2;
  G(1, 2) = -4;
  G(2, 1) = -4;
  G(2, 2) = 8;
end

```

`4-2.png`：

```matlab
clear;
clc;
close all;

% Parameters
x0_list = {[1.5; 1.5], [-2; 4], [0; 3]};
colors = ["r", "b", "g"];
markers = ["o", "s", "d"];
labels = ["Initial point (1.5,1.5)", "Initial point (-2,4)", "Initial point (0,3)"];
max_iter = 100;
epsilon = 1e-6;

% Plot objective function contours
x1_range = linspace(-6, 6, 100);
x2_range = linspace(-6, 6, 100);
[X1, X2] = meshgrid(x1_range, x2_range);
F = zeros(size(X1));
for i = 1:size(X1,1)
  for j = 1:size(X1,2)
    F(i,j) = obj_fun([X1(i,j); X2(i,j)]);
  end
end

figure;
hold on;
grid on;
contour(X1, X2, F, 20, "LineStyle", "--", "DisplayName", "Objective function contours");

% Process each initial point
for idx = 1:length(x0_list)
  x0 = x0_list{idx};
  [x_opt, f_opt, history] = newton_basic(@obj_fun, @grad_fun, @hess_fun, x0, max_iter, epsilon);
  
  % Extract iteration data from history
  n_iter = size(history.x, 2) - 1;
  k_col = 0:n_iter;
  x_k_col = cell(1, n_iter + 1);
  for i = 1:n_iter + 1
    x_k_col{i} = history.x(:, i)';
  end
  x_k_col = x_k_col';
  
  % Construct table of iteration history
  disp("Iteration table for " + labels(idx) + ":");
  iter_info = table(k_col', x_k_col, history.f', history.grad_norm', ...
    'VariableNames', {'k', 'x_k', 'f_k', 'norm_gk'});
  disp(iter_info);
  disp(" ");
  
  % Plot iteration path
  x_iter = history.x';
  plot(x_iter(:,1), x_iter(:,2), "-", "Color", colors(idx), ...
    "Marker", markers(idx), "MarkerSize", 6, "LineWidth", 1.5, ...
    "DisplayName", labels(idx));
end

xlabel("$x_1$", "Interpreter", "Latex");
ylabel("$x_2$", "Interpreter", "Latex");
title("Newton's method iteration paths for different initial points");
legend("Location", "best");
hold off;

function f = obj_fun(x)
  f = 3*x(1)^2 + 3*x(2)^2 - x(1)^2*x(2);
end

function g = grad_fun(x)
  g = zeros(2,1);
  g(1) = 6*x(1) - 2*x(1)*x(2);
  g(2) = 6*x(2) - x(1)^2;
end

function G = hess_fun(x)
  G = zeros(2,2);
  G(1,1) = 6 - 2*x(2);
  G(1,2) = -2*x(1);
  G(2,1) = -2*x(1);
  G(2,2) = 6;
end

```

