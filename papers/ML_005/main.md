# 机器学习原理及算法005：线性预测模型

## 1. 引入

在此前的章节中，我们仔细讨论了 PAC 学习理论，给出了假设空间与 PAC 学习性之间的关系. 从本节开始，我们逐步介绍机器学习的相关算法，其本质上是对假设空间 $\mathcal{H}$ 的选取与 $\mathrm{ERM}_{\mathcal{H}}$ 法则的应用.

设样本空间 $\mathcal{S}|_{\boldsymbol{x}} \subset \mathbb{R}^d$，定义仿射函数空间：
$$
\begin{equation}
\mathcal{L}_d = \{ h_{\boldsymbol{w}, b} : \boldsymbol{w} \in \mathbb{R}^d, \space b \in \mathbb{R} \}.
\end{equation}
$$
其中：
$$
\begin{equation}
h_{\boldsymbol{w}, b}(\boldsymbol{x}) = \boldsymbol{w}^{\mathrm{T}}\boldsymbol{x} + b = \left( \sum\limits_{i = 1}^{d} w_i x_i \right) + b, \space \boldsymbol{x} \in \mathcal{S}|_{\boldsymbol{x}}.
\end{equation}
$$
这说明 $\mathcal{L}_d$ 是函数集合，其中任意函数被 $\boldsymbol{w} \in \mathbb{R}^d, \space b \in \mathbb{R}$ 参数化，最终以 $\boldsymbol{w}^{\mathrm{T}}\boldsymbol{x} + b$ 进行输出. 当 $b \not= 0$ 时，函数是非齐次的. 为方便起见，我们可以将 $b$ 纳入 $\boldsymbol{w}$ 中，这只需为 $\boldsymbol{w}$ 和 $\boldsymbol{x}$ 添加一维：
$$
\begin{equation}
\widetilde{\boldsymbol{w}} = \begin{bmatrix} \boldsymbol{w} \\ b \end{bmatrix} , \space \widetilde{\boldsymbol{x}} = \begin{bmatrix} \boldsymbol{x} \\ 1 \end{bmatrix} \in \mathbb{R}^{d + 1},
\end{equation}
$$
则有 $h_{\boldsymbol{w}, b}(\boldsymbol{x}) = h_{\widetilde{\boldsymbol{w}}}(\boldsymbol{x}) = \widetilde{\boldsymbol{w}}^{\mathrm{T}}\widetilde{\boldsymbol{x}}$. 在下文中，若未指定假设是齐次的，则 $h_{\boldsymbol{w}}$ 总表示隐去截距 $b$ 后的假设，即：此处的 $\boldsymbol{w}$ 实际上是 $\widetilde{\boldsymbol{w}}$，维数仍记为 $d$ 维.

上述仿射函数的输出是 $\mathbb{R}$ 中的值，这意味着 $\mathcal{L}_d$ 可以应用于各种问题. 例如在多分类问题中。可以构建 $\varphi : \mathbb{R} \rightarrow \mathcal{Y} = \{y_1, \space y_2, \space \dots\}$（如：二分类问题中构造 $\varphi(x) = \mathbb{I}(x > 0)$ 将正负函数值分为两类）；在回归问题中，可以构造 $\varphi : \mathbb{R} \rightarrow \mathbb{R}$（如：恒等函数）. 在这种情况下，复合函数 $\varphi \circ h$ 便成为问题的一个假设.

## 2. 半空间法

### 2.1 半空间法介绍

我们首先讨论二分类问题，如上文所说，在处理二分类问题（记 $\mathcal{Y} = \{ \pm 1\}$）时可构造如下假设空间：
$$
\begin{equation}
\mathrm{HS}_d = \mathrm{sign} \circ \mathcal{L}_d = \{ \mathrm{sign} \circ h_{\boldsymbol{w}, b} : \boldsymbol{w} \in \mathbb{R}^d, \space b \in \mathbb{R} \}.
\end{equation}
$$
即对于输入的 $\boldsymbol{x}$，假设返回标签 $\mathrm{sign}(\boldsymbol{w}^{\mathrm{T}}\boldsymbol{x} + b)$. $\mathrm{HS}_d$ 中每一个假设实际上是 $\mathbb{R}^{d + 1}$ 空间中的 $d$ 维超平面，将整个空间分为两个半空间，故称为**半空间法**. 容易证明，假设将与 $\widetilde{\boldsymbol{w}}$ 夹角为锐角的 $\widetilde{\boldsymbol{x}}$ 分为一类，将与 $\widetilde{\boldsymbol{w}}$ 夹角为钝角的 $\widetilde{\boldsymbol{x}}$ 分为一类.

若样本可以被某一半平面完美划分，则称样本是**线性可分**的. 当样本非线性可分时，使用 $\mathrm{ERM}$ 法则是十分困难的，一个流行的解决方案是使用替代的损失函数，从而最小化经验风险. 在本节的剩余内容中，我们介绍在线性可分情况下寻找 $\mathrm{ERM}$ 半空间的方法，并给出半空间假设的 VC 维；在本节之后的小节里，我们介绍处理非线性可分情况下的半空间寻找方法.

### 2.2 半空间线性规划

一个线性规划问题可以表述为：
$$
\begin{equation}
\max\limits_{\boldsymbol{w} \in \mathbb{R}^d} \boldsymbol{u}^{\mathrm{T}} \boldsymbol{w}, \text{ s.t. } \boldsymbol{Aw} \geq \boldsymbol{v},
\end{equation}
$$
其中 $\boldsymbol{w} \in \mathbb{R}^n$ 是自变量，$\boldsymbol{A} \in \mathbb{R}^{m \times d}, \space \boldsymbol{u} \in \mathbb{R}^d, \space \boldsymbol{v} \in \mathbb{R}^m$ 为参数，这些参数的定义将在下文进行解释. 线性规划问题可以被有效求解（收敛性、收敛速度等），这里不作赘述. 下面我们将证明可分情形的半空间 $\mathrm{ERM}$ 问题可以表述为线性规划问题.

设训练集 $\mathcal{S} = \{(\boldsymbol{x}_i, \space y_i)\}_{i = 1}^{m}$，由于问题可分，故存在 $\boldsymbol{w}^*$，使得 $\mathrm{sign}(\boldsymbol{w}^{\mathrm{T}} \boldsymbol{x}_i) = y_i$，这等价于 $y_i(\boldsymbol{w}^{\mathrm{T}} \boldsymbol{x}_i) > 0 \space (i \in [m])$. 定义：
$$
\begin{equation}
\gamma = \min\limits_{i \in [m]} [y_i(\boldsymbol{w}^{\mathrm{T}} \boldsymbol{x}_i)],
\end{equation}
$$
令 $\overline{\boldsymbol{w}} = \frac{1}{\gamma} \boldsymbol{w}^*$，则对任意 $i \in [m]$，成立：
$$
\begin{equation}
y_i(\overline{\boldsymbol{w}}^{\mathrm{T}} \boldsymbol{x}_i) = \frac{1}{\gamma} y_i(\boldsymbol{w}^{*\mathrm{T}} \boldsymbol{x}_i) \geq 1.
\end{equation}
$$
于是我们可以将目标改为对向量 $\overline{\boldsymbol{w}}$ 的寻找. 构建 $\boldsymbol{A} = \begin{bmatrix} y_1 \boldsymbol{x}_1, \space y_2 \boldsymbol{x}_2, \space \dots, \space y_m \boldsymbol{x}_m \end{bmatrix}^{\mathrm{T}}$，$\boldsymbol{v} = (1, \space 1, \space \dots, \space 1)^{\mathrm{T}}$，则式 $(6)$ 可写为 $\boldsymbol{A\overline{w}} \geq \boldsymbol{v}$. 尽管线性规划形式上需要最大化目标，但所有满足 $\boldsymbol{Aw} \geq \boldsymbol{v}$ 的向量 $\boldsymbol{w}$ 都是假设的候选输出，我们可以简单地选取虚拟目标 $\boldsymbol{u} = \boldsymbol{0} \in \mathbb{R}^{d}$，于是便构成式 $(5)$ 的线性规划问题.

### 2.3 半空间感知器

半空间感知器由 Rosenblatt 于 1958 年提出，其通过迭代产生一系列向量 $\boldsymbol{w}_k$，从而逼近参数 $\boldsymbol{w}$，具体算法伪代码如下：

```pseudocode
Input: Training set S = {(x_k, y_k)}
Init: w(0) = (0, 0, ..., 0)

for t = 1, 2, ...:
  if exist i s.t. y_i * (w(t)^T xi) <= 0 then
    w(t + 1) = w(t) + y_i * x_i
  else
  	return w(t)
  endif
endloop
```

我们先从直观上对上述操作进行分析：对于每一个 $\boldsymbol{w}_t$，若存在 $i$ 使得 $y_i (\boldsymbol{w}_t^{\mathrm{T}} \boldsymbol{x}_i) < 0$，则为 $\boldsymbol{w}_t$ 加上偏移量 $y_i \boldsymbol{x}_i$，于是有：
$$
\begin{equation}
y_i (\boldsymbol{w}_{t + 1}^{\mathrm{T}} \boldsymbol{x}_i) = y_i [(\boldsymbol{w}_t + y_i \boldsymbol{x}_i)^{\mathrm{T}} \boldsymbol{x}_i] = y_i (\boldsymbol{w}_t^{\mathrm{T}} \boldsymbol{x}_i) + \boldsymbol{x}_i^{\mathrm{T}} \boldsymbol{x}_i \geq y_i (\boldsymbol{w}_t^{\mathrm{T}} \boldsymbol{x}_i).
\end{equation}
$$
这表明添加修正量之后，$y_i (\boldsymbol{w}_{t + 1}^{\mathrm{T}} \boldsymbol{x}_i)$ 的值会增大，从而使其有可能大于 $0$，这样的修正使得假设对 $\boldsymbol{x}_i$ 的预测更加正确.

尽管修正量使得假设对 $\boldsymbol{x}_i$ 的预测更加正确，这一修正量也可能造成对其它某些 $\boldsymbol{x}_j$ 的预测更加“错误”. 因此我们有必要对该方法的正确性及收敛性进行严格的推导，我们给出如下定理：

::: theorem 5.1
假定训练集 $\mathcal{S} = \{(\boldsymbol{x}_i, \space y_i)\}_{i = 1}^{m}$ 可分，令 $B = \min \{\| \boldsymbol{w} \| : \forall i \in [m], \space y_i(\boldsymbol{w}^{\mathrm{T}} \boldsymbol{x}_i) \geq 1 \}$ 及 $R = \max\limits_{i \in [m]} \| \boldsymbol{x}_i \|$，选取初始向量 $\boldsymbol{w}_0 = \boldsymbol{0}$，则感知器算法最多迭代 $(RB)^2$ 次后停止，且终止时满足 $y_i(\boldsymbol{w}_t^{\mathrm{T}} \boldsymbol{x}_i) > 0, \space \forall i \in [m]$.
:::

::: proof
设迭代次数为 $T$，只需证 $T \leq (RB)^2$. 设 $\boldsymbol{w}^*$ 是 $B$ 意义下的最小范数向量，即其是满足 $y_i(\boldsymbol{w}^{\mathrm{T}} \boldsymbol{x}_i)$ 的向量 $\boldsymbol{w}$ 中范数最小的向量.

对于每一步迭代 $t \in [T]$，设其是使用 $(\boldsymbol{x}_i, \space y_i)$ 更新而成的，则成立：
$$
\begin{align}
\boldsymbol{w}^{*\mathrm{T}} \boldsymbol{w}_{t} - \boldsymbol{w}^{*\mathrm{T}} \boldsymbol{w}_{t - 1} &= \boldsymbol{w}^{*\mathrm{T}} (\boldsymbol{w}_{t} - \boldsymbol{w}_{t - 1}) \nonumber \\
&= \boldsymbol{w}^{*\mathrm{T}}(y_i \boldsymbol{x}_i) = y_i (\boldsymbol{w}^{*\mathrm{T}}\boldsymbol{x}_i) \geq 1.
\end{align}
$$
又 $\boldsymbol{w}^{*\mathrm{T}} \boldsymbol{w}_{0} = 0$，故：
$$
\begin{equation}
\boldsymbol{w}^{*\mathrm{T}} \boldsymbol{w}_{T} = \sum\limits_{t = 1}^{T} \left( \boldsymbol{w}^{*\mathrm{T}} \boldsymbol{w}_{t} - \boldsymbol{w}^{*\mathrm{T}} \boldsymbol{w}_{t - 1} \right) \geq T.
\end{equation}
$$
此外，我们还有 $\| w_T \|$ 的上界估计：
$$
\begin{align}
\| \boldsymbol{w}_t \|^2 &= \| \boldsymbol{w}_{t - 1} + y_i \boldsymbol{x}_i \|^2 \nonumber \\
&= \| \boldsymbol{w}_{t - 1} \|^2 + \underbrace{2y_i (\boldsymbol{w}_{t - 1}^{\mathrm{T}}\boldsymbol{x}_i)}_{ \leq 0} + \underbrace{y_i^2 \| \boldsymbol{x}_i \|^2}_{ \leq R^2} \nonumber \\
&= \| \boldsymbol{w}_{t - 1} \|^2 + R^2.
\end{align}
$$
又 $\|\boldsymbol{w}_0\| = 0$，有：
$$
\begin{equation}
\| \boldsymbol{w}_T \|^2 \leq TR^2 \implies \| \boldsymbol{w}_T \| \leq \sqrt{T}R.
\end{equation}
$$
于是我们可以给出 $\boldsymbol{w}^*$ 与 $\boldsymbol{w}_T$ 的夹角余弦值的下界估计：
$$
\begin{equation}
\cos (\widehat {\boldsymbol{w}^* \boldsymbol{w}_T}) = \frac{\boldsymbol{w}_T^{\mathrm{T}} \boldsymbol{w}^*}{\| \boldsymbol{w}_T \| \cdot \| \boldsymbol{w}^* \|} \geq \frac{T}{B \sqrt{T} R} = \frac{\sqrt{T}}{RB}.
\end{equation}
$$
由 Cauchy-Schwartz 不等式，不等式 $(13)$ 左侧最大值为 $1$，于是有：
$$
\begin{equation}
\frac{\sqrt{T}}{RB} \leq 1 \implies T \leq (RB)^2.
\end{equation}
$$
当 $T = (RB)^2$ 时，$\boldsymbol{w}^*$ 与 $\boldsymbol{w}_T$ 的夹角余弦值为 $1$，这说明 $\boldsymbol{w}_T$ 已经与 $\boldsymbol{w}^*$ 共线，则迭代已经达到要求. $\square$ 
:::

::: remark
尽管感知器法十分简单且具有良好收敛性，但收敛速率取决于参数 $B$. 在某些情况下，$B$ 是随着指数 $d$ 爆炸增长的. 在这种情况下，$\text{2.1}$ 所述的线性规划法将更为合适. 当然，若 $B$ 不太大的时候，感知器法收敛速度相当快，具有更优的性能.
:::

### 2.4 半空间法的 VC 维

我们从齐次情况出发，逐步完善半空间法的 VC 维理论.

::: theorem 5.2
$\mathbb{R}^d$ 中齐次半空间假设空间 $\mathrm{HS}_d = \{ \mathrm{sign} \circ h_{\boldsymbol{w}} : \boldsymbol{w} \in \mathbb{R}^d \}$ 的 VC 维是 $d$.
:::

::: proof
考虑向量 $\boldsymbol{e}_1, \space \boldsymbol{e}_2, \space \dots, \space \boldsymbol{e}_d$，其中 $\boldsymbol{e}_i$ 是 $\mathbb{R}^d$ 中单位向量，即：
$$
\begin{equation}
\boldsymbol{e}_i = (0, \space \dots, \space \overset{\substack{i\text{-th} \\ \downarrow}}{1}, \space \dots, \space 0).
\end{equation}
$$
对于任意 $\boldsymbol{y} = (y_1, \space y_2, \space \dots, \space y_d) \in \{ \pm 1\}^d$，构建 $\boldsymbol{w} = \boldsymbol{y}$，则 $\boldsymbol{w}^{\mathrm{T}} \boldsymbol{e}_i = \boldsymbol{y}^{\mathrm{T}} \boldsymbol{e}_i = y_i$. 由 $\boldsymbol{y}$ 的任意性可知，集合 $\{ \boldsymbol{e}_1, \space \boldsymbol{e}_2, \space \dots, \space \boldsymbol{e}_d \}$ 可以被半空间打散，故 $\mathrm{VCdim}(\mathrm{HS}_d) \geq d$.

对于任意的向量 $\boldsymbol{x}_1, \space \boldsymbol{x}_2, \space \dots, \space \boldsymbol{x}_{d + 1}$，显然这 $d + 1$ 个向量线性无关，故存在不全为 $0$ 的实数 $a_1, \space a_2, \space \dots, \space a_{d + 1}$，使得 $\sum\limits_{i = 1}^{d + 1} a_i \boldsymbol{x}_i = \boldsymbol{0}$. 令 $\mathcal{I} = \{i : a_i > 0\}$，$\mathcal{J} = \{j : a_j < 0\}$，易知 $\mathcal{I} \cap \mathcal{J} = \emptyset$，$\mathcal{I}, \space \mathcal{J}$ 不同时为空集. 若 $\mathcal{I}, \space \mathcal{J}$ 均非空，则：
$$
\begin{equation}
\sum\limits_{i \in \mathcal{I}} a_i \boldsymbol{x}_i = \sum\limits_{j \in \mathcal{J}} (-a_j) \boldsymbol{x}_j.
\end{equation}
$$
若 $\boldsymbol{x}_1, \space \boldsymbol{x}_2, \space \dots, \space \boldsymbol{x}_{d + 1}$ 被半空间打散，则存在 $\boldsymbol{w}$，使得对所有 $i \in \mathcal{I}$ 满足 $\boldsymbol{w}^{\mathrm{T}}\boldsymbol{x}_i > 0$；对所有 $j \in \mathcal{J}$ 满足 $\boldsymbol{w}^{\mathrm{T}} \boldsymbol{x}_j < 0$，进而有：
$$
\begin{equation}
0 < \sum\limits_{i \in \mathcal{I}} a_i(\boldsymbol{w}^{\mathrm{T}}\boldsymbol{x}_i) = \boldsymbol{w}^{\mathrm{T}}\left( \sum\limits_{i \in \mathcal{I}} a_i\boldsymbol{x}_i \right) = \boldsymbol{w}^{\mathrm{T}}\left( \sum\limits_{j \in \mathcal{J}} -a_j\boldsymbol{x}_j \right) = \sum\limits_{j \in \mathcal{J}} -a_j(\boldsymbol{w}^{\mathrm{T}}\boldsymbol{x}_j) < 0,
\end{equation}
$$
矛盾. 若 $\mathcal{I}$ 是空集（或 $\mathcal{J}$ 是空集），则将式 $(17)$ 右侧（左侧）替换为“$=0$”，同样可引出矛盾.

由 $\boldsymbol{x}_1, \space \boldsymbol{x}_2, \space \dots, \space \boldsymbol{x}_{d + 1}$ 选择的任意性可知，任意 $\mathbb{R}^d$ 中的 $(d + 1)$ 个元素的集合不能被半空间打散，故 $\mathrm{VCdim}(\mathrm{HS}_d) = d$. $\square$ 
:::

对于非齐次情况，我们同样有类似的定理：

::: theorem 5.3
$\mathbb{R}^d$ 中非齐次半空间假设空间 $\mathrm{HS}_d = \{ \mathrm{sign} \circ h_{\boldsymbol{w}, b} : \boldsymbol{w} \in \mathbb{R}^d, \space b \in \mathbb{R} \}$ 的 VC 维是 $d + 1$.
:::

该定理的证明与定理 $\text{Thm 5.2}$ 类似，只需考虑扩展后的参数 $\widetilde{\boldsymbol{w}}$ 和 $\widetilde{\boldsymbol{x}}$，并将上述问题转换为 $\mathbb{R}^d \times \{1\}$ 中的问题即证.

### 2.5 半空间法在多分类问题的应用

半空间法适用于二分类问题，并可推广到多分类问题. 考虑 $\mathcal{Y} = \{y_1, \space y_2, \space \dots, \space y_k\}$，若对任意 $i \in [k]$，存在 $\boldsymbol{w}_i$ 使得：
$$
\begin{equation}
\begin{cases}
\boldsymbol{w}_i^{\mathrm{T}} \boldsymbol{x}_j > 0, & \space y_j = y_i, \\
\boldsymbol{w}_i^{\mathrm{T}} \boldsymbol{x}_j < 0, & \space y_j \not= y_i.
\end{cases} \quad (j \in [m])
\end{equation}
$$
则称训练集是**整体线性可分**的. 对于整体线性可分的训练集，我们可以重复进行 $k$ 次半空间法，其中第 $i \space (i \in [k])$ 次将样本按照 $y = y_i$ 和 $y \not= y_i$ 进行分类. 对于任意样本 $\boldsymbol{x}$，根据整体线性可分的性质，若成立：
$$
\begin{equation}
\begin{cases}
\boldsymbol{w}_i^{\mathrm{T}} \boldsymbol{x} > 0, & \space i = i_0, \\
\boldsymbol{w}_i^{\mathrm{T}} \boldsymbol{x} < 0, & \space i \not= i_0,
\end{cases} \quad (i \in [k])
\end{equation}
$$
则样本 $\boldsymbol{x}$ 应该被标记为 $y_{i_0}$；如果上式不成立，即：使 $\boldsymbol{w}_i^{\mathrm{T}} \boldsymbol{x}_j > 0$ 的指标 $i$ 多于一个或 $\boldsymbol{w}_i^{\mathrm{T}} \boldsymbol{x}_j < 0$ 对任意 $i$ 成立，则分类失效. 对于前者可以将样本 $\boldsymbol{x}_j$ 标记为这些指标中的一个或拒绝分类；对于后者则认为样本 $\boldsymbol{x}_j$ 不属于任何分类.

上述方法称为**是非两分法**，该方法只需重复进行 $k$ 次二分类问题即可对样本进行 $k$-分类. 然而，该方法的条件较强，要求任意一个标签都可以被某个半空间分为属于该标签和不属于标签的区域，这样的条件过于苛刻. 下面，我们放松这一条件，给出**成对两分法**：

对任意的 $i, \space j \in [k], \space i \not= j$，若存在 $\boldsymbol{w}_{ij}$ 使得：
$$
\begin{equation}
\begin{cases}
\boldsymbol{w}_{ij}^{\mathrm{T}} \boldsymbol{x}_t > 0, & \space y_t = y_i, \\
\boldsymbol{w}_{ij}^{\mathrm{T}} \boldsymbol{x}_t < 0, & \space y_t = y_j,
\end{cases}
\end{equation}
$$
则称样本是**成对线性可分**的，这表明一个半空间 $\boldsymbol{w}_{ij}$ 仅区分标签 $y_i$ 和 $y_j$，而对其它标签不感兴趣. 事实上，可以取 $\boldsymbol{w}_{ji} = -\boldsymbol{w}_{ij}$，于是我们只需考虑 $i < j$ 时的半空间选择，共计 $\frac{1}{2} k(k - 1)$ 次选择. 这表明成对两份方法把 $k$-分类问题转换为 $k$ 个二分类问题. 对于任意样本 $\boldsymbol{x}$，根据成对线性可分的性质，若：
$$
\begin{align}
\boldsymbol{w}_{i_0 j}^{\mathrm{T}} \boldsymbol{x} > 0 \quad (\exist i_0 \in [k], \space \forall j \not= i_0),
\end{align}
$$
则样本 $\boldsymbol{x}$ 应该被标记为 $y_{i_0}$. 若上式不成立，则分类失效. 我们试图避免分类失效区域的产生，

考虑 $\boldsymbol{w}_{ij}$， 

## 3. 线性回归

### 3.1 线性回归法介绍

线性回归是常用的统计工具，用来建立变量与观测值之间的关系. 从机器学习的角度来理解，有 $\mathcal{X} \subset \mathbb{R}^d$，$\mathcal{Y} = \mathbb{R}$. 例如，儿童的年龄与儿童的体重的关系就构成一个 $1$ 维的线性回归问题. 一般地，我们考虑 $d$ 维线性回归问题，其线性回归假设空间为
$$
\begin{equation}
\mathcal{H}_{\mathrm{reg}} = \mathcal{L}_d = \{ h_{\boldsymbol{w}, b} : \boldsymbol{w} \in \mathbb{R}^d, \space b \in \mathbb{R} \}.
\end{equation}
$$

如前文所述，我们在回归问题中使用平方损失函数 $\mathscr{l}(h, \space (\boldsymbol{x}, \space y)) = (h(\boldsymbol{x}) - y)^2$. 当然，还有其它很多损失函数可以使用，如绝对值损失函数 $\mathscr{l}(h, \space (\boldsymbol{x}, \space y)) = |h(\boldsymbol{x}) - y |$ 等.

需要注意的是，由于线性回归不是二分类问题，因此无法使用 VC 维理论进行分析. 一个可行的方法是离散化技巧，即当将输出 $y$ 看作 $64$ 位浮点数时，问题实际上是一个 $2^{64(d + 1)}$ 分类问题，这使我们可以对样本复杂度界限进行分析.

### 3.2 最小平方法

最小平方法使用平方损失函数来求解线性回归假设空间的 $\mathrm{ERM}$ 问题，其目标为：
$$
\begin{equation}
\arg\min\limits_{\boldsymbol{w}} L_{\mathcal{S}}(h_{\boldsymbol{w}}) = \arg\min\limits_{\boldsymbol{w}} \frac{1}{m} \sum\limits_{i = 1}^{m} \left( \boldsymbol{w}^{\mathrm{T}} \boldsymbol{x}_i - y_i \right)^2.
\end{equation}
$$
为求右侧函数的最小值，我们对其进行梯度计算：
$$
\begin{equation}
\nabla_{\boldsymbol{w}} L_{\mathcal{S}}(h_{\boldsymbol{w}}) = \frac{2}{m} \sum\limits_{i = 1}^{m} \left( \boldsymbol{w}^{\mathrm{T}} \boldsymbol{x}_i - y_i \right) \boldsymbol{x}_i.
\end{equation}
$$
记 $\boldsymbol{X} = [\boldsymbol{x}_1, \space \boldsymbol{x}_2, \space \dots, \space \boldsymbol{x}_m]^{\mathrm{T}}$，$\boldsymbol{y} = (y_1, \space y_2, \space \dots, \space y_m)^{\mathrm{T}}$，则：
$$
\begin{equation}
\nabla_{\boldsymbol{w}} L_{\mathcal{S}}(h_{\boldsymbol{w}}) = \frac{2}{m} \sum\limits_{i = 1}^{m} \left( \boldsymbol{x}_i \boldsymbol{x}_i^{\mathrm{T}} \boldsymbol{w} - \boldsymbol{x}_i y_i \right) = \frac{2}{m} (\boldsymbol{X}^{\mathrm{T}} \boldsymbol{Xw} - \boldsymbol{X}^{\mathrm{T}} \boldsymbol{y}).
\end{equation}
$$
令 $\nabla_{\boldsymbol{w}} L_{\mathcal{S}}(h_{\boldsymbol{w}}) = 0$，若记 $\boldsymbol{A} = \boldsymbol{X}^{\mathrm{T}} \boldsymbol{X}$，$\boldsymbol{b} = \boldsymbol{X}^{\mathrm{T}} \boldsymbol{y}$，则对 $\boldsymbol{w}$ 的求解等价于对下述线性方程组的求解：
$$
\begin{equation}
\boldsymbol{A} \boldsymbol{w} - \boldsymbol{b} = 0.
\end{equation}
$$
首先，我们给出 $\boldsymbol{A}$ 的秩：

::: theorem 5.4
$\boldsymbol{A}$ 的定义同上，则 $\boldsymbol{A}$ 的秩等于 $\mathrm{span} \{ \boldsymbol{x}_1, \space \boldsymbol{x}_2, \space \dots, \space \boldsymbol{x}_m\}$ 的维数.
:::

::: proof
由高等代数相关结论（见附录）知 $\rank (\boldsymbol{X}^{\mathrm{T}} \boldsymbol{X}) = \rank (\boldsymbol{X})$，故：
$$
\begin{equation}
\dim \mathrm{span} \{ \boldsymbol{x}_1, \space \boldsymbol{x}_2, \space \dots, \space \boldsymbol{x}_m\} = \rank (\boldsymbol{X}) = \rank (\boldsymbol{X}^{\mathrm{T}} \boldsymbol{X}). \space \square
\end{equation}
$$
:::
随后，我们给出了线性方程组 $(21)$ 的解的存在性定理：

::: theorem 5.5
$\boldsymbol{A}, \space \boldsymbol{b}$ 的定义同上，则 $\boldsymbol{Aw} = \boldsymbol{b}$ 有解.
:::

::: proof
一方面，$\rank \boldsymbol{A} = \rank (\boldsymbol{X}^{\mathrm{T}} \boldsymbol{X}) = \rank (\boldsymbol{X}) \leq \rank [\boldsymbol{A} \mid \boldsymbol{b}]$. 另一方面，又因为：
$$
\begin{equation}
\rank [\boldsymbol{A} \mid \boldsymbol{b}] = \rank \boldsymbol{X}^{\mathrm{T}}[\boldsymbol{X} \mid \boldsymbol{y}] \leq \rank \boldsymbol{X}^{\mathrm{T}} = \rank \boldsymbol{X},
\end{equation}
$$
于是 $\rank [\boldsymbol{A} \mid \boldsymbol{b}] = \rank \boldsymbol{A}$，从而线性方程组 $(21)$ 有解. $\square$ 
:::

如果 $\rank \boldsymbol{A} = d$，则 $\boldsymbol{w} = \boldsymbol{A}^{-1} \boldsymbol{b}$ 是十分容易计算的（可参考数值线性代数相关内容，对 $\boldsymbol{A}$ 进行 LU 分解等算法）. 下面说明 $\boldsymbol{A}$ 是对称正定矩阵，于是对 $\boldsymbol{A}$ 的分解可使用 Cholesky 分解法，这在计算效率、数值稳定性等方面都表现更优.

::: theorem 5.6
设 $\boldsymbol{A} = \sum\limits_{i = 1}^{m} \boldsymbol{x}_i \boldsymbol{x}_i^{\mathrm{T}}$，其中 $\boldsymbol{x}_i \in \mathbb{R}^d$，若 $\boldsymbol{A}$ 满秩，则 $\boldsymbol{A}$ 正定.
:::

::: proof
$\boldsymbol{A}$ 的半正定性是显然的：任意 $\boldsymbol{v} \in \mathbb{R}^d$，$\boldsymbol{v}^{\mathrm{T}} \boldsymbol{Av} = \sum\limits_{i = 1}^{m} (\boldsymbol{x}_i^{\mathrm{T}} \boldsymbol{v})^{\mathrm{T}} (\boldsymbol{x}_i^{\mathrm{T}} \boldsymbol{v}) = \sum\limits_{i = 1}^{m} (\boldsymbol{x}_i^{\mathrm{T}} \boldsymbol{v})^2 \geq 0$. 易知 $\boldsymbol{v}^{\mathrm{T}} \boldsymbol{Av} = 0$ 当且仅当对任意的 $i \in [m]$，成立 $\boldsymbol{x}_i^{\mathrm{T}} \boldsymbol{v} = 0$. 设这样的 $\boldsymbol{v}$ 存在，则：
$$
\begin{equation}
\boldsymbol{Av} = \left(\sum\limits_{i = 1}^{m} \boldsymbol{x}_i \boldsymbol{x}_i^{\mathrm{T}}\right) \boldsymbol{v} = \sum\limits_{i = 1}^{m} \boldsymbol{x}_i \cdot \left(\boldsymbol{x}_i^{\mathrm{T}}\boldsymbol{v} \right) = \boldsymbol{0}.
\end{equation}
$$
又因为 $\boldsymbol{A}$ 满秩，故 $\boldsymbol{Av} = \boldsymbol{0}$ 仅有零解，故 $\boldsymbol{v}^{\mathrm{T}} \boldsymbol{Av} = 0$ 当且仅当 $\boldsymbol{v} = 0$，即 $\boldsymbol{A}$ 正定. $\square$ 
:::

如果 $\rank \boldsymbol{A} < d$，则矩阵分解的方法不再适用，我们使用特征值分解的方式求解 $\boldsymbol{w}$. 作 $\boldsymbol{A}$ 的特征值分解：$\boldsymbol{A} = \boldsymbol{V\Lambda} \boldsymbol{V}^{\mathrm{T}}$，其中 $\boldsymbol{V}$ 是正交矩阵，$\boldsymbol{\Lambda}$ 是对角阵. 定义 $\boldsymbol{\Lambda}^+$ 为对角阵满足：
$$
\begin{equation}
\boldsymbol{\Lambda}^+(i, \space i) = \begin{cases}
\frac{1}{\boldsymbol{\Lambda}(i, \space i)}, & \boldsymbol{\Lambda}(i, \space i) \not= 0, \\
0, & \boldsymbol{\Lambda}(i, \space i) = 0.
\end{cases}
\end{equation}
$$
定义 $\boldsymbol{A}^+ = \boldsymbol{V} \boldsymbol{\Lambda}^+ \boldsymbol{V}^{\mathrm{T}}$ 及 $\widehat{\boldsymbol{w}} = \boldsymbol{A}^+ \boldsymbol{b}$，记 $\boldsymbol{v}_i$ 为 $\boldsymbol{V}$ 的第 $i$ 列，则：
$$
\begin{equation}
\boldsymbol{A} \widehat{\boldsymbol{w}} = \boldsymbol{AA}^+ \boldsymbol{b} = \boldsymbol{V \Lambda} \boldsymbol{\Lambda}^{\mathrm{T}} \cdot \boldsymbol{V} \boldsymbol{\Lambda}^+ \boldsymbol{V}^{\mathrm{T}} \cdot \boldsymbol{b} = \sum\limits_{\substack{i = 1 \\ \boldsymbol{\Lambda}(i, \space i) \not= 0}}^{d} \boldsymbol{v}_i \boldsymbol{v}_i^{\mathrm{T}} \boldsymbol{b}.
\end{equation}
$$
由于 $\boldsymbol{Ax} = \boldsymbol{b}$ 有解，故 $\boldsymbol{b}$ 在 $\boldsymbol{A}$ 的列空间里. 根据矩阵特征值分解的性质，$\boldsymbol{b}$ 可记为 $\boldsymbol{b} = \sum\limits_{\boldsymbol{\Lambda}(i, \space i) \not= 0} c_i \boldsymbol{v}_i$. 由 $(\boldsymbol{v}_i^{\mathrm{T}} \boldsymbol{v}_j) = \mathbb{I}(i = j)$ 得：
$$
\begin{align}
\boldsymbol{A} \widehat{\boldsymbol{w}} = \sum\limits_{\substack{i = 1 \\ \boldsymbol{\Lambda}(i, \space i) \not= 0}}^{d} \boldsymbol{v}_i \boldsymbol{v}_i^{\mathrm{T}} \boldsymbol{b} &= \sum\limits_{\substack{i = 1 \\ \boldsymbol{\Lambda}(i, \space i) \not= 0}}^{d} \boldsymbol{v}_i \boldsymbol{v}_i^{\mathrm{T}} \left( \sum\limits_{\substack{j = 1 \\ \boldsymbol{\Lambda}(j, \space j) \not= 0}}^{d} c_j \boldsymbol{v}_j \right) \nonumber \\
&= \sum\limits_{\substack{i = 1 \\ \boldsymbol{\Lambda}(i, \space i) \not= 0}}^{d} \sum\limits_{\substack{j = 1 \\ \boldsymbol{\Lambda}(j, \space j) \not= 0}}^{d} c_j \boldsymbol{v}_i (\boldsymbol{v}_i^{\mathrm{T}} \boldsymbol{v}_j) \nonumber \\
&= \sum\limits_{\substack{i = 1 \\ \boldsymbol{\Lambda}(i, \space i) \not= 0}}^{d} \sum\limits_{\substack{j = 1 \\ \boldsymbol{\Lambda}(j, \space j) \not= 0}}^{d} c_j \boldsymbol{v}_i \mathbb{I}(i = j) \nonumber \\
&= \sum\limits_{\substack{i = 1 \\ \boldsymbol{\Lambda}(i, \space i) \not= 0}}^{d}c_i \boldsymbol{v}_i = \boldsymbol{b}.
\end{align}
$$
因此，$\widehat{\boldsymbol{w}}$ 是 $\boldsymbol{A} \boldsymbol{w} - \boldsymbol{b} = 0$ 的一个解，事实上，$\boldsymbol{A}^+$ 是 $\boldsymbol{A}$ 的**Moore-Penrose 广义逆**. 综合上述讨论，我们形式上给出如下定理：

::: theorem 5.7
$\boldsymbol{A}, \space \boldsymbol{b}$ 的定义同上，若 $\rank \boldsymbol{A} = d$，则 $\boldsymbol{w} = \boldsymbol{A}^{-1}\boldsymbol{b}$ 是 $L_{\mathcal{S}}(h_{\boldsymbol{w}})$ 的全局唯一极小值点；若 $\rank \boldsymbol{A} < d$，则 $\boldsymbol{w} = \boldsymbol{A}^+ \boldsymbol{b}$ 是 $L_{\mathcal{S}}(h_{\boldsymbol{w}})$ 的一个局部最小值点，其中 $\boldsymbol{A}^+$ 是 $\boldsymbol{A}$ 的 Moore-Penrose 广义逆.
:::

### 3.3 多项式线性回归

在某些情况下，多项式预测的效果要优于线性预测. 记一个 $n$ 阶多项式为 $p(x) = \sum\limits_{i = 0}^{n} a_i x^i$，则 $\boldsymbol{a} = (a_0, \space a_1, \space \dots, \space a_n)^{\mathrm{T}}$ 构成 $\mathbb{R}^{n + 1}$ 下的一个向量. 在线性预测的基础上，我们可以定义多项式线性回归：
$$
\begin{align}
\mathcal{H}_{\mathrm{poly}}^{n} = \mathcal{L}_{n + 1} \circ \boldsymbol{\psi} = \{ h_{\boldsymbol{w}} \circ \boldsymbol{\psi} : \boldsymbol{w} \in \mathbb{R}^{n + 1} \},
\end{align}
$$
其中 $\boldsymbol{\psi}(x) = (1, \space x, \space x^2, \space \dots, \space x^n)^{\mathrm{T}}$. 于是对任意 $x \in \mathbb{R}$，$p(x) = \boldsymbol{a}^{\mathrm{T}} \boldsymbol{\psi}(x) = h_{\boldsymbol{a}} \circ \boldsymbol{\psi}(x)$，$\mathcal{H}_{\mathrm{poly}}^{n}$ 称为 $n$ 阶多项式的一个假设空间，并且我们可以通过 $\text{3.2}$ 节的方法寻找到最优参数 $\boldsymbol{a}^*$.

## 4. Logistic 回归

在前文，我们依次介绍了线性预测在二分类问题和回归问题中的应用. 现在，我们重新将目光拉回二分类问题上，可以发现半空间法具有一定的局限性：其为空间中每一个样本都分配了一个确定的标签，而在实际应用中，这样的情况并不成立.

在《机器学习原理及算法001：PAC 学习理论（一）》中，我们提到具有同样属性的木瓜可能好吃也可能不好吃，“规律”实际应该表示在该属性下，木瓜好吃的概率和不好吃的概率，而非确定性的“木瓜要么好吃，要么不好吃”. 在这种情况下，半空间法便适用性会大幅减弱，因此我们需要考虑新的方法. 接下来，我们介绍一种新的方法：**Logistic 回归**，这一方法解决了上述问题.

如前文所述，一个仿射变换 $h$ 将 $\mathbb{R}^d$ 映射为 $\mathbb{R}$，与其通过 $h$ 的正负来判断标签的类型，不如进一步通过函数 $\varphi$ 将 $\mathbb{R}$ 映射到 $[0, \space 1]$ 上，表示样本取某一固定标签的概率. 例如，我们可以将 $h > 0$ 的部分映射为 $(\frac{1}{2}, \space 1]$，表示样本取标签 $y = 1$ 的概率更高；将 $h < 0$ 的部分映射为 $[0, \space \frac{1}{2})$，表示样本取标签 $y = -1$ 的概率更高. 在这个例子中，一个可行的函数是 sigmoid 函数：
$$
\begin{equation}
\varphi_{\mathrm{sig}}(z) = \dfrac{1}{1 + \mathrm{e}^{-z}}.
\end{equation}
$$

当 $z > 0$ 时，$\varphi_{\mathrm{sig}}(z) > \frac{1}{2}$；当 $z < 0$ 时，$\varphi_{\mathrm{sig}}(z) < \frac{1}{2}$. 因此，我们很自然地给出如下假设空间：
$$
\begin{equation}
\mathcal{H}_{\mathrm{sig}} = \varphi_{\mathrm{sig}} \circ \mathcal{L}_d = \{ \varphi_{\mathrm{sig}} \circ h_{\boldsymbol{w}, b} : \boldsymbol{w} \in \mathbb{R}^d, \space b \in \mathbb{R} \}.
\end{equation}
$$
任意 $h \in \mathcal{H}_{\mathrm{sig}}$ 则将 $\mathcal{X} \subset \mathbb{R}^d$ 中的样本映射为 $[0, \space 1]$，表示二分类问题中将 $\boldsymbol{x}$ 映射为 $1$ 的概率.

值得指出的是，当 $| h_{\boldsymbol{w}, b}(\boldsymbol{x}) |$ 很大时，半空间假设和 Logistic 假设的预测是相似的；当 $| h_{\boldsymbol{w}, b}(\boldsymbol{x}) |$ 接近 $0$ 时，$\varphi_{\mathrm{sig}}(h_{\boldsymbol{w}, b}(\boldsymbol{x}))$ 接近 $\frac{1}{2}$. 直观上，Logistic 假设在这种情况下并不确信标签的值，而是猜测其标签为 $\mathrm{sign} (\boldsymbol{w}^{\mathrm{T}} \boldsymbol{x})$ 的概率稍大于 $50\%$. 相比之下，半空间假设则总是输出确定的 $0, \space 1$，即使 $| h_{\boldsymbol{w}, b}(\boldsymbol{x}) |$ 十分接近 $0$.

接下来，我们讨论损失函数. 

