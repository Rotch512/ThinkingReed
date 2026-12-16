# 第一章 绪论

## 1.1 站在巨人的肩膀上

### 1.1.1 穿行于数学严谨与概念直觉之间

这个博客专栏始于一个朴素的想法：把深度学习中那些被反复使用、却未必被彻底理解的概念，重新放回数学与直觉的双重坐标里加以审视。支撑这一工作的主要参考，是两本写作路径迥异却高度互补的著作：

1. **Mathematical Foundations of Deep Learning Models and Algorithms**（Konstantinos Spiliopoulos、Richard B. Sowers、Justin Sirignano 著，American Mathematical Society，Graduate Studies in Mathematics 第 252 卷，2025）。这本书以**数学透镜**审视深度学习：从统计学习的基础理论出发，逐步推进到优化方法、网络结构与现代深度学习模型体系；内容包含大量严格推导，并设有专门附录补充概率论、随机过程与分析学背景，适合愿意在数学上“沉下去”的读者。
2. **Deep Learning: Foundations and Concepts**（Christopher M. Bishop、Hugh Bishop 著，Springer，2024）。这本书以**概念透镜**梳理深度学习：从概率基础与网络基本原理出发，以短章节线性推进，覆盖现代深度学习的核心架构、生成模型与前沿主题；强调通过视觉、文字与数学三种通道建立直觉，突出真实世界中的实用价值，适合希望先建立全局方位感、再逐步深入的读者。

这两本书放在一起读，恰好构成一种必要的张力：前者会追问一个算法在什么条件下收敛、误差如何被控制、不确定性如何被量化；后者则说明了每一项技术为什么会出现、在整体深度学习谱系中处于什么位置，并用同一套概率思维把不同的模型联系起来。这个博客专栏所做的，正是在两者之间往返：对数学推导做诠释，对概念叙述做注解，并在必要时在两本书之间架起连接的桥梁。

这里的每一篇笔记都同时服务于两个目的：作为我自己的学习记录，迫使我把“看起来懂了”的部分真正写清楚；也作为面向公众的阅读材料，希望它能让同样在两本书之间穿行的读者少走一些弯路。在接下来的章节中，本专栏将沿着两本书的脉络逐步展开，不追求覆盖全部内容，而是选择那些在数学与概念之间最需要“翻译”的主题，做尽量诚实的梳理与辨析。

### 1.1.2 参考网址

此处给出两本参考书籍的相关网址，供读者参考。

1. *Mathematical Foundations of Deep Learning Models and Algorithms* 一书的官方网址为 [https://www.ams.org/books/gsm/252/](https://www.ams.org/books/gsm/252/)；其配套的代码、数据集与勘误则发布在 [https://mathdl.github.io/](https://mathdl.github.io/)。

2. *Deep Learning: Foundations and Concepts* 在 https://www.bishopbook.com/ 上提供免费的在线版本，并同步分享部分习题解答与勘误。

## 1.2 深度学习是什么

### 1.2.1 深度学习是一系列函数的复合

从数学形式上看，深度学习所构造的是一类由简单操作层层复合而成的函数，粗略地说具有如下形式：
$$
\begin{align}
(\text{Nonlinear function}) &\circ (\text{Linear transformation}) \nonumber \\
&\circ (\text{Nonlinear function}) \circ (\text{Linear transformation}) \circ \dots
\end{align}
$$
每一层线性变换接受上一层（或最开始）提供的向量 $\boldsymbol{x} \in \mathbb{R}^d$，通过线性变换得到：
$$
\begin{align}
\boldsymbol{h} = \boldsymbol{Wx} + \boldsymbol{b}.
\end{align}
$$
其中矩阵 $\boldsymbol{W} \in \mathbb{R}^{d' \times d}$ 和向量 $\boldsymbol{b} \in \mathbb{R}^{d'}$ 称为**权重**和**偏置**，共同构成模型的**参数**。与传统方法不同，这里的 $\boldsymbol{W}$ 和 $\boldsymbol{b}$ 不是人手工设定的，而是先给定初始值（一般为零或随机数填充），再根据模型在训练数据上的表现，由一定的算法自动调整、修正，直到模型输出接近真实目标。所谓“学习”，很大一部分就是学习这些参数。

在线性变换之后，再逐元素施加一个简单的非线性函数，例如 Sigmoid 函数或双曲正切函数（见 1.3.2 节）。非线性函数是不可或缺的：如果各层只做线性变换，多个线性变换复合起来仍然只是一个线性变换，堆任意多层也等价于堆一层，表达能力不会增加；加入非线性后，多层复合才能表达复杂的非线性关系。

> 若不加入非线性函数，以两层网络为例：
> $$
> \begin{align}
> \boldsymbol{h}^{(1)} &= \boldsymbol{W}^{(1)} \boldsymbol{x} + \boldsymbol{b}^{(1)}, \nonumber \\
> \boldsymbol{h}^{(2)} &= \boldsymbol{W}^{(2)} \boldsymbol{h}^{(1)} + \boldsymbol{b}^{(2)}. \nonumber
> \end{align}
> $$
> 联立消去 $\boldsymbol{h}^{(1)}$ 得：
> $$
> \begin{align}
> \boldsymbol{h}^{(2)} = \left( \boldsymbol{W}^{(2)} \boldsymbol{W}^{(1)} \right) \boldsymbol{x} + \left( \boldsymbol{W}^{(2)} \boldsymbol{b}^{(1)} + \boldsymbol{b}^{(2)} \right). \nonumber
> \end{align}
> $$
> 这表明该两层网络叠加起来仍是一层线性变换。而若叠加非线性函数：
> $$
> \begin{align}
> \boldsymbol{h}^{(1)} &= \sigma \left( \boldsymbol{W}^{(1)} \boldsymbol{x} + \boldsymbol{b}^{(1)} \right), \nonumber \\
> \boldsymbol{h}^{(2)} &= \sigma \left( \boldsymbol{W}^{(2)} \boldsymbol{h}^{(1)} + \boldsymbol{b}^{(2)} \right). \nonumber
> \end{align}
> $$
> 合并得：
> $$
> \begin{align}
> \boldsymbol{h}^{(2)} = \sigma \left[ \boldsymbol{W}^{(2)} \sigma \left( \boldsymbol{W}^{(1)} \boldsymbol{x} + \boldsymbol{b}^{(1)} \right) + \boldsymbol{b}^{(2)} \right]. \nonumber
> \end{align}
> $$
> 其表达能力相较于纯线性变换有很大提升。以二分类任务（把样本划分为两个不同的类别）为例，仅用线性变换，相当于在输入空间里放置一个超平面（例如，$2$ 维平面中的超平面是 $1$ 维的直线；$3$ 维空间中的超平面是 $2$ 维的平面），将空间一分为二；超平面的一侧全部归入同一类、另一侧全部归入另一类。这种方法的局限性将在 1.3.1 说明。加入非线性函数后，层与层之间不再能合并，划分两个类别的边界也可以成为曲面，从而能处理线性超平面分不开的相当一部分问题。

随着层数增多、中间层维度变大，模型中可调整的参数也变得更多，简单操作能够通过复合形成更灵活的函数关系。位于输入与输出之间的中间层不直接接触原始输入，也不直接对应最终结果，它们的作用是把上一层的输出转换成下一层更容易处理的中间表示；多个这样的层逐级叠加，模型就能从简单片段组合出复杂映射。“深度学习”一词的“深”，指的就是这种多层堆叠。

### 1.2.2 深度学习的表示与经验损失

在数学上，我们可以把**深度学习模型**（也就是一个复合函数），写作：
$$
\begin{align}
\mathfrak{m}: \mathcal{X} \to \mathcal{Y}.
\end{align}
$$
其中 $\mathcal{X}$ 是输入向量 $\boldsymbol{x}$ 构成的空间，称为**特征空间**，一般取 $\mathcal{X} \subset \mathbb{R}^d$；$\mathcal{Y}$ 是模型输出所在的空间，其元素既可以是用于分类的 one-hot 向量，也可以是某种连续指标，同样有 $\mathcal{Y} \subset \mathbb{R}^{d'}$。

::: Example

例如，根据年龄、身高、体重来评估一个人的健康程度时，可以取
$$
\mathcal{X} = [0, 200] \times [0, 300] \times [0, 1000], \qquad \mathcal{Y} = [0, +\infty).
$$
一个输入样本可以写成 $\boldsymbol{x} = (21, 180, 160)$，称为**特征向量**；对应的输出 $\widehat{y}$ 就是表示其健康程度的评分，称为预测值。

:::

在计算机中，我们往往使用参数来刻画一个映射，比如线性映射的参数就是权重 $\boldsymbol{W}$ 和偏置 $\boldsymbol{b}$。以下我们用 $\boldsymbol{\theta}$ 表示深度学习模型的全部**参数**，用 $\boldsymbol{\Theta}$ 表示**参数空间**，则深度学习模型实际为：
$$
\begin{align}
\mathfrak{m}: \mathcal{X} \times \boldsymbol{\Theta} \to \mathcal{Y}, \qquad \boldsymbol{x} \mapsto \mathfrak{m}(\boldsymbol{x}; \boldsymbol{\theta}).
\end{align}
$$
给定一个具体输入 $\boldsymbol{x} \in \mathcal{X}$ 和一组参数 $\boldsymbol{\theta} \in \boldsymbol{\Theta}$，模型输出 $\mathfrak{m}(\boldsymbol{x}; \boldsymbol{\theta})$。这里 $\boldsymbol{x}$ 是数据里给定的、不变的样本点；$\boldsymbol{\theta}$ 才是模型训练时要调整的对象。学习的目标，就是找到一组参数 $\boldsymbol{\theta}^* \in \boldsymbol{\Theta}$，使映射 $\boldsymbol{x} \mapsto \mathfrak{m}(\boldsymbol{x}; \boldsymbol{\theta})$ 达到任务要求。

以监督学习为例，其训练**数据集**是一组真实的“特征-标签”对：
$$
\begin{align}
\mathcal{D} = \{ ({\boldsymbol{x}_m, \boldsymbol{y}_m}) \}_{m = 1}^{M}.
\end{align}
$$
由于同一对样本可能重复出现（相同的特征对应相同的标签），且顺序无关紧要，所以可以把它看成一个多重集。为了衡量某组参数 $\boldsymbol{\theta}$ 好不好，需要对每个数据点定义逐点损失：

::: definition 1 逐点损失

模型 $\mathfrak{m}$ 在每个数据点 $(\boldsymbol{x}, \boldsymbol{y})$ 的**逐点损失**定义为：
$$
\begin{align}
\lambda_{(\boldsymbol{x}, \boldsymbol{y})}(\boldsymbol{\theta}) = \ell_{\boldsymbol{y}}(\mathfrak{m}(\boldsymbol{x}; \boldsymbol{\theta})).
\end{align}
$$
其中 $\ell_{\boldsymbol{y}}(\widehat{\boldsymbol{y}})$ 度量预测值 $\widehat{\boldsymbol{y}}$ 与真值 $\boldsymbol{y}$ 的偏差，通常在 $\widehat{\boldsymbol{y}} = \boldsymbol{y}$ 时取 $0$，偏差越大则损失值越大。

:::

::: example

例如，$\ell_{\boldsymbol{y}}(\widehat{\boldsymbol{y}}) = (\widehat{\boldsymbol{y}} - \boldsymbol{y})^{\mathrm{T}} (\widehat{\boldsymbol{y}} - \boldsymbol{y})$ 称为**平方误差**。

:::

把所有数据点的损失取平均，得到经验损失：

::: definition 2 经验损失

模型 $\mathfrak{m}$ 在训练集 $\mathcal{D} = \{ (\boldsymbol{x}_m, \boldsymbol{y}_m) \}_{m = 1}^{M}$ 上的**经验损失**定义为：
$$
\begin{align}
\Lambda(\boldsymbol{\theta}) = \dfrac{1}{M} \sum\limits_{m = 1}^{M} \lambda_{(\boldsymbol{x}_m, \boldsymbol{y}_m)}(\boldsymbol{\theta}) = \dfrac{1}{M} \sum\limits_{m = 1}^{M} \ell_{\boldsymbol{y}_m}(\mathfrak{m}(\boldsymbol{x}_m; \boldsymbol{\theta})).
\end{align}
$$
:::

于是对模型的训练便可以转化为最小化 $\Lambda(\boldsymbol{\theta})$ 的优化问题，即：
$$
\begin{align}
\boldsymbol{\theta}^* = \underset{\boldsymbol{\theta} \in \boldsymbol{\Theta}}{\operatorname{argmin}} \, \Lambda(\boldsymbol{\theta}).
\end{align}
$$
优化问题的发展成熟度极高，为深度学习的训练提供了基础。一般地，可以把 $\boldsymbol{\theta}$ 看作一个向量，若 $\Lambda(\boldsymbol{\theta})$ 对 $\boldsymbol{\theta}$ 可微，则可以从某个初始值 $\boldsymbol{\theta}_0$ 出发，沿着 $\Lambda$ 的负梯度方向一步步调整：
$$
\begin{align}
\boldsymbol{\theta}_{k + 1} = \boldsymbol{\theta}_k - \eta \cdot \nabla_{\boldsymbol{\theta}} \Lambda (\boldsymbol{\theta}_k).
\end{align}
$$
这就是大名鼎鼎的“**梯度下降法**”，其中 $\eta > 0$ 用于控制调整的强度，称为步长，在深度学习领域也称为学习率。

最后，我们补充几个符号。训练数据中的样本 $\boldsymbol{x}$ 服从真实世界中的某一分布，这样的**真实分布测度**记作 $\mathbb{P}$，**期望**记作 $\mathbb{E}$；当这些样本被选取进入训练集，全部训练样本共同构成训练集上的离散分布（经验分布），**经验分布测度**记作 $P_{\mathcal{D}}$，**期望**记作 $E_{\mathcal{D}}$。

::: example

假设身高服从正态分布 $\mathbb{P} = \mathcal{N}(170, 10^2)$（均值为 $170\ \mathrm{cm}$，标准差为 $10\ \mathrm{cm}$），则该真实分布的期望为：
$$
\mathbb{E}[x] = 170.
$$
从中抽取 $M = 5$ 个样本进入训练集，设观测值为：
$$
\mathcal{D}|_x = \{168, 172, 160, 178, 167\}.
$$
此时，训练集上的经验分布 $P_{\mathcal{D}}$ 是一个离散分布，每个样本点各占 $\frac{1}{5}$ 的概率；相应的经验期望为
$$
E_{\mathcal{D}}[x] = \frac{1}{5}\sum_{m=1}^{5} x_m = \frac{168 + 172 + 160 + 178 + 167}{5} = 169.
$$
可以看到，真实期望 $\mathbb{E}[x] = 170$ 由真实分布 $\mathbb{P}$ 决定，而经验期望 $E_{\mathcal{D}}[x] = 169$ 会随所抽取的有限训练集 $\mathcal{D}|_x$ 变化。

:::

### 1.2.3 回归任务 VS 分类任务

本小节讨论深度学习的两类经典任务：“**回归任务**”与“**分类任务**”，并揭示损失函数的基本选取方法。

首先我们讨论回归任务。回归任务的输出目标是一个连续的值，例如前文举例的健康程度指标。简单来讲，设输入空间 $\mathcal{X} = \mathbb{R}^d$，输出空间 $\mathcal{Y} = \mathbb{R}$，模型为 $\mathfrak{m}: \mathbb{R}^d \times \boldsymbol{\Theta} \to \mathbb{R}$。由于模型输出是实数，最自然的损失函数选择便是平方误差：
$$
\begin{align}
\ell_y(y') = (y' - y)^2.
\end{align}
$$
代入 1.2.2 的经验损失，训练目标就变成最小化：
$$
\begin{align}
\Lambda(\boldsymbol{\theta}) = \frac{1}{M}\sum_{m=1}^M \left(y_m - \mathfrak{m}(\boldsymbol{x}_m; \boldsymbol{\theta})\right)^2.
\end{align}
$$
这就是我们熟悉的**最小二乘问题**。

再看分类任务。分类任务的标签是离散值，例如二分类中 $y \in \{0, 1\}$。如果模型直接输出硬类别 $0$ 或 $1$，参数 $\boldsymbol{\theta}$ 发生微小变化时，输出变化不连续（输出要么不变、要么发生跳变），无法计算损失对参数的导数，梯度下降也就无从谈起。因此，分类问题通常把模型输出解释为概率：让模型输出一个介于 $0$ 与 $1$ 之间的值：
$$
\begin{align}
\mathfrak{m}(\boldsymbol{x}; \boldsymbol{\theta}) \in (0, 1),
\end{align}
$$
表示特征为 $\boldsymbol{x}$ 时标签为 $1$ 的概率，相应地 $1 - \mathfrak{m}(\boldsymbol{x}; \boldsymbol{\theta})$ 表示标签为 $0$ 的概率。这样输出随参数连续变化，才具备求导和优化的基础。

有了概率解释，就可以用最大似然来确定参数。给定训练集 $\{(\boldsymbol{x}_m, y_m)\}_{m=1}^M$，其中 $y_m \in \{0, 1\}$，在假设样本相互独立的前提下，观测到当前标签序列的似然为：
$$
\begin{align}
\mathcal{L}(\boldsymbol{\theta}) = \prod_{m=1}^M \mathfrak{m}^{y_m}(\boldsymbol{x}_m; \boldsymbol{\theta}) \left(1 - \mathfrak{m}(\boldsymbol{x}_m; \boldsymbol{\theta})\right)^{1 - y_m}.
\end{align}
$$
最大似然希望找到使该乘积最大的参数，即最大化：
$$
\begin{align}
\underset{\boldsymbol{\theta} \in \boldsymbol{\Theta}}{\operatorname{argmax}} \mathcal{L}(\boldsymbol{\theta}).
\end{align}
$$
取对数把乘积变成求和，再改变符号并除以 $M$，就转化为最小化问题：
$$
\begin{align}
\Lambda(\boldsymbol{\theta}) = \frac{1}{M}\sum_{m=1}^M \left\{ -y_m \ln \mathfrak{m}(\boldsymbol{x}_m; \boldsymbol{\theta}) - (1 - y_m)\ln\left(1 - \mathfrak{m}(\boldsymbol{x}_m; \boldsymbol{\theta})\right) \right\}.
\end{align}
$$
这正是把逐点损失取为：
$$
\begin{align}
\ell_y(y') = -y \ln y' - (1 - y)\ln(1 - y')
\end{align}
$$
称为**二元交叉熵**（或负对数似然）。在标准逻辑斯谛回归中，模型 $\mathfrak{m}$ 就是线性映射与 Sigmoid 函数的复合。

训练完成后，对新的输入 $\boldsymbol{x}$，根据输出概率做决策：
- 若 $\mathfrak{m}(\boldsymbol{x}; \boldsymbol{\theta}^*) > 1 - \mathfrak{m}(\boldsymbol{x}; \boldsymbol{\theta}^*)$，等价于 $\mathfrak{m}(\boldsymbol{x}; \boldsymbol{\theta}^*) > \frac{1}{2}$，则判定标签为 $1$；
- 若 $\mathfrak{m}(\boldsymbol{x}; \boldsymbol{\theta}^*) \le 1 - \mathfrak{m}(\boldsymbol{x}; \boldsymbol{\theta}^*)$，等价于 $\mathfrak{m}(\boldsymbol{x}; \boldsymbol{\theta}^*) \le \frac{1}{2}$，则判定标签为 $0$。

如果类别不止两个，比如 $K$ 个类别，就把输出扩展为 $K$ 维向量，经 SoftMax 函数归一化为概率分布，逐点损失相应推广为多类交叉熵 $-\sum\limits_{k=1}^K y_k \ln \widehat{y}_k$，其中 $\boldsymbol{y}$ 为 one-hot 标签。

可以看出，回归与分类最终都归入同一个统一框架：选定一类参数化模型 $\mathfrak{m}(\cdot; \boldsymbol{\theta})$，针对任务定义逐点损失 $\ell$，再最小化全部数据上的平均经验损失 $\Lambda(\boldsymbol{\theta})$。

因此，面对一个具体问题，建立模型时本质上要回答以下五个核心疑问：
1. 应该选择什么合适的损失函数 $\lambda_{(\boldsymbol{x}, \boldsymbol{y})}(\boldsymbol{\theta})$？
2. 应该选择什么合适的模型类 $\mathfrak{m}(\boldsymbol{x}; \boldsymbol{\theta})$？
3. 应该如何求解这个最小化问题，得到最优参数 $\boldsymbol{\theta}^*$？
4. 如果参数空间的维数或样本数 $M$ 非常大，或者可用样本数 $M$ 不够大，该怎么办？
5. 如何判断构造出的模型在来自同类问题的未见数据上是否表现良好？

## 1.3 深度学习简史

### 1.3.1 神经元抽象与感知机困局

人们普遍认为，深度学习领域以及使用神经网络模型刻画函数关系的相关实践植根于神经科学，始于 McCulloch & Pitts 在 1943 年的工作。该工作受大脑中简单神经元协同完成复杂任务这一原理启发，奠定了现在所谓神经网络模型的基础。

该模型使用 $x_j(t) \in \{0, 1\}$ 表示第 $j$ 个神经元在时刻 $t$ 的状态，其中 $1$ 代表兴奋状态，$0$ 代表静息状态；$\mathcal{E}_i$ 表示神经元 $i$ 的兴奋性输入集合（哪些神经元会促进神经元 $i$ 兴奋）；$\mathcal{I}_i$ 表示神经元 $i$ 的抑制性输入集合（哪些神经元会抑制神经元 $i$ 兴奋）；$\theta_i$ 表示神经元 $i$ 的兴奋阈值。更新规则为：
$$
\begin{align}
x_i(t + 1) = \begin{cases}
1, & \sum\limits_{j \in \mathcal{E}_i} x_j(t) \geq \theta_i \land \sum\limits_{j \in \mathcal{I}_i} x_j(t) = 0,\\
0, &\text{otherwise}.
\end{cases}
\end{align}
$$
该工作仅给出了理论构想与证明，并未涉及连接权重的学习。随后，Rosenblatt 于 1958 年提出了**感知机**（perceptron）模型，用于执行二分类任务。该模型接受输入向量 $\boldsymbol{x} \in \mathbb{R}^d$，输出预测标签 $\widehat{y}$，并与真实分类标签 $y \in \{-1, 1\}$ 做比较。

具体而言，该模型提供参数 $\boldsymbol{w} \in \mathbb{R}^d$，$b \in \mathbb{R}$，构造 $\widehat{y} = \operatorname{sign} \left( \boldsymbol{w}^{\mathrm{T}} \boldsymbol{x} + b \right)$，随后遍历训练集 $\{ (\boldsymbol{x}_i, y_i) \}_{i = 1}^{M}$，若遇到 $\widehat{y}_i \neq y_i$，则更新：
$$
\begin{align}
\boldsymbol{w} \leftarrow \boldsymbol{w} + y_i \boldsymbol{x}_i, \qquad b \leftarrow b + y_i.
\end{align}
$$
在数据理想的情况下，算法保证在有限步内收敛。

> 这里给出更新规则的由来（不妨设 $\boldsymbol{w}^{\mathrm{T}} \boldsymbol{x}_i + b \neq 0$，事实上若该式为 $0$，则认为其可划分为任意一类，不触发更新）：
>
> 定义误差 $L_i(\boldsymbol{w}, b) = \max \{ 0, \space -y_i(\boldsymbol{w}^{\mathrm{T}} \boldsymbol{x}_i + b) \}$，显然 $L_i(\boldsymbol{w}, b) > 0$ 当且仅当 $\widehat{y}_i \neq y_i$，即该样本被错分。对于当前错分样本 $i$，沿 $L_i$ 的负梯度方向走一步即可减少该样本的误差。计算梯度方向：
> $$
> \begin{align}
> \nabla_{\boldsymbol{w}} L_i = -y_i \boldsymbol{x}_i, \qquad \nabla_{b} L_i = -y_i. \nonumber
> \end{align}
> $$
> 则有：
> $$
> \begin{align}
> \boldsymbol{w} \leftarrow \boldsymbol{w} - \nabla_{\boldsymbol{w}} L_i &= \boldsymbol{w} + y_i \boldsymbol{x}_i, \nonumber \\
> b \leftarrow b - \nabla_{b} L_i &= b + y_i. \nonumber
> \end{align}
> $$

感知机模型具有相当大的影响力，特别是因为它能够以类似于人类大脑的方式从数据中学习。但随后 Minsky & Papert 于 1969 年指出：感知机本质是单层网络，决策边界只能是超平面 $\boldsymbol{w}^{\mathrm{T}} \boldsymbol{x} + b = 0$，因此该模型只能处理“线性可分”的问题；他们同时推测这种局限会扩展到多层网络。尽管该推测后来被证明错误，但在当时直接导致了神经网络研究遇冷。

> 称一个样本集是“线性可分”的，若存在超平面 $\boldsymbol{w}^{\mathrm{T}} \boldsymbol{x} + b = 0$ 将其完全分开，直观理解如下图所示：
>
> ![线性可分、线性不可分样本对比](src/fig_001.png)
>
> 左侧的样本可以被一条直线（$2$ 维空间超平面）分开，故是“线性可分”的；右侧的样本显然无法被任何直线分开，故是“线性不可分”的。

### 1.3.2 链式法则与可微性革命

尽管 Minsky & Papert 推测单层感知机的局限会扩展到多层网络，但这一推测后来被证明是错误的。突破单层限制的结构性做法，正是在输入与输出之间插入一层或多层不直接接触原始输入、也不直接对应最终标签的中间神经元，称为**隐藏层**（hidden layer），其中的神经元称为**隐藏单元**（hidden unit）。

类似单层感知机，记模型的输入向量 $\boldsymbol{x} \in \mathbb{R}^d$，输出预测值 $\widehat{y}$；真实值 $y \in \mathbb{R}$。设多层网络共有 $K$ 层，对 $l = 1, 2, \dots, K$，定义：
$$
\begin{align}
\begin{cases}
\boldsymbol{h}^{(l)} = \boldsymbol{W}^{(l)} \boldsymbol{\alpha}^{(l - 1)} + \boldsymbol{b}^{(l)}, \\
\boldsymbol{\alpha}^{(l)} = \sigma \left( \boldsymbol{h}^{(l)} \right).
\end{cases}
\end{align}
$$
其中 $\boldsymbol{W}^{(l)}$ 和 $\boldsymbol{b}^{(l)}$ 是 $l$ 层的权重与偏置；$\boldsymbol{\alpha}^{(l - 1)}$ 是 $(l - 1)$ 层的输出、$l$ 层的输入，故自然有 $\boldsymbol{\alpha}^{(0)} = \boldsymbol{x}$，$\alpha^{(K)} = \widehat{y}$；$\boldsymbol{h}^{(l)}$ 是 $l$ 层的隐藏状态，经非线性函数 $\sigma(\cdot)$ 激活后输出 $\boldsymbol{\alpha}^{(l)}$，故 $\sigma(\cdot)$ 亦称激活函数。

用函数 $L = L(\widehat{y}, y)$ 衡量预测值 $\widehat{y}$ 与真实值 $y$ 的差别（即损失，如：$L(\widehat{y}, y) = (\widehat{y} - y)^2$）。设 $\sigma(\cdot)$ 可微，应用微积分中的链式法则，可以得到损失 $L$ 关于各个参数的偏导数：
$$
\begin{align}
\boldsymbol{\delta}^{(l)} = \nabla_{\boldsymbol{h}^{(l)}} L = \dfrac{\partial L}{\partial \boldsymbol{h}^{(l)}} &= \dfrac{\partial L}{\partial \boldsymbol{\alpha}^{(l)}} \cdot \dfrac{\partial \boldsymbol{\alpha}^{(l)}}{\partial \boldsymbol{h}^{(l)}} \\
&= \begin{cases}
\nabla_{\widehat{y}} L \cdot \sigma'(\boldsymbol{h}^{(K)}), & l = K, \\
\left[ \left( \boldsymbol{W}^{(l + 1)} \right)^{\mathrm{T}} \boldsymbol{\delta}^{(l + 1)} \right] \odot \sigma'(\boldsymbol{h}^{(l)}), & l = 1, 2, \dots, K - 1.
\end{cases}
\end{align}
$$
以及：
$$
\begin{align}
\begin{cases}
\nabla_{\boldsymbol{W}^{(l)}} L = \dfrac{\partial L}{\partial \boldsymbol{W}^{(l)}} = \dfrac{\partial L}{\partial \boldsymbol{h}^{(l)}} \cdot \dfrac{\partial \boldsymbol{h}^{(l)}}{\partial \boldsymbol{W}^{(l)}} = \boldsymbol{\delta}^{(l)} (\boldsymbol{\alpha}^{(l - 1)})^{\mathrm{T}}, \\
\nabla_{\boldsymbol{b}^{(l)}} L = \dfrac{\partial L}{\partial \boldsymbol{b}^{(l)}} = \dfrac{\partial L}{\partial \boldsymbol{h}^{(l)}} \cdot \dfrac{\partial \boldsymbol{h}^{(l)}}{\partial \boldsymbol{b}^{(l)}} = \boldsymbol{\delta}^{(l)},
\end{cases} \qquad l = 1, 2, \dots, K.
\end{align}
$$
于是更新规则可进一步推广为：
$$
\begin{align}
\boldsymbol{W}^{(l)} \leftarrow \boldsymbol{W}^{(l)} - \eta \cdot \nabla_{\boldsymbol{W}^{(l)}} L &= \boldsymbol{W}^{(l)} - \eta \cdot \boldsymbol{\delta}^{(l)} (\boldsymbol{\alpha}^{(l - 1)})^{\mathrm{T}}, \nonumber \\
\boldsymbol{b}^{(l)} \leftarrow \boldsymbol{b}^{(l)} - \eta \cdot \nabla_{\boldsymbol{b}^{(l)}} L &= \boldsymbol{b}^{(l)} - \eta \cdot \boldsymbol{\delta}^{(l)}. \nonumber
\end{align}
$$
其中 $\eta$ 称为**学习率**（learning rate），用于控制沿负梯度方向前进的步长。

最后，需要补充关于激活函数 $\sigma(\cdot)$ 的选择。单层感知机中，$\operatorname{sign}(\cdot)$ 相当于激活函数，尽管其几乎处处可微，但导数几乎处处为 $0$。因此，选取一个既可微又有合理导数的激活函数尤为重要。一般地，人们常选择以下激活函数：

![两种激活函数及其导数图像](src/fig_002.png)

1. **Sigmoid 函数**：$S(x) = \dfrac{1}{1 + e^{-x}}$，其图像关于点 $(0, \frac{1}{2})$ 中心对称；
2. **双曲正切函数**：$\tanh(x) = \dfrac{\mathrm{e}^{x} - \mathrm{e}^{-x}}{\mathrm{e}^{x} + \mathrm{e}^{-x}} = 2S(2x) - 1$，其图像关于原点 $(0, 0)$ 中心对称。

函数图像如上图所示。两种激活函数处处可微，且导数处处不为 $0$，弥补了 $\operatorname{sign}$ 的缺点，为模型的可训练性提供了保障。

### 1.3.3 算力扩张与深层复兴

从上文公式可见，反向传播依赖局部导数逐层连乘。而 Sigmoid 与双曲正切在 $|x| \gg 0$ 时进入饱和，导数趋近于零；层数一多，梯度便随深度呈指数级衰减。因此实践中往往只有最后两层权重能学到有效信息，超过两层的网络鲜有成功案例。此外，受限于算力与数据规模，深层网络难以稳定地从原始输入中自动学习有效表征，真实应用仍依赖人工特征提取和定制化预处理。2000 年前后，由于具备全面的数学理论基础，且在中小规模数据上稳健、调参简单，支持向量机、核方法与高斯过程成为主流，神经网络研究再次遇冷。

转折来自算力、数据和网络结构的共同变化。**图形处理器**（GPU）原本用于图形渲染和矩阵计算，其并行架构正好适配神经网络逐层的矩阵运算；ImageNet 等大规模标注数据集也在这时兴起，深层训练所需的算力与样本逐渐齐备。在此基础上，卷积神经网络（CNN）通过局部连接和权重共享，把图像中“局部模式与位置无关”这一先验写入结构，不再完全依赖人工特征。2012 年，Krizhevsky、Sutskever 与 Hinton 用深层卷积网络（AlexNet）在 ImageNet 上训练成功，神经网络由此重新成为主流研究方向，深度学习进入快速发展期。

![ImageNet 数据集](src/fig_003.png)

然而冲突并未被完全解决。网络继续加深时，梯度衰减依然存在，数百层网络仍难以直接训练；语音、文本等序列数据缺少类似图像平移不变性的结构先验；参数规模膨胀至百万乃至十亿级时，又放大了优化难度、过拟合风险与多 GPU 通信瓶颈……这些矛盾并未让神经网络发展再度遇冷，而是在随后几年里陆续得到针对性缓解。

### 1.3.4 结构先验与大模型时代

针对上一小节末尾留下的矛盾，随后几年的进展主要集中在两件事上：改写结构先验，以及扩大训练规模。

在结构先验方面，为缓解深层网络梯度衰减问题，He 等人于 2015 年提出了残差连接。其核心思想是不再让某一层直接学习映射目标 $\boldsymbol{y} = H(\boldsymbol{x}; \boldsymbol{W}, \boldsymbol{b})$，而是学习对 $\boldsymbol{x}$ 的修正，即：
$$
\begin{align}
\boldsymbol{y} = \boldsymbol{x} + \widetilde{H}(\boldsymbol{x}; \boldsymbol{W}, \boldsymbol{b}).
\end{align}
$$
这样做有两方面好处：

1. $\dfrac{\partial \boldsymbol{y}}{\partial \boldsymbol{x}} = \boldsymbol{I} + \dfrac{\partial \widetilde{H}}{\partial \boldsymbol{x}}$，恒等项 $\boldsymbol{I}$ 保证了在 $\dfrac{\partial \widetilde{H}}{\partial \boldsymbol{x}}$ 接近零的时候，梯度也能顺利传播；
2. 如果某一残差块已经足够优秀，无需再进行改变，网络只需把 $\boldsymbol{W}$ 和 $\boldsymbol{b}$ 学习到接近零，这比学习一个恒等变换要容易得多。

针对序列数据处理，循环神经网络（RNN）沿时间步递推，把此前各时刻的历史信息压缩进隐藏状态 $\boldsymbol{h}_t$，再结合当前输入 $\boldsymbol{x}_t$ 计算当前输出：
$$
\begin{align}
\boldsymbol{h}_t = \sigma \left( \boldsymbol{Wh}_{t - 1} + \boldsymbol{Ux}_t + \boldsymbol{b} \right), \qquad \widehat{\boldsymbol{y}}_t = \phi(\boldsymbol{Vh}_t + \boldsymbol{c}).
\end{align}
$$
其中 $\boldsymbol{W}, \boldsymbol{U}, \boldsymbol{V}$ 为权重矩阵，$\boldsymbol{b}, \boldsymbol{c}$ 为偏置，$\phi(\cdot)$ 为输出层变换。该结构将时间上的因果性直接写入模型：当前输出只依赖当前及过去的输入，不依赖未来。但历史信息必须沿时间步逐个传递并压缩进固定维度的隐藏状态，难以并行，且长程依赖也容易在复合与连乘中衰减。

为缓解 RNN 的困难，注意力机制直接计算序列中不同位置之间的关联权重，再与前馈神经网络组合成 Transformer 架构（Vaswani 等人，2017），成为机器翻译和大语言模型的骨干。

![RNN 与 注意力机制对比](src/fig_004.svg)

在训练规模方面，自动微分工具把反向传播梯度的代码生成自动化，研究者不再需要手工推导复杂的反向传播公式；开源框架（如：PyTorch、TensorFlow 等）进一步降低了试验成本。部分大模型的训练在包含数千块 GPU 的集群上完成，模型参数量从百万级扩展到数十亿乃至万亿级。预训练加微调的模式更让同一个大模型适配多种下游任务，形成所谓基础模型，应用也从图像、语音和文本扩展到高维偏微分方程、生物、医学和金融等领域。

不过，这些进展主要解决的是工程上的训练和算力瓶颈，逼近、优化与泛化之间的根本问题并没有消失。真实数据常常具备极高的潜在维度，却只被人们认识到了表层的低维结构；数据有限时，能拟合训练集的模型有很多，最终选出的模型为什么能在新数据上奏效，仍缺少充分的理论说明。深度网络中的泛化与过拟合控制、超参数选择、非凸优化的全局收敛、大模型行为边界……这些问题都还没有严格答案。解答这些问题的钥匙，也许要到数学的世界中寻找。