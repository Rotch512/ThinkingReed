# 第一章 绪论

## 1.1 站在巨人的肩膀上

### 1.1.1 穿行于数学严谨与概念直觉之间

这个博客专栏始于一个朴素的想法：把深度学习中那些被反复使用、却未必被彻底理解的概念，重新放回数学与直觉的双重坐标里加以审视．支撑这一工作的主要参考，是两本写作路径迥异却高度互补的著作：

1. **Mathematical Foundations of Deep Learning Models and Algorithms**（Konstantinos Spiliopoulos、Richard B. Sowers、Justin Sirignano 著，American Mathematical Society，Graduate Studies in Mathematics 第 252 卷，2025）．这本书以**数学透镜**审视深度学习：从统计学习的基础理论出发，逐步推进到优化方法、网络结构与现代深度学习模型体系；内容包含大量严格推导，并设有专门附录补充概率论、随机过程与分析学背景，适合愿意在数学上“沉下去”的读者．
2. **Deep Learning: Foundations and Concepts**（Christopher M. Bishop、Hugh Bishop 著，Springer，2024）．这本书以**概念透镜**梳理深度学习：从概率基础与网络基本原理出发，以短章节线性推进，覆盖现代深度学习的核心架构、生成模型与前沿主题；强调通过视觉、文字与数学三种通道建立直觉，突出真实世界中的实用价值，适合希望先建立全局方位感、再逐步深入的读者．

这两本书放在一起读，恰好构成一种必要的张力：前者会追问一个算法在什么条件下收敛、误差如何被控制、不确定性如何被量化；后者则说明了每一项技术为什么会出现、在整体深度学习谱系中处于什么位置，并用同一套概率思维把不同的模型联系起来．这个博客专栏所做的，正是在两者之间往返：对数学推导做诠释，对概念叙述做注解，并在必要时在两本书之间架起连接的桥梁．

这里的每一篇笔记都同时服务于两个目的：作为我自己的学习记录，迫使我把“看起来懂了”的部分真正写清楚；也作为面向公众的阅读材料，希望它能让同样在两本书之间穿行的读者少走一些弯路．在接下来的章节中，本专栏将沿着两本书的脉络逐步展开，做尽量诚实的梳理与辨析．

### 1.1.2 参考网址

此处给出两本参考书籍的相关网址，供读者参考．

1. *Mathematical Foundations of Deep Learning Models and Algorithms* 一书的官方网址为 [https://www.ams.org/books/gsm/252/](https://www.ams.org/books/gsm/252/)；其配套的代码、数据集与勘误则发布在 [https://mathdl.github.io/](https://mathdl.github.io/)．

2. *Deep Learning: Foundations and Concepts* 在 https://www.bishopbook.com/ 上提供免费的在线版本，并同步分享部分习题解答与勘误．

### 1.1.3 常用符号

阅读本专栏，读者需要具备扎实的线性代数、微积分（矩阵微积分）、概率论、数理统计基础．更深层次地，需要对实分析（测度论）、随机分析等内容有一定了解．当然，知识壁垒并不能阻碍前进．本专栏会尽可能在各专业名词第一次出现时进行简要解释，供读者理解与进一步查阅．

本专栏使用粗体小写字母表示向量（如 $\boldsymbol{x}, \boldsymbol{y}, \boldsymbol{z}$）；使用粗体大写字母表示矩阵（如 $\boldsymbol{A}, \boldsymbol{B}, \boldsymbol{C}$）；使用非粗体字母表示标量．此外，本专栏还有如下符号约定：

**常见参数**：

- $\boldsymbol{\theta}$：可学习参数；
- $\eta$：学习率；
- $M$：给定数据集的样本数．

**数据**：

- $(\boldsymbol{x}_m)_{m = 1}^{M}$：特征数据；
- $(\boldsymbol{y}_m)_{m = 1}^{M}$：输出数据；
- $\mathcal{D} = \{(\boldsymbol{x}_m, \boldsymbol{y}_m)\}_{m = 1}^{M}$：数据集；
- $\mathcal{D}_{\text{train}}$：训练数据集；
- $\mathcal{D}_{\text{test}}$：测试数据集．

**空间**：

- $\mathbb{R}^{d}$：$d$ 维实向量空间；
- $\mathbb{R}^{d_1 \times d_2}$：$d_1 \times d_2$ 实矩阵空间，更高阶张量依次类推；
- $\mathcal{X}$：特征空间；
- $\mathcal{Y}$：输出空间；
- $\boldsymbol{\Theta}$：参数空间；
- $L^{q}(\mathbb{R}^{d}), \space 1 \leq q < \infty$：满足 $\| f \|_q < \infty$ 的可测实值函数按几乎处处相等划分所得的等价类构成的空间；
- $L^{\infty}(\mathbb{R}^{d})$：满足 $\| f \|_{\infty} < \infty$ 的可测实值函数按几乎处处相等划分所得的等价类构成的空间．

**范数**：

- $\| f \|_q = \left( \int_{\mathbb{R}^d} |f(\boldsymbol{x})|^q \, \mathrm{d}\boldsymbol{x} \right)^{1 / q}, \space 1 \leq q < \infty$：定义于 $\mathbb{R}^d$ 上的实值函数 $f$ 的 $L^q(\mathbb{R}^d)$ 范数；
- $\| f \|_{\infty} = \underset{\boldsymbol{x} \in \mathbb{R}^d}{\operatorname{ess \, sup}}  |f(\boldsymbol{x})|$：定义于 $\mathbb{R}^d$ 上的实值函数 $f$ 的 $L^{\infty}(\mathbb{R}^d)$ 范数，其中 $\operatorname{ess\,sup}$ 表示本质上确界；
- $\| \boldsymbol{x} \|_q = \left( \sum\limits_{i = 1}^{d} |x_i|^q \right)^{1 / q}$，$1 \leq q < \infty$，$\boldsymbol{x} \in \mathbb{R}^d$；
- $\| \boldsymbol{x} \|_{\infty} = \max\limits_{1 \leq i \leq d} |x_i|$，$\boldsymbol{x} \in \mathbb{R}^d$；
- $\| \boldsymbol{x} \| = \| \boldsymbol{x} \|_2$，$\boldsymbol{x} \in \mathbb{R}^d$．

**函数**：

- $\sigma(x)$：激活函数；
- $S(x)$：Sigmoid 函数；
- $S_{\text{softmax}}(\boldsymbol{x})$：Softmax 函数；
- $\mathrm{ReLU}(x)$：修正线性单元；
- $\mathfrak{m}(\boldsymbol{x})$：待估计 / 待学习的函数；
- $\mathfrak{m}(\boldsymbol{x}; \boldsymbol{\theta})$：$\mathfrak{m}(\boldsymbol{x})$ 的参数化模型；
- $\{ \ell_{\boldsymbol{y}} \}_{\boldsymbol{y} \in \mathcal{Y}}$：损失函数族；
- $\lambda_{(\boldsymbol{x}, \boldsymbol{y})}(\boldsymbol{\theta}) \overset{\text{def}}{=} \ell_{\boldsymbol{y}} \! \left( \mathfrak{m}(\boldsymbol{x}; \boldsymbol{\theta}) \right)$：逐点损失函数；
- $\Lambda(\boldsymbol{\theta}) \overset{\text{def}}{=} \dfrac{1}{| \mathcal{D} |} \sum\limits_{(\boldsymbol{x}, \boldsymbol{y}) \in \mathcal{D}} \lambda_{(\boldsymbol{x}, \boldsymbol{y})}(\boldsymbol{\theta})$：经验损失函数；
- $\Lambda_{\text{pop}}(\boldsymbol{\theta})$：总体损失函数．

**概率与期望**：

- $\mathbb{P}$：真实概率测度；
- $\mathbb{E}$：与 $\mathbb{P}$ 对应的期望算子；
- $P_{\mathcal{D}}$：经验概率测度；
- $E_{\mathcal{D}}$：与 $P_{\mathcal{D}}$ 对应的经验期望算子；
- $\mathbb{E}_{\mathcal{D}}$：关于随机训练集 $\mathcal{D}$ 的期望算子．

**其他运算符或符号**：

- 标量函数 $f$ 作用于向量或张量时，表示对其中的每个元素分别进行函数变换；
- $\odot$：Hadamard 乘积（逐元素相乘）；
- $\mathbb{I}_A(z) \overset{\text{def}}{=} \begin{cases} 1, & z \in A \\ 0, & \text{otherwise} \end{cases}$：指示函数，其中 $z \in S$，$A \subseteq S$，$S$ 为全集．

## 1.2 深度学习是什么

### 1.2.1 深度学习是一系列函数的复合

从数学形式上看，**深度学习**（deep learning）所构造的是一类由简单操作层层复合而成的函数，粗略地说具有如下形式：
$$
\begin{align}
(\text{Nonlinear function}) &\circ (\text{Linear transformation}) \nonumber \\
&\circ (\text{Nonlinear function}) \circ (\text{Linear transformation}) \circ \dots
\end{align}
$$
每一层线性变换接受上一层（或最开始）提供的向量 $\boldsymbol{x} \in \mathbb{R}^d$，通过线性变换（实际上是仿射变换）得到：
$$
\begin{align}
\boldsymbol{h} = \boldsymbol{Wx} + \boldsymbol{b}.
\end{align}
$$
其中矩阵 $\boldsymbol{W} \in \mathbb{R}^{d' \times d}$ 和向量 $\boldsymbol{b} \in \mathbb{R}^{d'}$ 称为**权重**（weight）和**偏置**（bias），共同构成模型的**参数**（parameter）．与传统方法不同，这里的 $\boldsymbol{W}$ 和 $\boldsymbol{b}$ 不是人为手工设定的，而是先给定初始值（通常将权重随机初始化、将偏置初始化为零，参数初始值一般无意义），再根据模型在训练数据上的表现，由算法自动调整、修正参数，直到模型输出与真实目标相近．所谓“机器学习”，很大一部分就是机器来学习这些参数．

在线性变换之后，再逐元素施加一个简单的非线性函数，例如 Sigmoid 函数或双曲正切函数（见 1.3.2 节）．非线性函数是不可或缺的：如果各层只做线性变换，多个线性变换复合起来仍然只是一个线性变换，堆任意多层也等价于堆一层，表达能力不会增加；加入非线性层后，多层复合才能表达复杂的非线性关系．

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
> 这表明该两层网络叠加起来仍是一层线性变换．而若叠加非线性函数：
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
> 其表达能力相较于纯线性变换有很大提升．

随着层数增多、中间层维度变大，模型中可调整的参数也变得更多，简单操作能够通过复合形成更灵活的函数关系．位于输入层与输出层之间、负责生成中间表示的网络层，称为**隐藏层**（hidden layer）．它们的作用是把上一层的输出转换成下一层更容易处理的中间表示；多个这样的层逐级叠加，模型就能从简单片段组合出复杂映射．“深度学习”一词的“深”，指的就是这种多层堆叠．

### 1.2.2 深度学习的表示与经验损失

在数学上，我们可以把深度学习模型（也就是一个复合函数），写作：
$$
\begin{align}
\mathfrak{m}: \mathcal{X} \to \mathcal{Y}.
\end{align}
$$
其中 $\mathcal{X}$ 是所有可能输入构成的集合，称为**特征空间**（feature space）．每个输入样本 $\boldsymbol{x}$ 通常用 $d$ 个数值描述，即向量 $\boldsymbol{x} \in \mathbb{R}^d$，故一般取 $\mathcal{X} \subset \mathbb{R}^d$；$\mathcal{Y}$ 是所有可能输出构成的集合，称为**输出空间**（output space），类似地，通常取 $\mathcal{Y} \subset \mathbb{R}^{d'}$．

::: example

以手写数字识别为例：输入一张 $28 \times 28$ 像素的灰度图，模型需要判断（分类）图中写的是 $0, 1, \dots, 9$ 中的哪一个数字：

- **特征空间**：把全部像素按确定顺序排成一个向量，每个像素值归一化为 $[0, 1]$ 内的实数，则一张图像可写成 $\boldsymbol{x} \in [0, 1]^{784}$，特征空间取：
  $$
  \mathcal{X} = [0, 1]^{784} \subset \mathbb{R}^{784}.
  $$
  
- **输出空间**：共有 $10$ 个类别，用长度为 $10$ 的向量表示：第 $1$ 到第 $10$ 个位置依次代表数字 $0$ 到 $9$，若样本是数字 $k$，就把第 $k+1$ 个位置置为 $1$，其余位置全置为 $0$．这种表示称为**独热编码**（one-hot）：
  $$
  \begin{array}{c|c}
  \text{Number} & \text{One-hot Vector} \\ \hline
  0 & \boldsymbol{e}_1 = (1, 0, 0, 0, 0, 0, 0, 0, 0, 0)^{\mathrm{T}} \\
  3 & \boldsymbol{e}_4 = (0, 0, 0, 1, 0, 0, 0, 0, 0, 0)^{\mathrm{T}} \\
  7 & \boldsymbol{e}_8 = (0, 0, 0, 0, 0, 0, 0, 1, 0, 0)^{\mathrm{T}}
  \end{array}
  $$
  因此输出空间为全部 $10$ 个 one-hot 向量构成的集合：
  $$
  \mathcal{Y} = \left\{ \boldsymbol{e}_1, \boldsymbol{e}_2, \dots, \boldsymbol{e}_{10} \right\} \subset \mathbb{R}^{10}.
  $$
  于是我们的深度学习模型即为 $\mathfrak{m}_{\text{digit}}: [0, 1]^{784} \to \left\{ \boldsymbol{e}_1, \boldsymbol{e}_2, \dots, \boldsymbol{e}_{10} \right\}$．

:::

前文提到，深度学习模型由线性变换与非线性函数交替复合而成，其中非线性函数的形式固定，真正需要从数据中学习的，是各层线性变换的权重 $\boldsymbol{W}$ 与偏置 $\boldsymbol{b}$．把全部可学习的参数放到一起看作向量 $\boldsymbol{\theta}$，其所有可能取值构成**参数空间** $\boldsymbol{\Theta}$，则深度学习模型实际可以写成：
$$
\begin{align}
\mathfrak{m}: \mathcal{X} \times \boldsymbol{\Theta} \to \mathcal{Y}, \qquad (\boldsymbol{x}, \boldsymbol{\theta}) \mapsto \mathfrak{m}(\boldsymbol{x}; \boldsymbol{\theta}).
\end{align}
$$
给定一个具体输入 $\boldsymbol{x} \in \mathcal{X}$ 和一组参数 $\boldsymbol{\theta} \in \boldsymbol{\Theta}$，模型输出 $\mathfrak{m}(\boldsymbol{x}; \boldsymbol{\theta})$．这里 $\boldsymbol{x}$ 是数据里给定的、不变的样本点；$\boldsymbol{\theta}$ 是模型训练时要调整的对象．学习的目标，就是找到一组参数 $\boldsymbol{\theta}^* \in \boldsymbol{\Theta}$，使映射 $\boldsymbol{x} \mapsto \mathfrak{m}(\boldsymbol{x}; \boldsymbol{\theta})$ 满足任务要求．

::: remark

事实上，并非所有激活函数的形式都是固定的，例如 PReLU 激活函数具有可学习参数．

:::

以监督学习为例，其训练**数据集**（dataset）是一组真实的“特征-标签”对：
$$
\begin{align}
\mathcal{D} = \{ ({\boldsymbol{x}_m, \boldsymbol{y}_m}) \}_{m = 1}^{M}.
\end{align}
$$
由于同一对样本可能重复出现，且顺序无关紧要，所以可以把它看成一个多重集．为了衡量某组参数 $\boldsymbol{\theta}$ 好不好，需要对每个数据点定义逐点损失：

::: definition 1 逐点损失

模型 $\mathfrak{m}$ 在每个数据点 $(\boldsymbol{x}, \boldsymbol{y})$ 的**逐点损失**（pointwise loss）定义为：
$$
\begin{align}
\lambda_{(\boldsymbol{x}, \boldsymbol{y})}(\boldsymbol{\theta}) = \ell_{\boldsymbol{y}}(\mathfrak{m}(\boldsymbol{x}; \boldsymbol{\theta})).
\end{align}
$$
其中 $\ell_{\boldsymbol{y}}(\widehat{\boldsymbol{y}})$ 度量预测值 $\widehat{\boldsymbol{y}}$ 与真值 $\boldsymbol{y}$ 的偏差，通常在 $\widehat{\boldsymbol{y}} = \boldsymbol{y}$ 时取 $0$，且损失值随偏差增大而增大．

:::

::: example

例如，$\ell_{\boldsymbol{y}}(\widehat{\boldsymbol{y}}) = (\widehat{\boldsymbol{y}} - \boldsymbol{y})^{\mathrm{T}} (\widehat{\boldsymbol{y}} - \boldsymbol{y})$ 称为**平方误差**（squared error）．

:::

把所有数据点的损失取平均，得到数据集上的经验损失：

::: definition 2 经验损失

模型 $\mathfrak{m}$ 在训练集 $\mathcal{D} = \{ (\boldsymbol{x}_m, \boldsymbol{y}_m) \}_{m = 1}^{M}$ 上的**经验损失**（empirical loss）定义为：
$$
\begin{align}
\Lambda(\boldsymbol{\theta}) = \dfrac{1}{M} \sum\limits_{m = 1}^{M} \lambda_{(\boldsymbol{x}_m, \boldsymbol{y}_m)}(\boldsymbol{\theta}) = \dfrac{1}{M} \sum\limits_{m = 1}^{M} \ell_{\boldsymbol{y}_m}(\mathfrak{m}(\boldsymbol{x}_m; \boldsymbol{\theta})).
\end{align}
$$
:::

于是对模型的训练便可以转化为最小化 $\Lambda(\boldsymbol{\theta})$ 的优化问题，即：
$$
\begin{align}
\boldsymbol{\theta}^* \in \underset{\boldsymbol{\theta} \in \boldsymbol{\Theta}}{\operatorname{argmin}} \, \Lambda(\boldsymbol{\theta}).
\end{align}
$$
优化问题的发展成熟度极高，为深度学习的训练提供了基础．一般地，若 $\Lambda(\boldsymbol{\theta})$ 对 $\boldsymbol{\theta}$ 可微，则可以从某个初始值 $\boldsymbol{\theta}_0$ 出发，沿着 $\Lambda$ 的负梯度方向一步步调整：
$$
\begin{align}
\boldsymbol{\theta}_{k + 1} = \boldsymbol{\theta}_k - \eta \cdot \nabla_{\boldsymbol{\theta}} \Lambda (\boldsymbol{\theta}_k).
\end{align}
$$
这就是大名鼎鼎的“**梯度下降法**”（gradient descent），其中 $\eta > 0$ 用于控制调整的强度，称为**步长**（step size），在深度学习领域也称为**学习率**（learning rate）．

最后，我们补充几个符号．训练数据中的样本服从真实世界中的某一分布，这样的**真实分布测度**记作 $\mathbb{P}$，**期望**记作 $\mathbb{E}$；当这些样本被选取进入训练集，全部训练样本共同构成训练集上的离散分布（经验分布），**经验分布测度**记作 $P_{\mathcal{D}}$，**期望**记作 $E_{\mathcal{D}}$．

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
可以看到，真实期望 $\mathbb{E}[x] = 170$ 由真实分布 $\mathbb{P}$ 决定，而经验期望 $E_{\mathcal{D}}[x] = 169$ 会随所抽取的有限训练集 $\mathcal{D}|_x$ 变化．

:::

### 1.2.3 回归任务 VS 分类任务

本小节讨论深度学习的两类经典任务：“**回归任务**”（regression）与“**分类任务**”（classification），并揭示损失函数的基本选取方法．

首先我们讨论回归任务．回归任务的输出目标是一个连续的值（例如根据房屋面积、地段指标等预测房价）．简单来讲，设输入空间 $\mathcal{X} = \mathbb{R}^d$，输出空间 $\mathcal{Y} = \mathbb{R}$，模型为 $\mathfrak{m}: \mathbb{R}^d \times \boldsymbol{\Theta} \to \mathbb{R}$．由于模型输出是实数，最自然的损失函数选择便是平方误差：
$$
\begin{align}
\ell_y(\widehat{y}) = (\widehat{y} - y)^2.
\end{align}
$$
代入经验损失公式，训练目标就变成最小化：
$$
\begin{align}
\Lambda(\boldsymbol{\theta}) = \frac{1}{M}\sum_{m=1}^M \left(y_m - \mathfrak{m}(\boldsymbol{x}_m; \boldsymbol{\theta})\right)^2.
\end{align}
$$
这就是我们熟悉的**最小二乘问题**（least-squares problem）．



再看分类任务．分类任务的标签是离散类别，通常表示为 one-hot 向量．简单起见，此处以标签为 $y \in \{0, 1\}$ 的二分类任务为例．需要说明的是，如果要求模型直接输出离散的 $0/1$，那么参数 $\boldsymbol{\theta}$ 发生微小变化时，输出变化不连续（要么不变、要么跳变），无法计算损失对参数的导数，梯度下降也就无从谈起．因此，二分类问题通常把模型输出解释为概率，让模型输出一个介于 $0$ 与 $1$ 之间的值：
$$
\begin{align}
\mathfrak{m}(\boldsymbol{x}; \boldsymbol{\theta}) \in [0, 1],
\end{align}
$$
用以表示标签为 $1$ 的概率；相应地 $1 - \mathfrak{m}(\boldsymbol{x}; \boldsymbol{\theta})$ 表示标签为 $0$ 的概率．这样输出随参数连续变化，才具备求导和优化的基础．

有了概率解释，就可以用最大似然来确定参数．给定训练集 $\{(\boldsymbol{x}_m, y_m)\}_{m=1}^M$，其中 $y_m \in \{0, 1\}$，在假设样本相互独立的前提下，观测到当前标签序列的似然为：
$$
\begin{align}
\mathcal{L}(\boldsymbol{\theta}) = \prod_{m=1}^M \mathfrak{m}^{y_m}(\boldsymbol{x}_m; \boldsymbol{\theta}) \left(1 - \mathfrak{m}(\boldsymbol{x}_m; \boldsymbol{\theta})\right)^{1 - y_m}.
\end{align}
$$
最大似然希望找到使该乘积最大的参数，即：
$$
\begin{align}
\boldsymbol{\theta}^* \in \underset{\boldsymbol{\theta} \in \boldsymbol{\Theta}}{\operatorname{argmax}} \mathcal{L}(\boldsymbol{\theta}).
\end{align}
$$
对 $\mathcal{L}(\boldsymbol{\theta})$ 取对数（把乘积变成求和），再改变符号并除以 $M$，就转化为最小化问题：
$$
\begin{align}
\Lambda(\boldsymbol{\theta}) = -\frac{1}{M}\sum_{m=1}^M \left\{ y_m \ln \mathfrak{m}(\boldsymbol{x}_m; \boldsymbol{\theta}) + (1 - y_m)\ln\left(1 - \mathfrak{m}(\boldsymbol{x}_m; \boldsymbol{\theta})\right) \right\}.
\end{align}
$$
这正是把逐点损失取为：
$$
\begin{align}
\ell_y(\widehat{y}) = -y \ln \widehat{y} - (1 - y)\ln(1 - \widehat{y}),
\end{align}
$$
即：**二元交叉熵**（binary cross-entropy）或**负对数似然**（negative log-likelihood）．

::: remark

此处认为 $0 \ln 0 = 0$．

:::

训练完成后，对新的输入 $\boldsymbol{x}$，根据输出概率做决策：
- 若 $\mathfrak{m}(\boldsymbol{x}; \boldsymbol{\theta}^*) > 1 - \mathfrak{m}(\boldsymbol{x}; \boldsymbol{\theta}^*)$，等价于 $\mathfrak{m}(\boldsymbol{x}; \boldsymbol{\theta}^*) > \frac{1}{2}$，则判定标签为 $1$；
- 若 $\mathfrak{m}(\boldsymbol{x}; \boldsymbol{\theta}^*) \le 1 - \mathfrak{m}(\boldsymbol{x}; \boldsymbol{\theta}^*)$，等价于 $\mathfrak{m}(\boldsymbol{x}; \boldsymbol{\theta}^*) \le \frac{1}{2}$，则判定标签为 $0$．

对于 $K$ 分类任务 $\widehat{\boldsymbol{y}} = (\widehat{y}_1, \dots, \widehat{y}_K) \in [0, 1]^K$，逐点损失推广为多类交叉熵：
$$
\begin{align}
\ell_{\boldsymbol{y}}(\widehat{\boldsymbol{y}}) = -\sum\limits_{k=1}^K y_k \ln \widehat{y}_k.
\end{align}
$$
::: remark

此处要求 $\sum\limits_{k = 1}^{K} \widehat{y} = 1$，可以通过 Softmax 函数进行归一化：设模型在概率归一化之前的输出为 $\boldsymbol{z} = (z_1, \dots, z_K)^{\mathrm{T}} \in \mathbb{R}^K$，则：
$$
\begin{align}
\widehat{y}_k = \dfrac{\mathrm{e}^{z_k}}{\sum\limits_{j = 1}^{K} \mathrm{e}^{z_j}},
\qquad k = 1, 2, \dots, K.
\end{align}
$$
:::

可以看出，回归与分类最终都归入同一个统一框架：选定一类参数化模型 $\mathfrak{m}(\cdot; \boldsymbol{\theta})$，针对任务定义逐点损失 $\ell$，再最小化全部数据上的平均经验损失 $\Lambda(\boldsymbol{\theta})$．

### 1.2.4 过拟合与欠拟合

前面两节把训练等价于最小化经验损失 $\Lambda(\boldsymbol{\theta})$，但经验损失只是在给定训练集 $\mathcal{D}$ 上的平均误差．训练损失很小，并不意味着模型真正学到了背后的规律，它很可能在未见过的新样本上表现差劲．

**过拟合**（overfitting）指的就是这种情况：模型在训练集上拟合得很好，但在训练集之外的新数据点上却很不准确．其原因通常是模型容量相对于训练数据过大，使模型不仅学习了数据中的一般规律，还拟合了训练样本中的随机噪声．例如，当模型自由度 $\rho$（简单理解为可调参数数量）远大于样本数量 $M$ 时，往往存在大量不同的模型都能把训练数据完全拟合，但它们在新数据点上的预测可能差别很大．

::: example

考虑二次模型 $\mathfrak{m}(x; \boldsymbol{\theta}) = ax^2 + bx + c$，参数为 $\boldsymbol{\theta} = (a, b, c)$．假设训练集只有一个数据点 $(x_0, y_0)$．只要取 $c = y_0$、$b = -ax_0$，无论 $a$ 取什么实数，都有：
$$
\begin{align}
\mathfrak{m}(x_0; \boldsymbol{\theta}) = a(x_0)^2 - ax_0 \cdot x_0 + y_0 = y_0.
\end{align}
$$
也就是说，有无穷多条二次曲线都能精确穿过这一个点，但仅凭这一个观测点，无法判断哪条曲线真正反映了数据背后的规律．这说明训练误差很小并不意味着泛化性能良好．

:::

参数更多的复杂模型，例如神经网络，更容易出现这种现象．缓解过拟合最直接的办法是增大数据集，用更多样本去约束模型的自由度；此外，深度学习领域还发展出了 dropout、数据归一化、惩罚项（正则化）、权重衰减等技术来控制模型的有效复杂度，这些会在后续章节展开．

为了衡量模型到底是在“记住训练数据”还是“学到规律”，需要另外引入来自同一分布的测试集：
$$
\begin{align}
\mathcal{D}_{\text{train}} = \{(x_i, y_i) \sim \mathbb{P}\}_{i = 1}^{M}, \qquad \mathcal{D}_{\text{test}} = \{(x_i, y_i) \sim \mathbb{P}\}_{i = M + 1}^{M'}.
\end{align}
$$
模型只使用 $\mathcal{D}_{\text{train}}$ 训练，训练集上计算出的误差称为**训练误差**；模型在未见过的 $\mathcal{D}_{\text{test}}$ 上计算出的误差称为**测试误差**．我们真正希望得到的是测试误差小、即在未见数据上表现良好，这种能力称为**泛化**（generalization）．

与过拟合相对的是**欠拟合**（underfitting）．当模型容量不足、函数表达能力较弱或训练不充分时，模型可能连训练数据中的基本规律都无法刻画，此时训练误差和测试误差通常都会偏高．缓解欠拟合通常需要增大模型容量、引入非线性特征或改进训练过程．

::: example

例如，若真实关系明显是二次的，却只使用线性模型 $\mathfrak{m}(x; \boldsymbol{\theta}) = wx + b$ 去拟合，那么无论怎样调整参数，训练误差都难以降到很低．

:::

上述讨论带来函数类选择上的两难：模型类容量不能太大，否则容易记住训练集里的噪声而损害泛化；也不能太小，否则连训练数据本身都拟合不好．需要在两者之间找到既能拟合训练数据、又能在未见数据上表现良好的范围．

综合 1.2.3 与 1.2.4 的讨论，当我们面对具体问题、建立模型时本质上要回答以下五个核心疑问：

1. 选择什么样的参数空间 $\boldsymbol{\Theta}$，即选择什么类型的模型 $\mathfrak{m}(\boldsymbol{x}; \boldsymbol{\theta})$？
2. 如何选择合适的损失函数 $\lambda_{(\boldsymbol{x}, \boldsymbol{y})}(\boldsymbol{\theta})$？
3. 确定参数空间和损失函数后，如何求解这个最小化问题，得到最优参数 $\boldsymbol{\theta}^*$？
4. 如果参数空间的维数或样本数 $M$ 非常大，或者可用样本数 $M$ 不够大，该怎么办？
5. 如何判断构造出的模型在来自同类问题的未见数据上是否表现良好？

### 1.2.5 “偏差-方差”权衡

这一小节我们来深入理解过拟合与欠拟合以及泛化的问题．设数据 $\mathcal{D}$ 来自对特征-标签随机变量 $(X, Y) \sim \mathbb{P}$ 的采样．在标准回归设定下，我们通过最小化真实标签与预测标签之间的平均平方误差来选择参数：
$$
\begin{align}
\min \mathbb{E} \left[ (Y - \mathfrak{m}(X; \boldsymbol{\theta}))^2 \right].
\end{align}
$$
::: lemma 1

对任意有界可测函数 $G(\cdot)$，成立：
$$
\mathbb{E}[(Y - \mathbb{E}[Y | X]) G(X)] = 0.
$$
:::

::: proof

由期望的塔性质，得：
$$
\begin{align}
\mathbb{E}[(Y - \mathbb{E}[Y | X]) G(X)] &= \mathbb{E} \Big[ \mathbb{E} \big[ (Y - \mathbb{E}[Y | X]) G(X) \mid X \big] \Big] \nonumber \\
&= \mathbb{E} \Big[ \mathbb{E} \big[ (Y - \mathbb{E}[Y | X]) \mid X \big] G(X) \Big] \nonumber \\
&= \mathbb{E} \Big[ \big( \mathbb{E}[Y | X] - \mathbb{E}[Y | X] \big) G(X) \Big] \nonumber \\
&= \mathbb{E}[0 \cdot G(X)] = 0. \space \square
\end{align}
$$
:::

::: proposition 2

不考虑参数 $\boldsymbol{\theta}$ 的限制，使得 $\mathbb{E} \left[ (Y - \mathfrak{m}(X))^2 \right]$ 最小的理论解是 $\mathfrak{m}_{\text{opt}}(X) = \mathbb{E}[Y | X]$．

:::

::: proof

由期望的线性性，得：
$$
\begin{align}
\mathbb{E} \left[ (Y - \mathfrak{m}(X))^2 \right] &= \mathbb{E} \left\{ [(Y - \mathfrak{m}_{\text{opt}}(X)) + (\mathfrak{m}_{\text{opt}}(X) - \mathfrak{m}(X))]^2 \right\} \nonumber \\
&= \mathbb{E} \left[ (Y - \mathfrak{m}_{\text{opt}}(X))^2 \right] + \mathbb{E} \left[ (\mathfrak{m}_{\text{opt}}(X) - \mathfrak{m}(X))^2 \right] + 2\mathbb{E} \left[ (Y - \mathfrak{m}_{\text{opt}}(X)) \cdot (\mathfrak{m}_{\text{opt}}(X) - \mathfrak{m}(X)) \right].
\end{align}
$$
由于 $\mathfrak{m}_{\text{opt}}(X) - \mathfrak{m}(X)$ 是关于 $X$ 的可测函数（假设有界），依引理，得：
$$
\begin{align}
\mathbb{E} \left[ (Y - \mathfrak{m}(X))^2 \right] = \mathbb{E} \left[ (Y - \mathfrak{m}_{\text{opt}}(X))^2 \right] + \mathbb{E} \left[ (\mathfrak{m}_{\text{opt}}(X) - \mathfrak{m}(X))^2 \right].
\end{align}
$$
其中等式右侧第一项是常数；右侧第二项非负，且其等于零当且仅当 $\mathfrak{m}(X) = \mathfrak{m}_{\text{opt}}(X) = \mathbb{E}[Y | X]$ 几乎处处成立． $\square$

:::

参数化模型类 $\{\mathfrak{m}(\cdot; \boldsymbol{\theta})\}_{\boldsymbol{\theta} \in \boldsymbol{\Theta}}$ 只是全部可测映射的一个子集，所以参数化模型通常无法完全达到 $\mathfrak{m}_{\text{opt}}(\cdot)$．因此，我们需要考虑参数的限制，使用与上文相似的方法，得到实际上的平均平方误差为：
$$
\begin{align}
\mathbb{E} \left[ (Y - \mathfrak{m}(X; \boldsymbol{\theta}^*))^2 \right] = \mathbb{E} \left[ (Y - \mathfrak{m}_{\text{opt}}(X))^2 \right] + \mathbb{E} \left[ (\mathfrak{m}_{\text{opt}}(X) - \mathfrak{m}(X; \boldsymbol{\theta}^*))^2 \right].
\end{align}
$$
由于最优参数 $\boldsymbol{\theta}^*$ 是在训练集 $\mathcal{D}$ 上训练得到的，会随训练集的随机抽样变化而变化，因此对固定输入 $X$ 而言，预测值 $\mathfrak{m}(X; \boldsymbol{\theta}^*)$ 也是一个随机变量；记对随机训练集 $\mathcal{D}$ 求期望的算子为 $\mathbb{E}_{\mathcal{D}}$（例如，$\mathbb{E}_{\mathcal{D}}[\mathfrak{m}(X; \boldsymbol{\theta}^*)]$ 表示在给定输入 $X$ 的条件下，把所有可能抽到的随机训练集 $\mathcal{D}$ 各自训练出的模型预测值 $\mathfrak{m}(X; \boldsymbol{\theta}^*)$ 对 $\mathcal{D}$ 取平均）．我们对右侧第二项进行进一步拆解：
$$
\begin{align}
\mathbb{E} \left[ (\mathfrak{m}_{\text{opt}}(X) - \mathfrak{m}(X; \boldsymbol{\theta}^*))^2 \right] &= \mathbb{E} \left\{ [(\mathfrak{m}_{\text{opt}}(X) - \mathbb{E}_{\mathcal{D}}[\mathfrak{m}(X; \boldsymbol{\theta}^*)]) + (\mathbb{E}_{\mathcal{D}}[\mathfrak{m}(X; \boldsymbol{\theta}^*)] - \mathfrak{m}(X; \boldsymbol{\theta}^*))]^2 \right\} \nonumber \\
&= \mathbb{E} \left[ (\mathfrak{m}_{\text{opt}}(X) - \mathbb{E}_{\mathcal{D}}[\mathfrak{m}(X; \boldsymbol{\theta}^*)])^2 \right] + \mathbb{E} \left[ (\mathbb{E}_{\mathcal{D}}[\mathfrak{m}(X; \boldsymbol{\theta}^*)] - \mathfrak{m}(X; \boldsymbol{\theta}^*))^2 \right] + \nonumber \\
&\qquad 2\mathbb{E} \left[ (\mathfrak{m}_{\text{opt}}(X) - \mathbb{E}_{\mathcal{D}}[\mathfrak{m}(X; \boldsymbol{\theta}^*)]) \cdot (\mathbb{E}_{\mathcal{D}}[\mathfrak{m}(X; \boldsymbol{\theta}^*)] - \mathfrak{m}(X; \boldsymbol{\theta}^*)) \right].
\end{align}
$$
考察交叉项：
$$
\begin{align}
&\mathbb{E} \left[ (\mathfrak{m}_{\text{opt}}(X) - \mathbb{E}_{\mathcal{D}}[\mathfrak{m}(X; \boldsymbol{\theta}^*)]) \cdot (\mathbb{E}_{\mathcal{D}}[\mathfrak{m}(X; \boldsymbol{\theta}^*)] - \mathfrak{m}(X; \boldsymbol{\theta}^*)) \right] \nonumber \\
= &\mathbb{E} \Big[ \mathbb{E} \Big[ (\mathfrak{m}_{\text{opt}}(X) - \mathbb{E}_{\mathcal{D}}[\mathfrak{m}(X; \boldsymbol{\theta}^*)]) \cdot (\mathbb{E}_{\mathcal{D}}[\mathfrak{m}(X; \boldsymbol{\theta}^*)] - \mathfrak{m}(X; \boldsymbol{\theta}^*)) \;\Big\vert{}\; X \Big] \Big] \nonumber \\
= &\mathbb{E} \Big[ (\mathfrak{m}_{\text{opt}}(X) - \mathbb{E}_{\mathcal{D}}[\mathfrak{m}(X; \boldsymbol{\theta}^*)]) \cdot \mathbb{E} \Big[ \mathbb{E}_{\mathcal{D}}[\mathfrak{m}(X; \boldsymbol{\theta}^*)] - \mathfrak{m}(X; \boldsymbol{\theta}^*) \;\Big\vert{}\; X \Big] \Big] \nonumber \\
= &\mathbb{E} \Big[ (\mathfrak{m}_{\text{opt}}(X) - \mathbb{E}_{\mathcal{D}}[\mathfrak{m}(X; \boldsymbol{\theta}^*)]) \cdot \mathbb{E}_{\mathcal{D}} \Big[ \mathbb{E}_{\mathcal{D}}[\mathfrak{m}(X; \boldsymbol{\theta}^*)] - \mathfrak{m}(X; \boldsymbol{\theta}^*) \Big] \Big] \nonumber \\
= &\mathbb{E} \Big[ (\mathfrak{m}_{\text{opt}}(X) - \mathbb{E}_{\mathcal{D}}[\mathfrak{m}(X; \boldsymbol{\theta}^*)]) \cdot \Big( \mathbb{E}_{\mathcal{D}} \big[ \mathbb{E}_{\mathcal{D}}[\mathfrak{m}(X; \boldsymbol{\theta}^*)] \big] - \mathbb{E}_{\mathcal{D}}[\mathfrak{m}(X; \boldsymbol{\theta}^*)] \Big) \Big] \nonumber \\
= &\mathbb{E} \Big[ (\mathfrak{m}_{\text{opt}}(X) - \mathbb{E}_{\mathcal{D}}[\mathfrak{m}(X; \boldsymbol{\theta}^*)]) \cdot \Big( \mathbb{E}_{\mathcal{D}}[\mathfrak{m}(X; \boldsymbol{\theta}^*)] - \mathbb{E}_{\mathcal{D}}[\mathfrak{m}(X; \boldsymbol{\theta}^*)] \Big) \Big] \nonumber \\
= &\mathbb{E} \Big[ (\mathfrak{m}_{\text{opt}}(X) - \mathbb{E}_{\mathcal{D}}[\mathfrak{m}(X; \boldsymbol{\theta}^*)]) \cdot 0 \Big] \nonumber \\
= &0.
\end{align}
$$
故交叉项消失，得到最终分解式：
$$
\begin{align}
\mathbb{E} \left[ (Y - \mathfrak{m}(X; \boldsymbol{\theta}^*))^2 \right]
&= \mathbb{E} \left[ (Y - \mathfrak{m}_{\text{opt}}(X))^2 \right] + \nonumber \\
&\qquad \mathbb{E} \left[ (\mathfrak{m}_{\text{opt}}(X) - \mathbb{E}_{\mathcal{D}}[\mathfrak{m}(X; \boldsymbol{\theta}^*)])^2 \right] + \nonumber \\
&\qquad \mathbb{E} \left[ (\mathbb{E}_{\mathcal{D}}[\mathfrak{m}(X; \boldsymbol{\theta}^*)] - \mathfrak{m}(X; \boldsymbol{\theta}^*))^2 \right] \nonumber \\
&= \text{Bayes error} + \mathbb{E}\left[ \text{bias}^2 + \text{variance} \right].
\end{align}
$$
等式右侧的三项各有清楚的含义：

1. **贝叶斯误差**（Bayes error）：$\mathbb{E}[(Y - \mathfrak{m}_{\text{opt}}(X))^2]$，常数，来源于数据本身的噪声．即使我们完全知道真实的条件期望 $\mathfrak{m}_{\text{opt}}$，这部分误差也无法消除；
2. **偏差**（bias）：衡量参数化模型类所能达到的平均预测与真实最优预测 $\mathfrak{m}_{\text{opt}}$ 之间的距离．模型太简单、表达能力不足时，偏差通常较大，对应欠拟合；
3. **方差**（variance）：衡量拟合模型对具体训练集 $\mathcal{D}$ 的敏感程度．换一批训练样本，预测结果波动越大，方差越大；模型过于复杂、数据又太少时，方差通常很大，对应过拟合．

经典统计学习给出了一个直观的权衡图景：当模型容量不足时，模型难以充分刻画数据中的规律，通常表现为高偏差、低方差；随着模型复杂度增加，它与理论最优预测的距离逐步缩小，偏差通常下降，但在样本有限的情况下，模型更容易过度贴合训练样本中的随机噪声，导致方差上升．因此，在传统视角下，总误差随模型复杂度先降后升，呈现一条 U 形曲线，其最低点对应所谓的“最优模型复杂度”．

![U 形曲线](src/fig_001.png)

然而，现代深度学习的经验现象并不总是遵循这一 U 形规律．当模型复杂度继续攀升，越过某个临界阈值、参数规模远超样本量甚至足以零误差插值训练集时，测试误差往往不会如经典预期那样持续恶化，而是在跨过峰值后再次回落，形成所谓的**双下降**（double descent）．整个过程可分为两个阶段：

1. 左侧是欠参数化的经典区间，测试误差随模型容量增大先下降后上升；
2. 在插值阈值附近达到峰值后，进入右侧的过参数化区间，模型即便能够完全拟合训练集，测试误差依然可能进一步降低．

![双下降](src/fig_002.png)

这一现象表明，过参数化模型在合适的网络架构、优化算法（如随机梯度下降）与数据分布配合下，仍能取得良好的泛化性能；同时也说明，仅靠参数数量与样本数量的简单对比，无法完整解释深度学习的泛化机制．过参数化模型为何能够在一定条件下收敛到泛化良好的解，以及结构偏置与优化动力学在其中扮演的角色，仍是亟待从理论上深入刻画的核心问题．

### 1.2.6 表示学习、学习范式与应用形态

在前面几小节中，我们从函数复合、经验损失、回归与分类，一直讨论到过拟合、欠拟合与“偏差-方差”权衡．把这些线索合在一起看，深度学习之所以能在许多复杂任务上取得突破，既得益于其内部形成的特征变换机制，也离不开多种学习范式与具体应用场景的支撑．

**表示学习**（representation learning）是理解深层网络作用的一把钥匙．原始输入（例如图像像素、语音波形或文本序列）往往维度高、结构复杂，直接用原始数值做预测十分困难．多层神经网络中的隐藏层并不直接对应最终标签，而是通过逐层变换，把原始输入加工成更具结构性与语义判别力的中间表示．过去需要大量人工经验与领域知识设计的**特征工程**（feature engineering），在很大程度上被这种端到端学得的中间表示所替代．

在训练数据的组织与监督信号来源上，常见做法可以归纳为几种主要的**学习范式**：

- **监督学习**（supervised learning）：训练数据由带有明确标签的样本对组成，模型通过最小化预测与真实标签之间的损失来学习映射关系，前文讨论的回归与分类均属于这一类；
- **无监督学习**（unsupervised learning）：训练数据只有输入而没有显式标签，模型试图从数据分布本身发掘潜在结构、聚类或数据生成模式，例如生成对抗网络（GAN）等方法便着眼于刻画或逼近数据分布；
- **自监督学习**（self-supervised learning）：不依赖人工标注的外部标签，而是直接从输入数据自身构造预测目标与监督信号——例如在序列建模中利用已有上下文预测下一个词或被遮蔽的部分，从而在大规模无标注数据上提取通用表征；
- **强化学习**（reinforcement learning）：智能体通过与环境交互获得奖励或惩罚，并据此调整自身的决策策略，以最大化长期累积奖励．

::: remark

上述学习范式并非严格互斥，例如自监督学习通常也被视为广义无监督学习的一种形式．

:::

在现代实践中，这些范式常常与**迁移学习**（transfer learning）相结合，其中一种典型方式是“**预训练加微调**”（pre-training and fine-tuning）．研究者先在大规模数据上进行预训练，让模型掌握具备广泛适用性的基础特征与规律；随后针对具体下游任务进行微调，从而降低新任务的训练成本并提升泛化表现．在这一背景下，领域逐渐发展出了所谓的**基础模型**（foundation model），即在大规模、多样化的数据上训练，并能够通过微调等方式适配广泛下游任务的模型．

深度学习的应用十分广泛，不同的任务形态与数据结构往往对应着不同的建模侧重与模型架构．随着数据类型和目标任务的差异，模型在特征组织、预测方式与训练目标上各有侧重，从而在各自适用的应用场景中展现出不同的能力分工．

![应用示例（部分图片由 AI 生成）](src/fig_003.png)

回到全局视角来看，深度学习以“多层函数复合 + 数据驱动调参”这一相对统一的框架，容纳了多种任务、范式与应用形态．真实世界的数据虽然往往位于极高维空间中，却常呈现出可被利用的低维结构；然而，模型在多大程度上能逼近目标函数、能否顺利收敛到优良参数，以及在未见样本上究竟能泛化到何种程度，这三个根本问题始终贯穿其中．没有任何单一架构或训练技巧可以保证在一切情形下都自动奏效，这正是深度学习在工程实践之外仍需持续回到数学与统计原理中审视的原因．

## 1.3 深度学习简史

### 1.3.1 神经元抽象与感知机困局

人们普遍认为，深度学习领域以及使用神经网络模型刻画函数关系的相关实践植根于神经科学，始于 McCulloch & Pitts 在 1943 年的工作．该工作受大脑中简单神经元协同完成复杂任务这一原理启发，奠定了现在所谓神经网络模型的基础．

该模型使用 $x_j(t) \in \{0, 1\}$ 表示第 $j$ 个神经元在时刻 $t$ 的状态，其中 $1$ 代表兴奋状态，$0$ 代表静息状态；$\mathcal{E}_i$ 表示神经元 $i$ 的兴奋性输入集合（哪些神经元会促进神经元 $i$ 兴奋）；$\mathcal{I}_i$ 表示神经元 $i$ 的抑制性输入集合（哪些神经元会抑制神经元 $i$ 兴奋）；$\theta_i$ 表示神经元 $i$ 的兴奋阈值．更新规则为：
$$
\begin{align}
x_i(t + 1) = \begin{cases}
1, & \sum\limits_{j \in \mathcal{E}_i} x_j(t) \geq \theta_i \land \sum\limits_{j \in \mathcal{I}_i} x_j(t) = 0,\\
0, &\text{otherwise}.
\end{cases}
\end{align}
$$
该工作仅给出了理论构想与证明，并未涉及连接权重的学习．随后，Rosenblatt 于 1958 年提出了**感知机**（perceptron）模型，用于执行二分类任务．该模型接受输入向量 $\boldsymbol{x} \in \mathbb{R}^d$，输出预测标签 $\widehat{y}$，并与真实分类标签 $y \in \{-1, 1\}$ 做比较．

具体而言，该模型使用参数 $\boldsymbol{w} \in \mathbb{R}^d$，$b \in \mathbb{R}$，构造 $\widehat{y} = \operatorname{sign} \left( \boldsymbol{w}^{\mathrm{T}} \boldsymbol{x} + b \right)$，随后遍历训练集 $\{ (\boldsymbol{x}_i, y_i) \}_{i = 1}^{M}$，若遇到 $\widehat{y}_i \neq y_i$，则更新：
$$
\begin{align}
\boldsymbol{w} \leftarrow \boldsymbol{w} + y_i \boldsymbol{x}_i, \qquad b \leftarrow b + y_i.
\end{align}
$$
在数据理想的情况下，算法保证在有限步内收敛．

> 这里给出更新规则的由来（不妨设 $\boldsymbol{w}^{\mathrm{T}} \boldsymbol{x}_i + b \neq 0$，事实上若该式为 $0$，则认为其可划分为任意一类，不触发更新）：
>
> 定义误差 $L_i(\boldsymbol{w}, b) = \max \{ 0, \space -y_i(\boldsymbol{w}^{\mathrm{T}} \boldsymbol{x}_i + b) \}$，显然 $L_i(\boldsymbol{w}, b) > 0$ 当且仅当 $\widehat{y}_i \neq y_i$，即该样本被错分．计算梯度方向：
> $$
> \begin{align}
> \nabla_{\boldsymbol{w}} L_i = -y_i \boldsymbol{x}_i, \qquad \nabla_{b} L_i = -y_i. \nonumber
> \end{align}
> $$
> 应用梯度下降法，并令步长 $\eta = 1$，则有：
> $$
> \begin{align}
> \boldsymbol{w} \leftarrow \boldsymbol{w} - \nabla_{\boldsymbol{w}} L_i &= \boldsymbol{w} + y_i \boldsymbol{x}_i, \nonumber \\
> b \leftarrow b - \nabla_{b} L_i &= b + y_i. \nonumber
> \end{align}
> $$

感知机模型具有相当大的影响力，特别是因为它能够以类似于人类大脑的方式从数据中学习．但随后 Minsky & Papert 于 1969 年指出：感知机本质是单层网络，决策边界只能是超平面 $\boldsymbol{w}^{\mathrm{T}} \boldsymbol{x} + b = 0$，因此该模型只能处理“线性可分”的问题；他们同时推测这种局限会扩展到多层网络．尽管该推测后来被证明错误，但在当时直接导致了神经网络研究遇冷．

> 称一个样本集是“线性可分”的，若存在超平面 $\boldsymbol{w}^{\mathrm{T}} \boldsymbol{x} + b = 0$ 将其完全分开，直观理解如下图所示：
>
> ![线性可分、线性不可分样本对比](src/fig_004.png)
>
> 左侧的样本可以被一条直线（$2$ 维空间超平面）分开，故是“线性可分”的；右侧的样本显然无法被任何直线分开，故是“线性不可分”的．
>

### 1.3.2 链式法则与可微性革命

尽管 Minsky & Papert 推测单层感知机的局限会扩展到多层网络，但这一推测后来被证明是错误的．突破单层限制的结构性做法，正是在输入层与输出层之间插入一层或多层用于生成中间表示的神经元，也就是隐藏层．

类似单层感知机，记模型的输入向量 $\boldsymbol{x} \in \mathbb{R}^d$，输出预测值 $\widehat{y}$；真实值 $y \in \mathbb{R}$．设多层网络共有 $K$ 层，对 $l = 1, 2, \dots, K$，定义：
$$
\begin{align}
\begin{cases}
\boldsymbol{h}^{(l)} = \boldsymbol{W}^{(l)} \boldsymbol{\alpha}^{(l - 1)} + \boldsymbol{b}^{(l)}, \\
\boldsymbol{\alpha}^{(l)} = \sigma \left( \boldsymbol{h}^{(l)} \right).
\end{cases}
\end{align}
$$
其中 $\boldsymbol{W}^{(l)}$ 和 $\boldsymbol{b}^{(l)}$ 是 $l$ 层的权重与偏置；$\boldsymbol{\alpha}^{(l - 1)}$ 是 $(l - 1)$ 层的输出、$l$ 层的输入，故自然有 $\boldsymbol{\alpha}^{(0)} = \boldsymbol{x}$，$\alpha^{(K)} = \widehat{y}$；$\boldsymbol{h}^{(l)}$ 是 $l$ 层的隐藏状态，经非线性函数 $\sigma(\cdot)$ 激活后输出 $\boldsymbol{\alpha}^{(l)}$，故 $\sigma(\cdot)$ 亦称激活函数．

1986 年，Rumelhart、Hinton 与 Williams 通过推广**反向传播算法**（backpropagation），为多层神经网络的训练提供了有效方法．该算法的数学基础是微积分中的链式法则．设 $\sigma(\cdot)$ 可微，可以得到损失 $\lambda$ 关于各个参数的偏导数：
$$
\begin{align}
\boldsymbol{\delta}^{(l)} = \nabla_{\boldsymbol{h}^{(l)}} \lambda = \dfrac{\partial \lambda}{\partial \boldsymbol{h}^{(l)}} &= \dfrac{\partial \lambda}{\partial \boldsymbol{\alpha}^{(l)}} \cdot \dfrac{\partial \boldsymbol{\alpha}^{(l)}}{\partial \boldsymbol{h}^{(l)}} \\
&= \begin{cases}
\nabla_{\widehat{y}} \lambda \cdot \sigma'(\boldsymbol{h}^{(K)}), & l = K, \\
\left[ \left( \boldsymbol{W}^{(l + 1)} \right)^{\mathrm{T}} \boldsymbol{\delta}^{(l + 1)} \right] \odot \sigma'(\boldsymbol{h}^{(l)}), & l = 1, 2, \dots, K - 1.
\end{cases}
\end{align}
$$
以及：
$$
\begin{align}
\begin{cases}
\nabla_{\boldsymbol{W}^{(l)}} \lambda = \dfrac{\partial \lambda}{\partial \boldsymbol{W}^{(l)}} = \dfrac{\partial \lambda}{\partial \boldsymbol{h}^{(l)}} \cdot \dfrac{\partial \boldsymbol{h}^{(l)}}{\partial \boldsymbol{W}^{(l)}} = \boldsymbol{\delta}^{(l)} (\boldsymbol{\alpha}^{(l - 1)})^{\mathrm{T}}, \\
\nabla_{\boldsymbol{b}^{(l)}} \lambda = \dfrac{\partial \lambda}{\partial \boldsymbol{b}^{(l)}} = \dfrac{\partial \lambda}{\partial \boldsymbol{h}^{(l)}} \cdot \dfrac{\partial \boldsymbol{h}^{(l)}}{\partial \boldsymbol{b}^{(l)}} = \boldsymbol{\delta}^{(l)},
\end{cases} \qquad l = 1, 2, \dots, K.
\end{align}
$$
于是更新规则可进一步推广为：
$$
\begin{align}
\boldsymbol{W}^{(l)} \leftarrow \boldsymbol{W}^{(l)} - \eta \cdot \nabla_{\boldsymbol{W}^{(l)}} \lambda &= \boldsymbol{W}^{(l)} - \eta \cdot \boldsymbol{\delta}^{(l)} (\boldsymbol{\alpha}^{(l - 1)})^{\mathrm{T}}, \nonumber \\
\boldsymbol{b}^{(l)} \leftarrow \boldsymbol{b}^{(l)} - \eta \cdot \nabla_{\boldsymbol{b}^{(l)}} \lambda &= \boldsymbol{b}^{(l)} - \eta \cdot \boldsymbol{\delta}^{(l)}. \nonumber
\end{align}
$$
最后，需要补充关于激活函数 $\sigma(\cdot)$ 的选择．单层感知机中，$\operatorname{sign}(\cdot)$ 相当于激活函数，尽管其几乎处处可微，但导数几乎处处为 $0$．因此，选取一个既可微又有合理导数的激活函数尤为重要．一般地，人们常选择以下激活函数：

![两种激活函数及其导数图像](src/fig_005.png)

1. **Sigmoid 函数**：$S(x) = \dfrac{1}{1 + e^{-x}}$，其图像关于点 $(0, \frac{1}{2})$ 中心对称；
2. **双曲正切函数**：$\tanh(x) = \dfrac{\mathrm{e}^{x} - \mathrm{e}^{-x}}{\mathrm{e}^{x} + \mathrm{e}^{-x}} = 2S(2x) - 1$，其图像关于原点 $(0, 0)$ 中心对称．

函数图像如上图所示．两种激活函数处处可微，且导数处处不为 $0$，弥补了 $\operatorname{sign}$ 的缺点，为模型的可训练性提供了保障．

### 1.3.3 算力扩张与深层复兴

从上文公式可见，反向传播依赖局部导数与权重矩阵逐层连乘．而 Sigmoid 与双曲正切在输入绝对值较大时进入饱和区，导数趋近于零；随着网络层数增加，梯度容易呈指数级衰减，使靠近输入端的网络层难以得到有效训练．此外，受限于算力与数据规模，深层网络难以稳定地从原始输入中自动学习有效表征，真实应用仍依赖人工特征提取和定制化预处理．2000 年前后，由于具备全面的数学理论基础，且在中小规模数据上稳健、调参简单，支持向量机、核方法与高斯过程成为主流，神经网络研究再次遇冷．

转折来自算力、数据和网络结构的共同变化．**图形处理器**（GPU）原本用于图形渲染和矩阵计算，其并行架构正好适配神经网络逐层的矩阵运算；ImageNet 等大规模标注数据集也在这时兴起，深层训练所需的算力与样本逐渐齐备．

在此基础上，**卷积神经网络**（CNN）通过局部连接和权重共享，使同一组参数能够提取图像不同位置的局部特征，不再完全依赖人工特征．同时，修正线性单元（ReLU）等非饱和激活函数的应用缓解了梯度消失问题．2012 年，Krizhevsky、Sutskever 与 Hinton 利用 GPU 成功训练了深层卷积网络（AlexNet），并在 ImageNet 图像识别竞赛中取得突破性成绩，神经网络由此重新成为主流研究方向，深度学习进入快速发展期．

![ImageNet 数据集](src/fig_006.png)

然而冲突并未被完全解决．网络继续加深时，梯度衰减依然存在，数百层网络仍难以直接训练；语音、文本等序列数据缺少类似图像平移不变性的结构先验；参数规模膨胀至百万乃至十亿级时，又放大了优化难度、过拟合风险与多 GPU 通信瓶颈……这些矛盾并未让神经网络发展再度遇冷，而是在随后几年里陆续得到针对性缓解．

### 1.3.4 结构先验与大模型时代

针对上一小节末尾留下的矛盾，随后几年的进展主要集中在两件事上：改写结构先验，以及扩大训练规模．

在结构先验方面，为缓解深层网络梯度衰减问题，He 等人于 2015 年提出了**残差连接**．其核心思想是不再让某一层直接学习映射目标 $\boldsymbol{y} = H(\boldsymbol{x}; \boldsymbol{W}, \boldsymbol{b})$，而是学习对 $\boldsymbol{x}$ 的修正（在输入与输出维度相同的情况下），即：
$$
\begin{align}
\boldsymbol{y} = \boldsymbol{x} + \widetilde{H}(\boldsymbol{x}; \boldsymbol{W}, \boldsymbol{b}).
\end{align}
$$
这样做有两方面好处：

1. $\dfrac{\partial \boldsymbol{y}}{\partial \boldsymbol{x}} = \boldsymbol{I} + \dfrac{\partial \widetilde{H}}{\partial \boldsymbol{x}}$，恒等项 $\boldsymbol{I}$ 保证了在 $\dfrac{\partial \widetilde{H}}{\partial \boldsymbol{x}}$ 接近零的时候，梯度也能顺利传播；
2. 如果输入已经足够接近目标表示，无需进行进一步变换，残差块只需学习一个接近零的映射，这比直接学习恒等映射更容易．

针对序列数据处理，早在 20 世纪 80、90 年代，人们便发展出了**循环神经网络**（RNN）．该网络沿时间步递推，把此前各时刻的历史信息压缩进隐藏状态 $\boldsymbol{h}_t$，再结合当前输入 $\boldsymbol{x}_t$ 计算当前输出：
$$
\begin{align}
\boldsymbol{h}_t = \sigma \left( \boldsymbol{Wh}_{t - 1} + \boldsymbol{Ux}_t + \boldsymbol{b} \right), \qquad \widehat{\boldsymbol{y}}_t = \phi(\boldsymbol{Vh}_t + \boldsymbol{c}).
\end{align}
$$
其中 $\boldsymbol{W}, \boldsymbol{U}, \boldsymbol{V}$ 为权重矩阵，$\boldsymbol{b}, \boldsymbol{c}$ 为偏置，$\phi(\cdot)$ 为输出层变换．该结构将时间上的因果性直接写入模型：当前输出只依赖当前及过去的输入，不依赖未来．但历史信息必须沿时间步逐个传递并压缩进固定维度的隐藏状态，难以并行，且长程依赖也容易在复合与连乘中衰减．

为缓解 RNN 的困难，**注意力机制**直接计算序列中不同位置之间的关联权重，再与前馈神经网络组合成 Transformer 架构（Vaswani 等人，2017），成为机器翻译和大语言模型的骨干．

![RNN 与 注意力机制对比](src/fig_007.svg)

在训练规模方面，自动微分工具实现了反向传播过程中梯度的自动计算，研究者不再需要手工推导复杂的反向传播公式；开源框架（如 PyTorch、TensorFlow 等）进一步降低了试验成本．部分大模型的训练在包含数千块 GPU 的集群上完成，模型参数量从百万级扩展到数十亿乃至万亿级．预训练加微调的模式更让同一个大模型适配多种下游任务，形成所谓基础模型，应用也从图像、语音和文本扩展到高维偏微分方程、生物、医学和金融等领域．

不过，这些进展主要解决的是工程上的训练和算力瓶颈，逼近、优化与泛化之间的根本问题并没有消失．真实世界的数据虽然具有高维的表示形式，却往往蕴含着可被利用的低维结构；数据有限时，能拟合训练集的模型有很多，最终选出的模型为什么能在新数据上奏效，仍缺少充分的理论说明．深度网络中的泛化与过拟合控制、超参数选择、非凸优化的全局收敛、大模型行为边界……这些问题仍缺乏系统而普适的理论解释．解答这些问题的钥匙，也许要到数学的世界中寻找．