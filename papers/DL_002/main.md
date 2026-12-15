# 卷积神经网络（二）：LeNet 模型

## 1. LeNet 介绍

LeNet 是第一个真正意义上的卷积神经网络，由 Yann LeCun 领衔于 1989 年首次提出. 在此之前，传统神经网络处理图像数据时面临两大核心难题：

1. 模型直接将图像展平为向量输入全连接层，会导致参数规模爆炸，例如处理 $28 \times 28$ 手写数字图像时，仅第一层隐藏层就需数十万参数，极易引发过拟合；
2. 模型因缺乏对图像空间结构的利用而无法有效捕捉边缘、纹理等局部特征与全局信息的关联.

LeNet 通过“卷积提取局部特征—池化压缩维度—全连接整合全局”的分层架构，成功解决了上述问题，实现了图像特征的高效学习与参数规模的有效控制. 该系列模型历经 5 次迭代（LeNet-1 至 LeNet-5），其中 1998 年发表的 LeNet-5 作为成熟版本，不仅确立了“卷积层 + 池化层 + 全连接层”这一基本范式，更在 MNIST 手写数字识别任务中达到了工业级精度——在包含 $60000$ 张训练图与 $10000$ 张测试图的数据集上，准确率突破 $98\%$，成为当时的领域标杆. 此外，这一成果亦成功应用于实际场景：LeNet-5 曾被部署于美国银行的支票手写体识别系统，替代传统人工流程后，识别效率提升 $3$ 倍以上，误识率则被控制在 $0.1\%$ 以下，充分验证了深度学习在金融实践中的价值.

相较于同期依赖手工特征的方法（如 SVM、决策树），LeNet 的核心优势在于实现了“端到端学习”：无需人工设计特征，模型可直接从数据中自动学习从像素到语义的映射关系. 这一方式降低了对领域知识的依赖，并赋予模型更强的泛化能力，使其在不同书写风格与扫描质量下仍能保持稳定性能. 作为卷积神经网络的奠基之作，LeNet-5 所确立的"卷积—池化"核心逻辑，为后续 AlexNet、VGG、ResNet 等模型奠定了坚实基础.

## 2. LeNet 的基本结构

LeNet 共有 $8$ 层，其中包括 $1$ 个输入层、$3$ 个卷积层、$2$ 个平均池化层、$1$ 个全连接层和 $1$ 个输出层，其具体架构如下图所示：

![LeNet 基本架构](src/1.png)

这里额外补充激活函数的选择：在 LeNet 提出时，其使用的是传统的 $\mathrm{sigmoid}( \cdot )$ 函数，此时 $\mathrm{ReLU}(\cdot)$ 函数尚未被提出. 以下我们使用 $\sigma(\cdot)$ 表示激活函数.

### 2.1 输入层：I 层

首先，LeNet 的输入层 I 接受一个 $32 \times 32$ 的矩阵（图像）. 事实上，它是由一个 $28 \times 28$ 的图像进行零填充操作得到的. 为了方便，我们用 $\boldsymbol{X}$ 表示 LeNet 的一个 $32 \times 32$ 的输入. 如图所示分别为 MNIST 数据集和 MNIST-Fashion 数据集的图像.

![MNIST 和 MNIST-Fashion](src/2.png)

### 2.2 第一个卷积层：C1 层

C1 层是第一个卷积层，包含 $6$ 个 $5 \times 5$ 的卷积核 $\boldsymbol{W}_{1, \alpha} \in \mathbb{R}^{5 \times 5}$. C1 层接受输入层 I 提供的 $32 \times 32$ 的图像，该图像与每个卷积核进行内卷积运算并添加偏置参数 $b_{1, \alpha} \in \mathbb{R}$，经激活函数 $\sigma(\cdot)$ 激活后输出 $6$ 个 $28 \times 28$ 的特征图. 用 $\boldsymbol{\mathcal{H}}_1$ 表示该卷积层，则：
$$
\begin{equation}
\boldsymbol{\mathcal{H}}_1 = [\boldsymbol{H}_{1, \alpha}], \space \boldsymbol{H}_{1, \alpha} = \sigma(\boldsymbol{X} \overset{\smile}{\ast} \boldsymbol{W}_{1, \alpha} + b_{1, \alpha}) \space (\alpha \in A),
\end{equation}
$$
其中 $A = \{1, \space 2, \space \dots, \space 6\}$. 可以发现，C1 层中一共包含 $(5 \times 5 + 1) \times 6 = 156$ 个参数及 $156 \times 28 \times 28 = 122304$ 个连接.

![从输入层 I 到 C1](src/3.png)

### 2.3 第二个池化层：S2 层

S2 层是平均池化层，采用 $2 \times 2$ 的池化窗口，将 C1 输出的每个 $28 \times 28$ 矩阵转换为 $14 \times 14$ 的矩阵. 用 $\boldsymbol{\mathcal{H}}_2$ 表示该池化层，则：
$$
\begin{equation}
\boldsymbol{\mathcal{H}}_2 = [\boldsymbol{H}_{2, \alpha}], \space \boldsymbol{H}_{2, \alpha} = a_{2, \alpha} \cdot \mathrm{avgdown}_{\lambda_2, \tau_2} (\boldsymbol{H}_{1, \alpha}) + b_{2, \alpha} \space (\alpha \in A),
\end{equation}
$$
其中 $\lambda_2 = \tau_2 = 2$，$A$ 与 C1 中的 $A$ 相同. 值得指出的是，LeNet 的池化层并非现代卷积神经网络中常用的池化层，而是包含一个权值参数 $a_{2, \alpha}$ 和一个偏置参数 $b_{2, \alpha}$ 的“子采样层”（论文中称为 Subsampling Layer）. 故 S2 层一共包含 $2 \times 6 = 12$ 个参数及 $(2 \times 2 + 1) \times (14 \times 14) \times 6 = 5880$ 个连接.

![从 C1 到池化层 S2](src/4.png)

### 2.4 第二个卷积层：C3 层

C3 层是第二个卷积层，包含 $16$ 个 $5 \times 5$ 复合卷积核，每个复合卷积核包含 $6$ 个卷积核，记为 $\boldsymbol{\mathcal{W}}_{\beta} = [\boldsymbol{W}_{2, \alpha \rightarrow 3, \beta}] \space (\alpha \in A, \space \beta \in B)$. C3 层接受 S2 层提供的 $6$ 个 $14 \times 14$ 的特征图，对于第 $\beta$ 个复合卷积核，将每个 $\boldsymbol{H}_{2, \alpha}$ 与 $\boldsymbol{W}_{2, \alpha \rightarrow 3, \beta}$ 进行内卷积操作并加和，再加上偏置参数 $b_{3, \beta} \in \mathbb{R}$，从而通过激活函数 $\sigma(\cdot)$ 输出 $16$ 个 $10 \times 10$ 的特征图，形式上记为：
$$
\begin{equation}
\boldsymbol{\mathcal{H}}_3 = [\boldsymbol{H}_{3, \beta}], \space \boldsymbol{H}_{3, \beta} = \sigma \left( \sum\limits_{\alpha \in A} \boldsymbol{H}_{2, \alpha} \overset{\smile}{\ast} \boldsymbol{W}_{2, \alpha \rightarrow 3, \beta} + b_{3, \beta} \right) \space (\beta \in B),
\end{equation}
$$
其中 $B = \{1, \space 2, \space \dots, \space 16\}$. 事实上，C3 层采用了稀疏的设计思想，即：并非每个复合卷积核都包含全部 $6$ 个卷积核. 形式上，我们仍以 $\boldsymbol{\mathcal{W}}_{\beta} = [\boldsymbol{W}_{2, \alpha \rightarrow 3, \beta}] \space (\alpha \in A, \space \beta \in B)$ 来表示每个复合卷积核，只需注意当某个卷积核 $\boldsymbol{W}_{2, \alpha \rightarrow 3, \beta}$ 不存在时，则记 $\boldsymbol{W}_{2, \alpha \rightarrow 3, \beta} = \boldsymbol{0}$，这表明其不是可学习的参数. 每个复合卷积核所含的（可学习）卷积核如下表所示：

| $\alpha \textbackslash \beta$ | $1$          | $2$          | $3$          | $4$          | $5$          | $6$          | $7$          | $8$          | $9$          | $10$         | $11$         | $12$         | $13$         | $14$         | $15$         | $16$         |
| ----------------------------- | ------------ | ------------ | ------------ | ------------ | ------------ | ------------ | ------------ | ------------ | ------------ | ------------ | ------------ | ------------ | ------------ | ------------ | ------------ | ------------ |
| $1$                           | $\checkmark$ |              |              |              | $\checkmark$ | $\checkmark$ | $\checkmark$ |              |              | $\checkmark$ | $\checkmark$ | $\checkmark$ | $\checkmark$ |              | $\checkmark$ | $\checkmark$ |
| $2$                           | $\checkmark$ | $\checkmark$ |              |              |              | $\checkmark$ | $\checkmark$ | $\checkmark$ |              |              | $\checkmark$ | $\checkmark$ | $\checkmark$ | $\checkmark$ |              | $\checkmark$ |
| $3$                           | $\checkmark$ | $\checkmark$ | $\checkmark$ |              |              |              | $\checkmark$ | $\checkmark$ | $\checkmark$ |              |              | $\checkmark$ |              | $\checkmark$ | $\checkmark$ | $\checkmark$ |
| $4$                           |              | $\checkmark$ | $\checkmark$ | $\checkmark$ |              |              | $\checkmark$ | $\checkmark$ | $\checkmark$ | $\checkmark$ |              |              | $\checkmark$ |              | $\checkmark$ | $\checkmark$ |
| $5$                           |              |              | $\checkmark$ | $\checkmark$ | $\checkmark$ |              |              | $\checkmark$ | $\checkmark$ | $\checkmark$ | $\checkmark$ |              | $\checkmark$ | $\checkmark$ |              | $\checkmark$ |
| $6$                           |              |              |              | $\checkmark$ | $\checkmark$ | $\checkmark$ |              |              | $\checkmark$ | $\checkmark$ | $\checkmark$ | $\checkmark$ |              | $\checkmark$ | $\checkmark$ | $\checkmark$ |

在上表中，对于每对 $(\alpha, \space \beta)$，若使用 $\checkmark$ 进行标记，则表明 $\boldsymbol{W}_{2, \alpha \rightarrow 3, \beta}$ 存在，即：第 $\alpha$ 个复合卷积核与第 $\beta$ 个特征图进行连接. 例如，对于 $\beta = 11$，$\boldsymbol{W}_{2, 1 \rightarrow 3, \beta}, \space \boldsymbol{W}_{2, 2 \rightarrow 3, \beta}, \space \boldsymbol{W}_{2, 5 \rightarrow 3, \beta}, \space \boldsymbol{W}_{2, 6 \rightarrow 3, \beta}$ 存在且是可学习参数，而 $\boldsymbol{W}_{2, 3 \rightarrow 3, \beta} = \boldsymbol{W}_{2, 4 \rightarrow 3, \beta} = \boldsymbol{0}$ 是不可学习的参数. 容易计算：

1. 当 $\beta = 1, \space 2, \space \dots, \space 6$ 时，复合卷积核 $\boldsymbol{H}_{3, \beta}$ 包含 $3$ 个卷积核，每个复合卷积核包含 $(5 \times 5) \times 3 + 1 = 76$ 个参数；
2. 当 $\beta = 7, \space 8, \space \dots, \space 15$ 时，复合卷积核 $\boldsymbol{H}_{3, \beta}$ 包含 $4$ 个卷积核，每个复合卷积核包含 $(5 \times 5) \times 4 + 1 = 101$ 个参数；
3. 当 $\beta = 16$ 时，复合卷积核 $\boldsymbol{H}_{3, \beta}$ 包含 $6$ 个卷积核，每个复合卷积核包含 $(5 \times 5) \times 6 + 1 = 151$ 个参数.

于是整个 C3 层包含 $76 \times 6 + 101 \times 9 + 151 \times 1 = 1516$ 个参数，共计 $1516 \times 10 \times 10 = 151600$ 个连接.

![卷积层 C3 层的稀疏连接](src/5.png)

### 2.5 第二个池化层：S4

S4 层是第二个池化层，同样采用 $2 \times 2$ 池化窗口，将 C3 输出的每个 $10 \times 10$ 矩阵转换为 $5 \times 5$ 的矩阵. 用 $\boldsymbol{\mathcal{H}}_4$ 表示该池化层，则：
$$
\begin{equation}
\boldsymbol{\mathcal{H}}_4 = [\boldsymbol{H}_{4, \beta}], \space \boldsymbol{H}_{4, \beta} = a_{4, \beta} \cdot \mathrm{avgdown}_{\lambda_4, \tau_4} (\boldsymbol{H}_{3, \beta}) + b_{4, \beta} \space (\beta\in B)
\end{equation}
$$
其中 $\lambda_4 = \tau_4 = 2$，$B$ 与 C3 中的 $B$ 相同. 容易计算，S2 层一共包含 $2 \times 16 = 32$ 个参数及 $(2 \times 2 + 1) \times (5 \times 5) \times 16 = 2000$ 个连接.

![池化层 S4](src/6.png)

### 2.6 第三个卷积层：C5 层

C5 层是第三个卷积层，包含 $120$ 个 $5 \times 5$ 复合卷积核，每个复合卷积核包含 $16$ 个卷积核，记为 $\boldsymbol{\mathcal{W}}_{\gamma} = [\boldsymbol{W}_{4, \beta \rightarrow 5, \gamma}] \space (\beta \in B, \space \gamma \in C)$. 对于第 $\gamma$ 个复合卷积核，将每个 $\boldsymbol{H}_{4, \beta}$ 与 $\boldsymbol{W}_{4, \beta\rightarrow 5, \gamma}$ 进行内卷积操作并加和，再加上偏置参数 $b_{3, \beta} \in \mathbb{R}$，从而通过激活函数 $\sigma(\cdot)$ 输出 $120$ 个 $1 \times 1$ 的特征图，形式上记为：
$$
\begin{equation}
\boldsymbol{\mathcal{H}}_5 = [\boldsymbol{H}_{5, \gamma}], \space \boldsymbol{H}_{5, \gamma} = \sigma \left( \sum\limits_{\beta \in B} \boldsymbol{H}_{4, \beta} \overset{\smile}{\ast} \boldsymbol{W}_{4, \beta \rightarrow 5, \gamma} + b_{5, \gamma} \right) \space (\gamma \in C),
\end{equation}
$$
其中  $C = \{1, \space 2, \space \dots, \space 120\}$. 于 C3 层不同的是，C5 层采用全连接，即：每个复合卷积核均包含全部 $16$ 个卷积核. 于是 C5 层包含 $[(5 \times 5) \times 16 + 1] \times 120 = 48120$ 个参数，共计 $48120 \times 1 \times 1 = 48120$ 个连接. 值得指出的是，这里使用卷积层，虽然与全连接层具有同样的参数个数，但是保留了特征图的空间结构更利于学习.

![卷积层 C5 的全连接及展开](src/7.png)

在上图中，我们将 C5 层的 $120$ 个 $1 \times 1$ 矩阵展平成一个 $120$ 维向量（展平层，记为 C5'），记为 $\boldsymbol{h}_5 = \mathrm{vec}(\boldsymbol{\mathcal{H}}_5)$.

### 2.7 全连接层：F6 层

F6 层是全连接层，其接受 C5' 层的 $120$ 个神经元的输入，输出 $84$ 个神经元. 用 $\boldsymbol{\mathcal{H}}_6$ 表示该全连接层，则：
$$
\begin{equation}
\boldsymbol{\mathcal{H}}_6 = [\boldsymbol{h}_{6}], \space \boldsymbol{h}_{6} = \sigma \left( \boldsymbol{W}_{6} \boldsymbol{h}_{5} + \boldsymbol{b}_6 \right),
\end{equation}
$$
其中 $\boldsymbol{W}_6 \in \mathbb{R}^{84 \times 120}$ 是权重参数，$\boldsymbol{b}_6 \in \mathbb{R}^{84}$ 是偏置参数. 容易计算，F6 层中一共包含 $84 \times 120 + 84 = 10164$ 个参数及 $10164$ 个连接.

![卷积层 C5 的全连接及展开](src/8.png)

### 2.8 输出层：O 层

最后，LeNet 的输出层 O 接受 F6 层的 $84$ 个神经元，通过构建全连接（输出层也是全连接层）输出一个向量 $\boldsymbol{o} \in \mathbb{R}^{10}$，记为：
$$
\begin{equation}
\boldsymbol{o} = \mathrm{softmax}(\boldsymbol{W}_7 \boldsymbol{h}_6 + \boldsymbol{b}_7).
\end{equation}
$$
其中 $\boldsymbol{W}_7 \in \mathbb{R}^{10 \times 84}$ 是权重参数，$\boldsymbol{b}_7 \in \mathbb{R}^{10}$ 是偏置参数. 显然，输出层 O 中一共包含 $84 \times 10 + 10 = 850$ 个参数及 $850$ 个连接.

## 3. LeNet 的反向传播

根据第二节，我们得到了经典 LeNet 模型的前向传播：
$$
\begin{equation}
\begin{cases}
\boldsymbol{\mathcal{I}} = [\boldsymbol{X}], & \boldsymbol{X} \in \mathbb{R}^{32 \times 32} \\

\boldsymbol{\mathcal{H}}_1 = [\boldsymbol{H}_{1,\alpha}], & \boldsymbol{H}_{1,\alpha} = \sigma\left( \boldsymbol{X} \overset{\smile}{\ast} \boldsymbol{W}_{1,\alpha} + b_{1,\alpha} \right) & (\alpha \in A) \\

\boldsymbol{\mathcal{H}}_2 = [\boldsymbol{H}_{2,\alpha}], & \boldsymbol{H}_{2,\alpha} = a_{2,\alpha} \cdot \mathrm{avgdown}_{\lambda_2, \tau_2}(\boldsymbol{H}_{1,\alpha}) + b_{2,\alpha} & (\alpha \in A) \\

\boldsymbol{\mathcal{H}}_3 = [\boldsymbol{H}_{3,\beta}], & \boldsymbol{H}_{3,\beta} = \sigma\left( \sum\limits_{\alpha \in A} \boldsymbol{H}_{2,\alpha} \overset{\smile}{\ast} \boldsymbol{W}_{2,\alpha \rightarrow 3,\beta} + b_{3,\beta} \right) & (\beta \in B) \\

\boldsymbol{\mathcal{H}}_4 = [\boldsymbol{H}_{4,\beta}], & \boldsymbol{H}_{4,\beta} = a_{4,\beta} \cdot \mathrm{avgdown}_{\lambda_4, \tau_4}(\boldsymbol{H}_{3,\beta}) + b_{4,\beta} & (\beta \in B) \\

\boldsymbol{\mathcal{H}}_5 = [\boldsymbol{H}_{5,\gamma}], & \boldsymbol{H}_{5,\gamma} = \sigma\left( \sum\limits_{\beta \in B} \boldsymbol{H}_{4,\beta} \overset{\smile}{\ast} \boldsymbol{W}_{4,\beta \rightarrow 5,\gamma} + b_{5,\gamma} \right) & (\gamma \in C) \\

\boldsymbol{\mathcal{H}}_6 = [\boldsymbol{h}_6], & \boldsymbol{h}_6 = \sigma\left( \boldsymbol{W}_6 \boldsymbol{h}_5 + \boldsymbol{b}_6 \right) \\

\boldsymbol{\mathcal{O}} = [\boldsymbol{o}], & \boldsymbol{o} = \mathrm{softmax}\left( \boldsymbol{W}_7 \boldsymbol{h}_6 + \boldsymbol{b}_7 \right)
\end{cases}.
\end{equation}
$$
下面，我们计算 LeNet 的反向传播. 不妨设使用平方损失函数 $L(\boldsymbol{o}) = \frac{1}{2} (\boldsymbol{o} - \boldsymbol{y})^{\mathrm{T}} (\boldsymbol{o} - \boldsymbol{y})$，其中 $\boldsymbol{y}$ 是真实标签，定义：

$$
\begin{equation}
\begin{cases}
\boldsymbol{\mathcal{U}}_1 = [\boldsymbol{u}_{1,\alpha}], & \boldsymbol{u}_{1,\alpha} = \boldsymbol{X} \overset{\smile}{\ast} \boldsymbol{W}_{1,\alpha} + b_{1,\alpha} & (\alpha \in A) \\
  
\boldsymbol{\mathcal{U}}_2 = [\boldsymbol{u}_{2,\alpha}], & \boldsymbol{u}_{2,\alpha} = \mathrm{avgdown}_{\lambda_2,\tau_2}(\boldsymbol{H}_{1,\alpha}) & (\alpha \in A) \\
  
\boldsymbol{\mathcal{U}}_3 = [\boldsymbol{u}_{3,\beta}], & \boldsymbol{u}_{3,\beta} = \sum\limits_{\alpha \in A} \boldsymbol{H}_{2,\alpha} \overset{\smile}{\ast} \boldsymbol{W}_{2,\alpha \rightarrow 3,\beta} + b_{3,\beta} & (\beta \in B) \\
  
\boldsymbol{\mathcal{U}}_4 = [\boldsymbol{u}_{4,\beta}], & \boldsymbol{u}_{4,\beta} = \mathrm{avgdown}_{\lambda_4,\tau_4}(\boldsymbol{H}_{3,\beta}) & (\beta \in B) \\
  
\boldsymbol{\mathcal{U}}_5 = [\boldsymbol{u}_{5,\gamma}], & \boldsymbol{u}_{5,\gamma} = \sum\limits_{\beta \in B} \boldsymbol{H}_{4,\beta} \overset{\smile}{\ast} \boldsymbol{W}_{4,\beta \rightarrow 5,\gamma} + b_{5,\gamma} & (\gamma \in C) \\
  
\boldsymbol{\mathcal{U}}_6 = [\boldsymbol{u}_6], & \boldsymbol{u}_6 = \boldsymbol{W}_6 \boldsymbol{h}_5 + \boldsymbol{b}_6\\
  
\boldsymbol{\mathcal{U}}_7 = [\boldsymbol{u}_7], & \boldsymbol{u}_7 = \boldsymbol{W}_7 \boldsymbol{h}_6 + \boldsymbol{b}_7
\end{cases}.
\end{equation}
$$
由内卷积运算及上下采样运算的性质，得：
$$
\begin{equation}
\begin{cases}
\boldsymbol{\delta}_7 = \dfrac{\partial L}{\partial \boldsymbol{u}_7} = \dfrac{\partial L}{\partial \boldsymbol{o}} \cdot \dfrac{\partial \boldsymbol{o}}{\partial \boldsymbol{u}_7} = \left( \mathrm{diag}(\boldsymbol{o}) - \boldsymbol{o}\boldsymbol{o}^{\mathrm{T}} \right) (\boldsymbol{o} - \boldsymbol{y}) \\
  
\boldsymbol{\delta}_6 = \dfrac{\partial L}{\partial \boldsymbol{u}_6} = \dfrac{\partial L}{\partial \boldsymbol{u}_7} \cdot \dfrac{\partial \boldsymbol{u}_7}{\partial \boldsymbol{u}_6} = \left( \boldsymbol{W}_7^{\mathrm{T}} \boldsymbol{\delta}_7 \right) \odot \sigma'(\boldsymbol{u}_6) \\
  
\boldsymbol{\delta}_{5,\gamma} = \dfrac{\partial L}{\partial \boldsymbol{u}_{5,\gamma}} = \dfrac{\partial L}{\partial \boldsymbol{u}_6} \cdot \dfrac{\partial \boldsymbol{u}_6}{\partial \boldsymbol{u}_{5,\gamma}} = \left( \boldsymbol{W}_6^{\mathrm{T}} \boldsymbol{\delta}_6 \right)_{\gamma} \odot \sigma'(\boldsymbol{u}_{5,\gamma}) & (\gamma \in C) \\

\boldsymbol{\delta}_{4,\beta} = \dfrac{\partial L}{\partial \boldsymbol{u}_{4,\beta}} = \sum\limits_{\gamma \in C}  \left( \dfrac{\partial L}{\partial \boldsymbol{u}_{5,\gamma}} \cdot \dfrac{\partial \boldsymbol{u}_{5,\gamma}}{\partial \boldsymbol{u}_{4,\beta}} \right) = \sum\limits_{\gamma \in C} \left( \boldsymbol{\delta}_{5,\gamma} \overset{\frown}{\ast} \mathrm{rot180} \left( \boldsymbol{W}_{4,\beta \rightarrow 5,\gamma} \right) \right) \cdot a_{4,\beta} & (\beta \in B) \\

\boldsymbol{\delta}_{3,\beta} = \dfrac{\partial L}{\partial \boldsymbol{u}_{3,\beta}} = \dfrac{\partial L}{\partial \boldsymbol{u}_{4,\beta}} \cdot \dfrac{\partial \boldsymbol{u}_{4,\beta}}{\partial \boldsymbol{u}_{3,\beta}} = \frac{1}{\lambda_4 \cdot \tau_4} \cdot \mathrm{avgup}_{\lambda_4,\tau_4}(\boldsymbol{\delta}_{4,\beta}) \odot \sigma'(\boldsymbol{u}_{3,\beta}) & (\beta \in B) \\

\boldsymbol{\delta}_{2,\alpha} = \dfrac{\partial L}{\partial \boldsymbol{u}_{2,\alpha}} = \sum\limits_{\beta \in B} \left( \dfrac{\partial L}{\partial \boldsymbol{u}_{3,\beta}} \cdot \dfrac{\partial \boldsymbol{u}_{3,\beta}}{\partial \boldsymbol{u}_{2,\alpha}} \right) = \sum\limits_{\beta \in B} \left( \boldsymbol{\delta}_{3,\beta} \overset{\frown}{\ast} \mathrm{rot180} \left( \boldsymbol{W}_{2,\alpha \rightarrow 3,\beta} \right) \right) \cdot a_{2,\alpha} & (\alpha \in A) \\

\boldsymbol{\delta}_{1,\alpha} = \dfrac{\partial L}{\partial \boldsymbol{u}_{1,\alpha}} = \dfrac{\partial L}{\partial \boldsymbol{u}_{2,\alpha}} \cdot \dfrac{\partial \boldsymbol{u}_{2,\alpha}}{\partial \boldsymbol{u}_{1,\alpha}} = \frac{1}{\lambda_2, \tau_2} \cdot \mathrm{avgup}_{\lambda_2,\tau_2}(\boldsymbol{\delta}_{2,\alpha}) \odot \sigma'(\boldsymbol{u}_{1,\alpha}) & (\alpha \in A)

\end{cases}.
\end{equation}
$$
进一步得到梯度：
$$
\begin{equation}
\begin{cases}
  \dfrac{\partial L}{\partial \boldsymbol{W}_7} = \boldsymbol{\delta}_7 \boldsymbol{h}_6^{\mathrm{T}}, & \dfrac{\partial L}{\partial \boldsymbol{b}_7} = \boldsymbol{\delta}_7 \\[6pt]
  
  \dfrac{\partial L}{\partial \boldsymbol{W}_6} = \boldsymbol{\delta}_6 \boldsymbol{h}_5^{\mathrm{T}}, & \dfrac{\partial L}{\partial \boldsymbol{b}_6} = \boldsymbol{\delta}_6 \\[6pt]
  
  \dfrac{\partial L}{\partial \boldsymbol{W}_{4,\beta \rightarrow 5,\gamma}} = \boldsymbol{H}_{4,\beta} \overset{\smile}{\ast} \boldsymbol{\delta}_{5,\gamma}, & \dfrac{\partial L}{\partial b_{5,\gamma}} = \sum\limits_{i,j} \boldsymbol{\delta}_{5,\gamma}(i,j) \quad (\beta \in B, \gamma \in C) \\[6pt]
  
  \dfrac{\partial L}{\partial a_{4,\beta}} = \sum\limits_{i,j} \boldsymbol{u}_{4,\beta}(i,j) \cdot \boldsymbol{\delta}_{4,\beta}(i,j), & \dfrac{\partial L}{\partial b_{4,\beta}} = \sum\limits_{i,j} \boldsymbol{\delta}_{4,\beta}(i,j) \quad (\beta \in B) \\[6pt]
  
  \dfrac{\partial L}{\partial \boldsymbol{W}_{2,\alpha \rightarrow 3,\beta}} = \boldsymbol{H}_{2,\alpha} \overset{\smile}{\ast} \boldsymbol{\delta}_{3,\beta}, & \dfrac{\partial L}{\partial b_{3,\beta}} = \sum\limits_{i,j} \boldsymbol{\delta}_{3,\beta}(i,j) \quad (\alpha \in A, \beta \in B) \\[6pt]
  
  \dfrac{\partial L}{\partial a_{2,\alpha}} = \sum\limits_{i,j} \boldsymbol{u}_{2,\alpha}(i,j) \cdot \boldsymbol{\delta}_{2,\alpha}(i,j), & \dfrac{\partial L}{\partial b_{2,\alpha}} = \sum\limits_{i,j} \boldsymbol{\delta}_{2,\alpha}(i,j) \quad (\alpha \in A) \\[6pt]
  
  \dfrac{\partial L}{\partial \boldsymbol{W}_{1,\alpha}} = \boldsymbol{X} \overset{\smile}{\ast} \boldsymbol{\delta}_{1,\alpha}, & \dfrac{\partial L}{\partial b_{1,\alpha}} = \sum\limits_{i,j} \boldsymbol{\delta}_{1,\alpha}(i,j) \quad (\alpha \in A)
\end{cases}.
\end{equation}
$$

## 4. LeNet 的 Tensorflow 实现

本节给出 LeNet 的 Tensorflow 实现，分别使用测试数据集 MNIST 和 MNIST-Fashion 进行测试. 考虑到现代深度学习框架的特性及优化，此处对 LeNet 进行了部分修改：

1. C3 层使用全连接，而非稀疏连接；
2. 平均池化层 S2、S4 不再加入学习参数.

基于上述修改，我们给出了如下代码：

```python
import tensorflow as tf
from tensorflow.keras import layers, models, datasets
from matplotlib import pyplot as plt

# Hyperparameters
DATASET = datasets.mnist # Also try `datasets.fashion_mnist`
EPOCHS = 50
BATCH_SIZE = 128
LEARNING_RATE = 0.9
VALIDATION_SPLIT = 0.1
MNIST_CLASS_NAMES = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"]
MNIST_FASHION_CLASS_NAMES = ["T-shirt/top", "Trouser", "Pullover",
  "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]

# Load dataset and preprocess
(x_train, y_train), (x_test, y_test) = DATASET.load_data()
x_train = x_train / 255.0
x_test = x_test / 255.0
x_train = tf.expand_dims(x_train, axis=3)
x_test = tf.expand_dims(x_test, axis=3)
class_names = MNIST_CLASS_NAMES if DATASET == datasets.mnist else MNIST_FASHION_CLASS_NAMES

# Construct LeNet-5 model
model = models.Sequential([
  layers.ZeroPadding2D(padding=((2, 2), (2, 2)), input_shape=(28, 28, 1)),
  layers.Conv2D(6, (5, 5), activation='sigmoid'),
  layers.AveragePooling2D((2, 2), strides=2),
  layers.Conv2D(16, (5, 5), activation='sigmoid'),
  layers.AveragePooling2D((2, 2), strides=2),
  layers.Conv2D(120, (5, 5), activation='sigmoid'),
  layers.Flatten(),
  layers.Dense(84, activation='sigmoid'),
  layers.Dense(10, activation='softmax')
])

# Compile and train the model
model.summary()
model.compile(
  optimizer=tf.keras.optimizers.SGD(learning_rate=LEARNING_RATE),
  loss=tf.keras.losses.SparseCategoricalCrossentropy(),
  metrics=["accuracy"])
history = model.fit(x_train, y_train, epochs=EPOCHS,
  batch_size=BATCH_SIZE, validation_split=VALIDATION_SPLIT)

# Evaluate the model
test_loss, test_acc = model.evaluate(x_test, y_test)
print(f"The testing accuracy={test_acc:.4f}, loss={test_loss:.4f}")

# Visualise
plt.figure(figsize=(12, 4))
# Accuracy
plt.subplot(1, 2, 1)
plt.plot(history.history["accuracy"], label="Training accuracy")
plt.plot(history.history["val_accuracy"], label="Validating accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.title("Accuracy of Training and Validating")
# Loss
plt.subplot(1, 2, 2)
plt.plot(history.history["loss"], label="Training loss")
plt.plot(history.history["val_loss"], label="Validating loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.title("Loss of Training and Validating")
# Draw
plt.tight_layout()
plt.show()

# Predict and show some results
predictions = model.predict(x_test)
current_index = 0
total_samples = len(x_test)
while True:
  print("Training is done! Input `c` to test 25 examples of a batch, "
    "input other characters will exit the program: ")
  inp = input().strip().lower()
  if inp == 'c':
    # Boundary check
    end_index = min(current_index + 25, total_samples)
    if current_index >= total_samples:
      print("All test examples have been displayed!")
      break
    # Plot 25 results
    batch_size = end_index - current_index
    plt.figure(figsize=(10, 10))
    for i in range(batch_size):
      img_index = current_index + i
      plt.subplot(5, 5, i + 1)
      plt.xticks([])
      plt.yticks([])
      plt.grid(False)
      plt.imshow(x_test[img_index].numpy().squeeze(), cmap=plt.cm.binary)

      y_predict = tf.argmax(predictions[img_index]).numpy()
      y_true = y_test[img_index]
      plt.xlabel(f"{class_names[y_predict]} ({class_names[y_true]})",
        color="green" if y_predict == y_true else "red")
    plt.show()
    current_index = end_index
  else:
    break

```

通过调用 `model.summary()` 可以得到模型参数，与前文几乎一致（除 S2、C3、S4 处不同）：

```
Model: "sequential"
_________________________________________________________________
Layer (type)                 Output Shape              Param #
=================================================================
zero_padding2d (ZeroPadding2 (None, 32, 32, 1)         0
_________________________________________________________________
conv2d (Conv2D)              (None, 28, 28, 6)         156
_________________________________________________________________
average_pooling2d (AveragePo (None, 14, 14, 6)         0
_________________________________________________________________
conv2d_1 (Conv2D)            (None, 10, 10, 16)        2416
_________________________________________________________________
average_pooling2d_1 (Average (None, 5, 5, 16)          0
_________________________________________________________________
conv2d_2 (Conv2D)            (None, 1, 1, 120)         48120
_________________________________________________________________
flatten (Flatten)            (None, 120)               0
_________________________________________________________________
dense (Dense)                (None, 84)                10164
_________________________________________________________________
dense_1 (Dense)              (None, 10)                850
=================================================================
Total params: 61,706
Trainable params: 61,706
Non-trainable params: 0
_________________________________________________________________
```

## 5. LeNet 的训练结果

本节以 Tensorflow 输出的形式给出了 LeNet 模型的训练结果，读者亦可跳过本节，直接阅读结果分析一节.

### 5.1 MNIST 上的训练结果

在 MNIST 上的训练结果：

```
Epoch 1/50
422/422 [==============================] - 4s 3ms/step - loss: 2.3151 - accuracy: 0.1033 - val_loss: 2.3073 - val_accuracy: 0.1050
Epoch 2/50
422/422 [==============================] - 1s 2ms/step - loss: 2.3034 - accuracy: 0.1079 - val_loss: 2.3040 - val_accuracy: 0.1050
Epoch 3/50
422/422 [==============================] - 1s 2ms/step - loss: 2.3031 - accuracy: 0.1093 - val_loss: 2.3046 - val_accuracy: 0.0952
Epoch 4/50
422/422 [==============================] - 1s 2ms/step - loss: 2.3029 - accuracy: 0.1095 - val_loss: 2.3037 - val_accuracy: 0.1050
Epoch 5/50
422/422 [==============================] - 1s 2ms/step - loss: 2.3031 - accuracy: 0.1078 - val_loss: 2.3040 - val_accuracy: 0.1050
Epoch 6/50
422/422 [==============================] - 1s 2ms/step - loss: 2.3028 - accuracy: 0.1102 - val_loss: 2.3043 - val_accuracy: 0.1050
Epoch 7/50
422/422 [==============================] - 1s 2ms/step - loss: 2.3030 - accuracy: 0.1089 - val_loss: 2.3046 - val_accuracy: 0.0960
Epoch 8/50
422/422 [==============================] - 1s 2ms/step - loss: 2.3027 - accuracy: 0.1091 - val_loss: 2.3034 - val_accuracy: 0.1050
Epoch 9/50
422/422 [==============================] - 1s 2ms/step - loss: 2.3028 - accuracy: 0.1099 - val_loss: 2.3016 - val_accuracy: 0.1045
Epoch 10/50
422/422 [==============================] - 1s 2ms/step - loss: 2.3024 - accuracy: 0.1109 - val_loss: 2.3024 - val_accuracy: 0.1050
Epoch 11/50
422/422 [==============================] - 1s 2ms/step - loss: 2.3018 - accuracy: 0.1121 - val_loss: 2.3006 - val_accuracy: 0.1050
Epoch 12/50
422/422 [==============================] - 1s 2ms/step - loss: 2.1500 - accuracy: 0.2040 - val_loss: 1.2997 - val_accuracy: 0.5360
Epoch 13/50
422/422 [==============================] - 1s 2ms/step - loss: 0.6212 - accuracy: 0.7981 - val_loss: 0.3050 - val_accuracy: 0.9033
Epoch 14/50
422/422 [==============================] - 1s 2ms/step - loss: 0.2633 - accuracy: 0.9199 - val_loss: 0.1462 - val_accuracy: 0.9565
Epoch 15/50
422/422 [==============================] - 1s 2ms/step - loss: 0.1704 - accuracy: 0.9474 - val_loss: 0.1261 - val_accuracy: 0.9615
Epoch 16/50
422/422 [==============================] - 1s 2ms/step - loss: 0.1303 - accuracy: 0.9592 - val_loss: 0.0895 - val_accuracy: 0.9713
Epoch 17/50
422/422 [==============================] - 1s 2ms/step - loss: 0.1061 - accuracy: 0.9670 - val_loss: 0.0768 - val_accuracy: 0.9783
Epoch 18/50
422/422 [==============================] - 1s 2ms/step - loss: 0.0901 - accuracy: 0.9718 - val_loss: 0.0754 - val_accuracy: 0.9755
Epoch 19/50
422/422 [==============================] - 1s 2ms/step - loss: 0.0800 - accuracy: 0.9754 - val_loss: 0.0861 - val_accuracy: 0.9757
Epoch 20/50
422/422 [==============================] - 1s 2ms/step - loss: 0.0719 - accuracy: 0.9774 - val_loss: 0.0675 - val_accuracy: 0.9787
Epoch 21/50
422/422 [==============================] - 1s 2ms/step - loss: 0.0656 - accuracy: 0.9795 - val_loss: 0.0626 - val_accuracy: 0.9797
Epoch 22/50
422/422 [==============================] - 1s 2ms/step - loss: 0.0598 - accuracy: 0.9820 - val_loss: 0.0550 - val_accuracy: 0.9817
Epoch 23/50
422/422 [==============================] - 1s 2ms/step - loss: 0.0560 - accuracy: 0.9828 - val_loss: 0.0550 - val_accuracy: 0.9850
Epoch 24/50
422/422 [==============================] - 1s 2ms/step - loss: 0.0519 - accuracy: 0.9843 - val_loss: 0.0466 - val_accuracy: 0.9867
Epoch 25/50
422/422 [==============================] - 1s 2ms/step - loss: 0.0493 - accuracy: 0.9849 - val_loss: 0.0506 - val_accuracy: 0.9848
Epoch 26/50
422/422 [==============================] - 1s 2ms/step - loss: 0.0460 - accuracy: 0.9861 - val_loss: 0.0487 - val_accuracy: 0.9842
Epoch 27/50
422/422 [==============================] - 1s 2ms/step - loss: 0.0432 - accuracy: 0.9868 - val_loss: 0.0442 - val_accuracy: 0.9868
Epoch 28/50
422/422 [==============================] - 1s 2ms/step - loss: 0.0404 - accuracy: 0.9875 - val_loss: 0.0449 - val_accuracy: 0.9867
Epoch 29/50
422/422 [==============================] - 1s 2ms/step - loss: 0.0383 - accuracy: 0.9880 - val_loss: 0.0429 - val_accuracy: 0.9865
Epoch 30/50
422/422 [==============================] - 1s 2ms/step - loss: 0.0369 - accuracy: 0.9889 - val_loss: 0.0469 - val_accuracy: 0.9855
Epoch 31/50
422/422 [==============================] - 1s 2ms/step - loss: 0.0349 - accuracy: 0.9896 - val_loss: 0.0456 - val_accuracy: 0.9860
Epoch 32/50
422/422 [==============================] - 1s 2ms/step - loss: 0.0326 - accuracy: 0.9898 - val_loss: 0.0405 - val_accuracy: 0.9882
Epoch 33/50
422/422 [==============================] - 1s 2ms/step - loss: 0.0315 - accuracy: 0.9904 - val_loss: 0.0410 - val_accuracy: 0.9888
Epoch 34/50
422/422 [==============================] - 1s 2ms/step - loss: 0.0294 - accuracy: 0.9912 - val_loss: 0.0402 - val_accuracy: 0.9873
Epoch 35/50
422/422 [==============================] - 1s 2ms/step - loss: 0.0288 - accuracy: 0.9912 - val_loss: 0.0403 - val_accuracy: 0.9877
Epoch 36/50
422/422 [==============================] - 1s 2ms/step - loss: 0.0272 - accuracy: 0.9917 - val_loss: 0.0405 - val_accuracy: 0.9865
Epoch 37/50
422/422 [==============================] - 1s 2ms/step - loss: 0.0256 - accuracy: 0.9921 - val_loss: 0.0423 - val_accuracy: 0.9887
Epoch 38/50
422/422 [==============================] - 1s 2ms/step - loss: 0.0248 - accuracy: 0.9924 - val_loss: 0.0381 - val_accuracy: 0.9890
Epoch 39/50
422/422 [==============================] - 1s 2ms/step - loss: 0.0240 - accuracy: 0.9930 - val_loss: 0.0417 - val_accuracy: 0.9875
Epoch 40/50
422/422 [==============================] - 1s 2ms/step - loss: 0.0224 - accuracy: 0.9931 - val_loss: 0.0423 - val_accuracy: 0.9885
Epoch 41/50
422/422 [==============================] - 1s 2ms/step - loss: 0.0221 - accuracy: 0.9932 - val_loss: 0.0433 - val_accuracy: 0.9885
Epoch 42/50
422/422 [==============================] - 1s 2ms/step - loss: 0.0208 - accuracy: 0.9937 - val_loss: 0.0360 - val_accuracy: 0.9885
Epoch 43/50
422/422 [==============================] - 1s 2ms/step - loss: 0.0194 - accuracy: 0.9944 - val_loss: 0.0419 - val_accuracy: 0.9878
Epoch 44/50
422/422 [==============================] - 1s 2ms/step - loss: 0.0191 - accuracy: 0.9941 - val_loss: 0.0450 - val_accuracy: 0.9883
Epoch 45/50
422/422 [==============================] - 1s 2ms/step - loss: 0.0177 - accuracy: 0.9949 - val_loss: 0.0389 - val_accuracy: 0.9893
Epoch 46/50
422/422 [==============================] - 1s 2ms/step - loss: 0.0171 - accuracy: 0.9948 - val_loss: 0.0420 - val_accuracy: 0.9885
Epoch 47/50
422/422 [==============================] - 1s 2ms/step - loss: 0.0161 - accuracy: 0.9953 - val_loss: 0.0384 - val_accuracy: 0.9897
Epoch 48/50
422/422 [==============================] - 1s 2ms/step - loss: 0.0158 - accuracy: 0.9954 - val_loss: 0.0388 - val_accuracy: 0.9878
Epoch 49/50
422/422 [==============================] - 1s 2ms/step - loss: 0.0149 - accuracy: 0.9956 - val_loss: 0.0410 - val_accuracy: 0.9882
Epoch 50/50
422/422 [==============================] - 1s 2ms/step - loss: 0.0144 - accuracy: 0.9956 - val_loss: 0.0408 - val_accuracy: 0.9882
313/313 [==============================] - 0s 1ms/step - loss: 0.0394 - accuracy: 0.9882
The testing accuracy=0.9882, loss=0.0394
```

### 5.2 MNIST-Fashion 上的训练结果

在 MNIST-Fashion 上的测试结果：

```
Epoch 1/50
422/422 [==============================] - 4s 3ms/step - loss: 2.3159 - accuracy: 0.0996 - val_loss: 2.3038 - val_accuracy: 0.1050
Epoch 2/50
422/422 [==============================] - 1s 2ms/step - loss: 2.3050 - accuracy: 0.0986 - val_loss: 2.3026 - val_accuracy: 0.1050
Epoch 3/50
422/422 [==============================] - 1s 2ms/step - loss: 2.3044 - accuracy: 0.1006 - val_loss: 2.3035 - val_accuracy: 0.1027
Epoch 4/50
422/422 [==============================] - 1s 2ms/step - loss: 2.3040 - accuracy: 0.0998 - val_loss: 2.3028 - val_accuracy: 0.1008
Epoch 5/50
422/422 [==============================] - 1s 2ms/step - loss: 2.1922 - accuracy: 0.1535 - val_loss: 1.3732 - val_accuracy: 0.4000
Epoch 6/50
422/422 [==============================] - 1s 2ms/step - loss: 0.9692 - accuracy: 0.6156 - val_loss: 0.7556 - val_accuracy: 0.7023
Epoch 7/50
422/422 [==============================] - 1s 2ms/step - loss: 0.7020 - accuracy: 0.7261 - val_loss: 0.6050 - val_accuracy: 0.7663
Epoch 8/50
422/422 [==============================] - 1s 2ms/step - loss: 0.5983 - accuracy: 0.7657 - val_loss: 0.5366 - val_accuracy: 0.7947
Epoch 9/50
422/422 [==============================] - 1s 2ms/step - loss: 0.5242 - accuracy: 0.8011 - val_loss: 0.5305 - val_accuracy: 0.7972
Epoch 10/50
422/422 [==============================] - 1s 2ms/step - loss: 0.4792 - accuracy: 0.8206 - val_loss: 0.4765 - val_accuracy: 0.8233
Epoch 11/50
422/422 [==============================] - 1s 2ms/step - loss: 0.4507 - accuracy: 0.8343 - val_loss: 0.4295 - val_accuracy: 0.8413
Epoch 12/50
422/422 [==============================] - 1s 2ms/step - loss: 0.4275 - accuracy: 0.8427 - val_loss: 0.4366 - val_accuracy: 0.8313
Epoch 13/50
422/422 [==============================] - 1s 2ms/step - loss: 0.4107 - accuracy: 0.8491 - val_loss: 0.4105 - val_accuracy: 0.8458
Epoch 14/50
422/422 [==============================] - 1s 2ms/step - loss: 0.3932 - accuracy: 0.8557 - val_loss: 0.3926 - val_accuracy: 0.8527
Epoch 15/50
422/422 [==============================] - 1s 2ms/step - loss: 0.3815 - accuracy: 0.8589 - val_loss: 0.3767 - val_accuracy: 0.8610
Epoch 16/50
422/422 [==============================] - 1s 2ms/step - loss: 0.3681 - accuracy: 0.8641 - val_loss: 0.3756 - val_accuracy: 0.8630
Epoch 17/50
422/422 [==============================] - 1s 2ms/step - loss: 0.3580 - accuracy: 0.8684 - val_loss: 0.3542 - val_accuracy: 0.8677
Epoch 18/50
422/422 [==============================] - 1s 2ms/step - loss: 0.3480 - accuracy: 0.8719 - val_loss: 0.3465 - val_accuracy: 0.8710
Epoch 19/50
422/422 [==============================] - 1s 2ms/step - loss: 0.3405 - accuracy: 0.8747 - val_loss: 0.3562 - val_accuracy: 0.8643
Epoch 20/50
422/422 [==============================] - 1s 2ms/step - loss: 0.3329 - accuracy: 0.8771 - val_loss: 0.3303 - val_accuracy: 0.8770
Epoch 21/50
422/422 [==============================] - 1s 2ms/step - loss: 0.3258 - accuracy: 0.8802 - val_loss: 0.3354 - val_accuracy: 0.8727
Epoch 22/50
422/422 [==============================] - 1s 2ms/step - loss: 0.3172 - accuracy: 0.8834 - val_loss: 0.3293 - val_accuracy: 0.8775
Epoch 23/50
422/422 [==============================] - 1s 2ms/step - loss: 0.3114 - accuracy: 0.8841 - val_loss: 0.3273 - val_accuracy: 0.8763
Epoch 24/50
422/422 [==============================] - 1s 2ms/step - loss: 0.3066 - accuracy: 0.8859 - val_loss: 0.3220 - val_accuracy: 0.8825
Epoch 25/50
422/422 [==============================] - 1s 2ms/step - loss: 0.3034 - accuracy: 0.8875 - val_loss: 0.3116 - val_accuracy: 0.8852
Epoch 26/50
422/422 [==============================] - 1s 2ms/step - loss: 0.2956 - accuracy: 0.8903 - val_loss: 0.3135 - val_accuracy: 0.8805
Epoch 27/50
422/422 [==============================] - 1s 2ms/step - loss: 0.2917 - accuracy: 0.8927 - val_loss: 0.3098 - val_accuracy: 0.8865
Epoch 28/50
422/422 [==============================] - 1s 2ms/step - loss: 0.2857 - accuracy: 0.8936 - val_loss: 0.3207 - val_accuracy: 0.8835
Epoch 29/50
422/422 [==============================] - 1s 2ms/step - loss: 0.2826 - accuracy: 0.8945 - val_loss: 0.2989 - val_accuracy: 0.8905
Epoch 30/50
422/422 [==============================] - 1s 2ms/step - loss: 0.2792 - accuracy: 0.8956 - val_loss: 0.3196 - val_accuracy: 0.8737
Epoch 31/50
422/422 [==============================] - 1s 2ms/step - loss: 0.2741 - accuracy: 0.8978 - val_loss: 0.3160 - val_accuracy: 0.8803
Epoch 32/50
422/422 [==============================] - 1s 2ms/step - loss: 0.2710 - accuracy: 0.8996 - val_loss: 0.2970 - val_accuracy: 0.8865
Epoch 33/50
422/422 [==============================] - 1s 2ms/step - loss: 0.2668 - accuracy: 0.9007 - val_loss: 0.2942 - val_accuracy: 0.8887
Epoch 34/50
422/422 [==============================] - 1s 2ms/step - loss: 0.2629 - accuracy: 0.9023 - val_loss: 0.2932 - val_accuracy: 0.8867
Epoch 35/50
422/422 [==============================] - 1s 2ms/step - loss: 0.2591 - accuracy: 0.9029 - val_loss: 0.3036 - val_accuracy: 0.8858
Epoch 36/50
422/422 [==============================] - 1s 2ms/step - loss: 0.2548 - accuracy: 0.9059 - val_loss: 0.2892 - val_accuracy: 0.8940
Epoch 37/50
422/422 [==============================] - 1s 2ms/step - loss: 0.2537 - accuracy: 0.9055 - val_loss: 0.2986 - val_accuracy: 0.8880
Epoch 38/50
422/422 [==============================] - 1s 2ms/step - loss: 0.2517 - accuracy: 0.9059 - val_loss: 0.2891 - val_accuracy: 0.8890
Epoch 39/50
422/422 [==============================] - 1s 2ms/step - loss: 0.2465 - accuracy: 0.9074 - val_loss: 0.2823 - val_accuracy: 0.8923
Epoch 40/50
422/422 [==============================] - 1s 2ms/step - loss: 0.2435 - accuracy: 0.9100 - val_loss: 0.2815 - val_accuracy: 0.8933
Epoch 41/50
422/422 [==============================] - 1s 2ms/step - loss: 0.2409 - accuracy: 0.9098 - val_loss: 0.2814 - val_accuracy: 0.8897
Epoch 42/50
422/422 [==============================] - 1s 2ms/step - loss: 0.2385 - accuracy: 0.9116 - val_loss: 0.2816 - val_accuracy: 0.8963
Epoch 43/50
422/422 [==============================] - 1s 2ms/step - loss: 0.2354 - accuracy: 0.9130 - val_loss: 0.2842 - val_accuracy: 0.8918
Epoch 44/50
422/422 [==============================] - 1s 2ms/step - loss: 0.2319 - accuracy: 0.9141 - val_loss: 0.2746 - val_accuracy: 0.8957
Epoch 45/50
422/422 [==============================] - 1s 2ms/step - loss: 0.2315 - accuracy: 0.9127 - val_loss: 0.2846 - val_accuracy: 0.8950
Epoch 46/50
422/422 [==============================] - 1s 2ms/step - loss: 0.2273 - accuracy: 0.9153 - val_loss: 0.2902 - val_accuracy: 0.8945
Epoch 47/50
422/422 [==============================] - 1s 2ms/step - loss: 0.2229 - accuracy: 0.9164 - val_loss: 0.2737 - val_accuracy: 0.8973
Epoch 48/50
422/422 [==============================] - 1s 2ms/step - loss: 0.2249 - accuracy: 0.9155 - val_loss: 0.2746 - val_accuracy: 0.8967
Epoch 49/50
422/422 [==============================] - 1s 2ms/step - loss: 0.2209 - accuracy: 0.9175 - val_loss: 0.2717 - val_accuracy: 0.8988
Epoch 50/50
422/422 [==============================] - 1s 2ms/step - loss: 0.2193 - accuracy: 0.9183 - val_loss: 0.2652 - val_accuracy: 0.8987
313/313 [==============================] - 0s 1ms/step - loss: 0.2822 - accuracy: 0.8995
The testing accuracy=0.8995, loss=0.2822
```

## 6. 结果分析及改进

### 6.1 初步结果分析

在第四节中，我们得到了 LeNet 在 MNIST 数据集和 MNIST-Fashion 数据集上的测试精度，我们重新展示如下：

|              | MNIST    | MNIST-Fashion |
| ------------ | -------- | ------------- |
| **测试精度** | $0.9882$ | $0.8995$      |

可以发现，LeNet 在 MNIST 数据集上的测试精度很高，接近 $99\%$；LeNet 在 MNIST-Fashion 数据集上的测试精度不及 MNIST，其潜在原因是 MNIST-Fashion数据集比 MNIST 数据集多了更多的特征，包括布料纹理、裁剪边缘、褶皱等，且类别间歧义高（如长裤和紧身裤难以区分）. 在对 LeNet 进行扩展（通过增加卷积深度等方式，这表示我们更多地注意到了 MNIST-Fashion 数据集的特征）后，其在 MNIST-Fashion 数据集上的测试精度将会更高. 下面给出 LeNet 在两个数据集上的迭代信息和部分预测结果：

MNIST 上的迭代信息和部分预测结果：

![MNIST 迭代信息](src/9.png)

![MNIST 预测结果](src/10.png)

MNIST-Fashion 上的迭代信息和部分预测结果：

![MNIST-Fashion 上的迭代信息](src/11.png)

![MNIST_Fashion 上的预测结果](src/12.png)

### 6.2 第一轮优化

通过图像，我们还发现 LeNet 算法在前几轮迭代中的精度并不高，且存在一个迭代轮次使得 LeNet 的训练精度显著提升，这一现象的原因可能与 $\mathrm{sigmoid}(\cdot)$ 函数的“梯度死区”有关，使得算法在反向传播中梯度几乎为 $0$，参数几乎不会更新. 在现代深度学习框架中，我们一般通过使用 $\mathrm{ReLU}(\cdot)$ 函数来避免“梯度死区”、使用 Adam 方法来自适应调整学习率，避免长期停滞.

我们作如下改动：

```python
# Hyperparameters
LEARNING_RATE = 0.001
...

# Construct LeNet-5 model
model = models.Sequential([
  layers.ZeroPadding2D(padding=((2, 2), (2, 2)), input_shape=(28, 28, 1)),
  layers.Conv2D(6, (5, 5), activation='relu'),
  layers.AveragePooling2D((2, 2), strides=2),
  layers.Conv2D(16, (5, 5), activation='relu'),
  layers.AveragePooling2D((2, 2), strides=2),
  layers.Conv2D(120, (5, 5), activation='relu'),
  layers.Flatten(),
  layers.Dense(84, activation='relu'),
  layers.Dense(10, activation='softmax')
])
...

# Compile and train the model
model.compile(
  optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
  loss=tf.keras.losses.SparseCategoricalCrossentropy(),
  metrics=["accuracy"])
  
```

得到新的迭代信息（仅给出在 MNIST-Fashion 上的测试结果）：

![使用 ReLU 及 Adam](src/13.png)

我们发现，通过调整激活函数与学习器，显著改善了该问题，且测试准确率提高到了 $0.9060$.

### 6.3 第二轮优化

在第一轮优化中，我们还发现训练遭遇了“过拟合的问题”，可以通过为 LeNet 添加正则化或丢弃的方法缓解过拟合的问题：

```python
# Construct LeNet-5 model
model = models.Sequential([
  layers.ZeroPadding2D(padding=((2, 2), (2, 2)), input_shape=(28, 28, 1)),
  layers.Conv2D(6, (5, 5), activation='relu',
    kernel_regularizer = tf.keras.regularizers.l2(0.001)),
  layers.AveragePooling2D((2, 2), strides=2),
  layers.Conv2D(16, (5, 5), activation='relu',
    kernel_regularizer = tf.keras.regularizers.l2(0.001)),
  layers.AveragePooling2D((2, 2), strides=2),
  layers.Conv2D(120, (5, 5), activation='relu',
    kernel_regularizer = tf.keras.regularizers.l2(0.001)),
  layers.Flatten(),
  layers.Dropout(0.2),
  layers.Dense(84, activation='relu'),
  layers.Dropout(0.2),
  layers.Dense(10, activation='softmax')
])
```

其在 MNIST-Fashion 上的测试结果为：

![使用正则化及丢弃](src/14.png)

