# 卷积神经网络（三）：AlexNet 模型

## 1. AlexNet 介绍

深度学习飞速发展的标志性的起点普遍被认为是 AlexNet 的诞生及其在 ImageNet 大型视觉识别挑战赛（ImageNet Large Scale Visual Recognition Challenge, ILSVRC）竞赛中取得的突破性成果. 这一事件在学术和工业领域均起到了关键的催化作用.

ILSVRC 竞赛由 Stanford 大学于 2010 年发起，旨在推动大规模视觉识别技术的发展. 其核心是一个拥有超过百万张标注图像、涵盖上千个物体类别的数据库. 在 2012 年之前，参赛系统主要基于传统的计算机视觉方法（如 SIFT、HOG 等特征结合支持向量机分类器）. 这些算法的错误率已进入瓶颈期，难以进一步优化.

2012 年，Alex Krizhevsky、Ilya Sutskever 和 Geoffrey Hinton 提出了一种深层的卷积神经网络结构，即后来被称为 AlexNet 的模型. 该模型在 ILSVRC 2012 竞赛中以显著优势夺冠，其 top-5 错误率降至 $15.3\%$，远优于第二名的 $26.2\%$. 这一成绩的取得，并非偶然，而是源于多项关键的技术创新：

1. **成功训练了更深的网络结构**：AlexNet 包含 $5$ 个卷积层和 $3$ 个全连接层，在当时属于较深的网络. 它证明了通过恰当的激活函数和训练技巧，可以有效训练深层模型，从而学习到更复杂的特征层次；
2. **采用 $\mathbf{\mathrm{ReLU}}$ 激活函数**：与传统的 $\tanh(\cdot)$ 或 $\mathrm{sigmoid}(\cdot)$ 函数相比，$\mathrm{ReLU}(\cdot)$ 函数计算简单且能有效缓解梯度消失问题，大幅加快了模型的训练收敛速度；
3. **引入GPU并行计算**：该工作首次成功利用 GPU（NVIDIA GTX 580）的大规模并行计算能力来训练神经网络，使得在合理时间内处理海量数据成为可能，为后续更大模型的训练奠定了硬件基础；
4. **应用正则化技术**：为防止过拟合，模型采用了 Dropout 技术，在训练期间随机“关闭”部分神经元，强制网络学习更鲁棒的特征. 同时，模型还使用了数据增强（如图像翻转、裁剪）来扩充训练集.

AlexNet 的成功具有里程碑式的意义。它有力地证明了：基于大数据和强大算力的端到端深度学习模型，在复杂视觉任务上的性能可以远超精心设计的传统方法. 这一结论迅速重塑了计算机视觉的研究范式，并激发了全球研究者对深度卷积神经网络的广泛探索，直接推动了 VGG、GoogLeNet、ResNet 等后续一系列重要模型的出现。因此 AlexNet 被视为深度学习时代开启的关键节点.

## 2. AlexNet 的基本结构

AlexNet 的结构较为复杂，我们将由一系列基本层结构（卷积层、池化层、局部响应归一化层等）仍记为卷积层，则 AlexNet 包含 $9$ 层，其中包括 $1$ 个输入层、$5$ 个卷积层、$2$ 个全连接层和 $1$ 个输出层（输出层也是全连接层），其具体架构如下图所示：

![AlexNet 基本架构](src/1.png)

### 2.1 输入层：I 层

首先，AlexNet 的输入层 I 接受一个 $227 \times 227 \times 3$ 的张量（包含 R、G、B 三个通道的图像）. 我们用 $\boldsymbol{\mathcal{X}} = \left[\boldsymbol{X}^{(i)}\right]_{i = 1}^{3}$ 表示 AlexNet 的一个 $227 \times 227 \times 3$ 的输入. 由于 ImageNet 数据集较大（约 $153$ GB），本文使用 Imagenette 数据集替代，其包含 $10$ 种易于区分的类别. 以下是部分 Imagenette 数据集中的图片：

![Imagenette](src/2.png)

值得注意的是，ImageNet 数据集中图像的大小往往是 $224 \times 224 \times 3$，在 AlexNet 的论文中将这些图像预处理成 $256 \times 256 \times 3$ 的图像并随机裁剪其中 $227 \times 227 \times 3$ 的区域. 选择 $227$ 而非 $224$ 的原因是保障后续膨胀内卷积操作的完整性.

### 2.2 第一个卷积层：C1 层

C1 层是第一个卷积层，包含 $96$ 个 $11 \times 11 \times 3$ 的卷积核 $\boldsymbol{\mathcal{W}}_{1, \alpha} = \left[\boldsymbol{W}_{1, \alpha}^{(i)}\right]_{i = 1}^{3}, \space \boldsymbol{W}_{1, \alpha}^{(i)} \in \mathbb{R}^{11 \times 11}, \space A = \{1, \space 2, \space \dots, \space 96\}$. C1 层接受输入层 I 提供的 $227 \times 227 \times 3$ 的图像，对于任意 $\alpha$，对于每个 $i$，将 $\boldsymbol{X}^{(i)}$ 与 $\boldsymbol{W}_{1, \alpha}^{(i)}$ 进行步长为 $(4, 4)$ 的内卷积运算并加和，再添加偏置参数 $b_{1, \alpha} \in \mathbb{R}$，经激活函数 $\sigma(\cdot)$ 激活后输出第 $\alpha$ 个 $55 \times 55$ 的特征图. 用 $\boldsymbol{\mathcal{H}}_1$ 表示该卷积层，则：
$$
\begin{equation}
\boldsymbol{\mathcal{H}}_1 = [\boldsymbol{H}_{1, \alpha}], \space \boldsymbol{H}_{1, \alpha} = \sigma\left( \sum\limits_{i = 1}^{3} \boldsymbol{X}^{(i)} \overset{\smile}{\ast}_{(4, 4)} \boldsymbol{W}_{1, \alpha}^{(i)} + b_{1, \alpha} \right) \space (\alpha \in A),
\end{equation}
$$
可以发现，C1 层中一共包含 $(11 \times 11 \times 3 + 1) \times 96 = 34944$ 个参数.

![从输入层 I 到 C1](src/3.png)

在上图中，这 $96$ 个卷积核被分为了两组，其中每组包含 $48$ 个卷积核. 我们重新审视图一，多个卷积层、全连接层都被分为了两组，这也是一种稀疏思想的应用，一方面能避免不同层之间的连接数过多；另一方面两个小组可以使用不同的 GPU 进行并行运算.

在进行卷积操作后，这 $96$ 个 $55 \times 55$ 的特征图被输送到最大池化层中，以 $(3, \space 3)$ 为大小、$(2, \space 2)$ 为步长进行重叠最大池化，输出两组、每组 $48$ 张 $27 \times 27$ 的特征图. 这两组特征图再通过局部响应归一化操作（该操作将在下文进行详解），输出同组数、同维度的特征图.

### 2.3 第二个卷积层：C2 层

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

## 3. AlexNet 的创新分析

### 3.1 ReLU 激活函数

在 AlexNet 之前，神经网络（包括 LeNet）一般都把激活函数选为 $\mathrm{sigmoid}(\cdot)$ 或 $\tanh(\cdot)$. 这类函数在自变量非常大或者非常小时，函数输出基本不变，因此称为**饱和函数**. 为了提高训练速度，AlexNet 使用了校正线性函数（Rectified Linear Unit, ReLU）：$\mathrm{ReLU}(x) = \max \{0, x \}$. 该函数是一种非饱和函数，在训练时间上比饱和函数更快. 此外，与 $\mathrm{sigmoid}(\cdot)$ 和 $\tanh(\cdot)$ 相比，$\mathrm{ReLU}(x)$ 利用分片线性结构实现了非线性的表达能力，梯度消失现象相对较弱，有助于训练更深的网络.

### 3.2 使用 GPU 进行训练



### 3.3 局部响应归一化



### 3.4 重叠池化



### 3.5 Dropout 减少过拟合



## 4. Alex 的 Tensorflow 实现

本节给出 AlexNet 的 Tensorflow 实现，使用测试数据集 Imagenette 进行测试：

```python
import tensorflow as tf
import tensorflow_datasets as tfds
import matplotlib.pyplot as plt
import numpy as np
from tensorflow.keras import layers, models, optimizers
from tensorflow.keras.callbacks import ReduceLROnPlateau
from tensorflow.keras.models import load_model
from datetime import datetime
import os
import sys

# Paths
DATASET_PATH = "D:\\datasets"
MODEL_PATH = "AlexNet\\model\\weight.h5"
MODEL_SUMMARY_PATH = "AlexNet\\model\\summary.txt"
TRAIN_VISUALIZATION_PATH = "AlexNet\\train\\result.png"
PREDICT_VISUALIZATION_PATH = "AlexNet\\predict\\result_%s.png"

# Hyperparameters
# Training parameters
EPOCHS = 50
BATCH_SIZE = 64
N_CLASSES = 10
# SGD parameters
LEANRNING_RATE = 0.01
MOMENTUM = 0.9
DECAY = 0.0005
# Callbacks parameters
LEANRNING_RATE_SCHEDULER_PATIENCE = 10
LEANRNING_RATE_SCHEDULER_FACTOR = 0.1
EARLY_STOPPING_PATIENCE = 20

def load_imagenette(n_classes=10, batch_size=32):
  # Load the Imagenette dataset
  (train_dataset, validation_dataset), metadata = tfds.load(
    name="imagenette",
    split=["train", "validation"],
    data_dir=DATASET_PATH,
    with_info=True,
    as_supervised=True,
    shuffle_files=True,
  )
  # Get class names
  class_names = [metadata.features["label"].int2str(i) for i in range(n_classes)]
  
  # Preprocessing
  def preprocess(image, label):
    image = tf.image.resize(image, (224, 224))
    image = tf.cast(image, tf.float32) / 255.0
    # Normalize using ImageNet mean and std
    image = tf.subtract(image, [0.485, 0.456, 0.406])
    image = tf.divide(image, [0.229, 0.224, 0.225])
    return image, label
  
  # Data augmentation
  def augment(image, label):
    image = tf.image.random_flip_left_right(image)
    image = tf.image.random_brightness(image, max_delta=0.2)
    return image, label
  
  # Prepare train-dataset
  train_dataset = train_dataset.map(preprocess, num_parallel_calls=tf.data.AUTOTUNE)
  train_dataset = train_dataset.map(augment, num_parallel_calls=tf.data.AUTOTUNE)
  train_dataset = train_dataset.shuffle(1000).batch(batch_size).prefetch(tf.data.AUTOTUNE)
  
  # Prepare validation-dataset
  validation_dataset = validation_dataset.map(preprocess, num_parallel_calls=tf.data.AUTOTUNE)
  validation_dataset = validation_dataset.shuffle(1000).batch(batch_size).prefetch(tf.data.AUTOTUNE)
  
  return train_dataset, validation_dataset, class_names

def get_alexnet_model(n_classes):
  # Local Response Normalization (implemented for `save` compatibility)
  def local_response_normalization(x):
    return tf.nn.local_response_normalization(
      x, depth_radius=5, bias=1.0, alpha=0.0001, beta=0.75
    )
  
  # Define AlexNet model
  model = models.Sequential([
    layers.Input(shape=(224, 224, 3)),
    
    layers.Conv2D(96, (11, 11), strides=(4, 4), activation="relu", name="Conv_1"),
    layers.Lambda(local_response_normalization, name="LRN_1"),
    layers.MaxPooling2D((3, 3), strides=(2, 2), name="Pool_1"),
    
    layers.Conv2D(256, (5, 5), padding="same", activation="relu", name="Conv_2"),
    layers.Lambda(local_response_normalization, name="LRN_2"),
    layers.MaxPooling2D((3, 3), strides=(2, 2), name="Pool_2"),
    
    layers.Conv2D(384, (3, 3), padding="same", activation="relu", name="Conv_3"),
    layers.Conv2D(384, (3, 3), padding="same", activation="relu", name="Conv_4"),
    layers.Conv2D(256, (3, 3), padding="same", activation="relu", name="Conv_5"),
    layers.MaxPooling2D((3, 3), strides=(2, 2), name="Pool_5"),
    
    layers.Flatten(name="Flatten"),
    layers.Dense(4096, activation="relu", name="FC_6"),
    layers.Dropout(0.5, name="Dropout_6"),
    layers.Dense(4096, activation="relu", name="FC_7"),
    layers.Dropout(0.5, name="Dropout_7"),
    
    layers.Dense(n_classes, activation="softmax", name="FC_8")
  ])
  return model

def train_visualization(history):
  plt.figure(figsize=(12, 4))
  
  # Accuracy
  plt.subplot(1, 2, 1)
  plt.plot(history.history["accuracy"], label="Training Accuracy")
  plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
  plt.title("Model Accuracy")
  plt.xlabel("Epoch")
  plt.ylabel("Accuracy")
  plt.legend()
  
  # Loss
  plt.subplot(1, 2, 2)
  plt.plot(history.history["loss"], label="Training Loss")
  plt.plot(history.history["val_loss"], label="Validation Loss")
  plt.title("Model Loss")
  plt.xlabel("Epoch")
  plt.ylabel("Loss")
  plt.legend()
  
  # Save and show the plot
  plt.tight_layout()
  plt.savefig(TRAIN_VISUALIZATION_PATH)
  plt.show()

def predict_visualization(model, dataset, class_names):
  # Predict 9 samples
  global iterator
  try:
    images, labels = next(iterator)
  except StopIteration:
    iterator = iter(dataset)
    images, labels = next(iterator)
    
  predictions = model.predict(images, verbose=0)
  predicted_labels = np.argmax(predictions, axis=1)
  
  # Plot the results
  plt.figure(figsize=(12, 12))
  for i in range(9):
    plt.subplot(3, 3, i+1)
    
    img = images[i].numpy()
    # Reverse normalization for visualization
    img = img * [0.229, 0.224, 0.225] + [0.485, 0.456, 0.406]
    img = np.clip(img, 0, 1)
    
    plt.imshow(img)
    true_label = class_names[labels[i].numpy()]
    pred_label = class_names[predicted_labels[i]]
    color = "green" if true_label == pred_label else "red"
    plt.title(f"True: {true_label}\nPred: {pred_label}", color=color)
    plt.axis("off")
  
  # Save and show the plot
  plt.tight_layout()
  current_time = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
  plt.savefig(PREDICT_VISUALIZATION_PATH % current_time)
  plt.show()

def train():
  train_dataset, validation_dataset, class_names = load_imagenette(
    n_classes=N_CLASSES, batch_size=BATCH_SIZE)
  
  # Check if model exists
  if os.path.exists(MODEL_PATH):
    # Existing model found, load it
    print(f"Model found, loading {MODEL_PATH}...")

    try:
      model = load_model(MODEL_PATH)
    except Exception as e:
      print(f"Loading failed! [Exception]: {str(e)[:100]}")
      print(f"Please delete {MODEL_PATH} manually and retrain the model.")
      return
  else:
    # No existing model, start training
    print("Model not found, starting training...")

    # Construct AlexNet model
    model = get_alexnet_model(N_CLASSES)

    # Save model's summary
    model.summary()
    with open(MODEL_SUMMARY_PATH, "w", encoding="utf-8") as f:
      original_stdout = sys.stdout
      sys.stdout = f
      model.summary()
      sys.stdout = original_stdout
      print(f"Model summary saved to {MODEL_SUMMARY_PATH}.")

    # Compile the model
    model.compile(
      optimizer=optimizers.SGD(
        learning_rate=LEANRNING_RATE,
        momentum=MOMENTUM,
        decay=DECAY
      ),
      loss=tf.keras.losses.SparseCategoricalCrossentropy(),
      metrics=["accuracy"]
    )
    
    # Callbacks
    learning_rate_scheduler = ReduceLROnPlateau(
      monitor="val_loss",
      factor=LEANRNING_RATE_SCHEDULER_FACTOR,
      patience=LEANRNING_RATE_SCHEDULER_PATIENCE,
      verbose=1
    )
    
    # Train the model
    history = model.fit(
      train_dataset,
      validation_data=validation_dataset,
      epochs=EPOCHS,
      callbacks=[learning_rate_scheduler]
    )
    
    # Save the model and visualize training process
    model.save(MODEL_PATH)
    print(f"Model trained done! Saved to {MODEL_PATH}.")
    train_visualization(history)
  
  # Evaluation
  print("\nStarting evaluating...")
  test_loss, test_acc = model.evaluate(validation_dataset, verbose=1)
  print(f"Accuracy: {test_acc:.4f}")
  print(f"Loss: {test_loss:.4f}")
  
  return model, validation_dataset, class_names

if __name__ == "__main__":

  # Create dir
  dirs = [
    "AlexNet\\model",
    "AlexNet\\train",
    "AlexNet\\predict"
  ]
  for dir_path in dirs:
    os.makedirs(dir_path, exist_ok=True)

  # Train
  model, val_dataset, class_names = train()
    
  # Predict
  iterator = iter(val_dataset)
  print("\n===== Prediction mode =====")
  while True:
    print("Input `c` to test 9 examples of a batch, "
      "input other characters will exit the program: ")
    user_input = input().strip().lower()
    if user_input == "c":
      predict_visualization(model, val_dataset, class_names)
    else:
      print(f"Existing program...")
      iterator = None
      break

```

通过调用 `model.summary()` 可以得到模型参数：

```
Model: "sequential"
_________________________________________________________________
Layer (type)                 Output Shape              Param #   
=================================================================
Conv_1 (Conv2D)              (None, 54, 54, 96)        34944     
_________________________________________________________________
LRN_1 (Lambda)               (None, 54, 54, 96)        0         
_________________________________________________________________
Pool_1 (MaxPooling2D)        (None, 26, 26, 96)        0         
_________________________________________________________________
Conv_2 (Conv2D)              (None, 26, 26, 256)       614656    
_________________________________________________________________
LRN_2 (Lambda)               (None, 26, 26, 256)       0         
_________________________________________________________________
Pool_2 (MaxPooling2D)        (None, 12, 12, 256)       0         
_________________________________________________________________
Conv_3 (Conv2D)              (None, 12, 12, 384)       885120    
_________________________________________________________________
Conv_4 (Conv2D)              (None, 12, 12, 384)       1327488   
_________________________________________________________________
Conv_5 (Conv2D)              (None, 12, 12, 256)       884992    
_________________________________________________________________
Pool_5 (MaxPooling2D)        (None, 5, 5, 256)         0         
_________________________________________________________________
Flatten (Flatten)            (None, 6400)              0         
_________________________________________________________________
FC_6 (Dense)                 (None, 4096)              26218496  
_________________________________________________________________
Dropout_6 (Dropout)          (None, 4096)              0         
_________________________________________________________________
FC_7 (Dense)                 (None, 4096)              16781312  
_________________________________________________________________
Dropout_7 (Dropout)          (None, 4096)              0         
_________________________________________________________________
FC_8 (Dense)                 (None, 10)                40970     
=================================================================
Total params: 46,787,978
Trainable params: 46,787,978
Non-trainable params: 0
_________________________________________________________________

```

## 5. LeNet 的训练结果

本节以 Tensorflow 输出的形式给出了 AlexNet 模型的训练结果，读者亦可跳过本节，直接阅读结果分析一节.

```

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

