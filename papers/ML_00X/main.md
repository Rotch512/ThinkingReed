# 机器学习原理及算法00X：支持向量机

## 1. 间隔与硬 SVM

设有训练集 $\mathcal{S} = \{ (\boldsymbol{x}_1, \space y_1), \space (\boldsymbol{x}_2, \space y_2), \space \dots, \space (\boldsymbol{x}_m, \space y_m) \}$，其中 $\boldsymbol{x}_i \in \mathbb{R}^d, \space y_i \in \{ \pm1 \}$，称训练集 $\mathcal{S}$ 是可分的当且仅当：
$$
\begin{equation}
\exist (\boldsymbol{w}, \space b), \text{ s.t. } y_i = \mathrm{sign}(\boldsymbol{w}^{\mathrm{T}}\boldsymbol{x}_i + b)
\end{equation}
$$
上式等价于存在将 $\mathbb{R}^d$ 分为两个半空间的超平面 $(\boldsymbol{w}, \space b)$，使得任意 $i = 1, \space 2, \space \dots, \space m$，成立 $y_i(\boldsymbol{w}^{\mathrm{T}}\boldsymbol{x}_i + b) > 0$；即：将位于同一半空间的样本点标记为同一标签. 我们称这样的超平面 $(\boldsymbol{w}, \space b)$ 为 $\mathrm{ERM}$ 超平面（其经验风险为 $0$，符合 $\mathrm{ERM}$ 准则）.

一般而言，对于任意可分训练集 $\mathcal{S}$，存在着很多 $\mathrm{ERM}$ 超平面，那么学习算法应该选择哪个半空间作为最终输出呢？硬支持向量机（Hard margin Support Vector Machine, Hard SVM）提出了一个准则：选取一个特定的 $\mathrm{ERM}$ 超平面 $(\boldsymbol{w}, \space b)$，使得训练集 $\mathcal{S}$ 中的样本点到该超平面的距离最小值最大. 我们首先给出空间 $\mathbb{R}^d$ 中点到超平面的距离公式：

::: theorem X.1 点到超平面的距离
设 $\boldsymbol{x} \in \mathbb{R}^d$，$\boldsymbol{w} \in \mathbb{R}^d$ 及 $\space b \in \mathbb{R}$，则点 $\boldsymbol{x}$ 到超平面 $(\boldsymbol{w}, \space b)$ 的距离为：
$$
\begin{equation}
d(\boldsymbol{x}, \space (\boldsymbol{w}, \space b)) = | \boldsymbol{w}^{\mathrm{T}}\boldsymbol{x} + b |.
\end{equation}
$$
:::


则硬 SVM 的目标可表述为：
$$
\begin{equation}
(\boldsymbol{w}^*, \space b^*) = \arg\max_{(\boldsymbol{w}, \space b)} \space \min\limits_{i \in [m]} y_i(\boldsymbol{w}^{\mathrm{T}}\boldsymbol{x}_i + b).
\end{equation}
$$
