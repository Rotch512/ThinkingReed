# 常见概率分布及其特征

## 1. 常用离散分布

### 1.1 Bernoulli 分布

若随机变量 $X$ 的取值为 $1$ 或 $0$，且 $\mathbb{P}(X = 1) = p$，$\mathbb{P}(X = 0) = 1 - p$，则称随机变量 $X$ 服从 **Bernoulli 分布**，又称**二点分布**或 **$0-1$ 分布**，记作 $X \sim B(1, \space p)$.

Bernoulli 分布的期望和方差分别为：
$$
\begin{equation}
\mathbb{E}(X) = p, \space \mathrm{Var}(X) = \mathbb{E}(X^2) - \mathbb{E}^2(X) = p - p^2.
\end{equation}
$$

### 1.2 二项分布

Bernoulli 分布描述了一次 Bernoulli 实验的成功次数，而**二项分布**描述了 $n$ 重 Bernoulli 分布的成功次数，即随机变量 $X$ 的可能取值为 $0, \space 1, \space 2, \space \dots, \space n$，且 $\mathbb{P}(X = k) = \binom{n}{k} p^k (1 - p)^{n - k}, \space k = 0, \space 1, \space 2, \space \dots, \space n$，记作 $X \sim B(n, \space p)$.

容易验证：
$$
\begin{equation}
\sum\limits_{k = 0}^{n} \mathbb{P}(X = k) = \sum\limits_{k = 0}^{n} \binom{n}{k} p^k (1 - p)^{n - k} = \left[ p + (1 - p) \right]^n = 1.
\end{equation}
$$
二项分布的期望和方差分别为：
$$
\begin{align}
\mathbb{E}(X) &= \sum\limits_{k = 0}^{n} k \binom{n}{k} p^k (1 - p)^{n - k} \nonumber \\
&= np \sum\limits_{k = 1}^{n} \binom{n - 1}{k - 1} p^{k - 1} (1 - p)^{n - k} \nonumber \\
&= np \cdot \left[ p + (1 - p) \right]^{n - 1} \nonumber \\
&= np, \\ \nonumber \\

\mathbb{E}(X^2) &= \sum\limits_{k = 0}^{n} k^2 \binom{n}{k} p^k (1 - p)^{n - k} \nonumber \\
&= \sum\limits_{k = 0}^{n} k(k - 1) \binom{n}{k} p^k (1 - p)^{n - k} + \sum\limits_{k = 0}^{n} k \binom{n}{k} p^k (1 - p)^{n - k} \nonumber \\
&= n(n - 1)p^2 \sum\limits_{k = 2}^{n} \binom{n - 2}{k - 2} p^{k - 2} (1 - p)^{n - k} + np \sum\limits_{k = 1}^{n} \binom{n - 1}{k - 1} p^{k - 1} (1 - p)^{n - k} \nonumber \\
&= n(n - 1)p^2 + np, \nonumber \\ \nonumber \\

\mathrm{Var}(X) &= \mathbb{E}(X^2) - \mathbb{E}^2(X) = np(1 - p).
\end{align}
$$

### 1.3 Poisson 分布

**Poisson 分布**的分布列为：
$$
\begin{equation}
\mathbb{P}(X = k) = \dfrac{\lambda^k}{k!} \mathrm{e}^{-\lambda}, \space k \in \mathbb{N}_+.
\end{equation}
$$
服从 Poisson 分布的随机变量 $X$ 记作 $X \sim P(\lambda)$. 容易验证：
$$
\begin{equation}
\sum\limits_{k = 0}^{\infty} \mathbb{P}(X = k) = \sum\limits_{k = 0}^{\infty} \dfrac{\lambda^k}{k!} \mathrm{e}^{-\lambda} = \mathrm{e}^{-\lambda} \sum\limits_{k = 0}^{\infty} \dfrac{\lambda^k}{k!} = \mathrm{e}^{-\lambda} \cdot \mathrm{e}^{\lambda} = 1.
\end{equation}
$$
Poisson 分布常用于单位时间（单位面积、单位产品等）上的计数过程，如：单位时间内商场的顾客数量、单位时间内某放射性物质放射出的 $\alpha-$粒子数.

Poisson 分布的期望和方差分别为：
$$
\begin{align}
\mathbb{E}(X) &= \sum\limits_{k = 0}^{\infty} k \dfrac{\lambda^k}{k!} \mathrm{e}^{-\lambda} \nonumber \\
&= \lambda \mathrm{e}^{-\lambda} \sum\limits_{k = 1}^{\infty} \dfrac{\lambda^{k - 1}}{(k - 1)!} \nonumber \\
&= \lambda \mathrm{e}^{-\lambda} \mathrm{e}^{\lambda} \nonumber \\
&= \lambda, \\ \nonumber \\

\mathbb{E}(X^2) &= \sum\limits_{k = 0}^{\infty} k^2 \dfrac{\lambda^k}{k!} \mathrm{e}^{-\lambda} \nonumber \\
&= \sum\limits_{k = 0}^{\infty} k(k - 1) \dfrac{\lambda^k}{k!} \mathrm{e}^{-\lambda} + \sum\limits_{k = 0}^{\infty} k \dfrac{\lambda^k}{k!} \mathrm{e}^{-\lambda} \nonumber \\
&= \lambda^2 \mathrm{e}^{-\lambda} \sum\limits_{k = 2}^{\infty} \dfrac{\lambda^{k - 2}}{(k - 2)!} + \lambda \mathrm{e}^{-\lambda} \sum\limits_{k = 1}^{\infty} \dfrac{\lambda^{k - 1}}{(k - 1)!} \nonumber \\
&= \lambda^2 \mathrm{e}^{-\lambda} \mathrm{e}^{\lambda} + \lambda \mathrm{e}^{-\lambda} \mathrm{e}^{\lambda} \nonumber \\
&= \lambda^2 + \lambda, \nonumber \\ \nonumber \\

\mathrm{Var}(X) &= \mathbb{E}(X^2) - \mathbb{E}^2(X) = \lambda.
\end{align}
$$
即：参数 $\lambda$ 既是 Poisson 分布的期望又是 Poisson 分布的方差. 此外，Poisson 分布可以用来近似二项分布.

::: theorem 1.1 Poisson 定理
在 $n$ 重 Bernoulli 试验中，记事件 $A$ 在一次试验中发生的概率为 $p_n$，且当 $n \rightarrow \infty$ 时，$np_n \rightarrow \lambda$，则：
$$
\begin{equation}
\lim\limits_{n \rightarrow \infty} \binom{n}{k} p_n^k (1 - p)^{n - k} = \dfrac{\lambda^k}{k!} \mathrm{e}^{-\lambda}.
\end{equation}
$$
:::
::: proof
记 $np_n = \lambda_n$，$p_n = \dfrac{\lambda_n}{n}$，有：
$$
\begin{align}
\binom{n}{k} p_n^k (1 - p_n)^{n - k} &= \dfrac{\lambda_n^k}{k!} \cdot \left( \dfrac{n!}{n^k (n - k)!} \right) \cdot \left( 1 - \dfrac{\lambda_n}{n} \right)^{n - k} \nonumber \\
&\sim \dfrac{\lambda_n^k}{k!} \cdot 1 \cdot e^{-\lambda_n} \nonumber \\
& \sim \dfrac{\lambda^k}{k!} \mathrm{e}^{-\lambda}. \space (n \rightarrow \infty) \space \square
\end{align}
$$
:::
于是，在二项分布中，若 $n$ 很大，$p$ 很小，则可以用 $P(np)$ 近似 $B(n, \space p)$.

### 1.4 超几何分布

超几何分布的命名来源于**超几何函数**，这里使用更贴近生活的例子（对有限总体进行不放回抽样）对其进行解释：设共有 $N$ 件产品，其中 $M$ 件为次品，从中不放回地抽取 $n \space (n \leq N)$ 件产品，记其中不合格产品的件数为 $X$，则随机变量 $X$ 服从超几何分布，记为 $X \sim H(N, \space M, \space n)$. 超几何分布的分布列为：
$$
\begin{equation}
\mathbb{P}(X = k) = \dfrac{\binom{M}{k} \binom{N - M}{n - k}}{\binom{N}{n}}, \space k = 0, \space 1, \space 2, \space \dots, \space r,
\end{equation}
$$
其中 $r = \min \{ M, \space n \}$. 下面我们利用数学归纳法证明 $\sum\limits_{k = 0}^{r} \mathbb{P}(X = k) = 1$，为方便起见，当 $r > n$ 时，认为 $\binom{n}{r} = 0$. 当 $N = M$ 时，显然成立：
$$
\begin{equation}
\sum\limits_{k = 0}^{r} \binom{M}{k}\binom{N - M}{n - k} = \sum\limits_{k = 0}^{r} \binom{M}{k} \binom{0}{n - k} = \binom{M}{n} = \binom{N}{n}.
\end{equation}
$$
假设上式对 $N$ 成立，则对 $N + 1$，利用等式 $\binom{n}{r} = \binom{n - 1}{r - 1} + \binom{n - 1}{r}$，有：
$$
\begin{align}
\sum\limits_{k = 0}^{r} \binom{M}{k}\binom{N + 1 - M}{n - k} &= \sum\limits_{k = 0}^{r} \binom{M}{k} \left[ \binom{N - M}{n - k - 1} + \binom{N - M}{n - k} \right] \nonumber \\
&= \sum\limits_{k = 0}^{r} \binom{M}{k} \binom{N - M}{n - k - 1} + \sum\limits_{k = 0}^{r} \binom{M}{k} \binom{N - M}{n - k} \nonumber \\
&= \binom{N}{n - 1} + \binom{N}{n} \nonumber \\
&= \binom{N + 1}{n}.
\end{align}
$$
因而有 $\sum\limits_{k = 0}^{r} \mathbb{P}(X = k) = 1$. 超几何分布的期望和方差分别为：
$$
\begin{align}
\mathbb{E}(X) &= \sum\limits_{k = 0}^{r} k \dfrac{\binom{M}{k} \binom{N - M}{n - k}}{\binom{N}{n}} \nonumber \\
&= \dfrac{nM}{N} \sum\limits_{k = 1}^{r} \dfrac{\binom{M - 1}{k - 1} \binom{N - M}{n - k}}{\binom{N - 1}{n - 1}} \nonumber \\
&= \dfrac{nM}{N}, \\ \nonumber \\

\mathbb{E}(X^2) &= \sum\limits_{k = 0}^{r} k^2 \dfrac{\binom{M}{k} \binom{N - M}{n - k}}{\binom{N}{n}} \nonumber \\
&= \sum\limits_{k = 0}^{r} k(k - 1) \dfrac{\binom{M}{k} \binom{N - M}{n - k}}{\binom{N}{n}} + \sum\limits_{k = 0}^{r} k \dfrac{\binom{M}{k} \binom{N - M}{n - k}}{\binom{N}{n}} \nonumber \\
&= \dfrac{n(n - 1) M(M - 1)}{N(N - 1)} \sum\limits_{k = 2}^{r} \dfrac{\binom{M - 2}{k - 2} \binom{N - M}{n - k}}{\binom{N - 2}{n - 2}} + \dfrac{nM}{N} \sum\limits_{k = 1}^{r} \dfrac{\binom{M - 1}{k - 1} \binom{N - M}{n - k}}{\binom{N - 1}{n - 1}}\nonumber \\
&= \dfrac{n(n - 1) M(M - 1)}{N(N - 1)} + \dfrac{nM}{N} \nonumber \\
&= \dfrac{nM [(M - 1)(n - 1) + (N - 1)]}{N(N - 1)}, \nonumber \\ \nonumber \\

\mathrm{Var}(X) &= \mathbb{E}(X^2) - \mathbb{E}^2(X) = \dfrac{nM(N - M)(N - n)}{N^2(N - 1)}.
\end{align}
$$
超几何分布可以用二项分布来近似：当 $n \ll N$ 时，即抽取个数 $n$ 远小于产品总数 $N$ 时，总体中的不合格品率 $p = \dfrac{M}{N}$ 改变微小，故不放回抽样可看作放回抽样. 此时超几何分布可用二项分布近似：
$$
\begin{equation}
\dfrac{\binom{M}{k} \binom{N - M}{n - k}}{\binom{N}{n}} \approx \binom{n}{k} p^k (1 - p)^{n - k}, \space p = \dfrac{M}{N}, \space k = 0, \space 1, \space 2, \space \dots, \space r.
\end{equation}
$$

### 1.5 几何分布

在 Bernoulli 试验序列中，若每次试验中事件 $A$ 发生的概率为 $p$，记 $X$ 为事件 $A$ 首次发生时的试验次数，则 $X$ 的可能取值为 $\mathbb{N}_+$，称随机变量 $X$ 服从**几何分布**，记作 $X \sim Ge(p)$. 类似地，几何分布的命名与**几何级数**有关，因而称之为几何级数. 几何分布的分不列为：
$$
\begin{equation}
\mathbb{P}(X = k) = (1 - p)^{k - 1} p, \space k \in \mathbb{N}_+.
\end{equation}
$$
以下用 $q$ 表示 $1 - p$，则超几何分布的期望和方差分别为：
$$
\begin{align}
\mathbb{E}(X) &= \sum\limits_{k = 0}^{\infty} k p q^{k - 1} = p \sum\limits_{k = 0}^{\infty} kq^{k - 1} = p \sum\limits_{k = 0}^{\infty} \dfrac{\mathrm{d}}{\mathrm{d}q} q^k \nonumber \\
&= p \dfrac{\mathrm{d}}{\mathrm{d}q} \left( \sum\limits_{k = 0}^{\infty} q^k \right) = p \dfrac{\mathrm{d}}{\mathrm{d}q} \left( \dfrac{1}{1 - q} \right) = \dfrac{p}{(1 - q)^2} \nonumber \\
&= \dfrac{1}{p}, \\ \nonumber \\

\mathbb{E}(X^2) &= \sum\limits_{k = 0}^{\infty} k^2 p q^{k - 1} \nonumber \\
&= pq \sum\limits_{k = 0}^{\infty} k(k - 1) q^{k - 2} + p \sum\limits_{k = 0}^{\infty} k q^{k - 1} \nonumber \\
&= pq \sum\limits_{k = 0}^{\infty} \dfrac{\mathrm{d}^2}{\mathrm{d}q^2} q^k - p \sum\limits_{k = 0}^{\infty} \dfrac{\mathrm{d}}{\mathrm{d}q} q^k \nonumber \\
&= pq \dfrac{\mathrm{d}^2}{\mathrm{d}q^2} \left( \sum\limits_{k = 0}^{\infty} q^k \right) + p \dfrac{\mathrm{d}}{\mathrm{d}q} \left( \sum\limits_{k = 0}^{\infty} q^k \right) \nonumber \\
&= pq \dfrac{\mathrm{d}^2}{\mathrm{d}q^2} \left( \dfrac{1}{1 - q} \right) + p \dfrac{\mathrm{d}}{\mathrm{d}q} \left( \dfrac{1}{1 - q} \right) \nonumber \\
&= \dfrac{2pq}{(1 - q)^3} + \dfrac{p}{(1 - q)^2} \nonumber \\
&= \dfrac{2q}{p^2} + \dfrac{1}{p}, \nonumber \\ \nonumber \\

\mathrm{Var}(X) &= \mathbb{E}(X^2) - \mathbb{E}^2(X) = \dfrac{1 - p}{p^2}.
\end{align}
$$
::: theorem 1.2 几何分布的无记忆性
设 $X \sim Ge(p)$，则对任意正整数 $m, \space n$，成立：
$$
\begin{equation}
\mathbb{P}(X > m + n \mid X > m) = \mathbb{P}(X > n).
\end{equation}
$$
:::
::: proof
因为：
$$
\begin{equation}
\mathbb{P}(X > n) = \sum\limits_{k = n + 1}^{\infty} (1 - p)^{k - 1}p = \dfrac{p(1 - p)^n}{1 - (1 - p)} = (1 - p)^n,
\end{equation}
$$
所以对任意正整数 $m, \space n$，条件概率：
$$
\begin{equation}
\mathbb{P}(X > m + n \mid X > m) = \dfrac{\mathbb{P}(X > m + n)}{\mathbb{P}(X > m)} = \dfrac{(1 - p)^{m + n}}{(1 - p)^m} = (1 - p)^n = \mathbb{P}(X > n). \space \square
\end{equation}
$$
:::
该定理的几何解释为：事件 $A$ 在前 $m$ 次试验中未发生，则在此基础上其在 $m + n$ 次试验中未发生的概率只与 $n$ 有关，而与 $m$ 无关（正如“忘记”了前 $m$ 次试验，因而称之为“无记忆性”）.

### 1.6 负二项分布

**负二项分布**是几何分布的一种延申，又称 **Pascal 分布**，其描述的是在 Bernoulli 实验序列中，事件 $A$ 第 $r$ 次发生时的试验次数. 显然，随机变量的取值为 $X \geq r$，记作 $X \sim Nb(r, \space p)$，其中 $p$ 是事件 $A$ 发生的概率. 根据定义，有 $Ge(p) = Nb(1, \space p)$.

假设 $A$ 第 $r$ 次发生时的试验次数为 $k$，则 $A$ 在前 $k - 1$ 次试验中发生了 $r - 1$ 次，故分布列为：
$$
\begin{equation}
\mathbb{P}(X = k) = \binom{k - 1}{r - 1} p^{r - 1} (1 - p)^{k - r} \cdot p = \binom{k - 1}{r - 1} p^r (1 - p)^{k - r}.
\end{equation}
$$
下面我们证明 $\sum\limits_{k = r}^{\infty} \mathbb{P}(X = k) = 1$，首先由 $\binom{\alpha}{k} = \dfrac{\alpha(\alpha - 1) \cdots (\alpha - k + 1)}{k!}$ 知：
$$
\begin{align}
\implies \binom{-\alpha}{k} &= \dfrac{-\alpha(-\alpha - 1) \cdots (-\alpha - k + 1)}{k!} \nonumber \\
&= (-1)^k \dfrac{(\alpha + k - 1)(\alpha + k - 2) \cdot \alpha}{k!} \nonumber \\
&= (-1)^k \binom{\alpha + k - 1}{k}.
\end{align}
$$
因此由广义二项展开式得：
$$
\begin{align}
(x - y)^{-\alpha} &= \sum\limits_{k = 0}^{\infty} \binom{-\alpha}{k} (-y)^k x^{-\alpha - k} \nonumber \\
&= \sum\limits_{k = 0}^{\infty} \binom{\alpha + k - 1}{k} y^k x^{-\alpha - k}.
\end{align}
$$
在负二项分布的分布列中，令 $m = k - r$，则：
$$
\begin{align}
\sum\limits_{k = r}^{\infty} \mathbb{P}(X = k) &= \sum\limits_{k = r}^{\infty} \binom{k - 1}{r - 1} p^r (1 - p)^{k - r} \nonumber \\
&= p^r \sum\limits_{m = 0}^{\infty} \binom{m + r - 1}{r - 1} (1 - p)^m \nonumber \\
&= p^r \sum\limits_{m = 0}^{\infty} \binom{r + m - 1}{m} (1 - p)^m \nonumber \\
&= p^r \cdot [1 - (1 - p)]^{-r} \nonumber \\
&= p^r \cdot p^{-r} \nonumber \\
&= 1.
\end{align}
$$
由于上述推导使用了负二项分布展开，因此该分布称为负二项分布. 负二项分布的期望和方差分别为：
$$
\begin{align}
\mathbb{E}(X) &= \sum\limits_{k = r + 1}^{\infty} k \binom{k - 1}{r - 1} p^r (1 - p)^{k - r} \nonumber \\
&= \dfrac{r}{p} \sum\limits_{k = r + 1}^{\infty} \binom{k}{r} p^{r + 1}(1 - p)^{k - r} \nonumber \\
&= \dfrac{r}{p} \sum\limits_{k = r + 1}^{\infty} \mathbb{P}_{Y \sim Nb(r + 1, \space p)}(Y = k) \nonumber \\
&= \dfrac{r}{p} \\ \nonumber \\

\mathbb{E}(X^2) &= \sum\limits_{k = r + 1}^{\infty} k(k + 1) \binom{k - 1}{r - 1} p^r (1 - p)^{k - r} - \sum\limits_{k = r + 1}^{\infty} k \binom{k - 1}{r - 1} p^r (1 - p)^{k - r}\nonumber \\
&= \dfrac{r(r + 1)}{p^2} \sum\limits_{k = r + 1}^{\infty} \binom{k + 1}{r + 1} p^{r + 2}(1 - p)^{k - r} - \dfrac{r}{p} \sum\limits_{k = r + 1}^{\infty} \binom{k}{r} p^{r + 1}(1 - p)^{k - r} \nonumber \\
&= \dfrac{r(r + 1)}{p^2} \sum\limits_{k' = r + 2}^{\infty} \mathbb{P}_{Y \sim Nb(r + 2, \space p)}(Y = k') - \dfrac{r}{p} \sum\limits_{k = r + 1}^{\infty} \mathbb{P}_{Z \sim Nb(r + 1, \space p)}(Z = k)\nonumber \\
&= \dfrac{r(r + 1)}{p^2} - \dfrac{r}{p} \\ \nonumber \\

\mathrm{Var}(X) &= \mathbb{E}(X^2) - \mathbb{E}^2(X) = \dfrac{r(1 - p)}{p^2}.
\end{align}
$$
若记 $A$ 第 $i$ 次发生时的试验次数为 $X_i \space (i = 1, \space 2, \space \dots, \space r)$，则 $X_i$ 独立同分布且 $X_i \sim Ge(p)$. 此时有 $X = \sum\limits_{i = 1}^{r} X_i \sim Nb(r, \space p)$，即负二项分布的随机变量可分解为 $r$ 个独立同分布的几何分布随机变量之和，几何分布和负二项分布的期望及方差也印证了这点.

## 2. 常用连续分布

### 2.1 均匀分布

若随机变量 $X$ 的密度函数为：
$$
\begin{equation}
p(x) = \begin{cases}
\dfrac{1}{b - a}, & a < x < b \\
0, & \text{otherwise},
\end{cases}
\end{equation}
$$
则称 $X$ 服从区间 $(a, \space b)$ 上的**均匀分布**，记作 $X \sim U(a, \space b)$，其分布函数为：
$$
\begin{equation}
p(x) = \begin{cases}
0, & x < a \\
\dfrac{x - a}{b - a}, & a \leq x < b \\
1, & x \geq b.
\end{cases}
\end{equation}
$$
均匀分布的期望和方差为：
$$
\begin{align}
\mathbb{E}(X) &= \int_{a}^{b} \dfrac{x}{b - a} \mathrm{d}x = \frac{x^2}{2 (b - a)} \Bigg|^{b}_{a} = \dfrac{a + b}{2}, \\ \nonumber \\
\mathbb{E}(X^2) &= \int_{a}^{b} \dfrac{x^2}{b - a} \mathrm{d}x = \frac{x^3}{3 (b - a)} \Bigg|^{b}_{a} = \dfrac{a^2 + ab + b^2}{3}, \nonumber \\ \nonumber \\
\mathrm{Var}(X) &= \mathbb{E}(X^2) - \mathbb{E}^2(X) = \dfrac{(b - a)^2}{12}.
\end{align}
$$

### 2.2 正态分布

若随机变量 $X$ 的密度函数为：
$$
\begin{equation}
p(x) = \dfrac{1}{\sqrt{2 \pi} \sigma} \mathrm{e}^{-\dfrac{(x - \mu)^2}{2 \sigma^2}}, \space -\infty < x < +\infty,
\end{equation}
$$
则称 $X$ 服从**正态分布**，称 $X$ 为**正态变量**，记作 $X \sim N(\mu, \space \sigma^2)$，其中 $\mu \in \mathbb{R}$ 称为**位置参数**，$\sigma > 0$ 称为**尺度参数**. $p(x)$ 的图像为钟形曲线，以 $x = \mu$ 为对称轴，$x = \mu \pm \sigma$ 为曲线的拐点. 固定 $\sigma$，改变 $\mu$ 的值，则 $p(x)$ 的图像左右平移；固定 $\mu$，改变 $\sigma$ 的值，则当 $\sigma$ 减小时，曲线愈发高而细，分布较为集中；$\sigma$ 增大时，曲线愈发矮而粗，分布较为分散. 这说明 $\mu$ 确定了分布的位置，$\sigma$ 确定了分布的尺度.

当 $\mu = 0, \space \sigma = 1$ 时，$N(0, \space 1)$ 称为标准正态分布. 通常记标准正态变量为 $U$，其密度分布函数为：
$$
\begin{equation}
\varphi(u) = \dfrac{1}{\sqrt{2 \pi}} \mathrm{e}^{-\dfrac{u^2}{2}}, \space -\infty < u < +\infty,
\end{equation}
$$
其概率分布函数为：
$$
\begin{equation}
\Phi(u) = \dfrac{1}{\sqrt{2 \pi}} \int_{-\infty}^{u}\mathrm{e}^{-\dfrac{t^2}{2}} \mathrm{d}t, \space -\infty < u < +\infty.
\end{equation}
$$
容易证明 $\Phi(u)$ 满足下述性质：

1. $\Phi(-u) = 1 - \Phi(u)$；
2. $\mathbb{P}(U > u) = 1 - \Phi(u)$；
3. $\mathbb{P}(a < U < b) = \Phi(b) - \Phi(a)$；
4. $\mathbb{P}(\left| U \right| < c) = 2\Phi(c) - 1$.

对于任意正态变量 $X \sim N(\mu, \space \sigma)$，其可以通过线性变换化成标准正态变量：
$$
\begin{align}
U = \dfrac{X - \mu}{\sigma} &\implies F_U(u) = \mathbb{P}(U \leq u) = \mathbb{P}\left(\dfrac{X - \mu}{\sigma} \leq u \right) = \mathbb{P}(X \leq \mu + u\sigma) = F_X(\mu + u\sigma), \nonumber \\
&\implies p_U(u) = \dfrac{\mathrm{d}}{\mathrm{d}u} F_X(X \leq \mu + u\sigma) = p_X(\mu + u\sigma) \cdot \sigma = \dfrac{1}{\sqrt{2 \pi}} \mathrm{e}^{-\dfrac{u^2}{2}}, \nonumber \\
&\implies U = \dfrac{X - \mu}{\sigma} \sim N(0, \space 1).
\end{align}
$$
下面，我们计算标准正态分布的期望和方差：
$$
\begin{align}
\mathbb{E}(U) &= \int_{\mathbb{R}} \dfrac{1}{\sqrt{2 \pi}} u\mathrm{e}^{-\frac{u^2}{2}} \mathrm{d}u = 0 \\ \nonumber \\
\mathbb{E}(U^2) &= \int_{\mathbb{R}} \dfrac{1}{\sqrt{2 \pi}} u^2 \mathrm{e}^{-\frac{u^2}{2}} \mathrm{d}u \nonumber \\
&= \dfrac{1}{\sqrt{2 \pi}} \int_{\mathbb{R}}u \mathrm{d}\left( -\mathrm{e}^{-\frac{u^2}{2}} \right) \nonumber \\
&= \dfrac{1}{\sqrt{2 \pi}} \left( -u\mathrm{e}^{-\frac{u^2}{2}} \Bigg|^{+\infty}_{-\infty} + \int_{\mathbb{R}} \mathrm{e}^{-\frac{u^2}{2}} \mathrm{d}u\right) \nonumber \\
&= \dfrac{1}{\sqrt{2 \pi}} \int_{\mathbb{R}} \mathrm{e}^{-\frac{u^2}{2}} \mathrm{d}u \nonumber \\
&= \dfrac{1}{\sqrt{2 \pi}} \cdot \sqrt{2 \pi} \nonumber \\
&= 1, \nonumber \\ \nonumber \\

\mathrm{Var}(U) &= \mathbb{E}(U^2) - \mathbb{E}^2(U) = 1.
\end{align}
$$
对于一般正态分布 $X$，有 $X = \mu + \sigma U$，根据期望和方差的性质，有：
$$
\begin{equation}
\mathbb{E}(X) = \mu, \space \mathrm{Var}(X) = \sigma^2.
\end{equation}
$$
即 $X$ 的期望即为其位置参数 $\mu$，方差即为其尺度参数的平方 $\sigma^2$.

事实上，非正态随机变量 $X$，若其期望 $\mathbb{E}(X)$ 和方差 $\mathrm{Var}(X)$ 存在，也可定义其**标准化随机变量**：
$$
\begin{equation}
X^* = \dfrac{X - \mathbb{E}(X)}{\sqrt{\mathrm{Var}(X)}},
\end{equation}
$$
显然有 $\mathbb{E}(X^*) = 0$，$\mathrm{Var}(X^*) = 1$.



### 2.3 Gamma 分布

