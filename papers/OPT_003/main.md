# 第三章 负梯度法和最速下降法

## 1. 算法介绍及实现

### 1.1 算法介绍

负梯度法是优化问题中的经典模型，其核心思想是将任意迭代点处沿目标函数下降最快的方向（即：负梯度方向）作为下降方向，再选取特定步长，以达到较大的下降. 具体描述如下：

设有最优化问题 $\min f(\boldsymbol{x}), \space \boldsymbol{x} \in \mathbb{R}^n$，当算法迭代进行到第 $k$ 步时，算法选取一个方向 $\boldsymbol{d}_k \in \mathbb{R}^{n}$ 和步长 $\alpha > 0$，使得：
$$
\begin{equation}
f(\boldsymbol{x}_k + \alpha \boldsymbol{d}_k) < f(\boldsymbol{x}_k).
\end{equation}
$$
设 $f$ 可微，对 $f$ 进行一阶 Taylor 展开，得：
$$
\begin{equation}
f(\boldsymbol{x}_k + \alpha\boldsymbol{d}_k) = f(\boldsymbol{x}_k) + \alpha \boldsymbol{d}_k^{\mathrm{T}} \nabla f(\boldsymbol{x}_k) + o(\alpha \| \boldsymbol{d}_k \|).
\end{equation}
$$
上式表明方向 $\boldsymbol{d}_k$ 必须满足 $\boldsymbol{d}_k^{\mathrm{T}} \nabla f(\boldsymbol{x}_k) < 0$. 限制 $\| \boldsymbol{d}_k \| = 1$，由 Cauchy-Schwarz 不等式得：
$$
\begin{equation}
\vert \boldsymbol{d}_k^{\mathrm{T}} \nabla f(\boldsymbol{x}_k) \vert \leq \| \boldsymbol{d}_k \| \| \nabla f(\boldsymbol{x}_k) \| = \| \nabla f(\boldsymbol{x}_k) \|,
\end{equation}
$$
等号成立当且仅当 $\boldsymbol{d}_k$ 与 $\nabla f(\boldsymbol{x})$ 共线，故当且仅当 $\boldsymbol{d}_k = -\frac{1}{\| \nabla f(\boldsymbol{x}_k) \|} \nabla f(\boldsymbol{x}_k)$ 时，$\boldsymbol{d}_k^{\mathrm{T}} \nabla f(\boldsymbol{x}_k) < 0$ 且达到最小.

记 $\boldsymbol{d}_k = -\nabla f(\boldsymbol{x}_k)$，称 $\boldsymbol{d}_k$ 为**最速下降方向**（负梯度方向），以最速下降方向为迭代方向的迭代法称为**负梯度法**. 特别地，采用精确线搜索步长的负梯度法称为**最速下降法**（Steepest Descent, SD）. 

### 1.2 算法实现

下面给出负梯度法的 `matlab` 代码：

```matlab
function [x_opt, f_opt, history] = steepest_descent(f, grad_f, x0, max_iter, epsilon, alpha_fun)
  % [Args]
  %   f: target function
  %   grad_f: gradient of target function
  %   x0: initial point
  %   max_iter: max iterations
  %   epsilon: epsilon
  %   alpha_fun: function to compute step size (optional)
  %              Default: @exact_line_search
  %              Signature: alpha = alpha_fun(f, x, d)
  % [Returns]
  %   x_opt: optimal solution
  %   f_opt: optimal function value
  %   history: history of iteration

  % Set default step size function if not provided
  if nargin < 6 || isempty(alpha_fun)
    alpha_fun = @exact_line_search;
  end

  % Check if the provided alpha function is valid
  if ~isa(alpha_fun, 'function_handle')
    error('alpha_fun must be a function handle');
  end

  % Construct history
  history.x = zeros(length(x0), max_iter + 1);
  history.f = zeros(1, max_iter + 1);
  history.grad_norm = zeros(1, max_iter + 1);
  history.alpha = zeros(1, max_iter);
    
  % Init
  x_k = x0;
  history.x(:, 1) = x0;
  history.f(1) = f(x0);
  history.grad_norm(1) = norm(grad_f(x0));
    
  % Iteration
  for k = 1 : max_iter
    g_k = grad_f(x_k);
    grad_norm = norm(g_k);

	% Converged
    if grad_norm < epsilon
      break;
    end
    
    d_k = -g_k;    
    alpha_k = alpha_fun(f, x_k, d_k);
    x_k = x_k + alpha_k * d_k;
        
    history.x(:, k + 1) = x_k;
    history.f(k + 1) = f(x_k);
    history.grad_norm(k + 1) = grad_norm;
    history.alpha(k) = alpha_k;
  end
  
  % Result
  x_opt = x_k;
  f_opt = f(x_k);
end

```

上述代码中，若指定 `alpha_fun= @exact_line_search`，则算法为最速下降法，其中 `@exact_line_search` 函数实现如下：

```matlab
function alpha = exact_line_search(f, x, d)
  phi = @(alpha) f(x + alpha * d);
  alpha_max = 1.0;

  h = 1e-6;
  d_phi_max = (phi(alpha_max + h) - phi(alpha_max)) / h;
  while d_phi_max < 0
    alpha_max = alpha_max * 2;
    d_phi_max = (phi(alpha_max + h) - phi(alpha_max)) / h;
  end

  options = optimset('TolX', 1e-8, 'Display', 'off');
  alpha = fminbnd(phi, 0, alpha_max, options);
end
  
```

### 1.3 算法测试

我们使用 Rosenbrock 函数进行测试. Rosenbrock 函数是优化领域的著名检验函数，其解析式为：
$$
\begin{equation}
f(x_1, \space x_2) = 100 (x_2 - x_1^2)^2 + (1 - x_1)
\end{equation}
$$
显然其有极小值点 $(x_1^*, \space x_2^*) = (1, \space 1)$. 我们给出其等高线图和 3D 图：

![3-2](src/3-1.png)

我们使用上述代码，以 $x_0 = (-1.2, \space 1)$ 为初始点，对 Rosenbrock 函数进行优化迭代 $10000$ 次，记录开始几次和结束几次的迭代信息，有：

```
==========================================================================================
Iter	 x1		 x2		 f(x)		 ||grad||	 Step Size	 Dist to Opt
==========================================================================================
0	     -1.2000 1.0000	 2.4200e+01	 2.3287e+02	 -	 		 2.2000e+00
1	     1.4409	 2.0779	 1.9469e-01	 2.3287e+02	 0.012249	 1.1646e+00
2	     1.4411	 2.0775	 1.9460e-01	 3.8478e-01	 0.001233	 1.1642e+00
3	     1.4407	 2.0773	 1.9451e-01	 4.3813e-01	 0.000951	 1.1640e+00
4	     1.4408	 2.0769	 1.9442e-01	 3.8466e-01	 0.001233	 1.1636e+00
5	     1.4405	 2.0767	 1.9433e-01	 4.3796e-01	 0.000951	 1.1633e+00
6	     1.4406	 2.0763	 1.9423e-01	 3.8454e-01	 0.001234	 1.1630e+00
7	     1.4403	 2.0761	 1.9414e-01	 4.3779e-01	 0.000952	 1.1627e+00
8	     1.4404	 2.0757	 1.9405e-01	 3.8443e-01	 0.001234	 1.1624e+00
9	     1.4400	 2.0755	 1.9396e-01	 4.3762e-01	 0.000952	 1.1621e+00
............
9991	 1.0009	 1.0019	 8.8146e-07	 1.1195e-03	 0.002273	 2.1013e-03
9992	 1.0009	 1.0019	 8.8004e-07	 1.2661e-03	 0.001774	 2.0998e-03
9993	 1.0009	 1.0019	 8.7862e-07	 1.1177e-03	 0.002273	 2.0979e-03
9994	 1.0009	 1.0019	 8.7720e-07	 1.2640e-03	 0.001774	 2.0964e-03
9995	 1.0009	 1.0019	 8.7579e-07	 1.1159e-03	 0.002273	 2.0945e-03
9996	 1.0009	 1.0019	 8.7437e-07	 1.2620e-03	 0.001774	 2.0930e-03
9997	 1.0009	 1.0019	 8.7296e-07	 1.1141e-03	 0.002273	 2.0911e-03
9998	 1.0009	 1.0019	 8.7155e-07	 1.2600e-03	 0.001774	 2.0897e-03
9999	 1.0009	 1.0019	 8.7015e-07	 1.1123e-03	 0.002273	 2.0878e-03
10000	 1.0009	 1.0019	 8.6874e-07	 1.2579e-03	 0.001774	 2.0863e-03
```

此外，我们给出如下可视化结果图：

![3-2](src/3-2.png)

## 2. 负梯度法的全局收敛性

本节将说明对于**梯度 Lipschitz 连续凸函数**而言，若在负梯度法中选取**固定步长**，则负梯度法具有**全局收敛性**. 首先我们给出如下引理：

::: lemma 3.1
设 $f(\boldsymbol{x})$ 是 $\mathbb{R}^{n}$ 上的 $L$-Lipschitz 连续函数，则：
$$
\begin{equation}
f(\boldsymbol{x}) - f(\boldsymbol{y}) - \nabla f(\boldsymbol{y})^{\mathrm{T}} (\boldsymbol{x} - \boldsymbol{y}) \leq \frac{L}{2} \| \boldsymbol{x} - \boldsymbol{y} \|^2.
\end{equation}
$$
:::
证明见附录.

::: theorem 3.2 负梯度法的全局收敛性
设 $f(\boldsymbol{x})$ 是 $\mathbb{R}^{n}$ 上的 $L$-Lipschitz 连续凸函数，且有全局唯一极小值点 $\boldsymbol{x}^*$，则对优化问题 $\min f(\boldsymbol{x}), \space \boldsymbol{x} \in \mathbb{R}^{n}$ 使用固定步长 $\alpha = \frac{1}{L}$ 的负梯度法产生的迭代序列 $\{\boldsymbol{x}_k\}$ 满足：
$$
\begin{equation}
\begin{cases}
\| \nabla f(\boldsymbol{x}_k) \| \leq \dfrac{L^2}{\sqrt{k(k + 1)}} \| \boldsymbol{x}_0 - \boldsymbol{x}^* \|, \\
f(\boldsymbol{x}_k) - f(\boldsymbol{x}^*) \leq \dfrac{L}{2(k + 1)} \| \boldsymbol{x}_0 - \boldsymbol{x}^* \|.
\end{cases}
\end{equation}
$$
:::
::: proof
定义函数 $g(\boldsymbol{y}; \boldsymbol{x}) = f(\boldsymbol{y}) - \nabla f(\boldsymbol{x})^{\mathrm{T}} \boldsymbol{y}$，其中 $\boldsymbol{x}$ 是参数，显然 $g(\boldsymbol{y}; \boldsymbol{x})$ 仍是凸函数，且 $\boldsymbol{x}$ 是其全局唯一极小值点，其梯度为：
$$
\begin{equation}
\nabla g(\boldsymbol{y}; \boldsymbol{x}) = \nabla f(\boldsymbol{y}) - \nabla f(\boldsymbol{x}).
\end{equation}
$$
应用 $\text{Lem 3.1}$，得：
$$
\begin{align}
f(\boldsymbol{x}) - f(\boldsymbol{y}) - \nabla f(\boldsymbol{x})^{\mathrm{T}} (\boldsymbol{x} - \boldsymbol{y}) &= g(\boldsymbol{x}; \boldsymbol{x}) - g(\boldsymbol{y}; \boldsymbol{x}) \nonumber \\
&\leq g\left(\boldsymbol{y} - \frac{1}{L} \nabla g(\boldsymbol{y}; \boldsymbol{x}); \boldsymbol{x} \right) - g(\boldsymbol{y}; \boldsymbol{x}) \nonumber \\
&\leq \nabla g(\boldsymbol{y}; \boldsymbol{x}) \left(-\frac{1}{L} \nabla g(\boldsymbol{y}; \boldsymbol{x}) \right) + \frac{L}{2} \| -\frac{1}{L} \nabla g(\boldsymbol{y}; \boldsymbol{x}) \|^2 \nonumber \\
&= -\frac{1}{2L} \| \nabla g(\boldsymbol{y}; \boldsymbol{x}) \|^2 \nonumber \\
&= -\frac{1}{2L} \| \nabla f(\boldsymbol{y}) - \nabla f(\boldsymbol{x}) \|^2.
\end{align}
$$
类似地，有：
$$
\begin{equation}
f(\boldsymbol{y}) - f(\boldsymbol{x}) - \nabla f(\boldsymbol{y})^{\mathrm{T}} (\boldsymbol{y} - \boldsymbol{x}) \leq -\frac{1}{2L} \| \nabla f(\boldsymbol{y}) - \nabla f(\boldsymbol{x}) \|^2.
\end{equation}
$$
将式 $(8)$ 与式 $(9)$ 相加，得：
$$
\begin{equation}
(\nabla f(\boldsymbol{x}) - \nabla f(\boldsymbol{y}))^{\mathrm{T}} (\boldsymbol{x} - \boldsymbol{y}) \geq \frac{1}{L} \| f(\boldsymbol{x}) - f(\boldsymbol{y}) \|^2.
\end{equation}
$$
记 $\boldsymbol{u}_k = \boldsymbol{x}_k - \boldsymbol{x}^*$，$v = f(\boldsymbol{x}_k) - f(\boldsymbol{x}^*)$，$\boldsymbol{g}_k = \nabla f(\boldsymbol{x}_k)$，则：
$$
\begin{equation}
\boldsymbol{x}_{k + 1} - \boldsymbol{x}_k = -\frac{1}{L} \boldsymbol{g}_k.
\end{equation}
$$
在式 $(10)$ 中，令 $\boldsymbol{x} = \boldsymbol{x}_{k + 1}$，$\boldsymbol{y} = \boldsymbol{x}_k$，则有：
$$
\begin{equation}
-\frac{1}{L} (\boldsymbol{g}_{k + 1} - \boldsymbol{g}_k)^{\mathrm{T}} \boldsymbol{g}_k = (\boldsymbol{g}_{k + 1} - \boldsymbol{g}_k)^{\mathrm{T}} (\boldsymbol{x}_{k + 1} - \boldsymbol{x}_k) \geq \frac{1}{L} \| \boldsymbol{g}_{k + 1} - \boldsymbol{g}_{k} \|^2,
\end{equation}
$$
整理可得：
$$
\begin{equation}
\boldsymbol{g}_k^{\mathrm{T}} \boldsymbol{g}_k \geq \boldsymbol{g}_{k + 1}^{\mathrm{T}} \boldsymbol{g}_{k + 1} \implies \| \boldsymbol{g}_{k + 1} \| < \| \boldsymbol{g}_k \|.
\end{equation}
$$
这表明 $\{ \| \boldsymbol{g}_k \|\}$ 是单调递减的. 在式 $(8)$ 中，令 $\boldsymbol{x} = \boldsymbol{x}_{k + 1}$，$\boldsymbol{y} = \boldsymbol{x}^*$，则有：
$$
\begin{align}
v_k = f(\boldsymbol{x}_k) - f(\boldsymbol{x}^*) &\leq \boldsymbol{g}_k^{\mathrm{T}}\boldsymbol{u}_k - \frac{1}{2L} \| \boldsymbol{g}_k \|^2 \nonumber \\
&= -L (\boldsymbol{x}_{k + 1} - \boldsymbol{x}_k)^{\mathrm{T}} \boldsymbol{u}_k - \frac{1}{2L} \| L (\boldsymbol{x}_{k + 1} - \boldsymbol{x}_k) \|^2 \nonumber \\
&= -\frac{L}{2} [2(\boldsymbol{x}_{k + 1} - \boldsymbol{x}_k)^{\mathrm{T}} \boldsymbol{u}_k + (\boldsymbol{x}_{k + 1} - \boldsymbol{x}_k)^{\mathrm{T}} (\boldsymbol{x}_{k + 1} - \boldsymbol{x}_k)] \nonumber \\
&= -\frac{L}{2} [2(\boldsymbol{u}_{k + 1} - \boldsymbol{u}_k)^{\mathrm{T}} \boldsymbol{u}_k + (\boldsymbol{u}_{k + 1} - \boldsymbol{u}_k)^{\mathrm{T}} (\boldsymbol{u}_{k + 1} - \boldsymbol{u}_k)] \nonumber \\
&= \frac{L}{2} (\| \boldsymbol{u}_k \|^2 - \| \boldsymbol{u}_{k + 1} \|^2).
\end{align}
$$
将式 $(14)$ 从 $0$ 累加到 $k$，得：
$$
\begin{equation}
\sum\limits_{l = 0}^{k} v_l \leq \frac{L}{2} (\| \boldsymbol{u}_0 \|^2 - \| \boldsymbol{u}_{k + 1} \|^2) \leq \frac{L}{2} \| \boldsymbol{u}_0 \|^2.
\end{equation}
$$
再次使用式 $(8)$，令 $\boldsymbol{x} = \boldsymbol{x}_k$，$\boldsymbol{y} = \boldsymbol{x}_{k + 1}$，则：
$$
\begin{align}
v_{k + 1} - v_k &= f(\boldsymbol{x}_{k + 1}) - f(\boldsymbol{x}_k) \nonumber \\
&\leq \boldsymbol{g}_{k + 1}^{\mathrm{T}} \left(-\frac{1}{L} \boldsymbol{g}_k\right) - \frac{1}{2L} \| \boldsymbol{g}_{k + 1} - \boldsymbol{g}_k \|^2 \nonumber \\
&= -\frac{1}{2L} (\| \boldsymbol{g}_{k + 1} \|^2 + \| \boldsymbol{g}_k \|^2).
\end{align}
$$
将式 $(16)$ 从 $0$ 累加到 $k$，得：
$$
\begin{align}
\sum\limits_{l = 0}^{k} v_l &= \sum\limits_{l = 0}^{k} v_l(l + 1 - l) \nonumber \\
&= \sum\limits_{l = 0}^{k} v_l (l + 1) - \sum\limits_{l = 0}^{k} v_l l \nonumber \\
&= \sum\limits_{l = 1}^{k + 1} v_{l - 1} l - \sum\limits_{l = 1}^{k} v_l l \nonumber \\
&= v_k (k + 1) + \sum\limits_{l = 1}^{k} (v_{l - 1} - v_l) l \nonumber \\
&\geq v_k (k + 1) + \sum\limits_{l = 1}^{k} \frac{l}{2L} (\| \boldsymbol{g}_l \|^2 + \| \boldsymbol{g}_{l - 1} \|^2) \nonumber \\
&\geq v_k (k + 1) + \frac{k(k + 1)}{2L} \| \boldsymbol{g}_k \|^2.
\end{align}
$$
其中最后一个不等式用到了 $\{ \| \boldsymbol{g}_k \|\}$ 的单调性. 联立式 $(15)$ 及式 $(17)$，有：
$$
\begin{equation}
(k + 1) v_k + \frac{k(k + 1)}{2L} \| \boldsymbol{g}_k \|^2 \leq \frac{L}{2} \| \boldsymbol{u}_0 \|^2.
\end{equation}
$$
注意到等式左边都大于 $0$，于是有：
$$
\begin{equation}
\begin{cases}
(k + 1) v_k \leq \dfrac{L}{2} \| \boldsymbol{u}_0 \|^2, \\
\dfrac{k(k + 1)}{2L} \| \boldsymbol{g}_k \|^2 \leq \frac{L}{2} \| \boldsymbol{u}_0 \|^2.
\end{cases}
\end{equation}
$$
将式 $(19)$ 整理后得到式 $(6)$，定理得证. $\square$ 
:::

::: remark
上述定理也说明，该负梯度法至少是**线性收敛**的.
:::

若使用固定步长，可定义固定步长函数：

```matlab
function alpha = fixed_alpha(L)
  alpha = 1 / L;
end

% alpha_fixed = @(f, x, d) fixed_alpha(L);
```

## 3. 正定二次函数的最速下降法

### 3.1 精确线搜索

考虑正定二次函数 $f(\boldsymbol{x}) = \frac{1}{2} \boldsymbol{x}^{\mathrm{T}} \boldsymbol{Gx} + \boldsymbol{b}^{\mathrm{T}}\boldsymbol{x}$，其中 $\boldsymbol{G} \in \mathbb{R}^{n \times n}$ 对称正定，其极小值点 $\boldsymbol{x}^*$ 为线性方程组 $\boldsymbol{Gx} = \boldsymbol{b}$ 的解. 对于当前迭代点 $\boldsymbol{x}_k$，负梯度方向为 $\boldsymbol{d}_k = -\nabla f(\boldsymbol{x}_k) = -\boldsymbol{Gx}_k - \boldsymbol{b}$. 考察 $\min\limits_{\alpha > 0} f\left(\boldsymbol{x}_k - \alpha \nabla f(\boldsymbol{x}_k) \right)$，有：
$$
\begin{align}
\frac{\mathrm{d}}{\mathrm{d}\alpha} f\left(\boldsymbol{x}_k - \alpha \nabla f(\boldsymbol{x}_k) \right) &= \nabla f\left(\boldsymbol{x}_k - \alpha \nabla f(\boldsymbol{x}_k) \right)^{\mathrm{T}} \nabla f(\boldsymbol{x}_k) = 0 \nonumber \\
\implies \alpha &= \frac{\nabla f(\boldsymbol{x}_k)^{\mathrm{T}} \nabla f(\boldsymbol{x}_k)}{\nabla f(\boldsymbol{x}_k)^{\mathrm{T}} \boldsymbol{G} \nabla f(\boldsymbol{x}_k)}.
\end{align}
$$
于是正定二次函数的最速下降法迭代公式为：
$$
\begin{equation}
\boldsymbol{x}_{k + 1} = \boldsymbol{x}_k - \frac{\boldsymbol{g}_k^{\mathrm{T}} \boldsymbol{g}_k}{\boldsymbol{g}_k^{\mathrm{T}} \boldsymbol{G} \boldsymbol{g}_k} \cdot \boldsymbol{g}_k, \space \boldsymbol{g}_k = \nabla f(\boldsymbol{x}_k).
\end{equation}
$$

此时可使用如下步长计算函数：

```matlab
function alpha = quadratic_alpha(G, b, x)
  g = G * x + b;
  numerator = g' * g;
  denominator = g' * G * g;
  alpha = numerator / denominator;
end

% alpha_quad = @(f, x, d) quadratic_alpha(G, b, x);

```

### 3.2 收敛性

下面，我们讨论正定二次函数的最速下降法的收敛速度，首先给出引理：

::: lemma 3.3 Kantorovich 不等式
设 $\boldsymbol{G} \in \mathbb{R}^{n \times n}$ 对称正定，则对任意 $\boldsymbol{x} \in \mathbb{R}^n \setminus \{ \boldsymbol{0} \}$，成立：
$$
\begin{align}
\frac{(\boldsymbol{x}^{\mathrm{T}} \boldsymbol{x})^{2}}{(\boldsymbol{x}^{\mathrm{T}} \boldsymbol{G} \boldsymbol{x}) \cdot (\boldsymbol{x}^{\mathrm{T}} \boldsymbol{G}^{-1} \boldsymbol{x})} \geq \frac{4 \lambda_{\max} \lambda_{\min}}{(\lambda_{\max} + \lambda_{\min})^2}.
\end{align}
$$
其中 $\lambda_{\max}$ 和 $\lambda_{\min}$ 分别为矩阵 $\boldsymbol{G}$ 的最大、最小特征值.
:::

证明见附录.

定义 $\| \boldsymbol{x} \|_{\boldsymbol{G}} = \boldsymbol{x}^{\mathrm{T}} \boldsymbol{Gx}$，称为 $\boldsymbol{G}$ 度量意义下范数，易知 $\frac{1}{2} \| \boldsymbol{x}_k - \boldsymbol{x}^* \|_{\boldsymbol{G}}^2 = f(\boldsymbol{x}_k) - f(\boldsymbol{x}^*)$. 即在 $\boldsymbol{G}$ 度量意义下，$\boldsymbol{x}_k$ 的误差等价于它与目标函数值 $f(\boldsymbol{x}_k)$ 的误差，我们可以给出如下定理：

::: theorem 3.4 正定二次函数最速下降法的收敛性
对正定二次函数，最速下降方法的收敛速度为：
$$
\begin{equation}
\frac{\| \boldsymbol{x}_{k + 1} - \boldsymbol{x}^* \|_{\boldsymbol{G}}^2}{\| \boldsymbol{x}_k - \boldsymbol{x}^* \|_{\boldsymbol{G}}^2} \leq \left( \frac{\lambda_{\max} - \lambda_{\min}}{\lambda_{\max} + \lambda_{\min}} \right)^2.
\end{equation}
$$
:::
::: proof
由式 $(21)$ 得：
$$
\begin{equation}
f(\boldsymbol{x}_{k + 1}) = f(\boldsymbol{x}_k) - \frac{1}{2} \frac{(\boldsymbol{g}_k^{\mathrm{T}} \boldsymbol{g}_k)^2}{\boldsymbol{g}_k^{\mathrm{T}} \boldsymbol{Gg}_k}.
\end{equation}
$$
由于 $\boldsymbol{Gx}^* = -\boldsymbol{b}$，故 $f(\boldsymbol{x}^*) = -\frac{1}{2} \boldsymbol{b}^{\mathrm{T}} \boldsymbol{G}^{-1} \boldsymbol{b}$，从而有：
$$
\begin{align}
\frac{f(\boldsymbol{x}_{k + 1}) - f(\boldsymbol{x}^*)}{f(\boldsymbol{x}_{k}) - f(\boldsymbol{x}^*)} &= \frac{f(\boldsymbol{x}_k) - \frac{1}{2} \frac{(\boldsymbol{g}_k^{\mathrm{T}} \boldsymbol{g}_k)^2}{\boldsymbol{g}_k^{\mathrm{T}} \boldsymbol{Gg}_k} - f(\boldsymbol{x}^*)}{f(\boldsymbol{x}_{k}) - f(\boldsymbol{x}^*)} \nonumber \\
&= 1 - \frac{\frac{1}{2} \frac{(\boldsymbol{g}_k^{\mathrm{T}} \boldsymbol{g}_k)^2}{\boldsymbol{g}_k^{\mathrm{T}} \boldsymbol{Gg}_k}}{\frac{1}{2} \boldsymbol{x}_k^{\mathrm{T}} \boldsymbol{Gx}_k + \boldsymbol{b}^{\mathrm{T}}\boldsymbol{x}_k + \frac{1}{2} \boldsymbol{b}^{\mathrm{T}} \boldsymbol{G}^{-1} \boldsymbol{b}} \nonumber \\
&= 1 - \frac{\frac{(\boldsymbol{g}_k^{\mathrm{T}} \boldsymbol{g}_k)^2}{\boldsymbol{g}_k^{\mathrm{T}} \boldsymbol{Gg}_k}}{(\boldsymbol{Gx}_k + \boldsymbol{b})^{\mathrm{T}}\boldsymbol{G}^{-1}(\boldsymbol{Gx}_k + \boldsymbol{b})} \nonumber \\
&= 1 - \frac{(\boldsymbol{g}_k^{\mathrm{T}} \boldsymbol{g}_k)^2}{(\boldsymbol{g}_k^{\mathrm{T}} \boldsymbol{Gg}_k)(\boldsymbol{g}_k^{\mathrm{T}} \boldsymbol{G}^{-1} \boldsymbol{g}_k)}.
\end{align}
$$
由 $\text{Lem 3.3}$ 可得：
$$
\begin{equation}
\frac{\| \boldsymbol{x}_{k + 1} - \boldsymbol{x}^* \|_{\boldsymbol{G}}^2}{\| \boldsymbol{x}_k - \boldsymbol{x}^* \|_{\boldsymbol{G}}^2} \leq \left( \frac{\lambda_{\max} - \lambda_{\min}}{\lambda_{\max} + \lambda_{\min}} \right)^2.
\end{equation}
$$
:::


### 3.3 敏度分析

## 附录

### A. Lem 3.1 的证明



### B. Lem 3.3 的证明

::: lemma 3.3 Kantorovich 不等式
设 $\boldsymbol{G} \in \mathbb{R}^{n \times n}$ 对称正定，则对任意 $\boldsymbol{x} \in \mathbb{R}^n \setminus \{ \boldsymbol{0} \}$，成立：
$$
\begin{align}
\frac{(\boldsymbol{x}^{\mathrm{T}} \boldsymbol{x})^{2}}{(\boldsymbol{x}^{\mathrm{T}} \boldsymbol{G} \boldsymbol{x}) \cdot (\boldsymbol{x}^{\mathrm{T}} \boldsymbol{G}^{-1} \boldsymbol{x})} \geq \frac{4 \lambda_{\max} \lambda_{\min}}{(\lambda_{\max} + \lambda_{\min})^2}.
\end{align}
$$
其中 $\lambda_{\max}$ 和 $\lambda_{\min}$ 分别为矩阵 $\boldsymbol{G}$ 的最大、最小特征值.
:::

::: proof
由于 $\boldsymbol{G}$ 实对称，因此存在正交矩阵 $\boldsymbol{U}$，使得 $\boldsymbol{G} = \boldsymbol{U}^{\mathrm{T}} \boldsymbol{\Lambda} \boldsymbol{U}$，其中 $\boldsymbol{\Lambda} = \mathrm{diag}(\lambda_1, \space \lambda_2, \space \dots, \space \lambda_n)$，$\lambda_i > 0\space (i \in [n])$ 是 $\boldsymbol{G}$ 特征值构成的对角阵（不妨设 $\lambda_1 < \lambda_2 < \cdots < \lambda_n$）. 记 $\boldsymbol{y} = \boldsymbol{Ux}, \space a_i = y_i^2$，则：
$$
\begin{align}
\frac{(\boldsymbol{x}^{\mathrm{T}} \boldsymbol{G} \boldsymbol{x}) \cdot (\boldsymbol{x}^{\mathrm{T}} \boldsymbol{G}^{-1} \boldsymbol{x})}{(\boldsymbol{x}^{\mathrm{T}} \boldsymbol{x})^{2}}
&= \frac{(\boldsymbol{x}^{\mathrm{T}} \boldsymbol{U}^{\mathrm{T}} \boldsymbol{\Lambda} \boldsymbol{U} \boldsymbol{x}) \cdot (\boldsymbol{x}^{\mathrm{T}} \boldsymbol{U}^{\mathrm{T}} \boldsymbol{\Lambda}^{-1} \boldsymbol{U} \boldsymbol{x})}{(\boldsymbol{x}^{\mathrm{T}} \boldsymbol{x})^{2}} \nonumber \\
&= \frac{(\boldsymbol{y}^{\mathrm{T}} \boldsymbol{\Lambda} \boldsymbol{y}) \cdot (\boldsymbol{y}^{\mathrm{T}} \boldsymbol{\Lambda}^{-1} \boldsymbol{y})}{(\boldsymbol{y}^{\mathrm{T}} \boldsymbol{y})^{2}} \nonumber \\
&= \frac{\left( \sum\limits_{i = 1}^{n} \lambda_i y_i^2 \right) \cdot \left( \sum\limits_{i = 1}^{n} \lambda_i^{-1} y_i^2 \right)}{\left( \sum\limits_{i = 1}^{n} y_i^2 \right)^2} \nonumber \\
&= \frac{\left( \sum\limits_{i = 1}^{n} \lambda_i a_i \right) \cdot \left( \sum\limits_{i = 1}^{n} \lambda_i^{-1} a_i \right)}{\left( \sum\limits_{i = 1}^{n} a_i \right)^2}.
\end{align}
$$
不妨设 $\sum\limits_{i = 1}^{n} a_i = 1$，则式 $(3)$ 等价于：
$$
\begin{equation}
\left( \sum\limits_{i = 1}^{n} \lambda_i a_i \right) \cdot \left( \sum\limits_{i = 1}^{n} \lambda_i^{-1} a_i \right) \leq \frac{(\lambda_1 + \lambda_n)^2}{4 \lambda_1 \lambda_n}.
\end{equation}
$$
其中式 $(5)$ 也称为 **Kantorovich 不等式的标量形式**. 构造：
$$
\begin{equation}
f(z) = \left( \sum\limits_{i = 1}^{n} \lambda_i^{-1} a_i \right) z^2 - \left( \frac{\lambda_1 + \lambda_n}{\sqrt{\lambda_1 \lambda_2}} \right) z + \left( \sum\limits_{i = 1}^{n} \lambda_i a_i \right),
\end{equation}
$$
则式 $(5)$ 等价于式 $(6)$ 的判别式 $\Delta \geq 0$. 下面说明存在 $z_0 \in \mathbb{R}$，使得 $f(z_0) \leq 0$，于是命题得证：
$$
\begin{align}
f \left( \sqrt{\lambda_1 \lambda_n} \right) &= \lambda_1 \lambda_n \left( \sum\limits_{i = 1}^{n} \lambda_i^{-1} a_i \right) - (\lambda_1 + \lambda_2) + \left( \sum\limits_{i = 1}^{n} \lambda_i a_i \right) \nonumber \\
&= \lambda_1 \lambda_n \left( \lambda_1^{-1} a_1 + \lambda_2^{-1} a_2 + \sum\limits_{i = 2}^{n - 1} \lambda_i^{-1} a_i \right) - (\lambda_1 + \lambda_2) + \left( \lambda_1 a_1 + \lambda_2 a_2 + \sum\limits_{i = 2}^{n - 1} \lambda_i a_i \right) \nonumber \\
&= (a_1 + a_n - 1)(\lambda_1 + \lambda_n) + \lambda_1 \lambda_2 \left( \sum\limits_{i = 2}^{n - 1} \lambda_i^{-1} a_i \right) + \left( \sum\limits_{i = 2}^{n - 1} \lambda_i a_i \right) \nonumber \\
&= \left( a_1 + a_n - \sum\limits_{i = 1}^{n}a_i \right)(\lambda_1 + \lambda_n) + \lambda_1 \lambda_2 \left( \sum\limits_{i = 2}^{n - 1} \lambda_i^{-1} a_i \right) + \left( \sum\limits_{i = 2}^{n - 1} \lambda_i a_i \right) \nonumber \\
&= -(\lambda_1 + \lambda_n)\left(\sum\limits_{i = 2}^{n - 1} a_i\right) + \lambda_1 \lambda_2 \left( \sum\limits_{i = 2}^{n - 1} \lambda_i^{-1} a_i \right) + \left( \sum\limits_{i = 2}^{n - 1} \lambda_i a_i \right) \nonumber \\
&= \sum\limits_{i = 2}^{n - 1} \left[ a_i (\lambda_1 \lambda_n \lambda_i^{-1} + \lambda_i - \lambda_1 - \lambda_n)\right] \nonumber \\
&= \sum\limits_{i = 2}^{n - 1} \left[ a_i \lambda_i^{-1} (\lambda_i^2 - (\lambda_1 + \lambda_n) \lambda_i + \lambda_1 \lambda_n)\right] \nonumber \\
&= \sum\limits_{i = 2}^{n - 1} \left[ a_i \lambda_i^{-1} (\lambda_i - \lambda_1) (\lambda_i - \lambda_n)\right].
\end{align}
$$
由于 $\lambda_1 \leq \lambda_i \leq \lambda_n$，故 $(\lambda_i - \lambda_1) (\lambda_i - \lambda_n) < 0$，所以 $f \left( \sqrt{\lambda_1 \lambda_n} \right) \leq 0$，从而 $\Delta \geq 0$，原命题得证. $\square$ 
:::
