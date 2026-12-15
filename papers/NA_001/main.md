# Rotch.Math-NumericalAnalysis（RMNA）库结构

## 1. 核心层

包含文件：`include/core.hpp`. 提供了基础的 `C++` 版本检查、RMNA 版本号及基本宏定义.

## 2. 基础层

包含文件：`include/utility.hpp`. 提供了 RMNA 库的基本工具，包括 RMNA 类型库、全局精度控制、数学库、异常控制及算法迭代日志库.

更详细地，`include/utility.hpp` 包含如下头文件：

1. `algorithm`（`C++` 标准库）；
2. `cmath`（`C++` 标准库）；
3. `cstdlib`（`C++` 标准库）；
4. `include/core.hpp`（核心层）；
5. `include/epsilon.hpp`（全局精度控制）；
6. `include/exception.hpp`（异常控制）；
7. `include/type.hpp`（RMNA 类型库，其中包含 `include/poly.hpp`，定义了多项式类）；
8. `include/recorder.hpp`（一元函数迭代日志库）；
9. `include/recorder2.hpp`（多元函数迭代日志库）；

### 3. 功能层

包含文件：

1. `include/nonlinear.hpp`（非线性方程求根算法）；
2. `include/nonlinear_sys.hpp`（非线性方程组求根算法）；
3. `include/interpolation.hpp`（插值算法）.

功能层提供了 RMNA 库支持的所有算法.

更详细地，`include/nonlinear.hpp` 包含如下头文件：

1. `include/bisection.hpp`（二分法求根算法）；
2. `include/newton.hpp`（Newton 法求根算法）；
3. `include/secant.hpp`（割线法求根算法）；
4. `include/regula_falsi.hpp`（Regula Falsi 法求根算法）.

`include/nonlinear_sys.hpp` 包含如下头文件：

1. `include/newton2.hpp`（Newton 法求根算法）.

`include/interpolation.hpp` 包含如下头文件：

1. `include/lagrange.hpp`（Lagrange 插值）；
2. `include/newton3.hpp`（Newton 插值）.

此外，`include/nonlinear.hpp` 还包含 `Project2` 的头文件，详见 `Project2` 的报告.