# PyTorch-GPU 环境搭建

关联文件：`./src/env`.

## 1. CUDA 安装

CUDA (Compute Unified Device Architecture)，是一种由 NVIDIA 推出的通用并行计算架构，该架构使 GPU 能够解决复杂的计算问题. 首先，我们使用如下命令检测显卡驱动对 CUDA 的支持情况：

```bash
nvidia-smi
```

本机的输出结果为：

```bash
Mon Nov  3 15:13:33 2025
+-----------------------------------------------------------------------------------------+
| NVIDIA-SMI 581.57                 Driver Version: 581.57         CUDA Version: 13.0     |
+-----------------------------------------+------------------------+----------------------+
| GPU  Name                  Driver-Model | Bus-Id          Disp.A | Volatile Uncorr. ECC |
| Fan  Temp   Perf          Pwr:Usage/Cap |           Memory-Usage | GPU-Util  Compute M. |
|                                         |                        |               MIG M. |
|=========================================+========================+======================|
|   0  NVIDIA GeForce RTX 4060 ...  WDDM  |   00000000:01:00.0  On |                  N/A |
| N/A   43C    P5              6W /  130W |    1368MiB /   8188MiB |      3%      Default |
|                                         |                        |                  N/A |
+-----------------------------------------+------------------------+----------------------+

+-----------------------------------------------------------------------------------------+
| Processes:                                                                              |
|  GPU   GI   CI              PID   Type   Process name                        GPU Memory |
|        ID   ID                                                               Usage      |
|=========================================================================================|
|    0   N/A  N/A            6744    C+G   ...em32\ApplicationFrameHost.exe      N/A      |
|    0   N/A  N/A            8456    C+G   ...y\StartMenuExperienceHost.exe      N/A      |
|    0   N/A  N/A            9708    C+G   C:\Windows\explorer.exe               N/A      |
|    0   N/A  N/A           10052    C+G   ...ntrolPanel\SystemSettings.exe      N/A      |
|    0   N/A  N/A           10376    C+G   ...yb3d8bbwe\WindowsTerminal.exe      N/A      |
|    0   N/A  N/A           12668    C+G   ...acted\runtime\WeChatAppEx.exe      N/A      |
|    0   N/A  N/A           13176    C+G   ...mba6cd70vzyy\ArmouryCrate.exe      N/A      |
|    0   N/A  N/A           14864    C+G   ..._cw5n1h2txyewy\SearchHost.exe      N/A      |
|    0   N/A  N/A           19800    C+G   ....0.3537.99\msedgewebview2.exe      N/A      |
|    0   N/A  N/A           24928    C+G   ...5n1h2txyewy\TextInputHost.exe      N/A      |
|    0   N/A  N/A           26720    C+G   ....0.3537.99\msedgewebview2.exe      N/A      |
|    0   N/A  N/A           27080    C+G   ...indows\System32\ShellHost.exe      N/A      |
|    0   N/A  N/A           28400    C+G   ...IA App\CEF\NVIDIA Overlay.exe      N/A      |
|    0   N/A  N/A           28880    C+G   ...8bbwe\PhoneExperienceHost.exe      N/A      |
|    0   N/A  N/A           30172    C+G   ...IA App\CEF\NVIDIA Overlay.exe      N/A      |
|    0   N/A  N/A           31548    C+G   ...Chrome\Application\chrome.exe      N/A      |
|    0   N/A  N/A           34336    C+G   ...App_cw5n1h2txyewy\LockApp.exe      N/A      |
|    0   N/A  N/A           35308    C+G   ...les\Tencent\Weixin\Weixin.exe      N/A      |
|    0   N/A  N/A           35740    C+G   ...xyewy\ShellExperienceHost.exe      N/A      |
+-----------------------------------------------------------------------------------------+
```

其中的 `CUDA Version: 13.0` 说明我们的显卡支持 CUDA 13. 若不支持，可通过更换显卡或升级显卡驱动的方式解决（参考网址 [NVIDIA 驱动下载页面](https://www.nvidia.cn/drivers/lookup/)，本机使用的配置为 `GeForce RTX 40 Series (Notebooks) | GeForce RTX 4060 Laptop GPU | Windows 11`）.

随后，我们安装  [CUDA Toolkit 13.0.1](https://developer.nvidia.com/cuda-13-0-1-download-archive)，具体安装过程略. 安装完毕后，我们可以使用如下命令检查 CUDA 是否安装成功：

```bash
nvcc -V
```

本机的输出结果为：

```bash
nvcc: NVIDIA (R) Cuda compiler driver
Copyright (c) 2005-2025 NVIDIA Corporation
Built on Wed_Aug_20_13:58:20_Pacific_Daylight_Time_2025
Cuda compilation tools, release 13.0, V13.0.88
Build cuda_13.0.r13.0/compiler.36424714_0
```

## 2. cuDNN 安装

cuDNN 是用于深度神经网络的 GPU 加速库. 它强调性能、易用性和低内存开销，且可以集成到更高级别的机器学习框架中. 为加速运算，我们安装 [cuDNN 9.13.1](https://developer.nvidia.com/cudnn-9-13-1-download-archive)（cuDNN 的安装非强制，但推荐）. 在安装目录运行 `tree` 命令得到其目录结构：

```bash
├─bin
│  └─13.0
├─include
│  └─13.0
└─lib
    └─13.0
        └─x64
```

我们只需将 `./bin/13.0`、`./include/13.0` 及 `./lib/13.0` 分别拷贝到 `%CUDA_PATH%/bin`、`%CUDA_PATH%/include` 及 `%CUDA_PATH%/lib` 下即可.

## 3. PyTorch-GPU 安装

我们使用 AnaConda 创建 Pytorch-GPU 环境（要求 Python 版本大于等于 3.10）：

```bash
conda create --name pytorch-gpu python==3.11
```

进入 `pytorch-gpu` 环境后，我们安装 PyTorch-GPU（参考网址 [PyTorch](https://pytorch.ac.cn/get-started/locally/)）：

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
```

我们在 VSCode 中配置编译环境. 使用快捷键 `Ctrl+Shift+P`，键入：

```bash
Python: Select Interpreter
```

选择 `python 3.11.0 (pytorch-gpu)`，随后便可使用已安装的 AnaConda 环境编译运行代码.

检测 Python 的版本：

```python
import sys

# Print Python version
print(sys.version)
print(sys.version_info)

```

本机的输出结果为：

```bash
(pytorch-gpu) D:\PyTorch>F:/Programs/AnaConda/envs/pytorch-gpu/python.exe d:/PyTorch/env/python.py
3.11.0 | packaged by conda-forge | (main, Oct 25 2022, 06:12:32) [MSC v.1929 64 bit (AMD64)]
sys.version_info(major=3, minor=11, micro=0, releaselevel='final', serial=0)
```

检测 Pytorch-GPU 的版本及对 GPU 的支持性：

```python
import torch

# Print PyTorch and CUDA information
print("PyTorch Version: ", torch.__version__)
print("Cuda Version: ", torch.version.cuda)
print("Cuda Available: ", torch.cuda.is_available())
print("cuDNN Version: ", torch.backends.cudnn.version())
print("cuDNN Enabled: ", torch.backends.cudnn.enabled)

# Print available GPUs
print("Number of GPUs Available: ", torch.cuda.device_count())
if torch.cuda.is_available():
  for i in range(torch.cuda.device_count()):
    print(f"GPU {i} Name: ", torch.cuda.get_device_name(i))
  print("Current Device Name: ", torch.cuda.get_device_name(
    torch.cuda.current_device()))

```

本机的输出结果为：

```bash
PyTorch Version:  2.9.0+cu130
Cuda Version:  13.0
Cuda Available:  True
cuDNN Version:  91200
cuDNN Enabled:  True
Number of GPUs Available:  1
GPU 0 Name:  NVIDIA GeForce RTX 4060 Laptop GPU
Current Device Name:  NVIDIA GeForce RTX 4060 Laptop GPU
```

这说明我们的 PyTorch 支持 CUDA 13，安装完毕.

## 4. PyTorch 下 Tensor 的测试

我们执行以下代码：

```python
import torch
import numpy as np

# Create tensors using different methods
a = torch.zeros(2, 3)
print(a)

b = torch.ones(2, 3)
print(b)

c = torch.randn(2, 3)
print(c)

# Create tensor from a NumPy array
numpy_array = np.array([[1, 2], [3, 4]])
tensor_from_numpy = torch.from_numpy(numpy_array)
print(tensor_from_numpy)

# Check for GPU availability and create a tensor on the appropriate device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
d = torch.randn(2, 3, device=device)
print(d)
print(f"Tensor is on device: {d.device}")

```

得到如下测试结果：

```bash
tensor([[0., 0., 0.],
        [0., 0., 0.]])
tensor([[1., 1., 1.],
        [1., 1., 1.]])
tensor([[-0.5044, -0.5016,  0.6335],
        [ 0.2507, -0.1912, -1.5217]])
tensor([[1, 2],
        [3, 4]])
tensor([[ 0.4161,  0.7231,  0.1053],
        [-0.4986,  0.4352, -0.3285]], device='cuda:0')
Tensor is on device: cuda:0
```

这说明我们成功在 GPU 上创建 `Tensor`.

## 5. 其它依赖库安装

说明：以下所有内容更新至 `2025.11.03`.

我们为 AnaConda 添加镜像源：

```bash
conda config --add channels https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
```

我们安装其它依赖库，参考指令如下：

```bash
conda install pandas
pip install geopandas  # 在本机使用 conda 安装会导致卡死
conda install shapely
conda install requests
conda install matplotlib
conda install fuzzysort
```

我们使用如下代码检测是否安装所有需要的包：

```python
import collections
import hashlib
import math
import os
import random
import re
import shutil
import sys
import tarfile
import time
import zipfile
from collections import defaultdict
import pandas as pd
import geopandas as gpd
import numpy as np
import requests
from matplotlib import pyplot as plt
import torch

print("All required modules imported successfully.")

```

本机的输出结果为：

```bash
All required modules imported successfully.
```

最后，我们说明可以使用如下命令列出当前环境下的全部包：

```bash
conda list
```

本机的输出结果：

```bash
# packages in environment at F:\Programs\AnaConda\envs\pytorch-gpu:
#
# Name                       Version                Build                  Channel
_openmp_mutex                4.5                    2_gnu                  https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
brotli                       1.2.0                  h17ff524_0             https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
brotli-bin                   1.2.0                  h6910e44_0             https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
brotli-python                1.2.0                  py311h69b5583_0        https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
bzip2                        1.0.8                  h0ad9c76_8             https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
ca-certificates              2025.10.5              h4c7d964_0             https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
cairo                        1.18.4                 h5782bbf_0             https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
certifi                      2025.10.5              pyhd8ed1ab_0           https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
cffi                         2.0.0                  py311h3485c13_1        https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
charset-normalizer           3.4.4                  pyhd8ed1ab_0           https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
contourpy                    1.3.3                  py311h3fd045d_2        https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
cycler                       0.12.1                 pyhd8ed1ab_1           https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
double-conversion            3.3.1                  he0c23c2_0             https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
filelock                     3.19.1                 pypi_0                 pypi
font-ttf-dejavu-sans-mono    2.37                   hab24e00_0             https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
font-ttf-inconsolata         3.000                  h77eed37_0             https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
font-ttf-source-code-pro     2.038                  h77eed37_0             https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
font-ttf-ubuntu              0.83                   h77eed37_3             https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
fontconfig                   2.15.0                 h765892d_1             https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
fonts-conda-ecosystem        1                      0                      https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
fonts-conda-forge            1                      0                      https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
fonttools                    4.60.1                 py311h3f79411_0        https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
freetype                     2.14.1                 h57928b3_0             https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
fsspec                       2025.9.0               pypi_0                 pypi
fuzzywuzzy                   0.18.0                 pyhd8ed1ab_1           https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
geopandas                    1.1.1                  pypi_0                 pypi
geos                         3.14.1                 hdade9fe_0             https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
graphite2                    1.3.14                 hac47afa_2             https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
h2                           4.3.0                  pyhcf101f3_0           https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
harfbuzz                     12.1.0                 h5f2951f_0             https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
hpack                        4.1.0                  pyhd8ed1ab_0           https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
hyperframe                   6.1.0                  pyhd8ed1ab_0           https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
icu                          75.1                   he0c23c2_0             https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
idna                         3.11                   pyhd8ed1ab_0           https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
jinja2                       3.1.6                  pypi_0                 pypi
kiwisolver                   1.4.9                  py311h275cad7_1        https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
krb5                         1.21.3                 hdf4eb48_0             https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
lcms2                        2.17                   hbcf6048_0             https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
lerc                         4.0.0                  h6470a55_1             https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
levenshtein                  0.27.3                 py311h3e6a449_0        https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
libblas                      3.9.0                  38_hf2e6a31_mkl        https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
libbrotlicommon              1.2.0                  hc82b238_0             https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
libbrotlidec                 1.2.0                  h431afc6_0             https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
libbrotlienc                 1.2.0                  ha521d6b_0             https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
libcblas                     3.9.0                  38_h2a3cdd5_mkl        https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
libclang13                   21.1.4                 default_ha2db4b5_0     https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
libdeflate                   1.22                   h2466b09_0             https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
libexpat                     2.7.1                  hac47afa_0             https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
libffi                       3.4.6                  h537db12_1             https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
libfreetype                  2.14.1                 h57928b3_0             https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
libfreetype6                 2.14.1                 hdbac1cb_0             https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
libgcc                       15.2.0                 h1383e82_7             https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
libglib                      2.86.0                 h5f26cbf_0             https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
libgomp                      15.2.0                 h1383e82_7             https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
libhwloc                     2.12.1                 default_h88281d1_1000  https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
libiconv                     1.18                   hc1393d2_2             https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
libintl                      0.22.5                 h5728263_3             https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
libjpeg-turbo                3.1.2                  hfd05255_0             https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
liblapack                    3.9.0                  38_hf9ab0e9_mkl        https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
libpng                       1.6.50                 h7351971_1             https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
libsqlite                    3.50.4                 hf5d6505_0             https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
libtiff                      4.7.0                  hfc51747_1             https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
libwebp-base                 1.6.0                  h4d5522a_0             https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
libwinpthread                12.0.0.r4.gg4f2fc60ca  h57928b3_10            https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
libxcb                       1.17.0                 h0e4246c_0             https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
libxml2                      2.13.9                 h741aa76_0             https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
libxslt                      1.1.43                 h25c3957_0             https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
libzlib                      1.3.1                  h2466b09_2             https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
llvm-openmp                  21.1.4                 hfa2b4ca_0             https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
markupsafe                   2.1.5                  pypi_0                 pypi
matplotlib                   3.10.7                 py311h1ea47a8_0        https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
matplotlib-base              3.10.7                 py311h1675fdf_0        https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
mkl                          2025.3.0               hac47afa_454           https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
mpmath                       1.3.0                  pypi_0                 pypi
munkres                      1.1.4                  pyhd8ed1ab_1           https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
networkx                     3.5                    pypi_0                 pypi
numpy                        2.3.3                  pypi_0                 pypi
openjpeg                     2.5.3                  h24db6dd_1             https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
openssl                      3.5.4                  h725018a_0             https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
packaging                    25.0                   pyh29332c3_1           https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
pandas                       2.3.3                  py311h11fd7f3_1        https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
pcre2                        10.46                  h3402e2f_0             https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
pillow                       11.3.0                 py311h26a3c52_3        https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
pip                          25.2                   pyh8b19718_0           https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
pixman                       0.46.4                 h5112557_1             https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
pthread-stubs                0.4                    h0e40799_1002          https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
pycparser                    2.22                   pyh29332c3_1           https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
pyogrio                      0.11.1                 pypi_0                 pypi
pyparsing                    3.2.5                  pyhcf101f3_0           https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
pyproj                       3.7.2                  pypi_0                 pypi
pyside6                      6.9.2                  py311h5d1a980_1        https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
pysocks                      1.7.1                  pyh09c184e_7           https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
python                       3.11.0                 hcf16a7b_0_cpython     https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
python-dateutil              2.9.0.post0            pyhe01879c_2           https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
python-levenshtein           0.27.3                 pyh332efcf_0           https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
python-tzdata                2025.2                 pyhd8ed1ab_0           https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
python_abi                   3.11                   8_cp311                https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
pytz                         2025.2                 pyhd8ed1ab_0           https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
qhull                        2020.2                 hc790b64_5             https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
qt6-main                     6.9.2                  ha0de62e_2             https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
rapidfuzz                    3.14.3                 py311h3e6a449_0        https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
requests                     2.32.5                 pyhd8ed1ab_0           https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
setuptools                   80.9.0                 pyhff2d567_0           https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
shapely                      2.1.2                  py311h362461e_1        https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
six                          1.17.0                 pyhe01879c_1           https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
sympy                        1.14.0                 pypi_0                 pypi
tbb                          2022.3.0               hd094cb3_0             https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
tk                           8.6.13                 h2c6b04d_2             https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
torch                        2.9.0+cu130            pypi_0                 pypi
torchvision                  0.24.0+cu130           pypi_0                 pypi
tornado                      6.5.2                  py311h3485c13_1        https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
typing-extensions            4.15.0                 pypi_0                 pypi
tzdata                       2025b                  h78e105d_0             https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
ucrt                         10.0.26100.0           h57928b3_0             https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
unicodedata2                 16.0.0                 py311h3485c13_1        https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
urllib3                      2.5.0                  pyhd8ed1ab_0           https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
vc                           14.3                   h2b53caa_32            https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
vc14_runtime                 14.44.35208            h818238b_32            https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
vcomp14                      14.44.35208            h818238b_32            https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
vs2015_runtime               14.44.35208            h38c0c73_32            https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
wheel                        0.45.1                 pyhd8ed1ab_1           https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
win_inet_pton                1.1.0                  pyh7428d3b_8           https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
xorg-libxau                  1.0.12                 h0e40799_0             https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
xorg-libxdmcp                1.1.5                  h0e40799_0             https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
xz                           5.2.6                  h8d14728_0             https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
zstandard                    0.25.0                 py311hf893f09_0        https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
zstd                         1.5.7                  hbeecb71_2             https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
```

