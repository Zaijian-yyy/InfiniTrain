# Tensor 布局第一阶段验证记录

验证日期：2026 年 12 月 6 日。基础提交：`9df8a0c`。
工作分支：`feat/tensor-stride`。改动仅保存在本地，尚未提交或推送。

## 已完成的实现

复用共享 TensorBuffer 作为底层 Storage，增加真实 Strides、元素单位的
StorageOffset 查询、共享存储判断及逻辑索引寻址。原有偏移构造函数及
SetData 继续使用字节单位，增加布局和边界检查。

CPU Transpose 通过交换 size 和 stride 返回共享存储的 View；Detach
保留布局；Contiguous 执行真实逻辑顺序复制，并通过独立 Autograd
Function 保持梯度连接。CPU CopyFrom 支持非连续源、非连续目标及重叠
别名复制。CPU Fill 按实际布局写入。CPU Add 读取双方的真实 stride，
保留连续输入的直接索引路径。

未适配的 Function 在前向边界显式连续化，并通过 VLOG(1) 记录回退。
反向贡献在进入原有累加路径前连续化。首次写入叶子梯度时复制到独立
缓冲区，避免将数据别名误当成梯度共享关系。测试比较工具使用 NoGrad，
防止检查非连续输出时额外创建未反传的依赖。

## 实际运行结果

| 检查 | 结果 |
| --- | --- |
| 框架 CPU 编译 | 通过，编译真实 InfiniTrain 源码，非模拟实现 |
| 新增 TensorLayoutCpu 测试 | 10 项通过 |
| CTest 选择的相关测试 | 173 项：167 通过、6 跳过、0 失败 |
| 完整 Tensor CPU 测试程序 | 16 通过、4 项加速器测试跳过 |
| 完整 Autograd CPU 测试程序 | 141 通过、2 项加速器测试跳过 |
| clang-format 16.0.6 | 全部受管理文件通过，5 个未跟踪新增源码文件另行通过 |
| Black | 通过，检查范围 scripts、infini_train、example，共 9 个 Python 文件 |
| git diff --check | 通过 |
| clang-tidy | 通过：LLVM 18 插件已构建，204 条编译命令全量扫描无诊断；补充头文件后的受影响源文件复查通过 |
| IWYU | 通过：Clang 17 / IWYU 0.21 全量检查 181 个源文件，退出码 0 |
| CUDA、指定比赛后端、整模型训练和性能 | 未执行 |

CTest 与完整程序的统计是不同入口的覆盖记录，不能相加当作独立测试数。
6 项跳过测试涉及加速器复制、SwiGLU Autocast 和 BF16。

新增测试检查共享 Storage、转置后的逻辑顺序、非零 offset、原对象释放后
的生命周期、非连续目标写入、重叠复制、广播 Add、非法 View、非均匀梯度、
分支梯度累加、回退路径的梯度连接、两次 SGD 更新，以及标量平方损失下
连续三次 SGD 更新。最后一项验证参数从 `[1,2,3,4,5,6]` 变为
`[0.512,1.024,1.536,2.048,2.56,3.072]`。

## 本机复现

在 PowerShell 中运行训练目录下的入口：

```powershell
& 'C:\Users\Administrator\Desktop\训练\tools\run-cpu-tests.ps1'
```

使用便携 Zig 0.14.1 提供 C++20 编译能力、Ninja 和 CMake，未替换系统
编译器。Windows 的 M_PI、localtime_r 和 GTest 动态库兼容设置位于仓库
外部的 tools 目录，未改动第三方源码或无关框架业务源码。

Linux 环境可以直接使用仓库的常规 CPU 构建：

```bash
cmake -S . -B build/cpu-linux -DUSE_CUDA=OFF -DUSE_NCCL=OFF \
  -DUSE_OMP=OFF -DBUILD_TEST=ON
cmake --build build/cpu-linux --target test_tensor_cpu_only test_tensor_cpu \
  test_autograd_cpu -j4
ctest --test-dir build/cpu-linux \
  -R 'TensorLayoutCpu|TensorCopyCpuTest|^CPU/(Tensor|Autograd|ActivationCheckpoint)' \
  --output-on-failure
```

功能编译与测试的实际执行环境为 Windows。后续已在 Ubuntu 24.04 / WSL1
完成 Linux 插件构建和 CPU 全量静态检查，尚未执行 Linux 框架完整构建及测试。

本机日志在仓库的 `work/`，包括 `reproduce-cpu.log`、`ctest-cpu.xml`、
`layout-tests.xml`、`tensor-tests.xml`、`autograd-tests.xml`、格式及静态检查
日志。`work/` 和构建产物未纳入 Git。

## 范围限制

这是一条已验证的 CPU FP32 最小训练闭环。通用非连续 View 推导、其他
基础 View、CUDA Stride Kernel、结构化 Feedback、版本计数和完整原地
修改语义尚未完成。不要在前向与反向之间修改保存的激活数据。现阶段不
能据此宣称已满足全部比赛验收标准或获得任何性能提升。

模型权重、分词器及真实训练数据尚未下载；小矩阵正确性测试数据直接
定义在 GTest 中。资料目录中的 CSV 仅为赛题文档给出的性能基线。

## 静态检查工具安装及复查

已安装专用 WSL1 发行版 `InfiniTrain-Ubuntu-24.04`，实际检查的是训练目录下
同一份工作区。工具包括 Clang / clang-tidy 18.1.3、Clang 17.0.6、
IWYU 0.21（基于 Clang 17.0.6）、CMake 3.28.3 和 Ninja 1.11.1。
WSL2 内核安装命令被自动审批以 `blocked by policy` 拦截，本次采用已启用的 WSL1。

插件已通过 Clang 18 构建并实际加载；两份数据库位于 `build/lint-tidy`
和 `build/lint-iwyu`，新增的两个实现文件和布局测试均已进入数据库。
clang-tidy 全量扫描 204 条编译命令，无诊断，退出码 0。
IWYU 首轮发现 `elementwise.cc` 缺少 `<ostream>`，补齐显式依赖后全量重跑
181 个源文件，退出码 0。该文件的 clang-tidy 和格式检查复查通过。

头文件修正后已重新编译三个 CPU 测试目标并执行相同的 173 项 CTest：
167 通过、6 跳过、0 失败。JUnit 记录为 `work/ctest-cpu-after-iwyu.xml`。

一键入口为训练目录下 `tools/run-linux-lint.ps1`；工具说明为
`tools/LINUX-TOOLS.md`。最终静态检查退出码记录在 `work/linux-lint-status.json`，
日志为 `work/clang-tidy-linux.log`、`work/iwyu-linux.log`；首轮 IWYU 日志
另存为 `work/iwyu-linux-first.log`。本次未暂存、提交或推送代码。
