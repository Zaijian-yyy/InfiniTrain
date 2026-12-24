# T2-2-1 · 参考资源与工具说明

本提交按 [诚信守则](HONOR_CODE.md) 第二节的情况 2 披露参考资源。评测代码为 [Zaijian-yyy/InfiniTrain 的 e49814e](https://github.com/Zaijian-yyy/InfiniTrain/tree/e49814ef248140fc9bd3434606e1037c93fa3cf8)。下文将直接修改的上游源码、行为对照和评测工具分别列出。

## 1. InfiniTensor/InfiniTrain · 代码基线

基于 [9df8a0c](https://github.com/InfiniTensor/InfiniTrain/tree/9df8a0ce764ca5976d24911c77b763a3a8004c87) 修改。上游采用 [MIT License](https://github.com/InfiniTensor/InfiniTrain/blob/9df8a0ce764ca5976d24911c77b763a3a8004c87/LICENSE)，版权归 InfiniTensor。下表链接指向基线，右列列出本次实现。

| 参考位置及原有功能 | 本次修改 |
|---|---|
| [tensor.h 第 41 行起](https://github.com/InfiniTensor/InfiniTrain/blob/9df8a0ce764ca5976d24911c77b763a3a8004c87/infini_train/include/tensor.h#L41) 的 TensorBuffer 和 Tensor | 沿用引用计数缓冲区，为别名单独记录形状、步长和存储偏移。新增 tensor_layout 统一处理布局判断。 |
| [tensor.cc 的 View 与 Transpose](https://github.com/InfiniTensor/InfiniTrain/blob/9df8a0ce764ca5976d24911c77b763a3a8004c87/infini_train/src/tensor.cc#L487-L590) | 用元数据表示可共享的变换。不兼容的 View 报错，Reshape 需要复制时经过可微的 Contiguous。 |
| [Tensor::Backward](https://github.com/InfiniTensor/InfiniTrain/blob/9df8a0ce764ca5976d24911c77b763a3a8004c87/infini_train/src/tensor.cc#L663) 和 [Function::Apply](https://github.com/InfiniTensor/InfiniTrain/blob/9df8a0ce764ca5976d24911c77b763a3a8004c87/infini_train/src/autograd/function.cc#L156) | 从当前损失统计可达依赖，处理部分输出未参与反向的情况。记录非连续输入的处理路径、物化原因和复制量。 |
| [CUDA TransposeForwardKernel](https://github.com/InfiniTensor/InfiniTrain/blob/9df8a0ce764ca5976d24911c77b763a3a8004c87/infini_train/src/kernels/cuda/transform.cu#L216) 及原有算子 | 以共享视图替代可避免的转置搬运，扩展 CPU 和 CUDA 步长访问。注意力融合和 BF16 归约也包含在本次对比内。 |
| [Llama3 训练入口](https://github.com/InfiniTensor/InfiniTrain/blob/9df8a0ce764ca5976d24911c77b763a3a8004c87/example/llama3/main.cc) | 复用默认架构、训练循环和计时输出。[run-ab.sh](evidence/run-ab.sh) 在仓库外生成固定种子的合成输入，分别启动两版程序。 |

详细接口限制见[布局与反馈说明](https://github.com/Zaijian-yyy/InfiniTrain/blob/e49814ef248140fc9bd3434606e1037c93fa3cf8/docs/tensor_views_feedback.md)。基线测量使用独立构建目录，未将测试权重或构建产物纳入代码提交。

## 2. PyTorch · 布局设计和行为对照

以下链接固定在 [PyTorch v2.6.0](https://github.com/pytorch/pytorch/tree/v2.6.0)，方便审阅时定位。此版本用于文档对照，不代表开发环境版本或已完成 PyTorch 数值验收。PyTorch 主体采用 BSD 风格许可，具体组件条款见 [LICENSE](https://github.com/pytorch/pytorch/blob/v2.6.0/LICENSE)。

- [c10/core/StorageImpl.h](https://github.com/pytorch/pytorch/blob/v2.6.0/c10/core/StorageImpl.h) 的 StorageImpl 与 [c10/core/TensorImpl.h](https://github.com/pytorch/pytorch/blob/v2.6.0/c10/core/TensorImpl.h) 的 TensorImpl 用于对照存储所有权和每个张量独立布局的职责。参赛版基于 InfiniTrain 现有 TensorBuffer 实现共享，保留旧接口的字节偏移约定，并将布局元数据按元素计数。
- [aten/src/ATen/native/TensorShape.cpp](https://github.com/pytorch/pytorch/blob/v2.6.0/aten/src/ATen/native/TensorShape.cpp) 中的 view、reshape、transpose、expand 与 split 用于对照形状变换、别名和复制边界。参赛版在自己的布局辅助函数和 Autograd 节点中实现步长推导、逆变换、广播梯度归约和未使用分块的梯度处理。负步长、任意重叠布局和完整的原地版本检查仍有差距。

## 3. NVIDIA Nsight Systems · 性能测量

使用 [Nsight Systems](https://developer.nvidia.com/nsight-systems) 2024.6.2 的 [命令行工具](https://docs.nvidia.com/nsight-systems/UserGuide/index.html)，涉及 profile 的 CUDA 追踪和 stats 的 cuda_gpu_kern_sum 报表。工具按 NVIDIA 随附许可使用，未修改或分发工具本体。

[measure.sh](evidence/measure.sh) 将训练计时与追踪分开运行。[训练统计](evidence/03_Llama_BF16_Training.sh) 汇总第 2 至 10 步，[内核统计](evidence/04_Nsys_Kernel_Comparison.sh) 按内核名聚合另采的 3 步调用，包含预热。该口径不包含 memcpy，不能据此断言所有搬运均已消除。

## 4. 材料组织与辅助工具

- 查阅上游 [#307](https://github.com/InfiniTensor/InfiniTrain/pull/307) 和 [#292](https://github.com/InfiniTensor/InfiniTrain/pull/292) 的测试截图，以及 [#297](https://github.com/InfiniTensor/InfiniTrain/pull/297) 和 [#298](https://github.com/InfiniTensor/InfiniTrain/pull/298) 的性能展示方式，用于选择中期材料的展示项目。本文的表格、脚本和数据来自本组测试，未转载其他选手的截图或测量值。这些 PR 在此作为公开提交材料引用。
- 使用 [OpenAI Codex](https://openai.com/codex/) 辅助编写复现脚本、运行评测、分析日志、整理引用及起草报告和 PR。图 2 至图 4 由实测输出或日志汇总在离屏终端中显示后截取。工具按服务条款使用，未分发工具本体。测试参数、限制与复现方式见[技术报告](REPORT.md)和[复现说明](evidence/复现说明.md)。
