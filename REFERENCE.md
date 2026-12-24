# 引用与工具说明（待成员核对）

- [InfiniTensor/InfiniTrain 基线](https://github.com/InfiniTensor/InfiniTrain/tree/9df8a0ce764ca5976d24911c77b763a3a8004c87) 提供 Tensor、Autograd、内核和训练示例。参赛版扩展布局元数据、视图反向、步长适配和反馈机制，并包含注意力、归约与测试改动。
- 语义对照涉及 PyTorch 的 Tensor.view、reshape、transpose、expand、split 和 contiguous。此处说明对照范围，未完成 PyTorch 实测。具体参考版本与外部代码复用情况待作者核实。
- 使用 NVIDIA Nsight Systems 2024.6.2 采集 CUDA 活动。补充实验采用程序生成的合成输入，未加载外部预训练权重。
- 本次使用 OpenAI Codex 辅助整理实验脚本、执行测试、分析日志、生成终端截图和起草 PR 材料。实现阶段的工具使用和其他参考来源需由参与者补充确认。
