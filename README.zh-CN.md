<img src="./assets/header.svg" width="100%" alt="Adrian Wang · LLM post-training · RL infra · Peking University">

<p align="center"><a href="https://github.com/Eppiehu?tab=repositories">仓库</a> &nbsp;·&nbsp; <a href="https://github.com/search?q=is%3Apr+author%3AEppiehu&amp;type=pullrequests">我的 PR</a> &nbsp;·&nbsp; <a href="https://wangchuanglab.com/">主页</a> &nbsp;|&nbsp; <a href="https://github.com/Eppiehu">English</a> · <b>中文</b></p>

我是 **Adrian Wang**，北京大学软件与微电子学院硕士研究生。我研究**大模型后训练与强化学习系统**，关注两个问题：训练代码算出的梯度是否符合预期？在不改变梯度的前提下，能省下多少显存？

我的代码已合并至 [Unsloth Zoo](https://github.com/unslothai/unsloth-zoo/pull/4204)、[Unsloth](https://github.com/unslothai/unsloth/pull/24981) 和 [verl](https://github.com/verl-project/verl/pull/8458)。

我开发了 [**RewardFlip**](https://github.com/Eppiehu/RewardFlip)，用来比较同一组回答在两套奖励函数下的 GRPO 训练信号。[试试在线示例](https://eppiehu.github.io/RewardFlip/)：平均奖励仍是 0.5，四个回答的优势值却全部反号。也可以直接在浏览器里分析自己的数据，无需上传。

### GRPO 显存优化 · [Unsloth Zoo #4138](https://github.com/unslothai/unsloth-zoo/pull/4138)（待审）

前向计算已经分块，为什么显存还在增长？我发现 Autograd 会把每一块的 FP32 中间张量和掩码都保留到反向传播。我用自定义 Autograd 函数在前向计算时保存每行的归一化信息，在反向传播时分块重算梯度。

[![GRPO 对数概率算子的峰值显存：RX 9060 XT 从 13.18 降至 6.04 GB，T4 从 10.73 降至 5.10 GB。](./assets/grpo-memory.svg)](https://github.com/unslothai/unsloth-zoo/pull/4138#issuecomment-8178841109)

[LeoBorcherding 的独立实测](https://github.com/unslothai/unsloth-zoo/pull/4138#issuecomment-8178841109)显示，两张卡上计算的对数概率和梯度均与基线逐位一致。这组合成数据只测了 **GRPO 对数概率的前向和反向计算**，不代表整次训练的显存降幅。两张卡的统计口径不同，请在同一卡内对比。

### 其他项目

<table>
<tr>
<td width="50%" valign="top">
<p><a href="https://github.com/Eppiehu/SQL-Agent-GRPO"><b>SQL-Agent-GRPO</b></a><br>
在 8GB 显存的笔记本上训练的 1.5B Text-to-SQL agent。SFT 加 GRPO 把测试集正确率从 57.1% 提到 <b>70.0%</b>。奖励只看最后答案时，4 次训练有 <b>3 次</b>丢掉了奖励看不见的习惯，比如不再交答案；加上 KL，4 次都保住了。</p>
<p><a href="https://github.com/Eppiehu/Countdown-GRPO"><b>Countdown-GRPO</b></a><br>
在三数算式题上比较两种 GRPO 训练起点。直接做 GRPO 的平均正确率为 <b>69.9%</b>，先用拒绝采样做 SFT 再做 GRPO 为 <b>68.5%</b>。</p>
</td>
<td width="50%" valign="top">
<a href="https://github.com/Eppiehu/EppieLM"><img src="./assets/card-eppielm.svg" width="100%" alt="EppieLM"></a>
<p>从零实现的 150M 参数 Decoder-only 模型。单卡 4090D 随机初始化预训练 <b>1.51B</b> token 并完成 SFT；区域 <code>torch.compile</code> 吞吐提升 <b>1.50×</b>。</p>
<p><a href="https://github.com/Eppiehu/EppieLM/releases/tag/v0.3.0">模型下载</a> &nbsp;·&nbsp; <a href="https://github.com/Eppiehu/EppieLM/blob/main/experiments/sponge_20261026/README.md">复现说明</a></p>
</td>
</tr>
</table>

### 开源贡献

**已合并 · [查看全部](https://github.com/search?q=author%3AEppiehu+is%3Apr+is%3Amerged+-user%3AEppiehu&type=pullrequests)**

| 项目 | PR | 内容 |
| :-- | :-- | :-- |
| **Unsloth Zoo** | [#4204](https://github.com/unslothai/unsloth-zoo/pull/4204) | 修复策略概率比溢出时，GRPO 裁剪后的损失有限、梯度却变成 NaN 的问题。 |
| **Unsloth Zoo** | [#4039](https://github.com/unslothai/unsloth-zoo/pull/4039) | 避免零权重样本让其他回答在下一步失去自适应熵奖励。 |
| **Unsloth** | [#24981](https://github.com/unslothai/unsloth/pull/24981) | 避免 FP32 舍入误差让恒定奖励的分组稀释 GRPO 训练信号。 |
| **verl** | [#8458](https://github.com/verl-project/verl/pull/8458) | 蒸馏时不再允许把 detach 后的 k3 估计量当作策略梯度的 reward：即使完全 on-policy、不做裁剪，更新也可能让反向 KL 上升。用精确期望梯度测试验证。 |
| **evaltrust** | [#182](https://github.com/k-dickinson/evaltrust/pull/182)、[#183](https://github.com/k-dickinson/evaltrust/pull/183) | 保留评测数据的分组标识，按组计算二元结果的显著性和置信区间，避免把同一任务的重复样本当成独立证据。 |
| **RocketMQ** | [#11416](https://github.com/apache/rocketmq/pull/11416)、[#11414](https://github.com/apache/rocketmq/pull/11414)、[#11399](https://github.com/apache/rocketmq/pull/11399) | 修复 `mqadmin` 的消息计数、消息体首尾空白被裁掉，以及文档里写错的参数。 |

**待审 · [PyTorch #210696](https://github.com/pytorch/pytorch/pull/210696)** — 为抗锯齿双线性插值实现确定性 CUDA 反向传播。每个输入元素按固定顺序累加梯度，避免原子加法带来的结果波动。新增的 `gradcheck` 覆盖了缩放后尺寸不变、插值权重却改变的情况。

<details>
<summary>更多贡献与待审 PR</summary>

<img src="./assets/terminal.svg" width="100%" alt="部分已合并和待审的开源贡献">

**其他已合并的修复**

| 项目 | PR | 内容 |
| :-- | :-- | :-- |
| **Unsloth** | [#25217](https://github.com/unslothai/unsloth/pull/25217) | 标准答案是 `1.6e-19` 这种极小的数时，GRPO 数值奖励不再给 `0` 满分。 |
| **Unsloth** | [#26182](https://github.com/unslothai/unsloth/pull/26182) | 背景材料提到全部选项时，GRPO 的 prompt 不再丢掉选项标签。 |

**待审**

| 项目 | PR | 内容 |
| :-- | :-- | :-- |
| **PyTorch** | [#210900](https://github.com/pytorch/pytorch/pull/210900) | 让 `torch.addr` 的反向传播支持混合数据类型，并为实数输入返回实数梯度。 |
| **Transformers** | [#52316](https://github.com/huggingface/transformers/pull/52316) | 文本生成流水线返回 token ID 时，一并保留生成分数。 |
| **vLLM** | [#76438](https://github.com/vllm-project/vllm/pull/76438) | 修复按字典或列表参数分组时，压测对比图报错的问题。 |
| **Megatron-LM** | [#10946](https://github.com/NVIDIA/Megatron-LM/pull/10946) | 让 Nemotron VL 封装层正确传递 <code>compute_mtp_loss</code>，RL 打分时可以关闭该损失。 |
| **Unsloth Zoo** | [#4044](https://github.com/unslothai/unsloth-zoo/pull/4044) | GRPO 熵的前向计算复用缓冲区，降低显存峰值。 |
| **Unsloth Zoo** | [#4040](https://github.com/unslothai/unsloth-zoo/pull/4040) | 自适应熵奖励为零时，跳过多余的反向计算。 |
| **verl** | [#9440](https://github.com/verl-project/verl/pull/9440) | 修复 token 概率接近 1 时，DPPO 误判是否裁剪的问题。 |

- **[verl #9034](https://github.com/verl-project/verl/pull/9034)**　KL 惩罚放进 reward 时只通过策略梯度起作用，只有 k1 的期望梯度等于 −∇KL；k3 在两步的例子里方向甚至相反（cosine −0.89）。
- **[verl #8386](https://github.com/verl-project/verl/pull/8386)**　k3 = eˣ − 1 − x 恒非负，但 FP32 下 x = −1e-4 时算出 −1.66e-8，累加后会让该拒绝的样本通过阈值。改用 `expm1(x) − x`。
- **[rLLM #942](https://github.com/rllm-org/rllm/pull/942)**　字节对齐把 Metaspace 的 `▁` 当成字面文本，对齐失败后反向 KL 蒸馏的优势全部变成 0。

</details>

### 荣誉与奖项

**2024 · Finalist（F 奖）** — 美国大学生数学建模竞赛（COMAP MCM）

### 联系我

如果你也在研究强化学习训练或模型评测，欢迎交流。[wangchuang26@stu.pku.edu.cn](mailto:wangchuang26@stu.pku.edu.cn) · [个人网站](https://wangchuanglab.com/)
