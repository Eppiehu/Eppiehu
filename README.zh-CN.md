<img src="./assets/header.svg" width="100%" alt="Adrian Wang · LLM post-training · RL infra · Peking University">

<p align="center"><a href="https://github.com/Eppiehu?tab=repositories">仓库</a> &nbsp;·&nbsp; <a href="https://github.com/search?q=is%3Apr+author%3AEppiehu&amp;type=pullrequests">我的 PR</a> &nbsp;·&nbsp; <a href="https://wangchuanglab.com/">主页</a> &nbsp;|&nbsp; <a href="https://github.com/Eppiehu">English</a> · <b>中文</b></p>

嗨，我是 **Adrian**，北京大学在读硕士，做 **大模型后训练** 和 **RL 训练框架**。我最关心的问题是：训练代码算出来的梯度，真的是公式里写的那个梯度吗？

<table>
<tr>
<td width="50%" valign="top">
<a href="https://github.com/Eppiehu/llm-post-training-lab"><img src="./assets/card-posttrain.svg" width="100%" alt="llm-post-training-lab"></a>
<p>手写 GRPO 和 DPO 损失并与 trl 数值对齐。Countdown 算式题测试正确率从 <b>3.5%</b> 提升到 <b>68.5%</b>；多步 agent 任务留出成功率 <b>17.1% → 82.1% → 95.4%</b>（SFT → DPO）。</p>
<p><a href="https://github.com/Eppiehu/llm-post-training-lab/tree/main/proj1_grpo">GRPO</a> &nbsp;·&nbsp; <a href="https://github.com/Eppiehu/llm-post-training-lab/tree/main/proj2_agent">Agent SFT + DPO</a></p>
</td>
<td width="50%" valign="top">
<a href="https://github.com/Eppiehu/EppieLM"><img src="./assets/card-eppielm.svg" width="100%" alt="EppieLM"></a>
<p>从零实现的 150M 参数 Decoder-only 模型。单卡 4090D 随机初始化预训练 <b>1.51B</b> token 并完成 SFT；区域 <code>torch.compile</code> 吞吐提升 <b>1.50×</b>。</p>
<p><a href="https://github.com/Eppiehu/EppieLM/releases/tag/v0.3.0">模型下载</a> &nbsp;·&nbsp; <a href="https://github.com/Eppiehu/EppieLM/blob/main/experiments/sponge_20261026/README.md">复现说明</a></p>
</td>
</tr>
</table>

### 开源贡献

<img src="./assets/terminal.svg" width="100%" alt="PR 列表：已合并 verl#8458、RocketMQ#11416/#11414/#11399；在审 verl#9034、verl#8386、rLLM#942">

<details>
<summary><b>展开看每个 PR 修了什么</b></summary>
<br>

**已合并**

- **[verl #8458](https://github.com/verl-project/verl/pull/8458)**　k3 估计量被 detach 后当 reward 用时，即使完全 on-policy、不做裁剪，更新也可能让反向 KL 上升。启动时拒绝这种组合，并用精确期望梯度测试验证。
- **[RocketMQ #11416](https://github.com/apache/rocketmq/pull/11416)**　`consumeMessage -c 2` 在两个队列各有一条消息时只打印一条。
- **[RocketMQ #11414](https://github.com/apache/rocketmq/pull/11414)**　`sendMessage` 会裁掉消息体首尾的空白。
- **[RocketMQ #11399](https://github.com/apache/rocketmq/pull/11399)**　文档里的结束时间参数写成了解析器不认的 `-d`。

**在审**

- **[verl #9034](https://github.com/verl-project/verl/pull/9034)**　KL 惩罚放进 reward 时只通过策略梯度起作用，只有 k1 的期望梯度等于 −∇KL；k3 在两步的例子里方向甚至相反（cosine −0.89）。
- **[verl #8386](https://github.com/verl-project/verl/pull/8386)**　k3 = eˣ − 1 − x 恒非负，但 FP32 下 x = −1e-4 时算出 −1.66e-8，累加后会让该拒绝的样本通过阈值。改用 `expm1(x) − x`。
- **[rLLM #942](https://github.com/rllm-org/rllm/pull/942)**　字节对齐把 Metaspace 的 `▁` 当成字面文本，对齐失败后反向 KL 蒸馏的优势全部变成 0。

</details>
