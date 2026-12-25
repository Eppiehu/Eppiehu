<img src="./assets/header.svg" width="100%" alt="Adrian Wang · LLM post-training · RL infra · Peking University">

<p align="center"><a href="https://github.com/Eppiehu?tab=repositories">Repos</a> &nbsp;·&nbsp; <a href="https://github.com/search?q=is%3Apr+author%3AEppiehu&amp;type=pullrequests">My PRs</a> &nbsp;·&nbsp; <a href="https://wangchuanglab.com/">Homepage</a> &nbsp;|&nbsp; <b>English</b> · <a href="https://github.com/Eppiehu/Eppiehu/blob/main/README.zh-CN.md">中文</a></p>

Hi, I'm **Adrian**, an M.S. student at Peking University. I work on **LLM post-training** and the systems behind it. One question guides my work: does the training code compute the gradient the math predicts?

**Open-source contributor** to [Unsloth](https://github.com/unslothai/unsloth/pull/24810), [verl](https://github.com/verl-project/verl/pull/8458) and [Apache RocketMQ](https://github.com/apache/rocketmq/pull/11416).

### Research interests

- **Reinforcement learning** · Policy gradients, reward design and on-policy distillation. I use small, reproducible examples to check how KL estimators change an update.
- **Training systems** · Mixed precision, CUDA and distributed training. I’m interested in reducing memory use without changing the result.

### Selected projects

I built [**RewardFlip**](https://github.com/Eppiehu/RewardFlip) to check how changes to a reward function affect GRPO training signals. In the [interactive demo](https://eppiehu.github.io/RewardFlip/), mean reward stays at 0.5 while all four advantages change sign. You can also compare your own scores locally in the browser.

<table>
<tr>
<td width="50%" valign="top">
<a href="https://github.com/Eppiehu/llm-post-training-lab"><img src="./assets/card-posttrain.svg" width="100%" alt="llm-post-training-lab"></a>
<p>Hand-written GRPO and DPO losses, numerically matched against TRL. Accuracy on three-number Countdown test problems goes from <b>3.5%</b> to <b>68.5%</b>; SFT raises held-out success on a multi-step agent task from <b>17.1%</b> to <b>82.1%</b>. Adding DPO with cross-entropy gives <b>93.8%</b>, but cross-entropy alone gives <b>95.4%</b>.</p>
<p><a href="https://github.com/Eppiehu/llm-post-training-lab/tree/main/proj1_grpo">GRPO</a> &nbsp;·&nbsp; <a href="https://github.com/Eppiehu/llm-post-training-lab/tree/main/proj2_agent">Agent SFT + DPO</a></p>
</td>
<td width="50%" valign="top">
<a href="https://github.com/Eppiehu/EppieLM"><img src="./assets/card-eppielm.svg" width="100%" alt="EppieLM"></a>
<p>A 150M-parameter decoder-only model built from scratch. Pretrained from random init on <b>1.51B</b> tokens on a single 4090D, then SFT; regional <code>torch.compile</code> gives <b>1.50×</b> throughput.</p>
<p><a href="https://github.com/Eppiehu/EppieLM/releases/tag/v0.3.0">Download</a> &nbsp;·&nbsp; <a href="https://github.com/Eppiehu/EppieLM/blob/main/experiments/sponge_20261026/README.md">Reproduce</a></p>
</td>
</tr>
</table>

### Open source

<img src="./assets/terminal.svg" width="100%" alt="Selected PRs: merged in Unsloth, verl and RocketMQ; under review in PyTorch, Transformers, vLLM, Megatron-LM, Unsloth and verl">

**Under review**

| Project | PR | Change |
| :-- | :-- | :-- |
| **PyTorch** | [#210696](https://github.com/pytorch/pytorch/pull/210696) | Adds a deterministic CUDA backward pass for antialiased bilinear interpolation. |
| **Transformers** | [#52316](https://github.com/huggingface/transformers/pull/52316) | Keeps generation scores when the text-generation pipeline returns token IDs. |
| **vLLM** | [#76438](https://github.com/vllm-project/vllm/pull/76438) | Fixes benchmark sweep plots that crash when curves are grouped by dict or list parameters. |
| **Megatron-LM** | [#10946](https://github.com/NVIDIA/Megatron-LM/pull/10946) | Passes <code>compute_mtp_loss</code> through the Nemotron VL wrapper, so RL scoring can turn it off. |
| **Unsloth** | [#24981](https://github.com/unslothai/unsloth/pull/24981) | Stops FP32 rounding from letting constant-reward groups dilute the GRPO signal. |
| **Unsloth Zoo** | [#4044](https://github.com/unslothai/unsloth-zoo/pull/4044) | Reuses a buffer in the GRPO entropy forward pass to lower peak memory. |
| **Unsloth Zoo** | [#4040](https://github.com/unslothai/unsloth-zoo/pull/4040) | Skips the entropy backward pass when the adaptive bonus is zero. |
| **Unsloth Zoo** | [#4039](https://github.com/unslothai/unsloth-zoo/pull/4039) | Keeps excluded samples from changing the adaptive entropy bonus. |
| **verl** | [#9440](https://github.com/verl-project/verl/pull/9440) | Stabilizes the DPPO clipping decision when a token probability is close to one. |

<details>
<summary><b>Merged fixes and more proposals</b></summary>
<br>

**Merged**

- **[Unsloth #24810](https://github.com/unslothai/unsloth/pull/24810)**　Unsloth Studio's numeric GRPO reward now grades fractions followed by a comma, such as `1/2,`, by value.
- **[verl #8458](https://github.com/verl-project/verl/pull/8458)**　When a detached k3 estimate is used as a reward, an update can increase reverse KL even fully on-policy with no clipping. Rejects that estimator/update combination at startup, verified with exact expected-gradient tests.
- **[RocketMQ #11416](https://github.com/apache/rocketmq/pull/11416)**　`consumeMessage -c 2` printed only one message when two queues held one each.
- **[RocketMQ #11414](https://github.com/apache/rocketmq/pull/11414)**　`sendMessage` trimmed leading/trailing whitespace from the message body.
- **[RocketMQ #11399](https://github.com/apache/rocketmq/pull/11399)**　Docs listed the end-time flag as `-d`, which the parser doesn't accept.

**More under review**

- **[verl #9034](https://github.com/verl-project/verl/pull/9034)**　A KL penalty placed in the reward acts only through the policy gradient, and only k1's expected gradient equals −∇KL; in a two-step example k3 even points the opposite way (cosine −0.89).
- **[verl #8386](https://github.com/verl-project/verl/pull/8386)**　k3 = eˣ − 1 − x is never negative, yet in FP32 x = −1e-4 gives −1.66e-8, and summed over tokens this lets samples that should be rejected pass the threshold. Uses `expm1(x) − x`.
- **[rLLM #942](https://github.com/rllm-org/rllm/pull/942)**　Byte alignment treated Metaspace `▁` as literal text; when alignment failed, reverse-KL distillation advantages all became 0.

</details>

### Honors & awards

**2024 · Finalist (F Award)** — COMAP Mathematical Contest in Modeling (MCM)

### Get in touch

If you're working on RL training or model evaluation, I'd love to compare notes. [wangchuang26@stu.pku.edu.cn](mailto:wangchuang26@stu.pku.edu.cn) · [Personal website](https://wangchuanglab.com/)
