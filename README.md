<img src="./assets/header.svg" width="100%" alt="Adrian Wang · LLM post-training · RL infra · Peking University">

<p align="center"><a href="https://github.com/Eppiehu?tab=repositories">Repos</a> &nbsp;·&nbsp; <a href="https://github.com/search?q=is%3Apr+author%3AEppiehu&amp;type=pullrequests">My PRs</a> &nbsp;·&nbsp; <a href="https://wangchuanglab.com/">Homepage</a> &nbsp;|&nbsp; <b>English</b> · <a href="https://github.com/Eppiehu/Eppiehu/blob/main/README.zh-CN.md">中文</a></p>

I'm **Adrian Wang**, an M.S. student at Peking University's School of Software and Microelectronics. I work on **LLM post-training and RL systems**. Does the code compute the gradient the math predicts? How much GPU memory can we save without changing it?

My contributions have landed in [Unsloth Zoo](https://github.com/unslothai/unsloth-zoo/pull/4204), [Unsloth](https://github.com/unslothai/unsloth/pull/24981) and [verl](https://github.com/verl-project/verl/pull/8458).

I built [**RewardFlip**](https://github.com/Eppiehu/RewardFlip) to compare two reward functions on the same GRPO completions. [Try the demo](https://eppiehu.github.io/RewardFlip/): the mean reward stays at 0.5, but all four advantages flip sign. You can also check your own scores locally in the browser.

### Reducing GRPO memory use · [Unsloth Zoo #4138](https://github.com/unslothai/unsloth-zoo/pull/4138) (open)

Why did memory keep growing when the forward pass already ran in chunks? Autograd kept every chunk's FP32 intermediates and masks alive until backward. My custom autograd function saves a normalizer per row during the forward pass, then recomputes gradients one chunk at a time.

[![Peak GRPO log-prob memory: RX 9060 XT from 13.18 to 6.04 GB; T4 from 10.73 to 5.10 GB.](./assets/grpo-memory.svg)](https://github.com/unslothai/unsloth-zoo/pull/4138#issuecomment-8178841109)

[LeoBorcherding's independent benchmark](https://github.com/unslothai/unsloth-zoo/pull/4138#issuecomment-8178841109) found **bit-identical log-probabilities and gradients** on both GPUs. This synthetic benchmark measures the **GRPO log-probability forward and backward passes**, not a full training run. Each GPU uses a different memory baseline, so compare within each panel.

### Other projects

<table>
<tr>
<td width="50%" valign="top">
<p><a href="https://github.com/Eppiehu/SQL-Agent-GRPO"><b>SQL-Agent-GRPO</b></a><br>
A 1.5B text-to-SQL agent trained on an 8 GB laptop GPU. SFT and GRPO raised test accuracy from 57.1% to <b>70.0%</b>. With an answer-only reward, <b>3 of 4</b> runs lost a habit the reward couldn't see, such as submitting an answer. Adding a KL penalty kept every habit in all 4 runs.</p>
<p><a href="https://github.com/Eppiehu/Countdown-GRPO"><b>Countdown-GRPO</b></a><br>
I compared two starting points for GRPO on three-number puzzles. Direct GRPO reached <b>69.9%</b> accuracy; a rejection-sampled SFT warm start reached <b>68.5%</b>.</p>
</td>
<td width="50%" valign="top">
<a href="https://github.com/Eppiehu/EppieLM"><img src="./assets/card-eppielm.svg" width="100%" alt="EppieLM"></a>
<p>A 150M-parameter decoder-only model built from scratch. Pretrained from random init on <b>1.51B</b> tokens on a single 4090D, then SFT; regional <code>torch.compile</code> gives <b>1.50×</b> throughput.</p>
<p><a href="https://github.com/Eppiehu/EppieLM/releases/tag/v0.3.0">Download</a> &nbsp;·&nbsp; <a href="https://github.com/Eppiehu/EppieLM/blob/main/experiments/sponge_20261026/README.md">Reproduce</a></p>
</td>
</tr>
</table>

### Open source

<img src="./assets/terminal.svg" width="100%" alt="Selected merged and open pull requests">

**Merged · [View all](https://github.com/search?q=author%3AEppiehu+is%3Apr+is%3Amerged+-user%3AEppiehu&type=pullrequests)**

| Project | PR | Change |
| :-- | :-- | :-- |
| **Unsloth Zoo** | [#4204](https://github.com/unslothai/unsloth-zoo/pull/4204) | Prevents an overflowing policy ratio from producing NaN gradients even when the clipped GRPO loss is finite. |
| **Unsloth Zoo** | [#4039](https://github.com/unslothai/unsloth-zoo/pull/4039) | Keeps samples with zero weight from switching off the entropy bonus for other completions. |
| **Unsloth** | [#24981](https://github.com/unslothai/unsloth/pull/24981) | Stops FP32 rounding from letting constant-reward groups dilute the GRPO signal. |
| **verl** | [#8458](https://github.com/verl-project/verl/pull/8458) | Rejects a detached k3 estimate as the policy-gradient reward in distillation: an update can increase reverse KL even fully on-policy with no clipping. Verified with exact expected-gradient tests. |
| **evaltrust** | [#182](https://github.com/k-dickinson/evaltrust/pull/182), [#183](https://github.com/k-dickinson/evaltrust/pull/183) | Preserves group IDs and uses cluster-aware tests and intervals for pass/fail scores, so repeated samples from one task don’t count as independent evidence. |
| **RocketMQ** | [#11416](https://github.com/apache/rocketmq/pull/11416), [#11414](https://github.com/apache/rocketmq/pull/11414), [#11399](https://github.com/apache/rocketmq/pull/11399) | `mqadmin` fixes: message counting, whitespace in message bodies, and a wrong flag in the docs. |

**Open · [PyTorch #210696](https://github.com/pytorch/pytorch/pull/210696)** — I proposed a deterministic CUDA backward kernel for antialiased bilinear interpolation. Each input element gathers gradients in a fixed order instead of relying on atomic adds. The new `gradcheck` cases cover scales that change interpolation weights even when a dimension stays the same size.

<details>
<summary>More contributions and open PRs</summary>

**Other merged fixes**

| Project | PR | Change |
| :-- | :-- | :-- |
| **Unsloth** | [#25217](https://github.com/unslothai/unsloth/pull/25217) | With a tiny reference such as `1.6e-19`, the numeric GRPO reward no longer gives `0` full credit. |
| **Unsloth** | [#26182](https://github.com/unslothai/unsloth/pull/26182) | GRPO prompts keep their choice labels when the context mentions every option. |

**Open**

| Project | PR | Change |
| :-- | :-- | :-- |
| **PyTorch** | [#210900](https://github.com/pytorch/pytorch/pull/210900) | Promotes mixed dtypes in the backward pass of `torch.addr` and returns real gradients for real inputs. |
| **Transformers** | [#52316](https://github.com/huggingface/transformers/pull/52316) | Keeps generation scores when the text-generation pipeline returns token IDs. |
| **vLLM** | [#76438](https://github.com/vllm-project/vllm/pull/76438) | Fixes benchmark sweep plots that crash when curves are grouped by dict or list parameters. |
| **Megatron-LM** | [#10946](https://github.com/NVIDIA/Megatron-LM/pull/10946) | Passes <code>compute_mtp_loss</code> through the Nemotron VL wrapper, so RL scoring can turn it off. |
| **Unsloth Zoo** | [#4044](https://github.com/unslothai/unsloth-zoo/pull/4044) | Reuses a buffer in the GRPO entropy forward pass to lower peak memory. |
| **Unsloth Zoo** | [#4040](https://github.com/unslothai/unsloth-zoo/pull/4040) | Skips the entropy backward pass when the adaptive bonus is zero. |
| **verl** | [#9440](https://github.com/verl-project/verl/pull/9440) | Stabilizes the DPPO clipping decision when a token probability is close to one. |

- **[verl #9034](https://github.com/verl-project/verl/pull/9034)**　A KL penalty placed in the reward acts only through the policy gradient, and only k1's expected gradient equals −∇KL; in a two-step example k3 even points the opposite way (cosine −0.89).
- **[verl #8386](https://github.com/verl-project/verl/pull/8386)**　k3 = eˣ − 1 − x is never negative, yet in FP32 x = −1e-4 gives −1.66e-8, and summed over tokens this lets samples that should be rejected pass the threshold. Uses `expm1(x) − x`.
- **[rLLM #942](https://github.com/rllm-org/rllm/pull/942)**　Byte alignment treated Metaspace `▁` as literal text; when alignment failed, reverse-KL distillation advantages all became 0.

</details>

### Honors & awards

**2024 · Finalist (F Award)** — COMAP Mathematical Contest in Modeling (MCM)

### Get in touch

If you're working on RL training or model evaluation, I'd love to compare notes. [wangchuang26@stu.pku.edu.cn](mailto:wangchuang26@stu.pku.edu.cn) · [Personal website](https://wangchuanglab.com/)
