# paper-math-readings

![Read the math behind a paper. Paper, notation, worked example.](docs/workflow.svg)

Start with the [paper list](papers.md), then follow a reading below.

```sh
head -20 papers.md
```

Readings of 15 equations from AI and ML papers, written with the agent skills in
[paper-math-skills](https://github.com/slavadubrov/paper-math-skills). Each
reading explains one paper's equations for an engineer who reads code but not
research notation. It quotes where each symbol is defined, gives shapes and
roles, and works the equation through with a NumPy check whose output is pasted
in.

The readings go with the series
[Reading the Math in AI Papers](https://slavadubrov.com/blog/2026/11/03/reading-math-in-ai-papers/).

| Reading | Paper | arXiv |
| ------- | ----- | ----- |
| [rope](readings/rope.md) | RoFormer | [2104.09864v5](https://arxiv.org/abs/2104.09864v5) |
| [mla](readings/mla.md) | DeepSeek-V2 | [2405.04434v5](https://arxiv.org/abs/2405.04434v5) |
| [dsa](readings/dsa.md) | DeepSeek-V3.2 | [2512.02556v1](https://arxiv.org/abs/2512.02556v1) |
| [gated-deltanet](readings/gated-deltanet.md) | Gated Delta Networks | [2412.06464v3](https://arxiv.org/abs/2412.06464v3) |
| [moe-routing](readings/moe-routing.md) | DeepSeek-V3 | [2412.19437v2](https://arxiv.org/abs/2412.19437v2) |
| [mhc](readings/mhc.md) | DeepSeek-V4 (mHC) | [2606.19348v1](https://arxiv.org/abs/2606.19348v1) |
| [lora](readings/lora.md) | LoRA | [2106.09685v2](https://arxiv.org/abs/2106.09685v2) |
| [classical-distillation](readings/classical-distillation.md) | Distilling the Knowledge in a Neural Network | [1503.02531v1](https://arxiv.org/abs/1503.02531v1) |
| [on-policy-distillation](readings/on-policy-distillation.md) | MiniLLM; DeepSeek-V4 | [2306.08543v4](https://arxiv.org/abs/2306.08543v4) |
| [dpo](readings/dpo.md) | Direct Preference Optimization | [2305.18290v3](https://arxiv.org/abs/2305.18290v3) |
| [grpo](readings/grpo.md) | DeepSeek-R1; DeepSeekMath | [2501.12948v1](https://arxiv.org/abs/2501.12948v1) |
| [elbo](readings/elbo.md) | Auto-Encoding Variational Bayes | [1312.6114v11](https://arxiv.org/abs/1312.6114v11) |
| [ddpm](readings/ddpm.md) | Denoising Diffusion Probabilistic Models | [2006.11239v2](https://arxiv.org/abs/2006.11239v2) |
| [pass-at-k](readings/pass-at-k.md) | Evaluating Large Language Models Trained on Code | [2107.03374v2](https://arxiv.org/abs/2107.03374v2) |
| [scaling-laws](readings/scaling-laws.md) | DeepSeek LLM | [2401.02954v1](https://arxiv.org/abs/2401.02954v1) |

`papers.md` gives the exact sections and equations of each reading.

## Limits

- The readings were written and checked by agents, so they can still contain
  errors.
- The NumPy checks test the equations on small inputs. They do not reproduce
  the papers' experiments.

## License

The readings are licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Quotations from the
papers remain under their authors' licenses.
