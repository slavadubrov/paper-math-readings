# paper-math-readings

Fifteen equations from AI papers, explained for engineers who read code but not research notation.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/diagrams/one-reading.dark.svg">
  <img alt="The reading of the DPO loss explains each symbol of equation (7) and computes the loss of three pairs: 0.29 when the model learned the right way, 0.69 before training, 1.39 when it learned the wrong way. The numbers also show that the last formula of Appendix A.4 in the paper swaps the two answers." src="docs/diagrams/one-reading.svg" width="840">
</picture>

Each reading takes the equation from one fixed arXiv version and has the same parts:

- every symbol with its shape, its role and the sentence of the paper that defines it
- the equation read from the inside out, one operation at a time
- a check with small numbers in NumPy, with its output
- what the code must decide because the equation leaves it open
- what the paper shows, and what it only suggests

The readings belong to the series
[Reading the Math in AI Papers](https://slavadubrov.com/blog/2026/11/03/reading-math-in-ai-papers/). Agents wrote and
checked them with the skills in [paper-math-skills](https://github.com/slavadubrov/paper-math-skills).

## The readings

[`papers.md`](papers.md) lists the exact sections and equations of each reading.

**Architecture** ([article](https://slavadubrov.com/blog/2026/11/11/reading-math-architecture-equations/))

| Reading | What the equation does | Paper |
| --- | --- | --- |
| [rope](readings/rope.md) | turns queries and keys by their position, so that attention sees only the distance between tokens | RoFormer, [2104.09864v5](https://arxiv.org/abs/2104.09864v5) |
| [mla](readings/mla.md) | stores one short vector for each token in place of the keys and values of every head | DeepSeek-V2, [2405.04434v5](https://arxiv.org/abs/2405.04434v5) |
| [dsa](readings/dsa.md) | scores all earlier tokens cheaply and attends to at most 2,048 of them | DeepSeek-V3.2, [2512.02556v1](https://arxiv.org/abs/2512.02556v1) |
| [gated-deltanet](readings/gated-deltanet.md) | updates a memory matrix token by token | Gated Delta Networks, [2412.06464v3](https://arxiv.org/abs/2412.06464v3) |
| [moe-routing](readings/moe-routing.md) | picks 8 of 256 experts for each token | DeepSeek-V3, [2412.19437v2](https://arxiv.org/abs/2412.19437v2) |
| [mhc](readings/mhc.md) | mixes four residual streams with a matrix whose rows and columns each sum to about 1 | DeepSeek-V4, [2606.19348v1](https://arxiv.org/abs/2606.19348v1) |
| [lora](readings/lora.md) | adds a small trainable correction to a frozen layer | LoRA, [2106.09685v2](https://arxiv.org/abs/2106.09685v2) |

**Training objectives** ([article](https://slavadubrov.com/blog/2026/11/12/reading-math-training-objectives/))

| Reading | What the equation does | Paper |
| --- | --- | --- |
| [classical-distillation](readings/classical-distillation.md) | trains a small model on the softened answers of a large one | Distilling the Knowledge in a Neural Network, [1503.02531v1](https://arxiv.org/abs/1503.02531v1) |
| [on-policy-distillation](readings/on-policy-distillation.md) | trains a student on text that it writes itself, scored by a frozen teacher | MiniLLM, [2306.08543v4](https://arxiv.org/abs/2306.08543v4); DeepSeek-V4 |
| [dpo](readings/dpo.md) | trains the model directly on pairs of a preferred and a rejected answer | Direct Preference Optimization, [2305.18290v3](https://arxiv.org/abs/2305.18290v3) |
| [grpo](readings/grpo.md) | scores each sampled answer against the other answers to the same question | DeepSeek-R1, [2501.12948v1](https://arxiv.org/abs/2501.12948v1); DeepSeekMath |

**Generative models and metrics**
([article](https://slavadubrov.com/blog/2026/11/13/reading-math-generative-models-and-metrics/))

| Reading | What the equation does | Paper |
| --- | --- | --- |
| [elbo](readings/elbo.md) | gives a number that samples can estimate and that is never above the log-likelihood | Auto-Encoding Variational Bayes, [1312.6114v11](https://arxiv.org/abs/1312.6114v11) |
| [ddpm](readings/ddpm.md) | trains a network to predict the noise in an image | Denoising Diffusion Probabilistic Models, [2006.11239v2](https://arxiv.org/abs/2006.11239v2) |
| [pass-at-k](readings/pass-at-k.md) | estimates the chance that at least one of k generated programs passes the tests | Codex, [2107.03374v2](https://arxiv.org/abs/2107.03374v2) |
| [scaling-laws](readings/scaling-laws.md) | turns a compute budget into a learning rate, a batch size, a model size and a number of tokens | DeepSeek LLM, [2401.02954v1](https://arxiv.org/abs/2401.02954v1) |

## Run the checks

You need [uv](https://docs.astral.sh/uv/). This runs the code of every reading again and compares the output with the
printed one; it takes a few seconds:

```bash
git clone https://github.com/slavadubrov/paper-math-readings
cd paper-math-readings
make check
```

`uv run scripts/run_checks.py dpo` runs one reading. To try your own numbers, copy the code block of a reading into a
file and run it with `uv run --no-project --with numpy python check.py`.

## Limits

- Agents wrote and checked the readings, so they can still have errors. Compare the quotes with the paper before you
  rely on one.
- The checks test the equations on small inputs. They do not repeat the experiments of the papers.

## License

The readings are licensed under [CC BY 4.0](LICENSE). Quotes from the papers remain under the licenses of their authors.
