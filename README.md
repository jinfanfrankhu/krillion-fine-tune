# Does fine-tuning an LLM on Krillion make its answers more niche?

Final project for LING 2270 at Yale, by Frank Hu and Gavin Warnakulasooriya.

[Krillion](https://github.com/Microhx/krillion-answers) is a question game
that rewards obscure but valid answers. We fine-tuned Qwen2.5-3B-Instruct on
high-scoring answers, expecting it to become more creative.

It didn't score any better. Its answers became more varied, but not more
niche, and it often forgot how to write long answers.

| | Base | Fine-tuned |
|---|---|---|
| Mean reward (food) | 0.096 | 0.093 |
| Niche answers (food) | 3.8% | 4.6% |
| Unique answers per prompt (food) | 60% | 94% |
| Answers not on the accepted list (food) | 55% | 77% |
| Mean length, open-ended prompts | 454 tokens | 117 tokens |

The changes in reward and niche rate are within noise (95% bootstrap
intervals over prompts include zero).

![Answer breakdown](results/plots/2_answer_breakdown.png)

The short-answer format also leaked into unrelated tasks. Asked for a short
story about a kitten in a cafe, one fine-tuned response was just "Cafe Cat."

## Method

- **Training:** LoRA SFT for one epoch on 17,622 top-tier answers to 820
  prompts, with no food prompts.
- **Evaluation:** 115 food prompts and 30 held-out non-food prompts,
  10 samples each.
- **Reward:** 1 for the top two tiers, 0.5 for "rare," 0 otherwise.
- **Open-ended test:** 7 ordinary prompts, 3 samples each.

## Limitations

- "Not on the list" doesn't mean invented. Some answers that did not appear on
  the official Krillion scoring list are real, such as the Greek goddess
  Eunomia.
- The open-ended test is small, and base outputs were cut off at 512 tokens.
- One model and one training run.

## Running it

We used a RunPod GPU, and the scripts expect `/workspace` paths.

```sh
pip install -r requirements.txt
python train.py
python eval.py
python visualizeResults.py
```
