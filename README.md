# Integer arithmetic with LoRA and GRPO

This repository accompanies NYU CS-GY 6953 Deep Learning, Fall 2026, Project 2. It compares the frozen Qwen2.5-0.5B-Instruct model with two rank-8 LoRA adaptations. The adaptations differ only in the reward for a formatted wrong answer. Both run for 150 optimizer steps on the same 300 sampled training prompts, using four completions per prompt, seed 42, and 540,672 trainable parameters.

## Files

- `experiment.py` trains the two runs and performs deterministic inference.
- `analysis.ipynb` prints validation counts, run times and parameter totals and plots logged rollout rewards. Its saved outputs are from the published run.
- `results/` contains aggregated metrics, per-step rollout logs, selected checkpoint information, and model and data hashes.
- `adapters/` contains both PEFT LoRA checkpoints.
- `submission.csv` contains 600 locally generated predictions. It was generated after the Kaggle competition closed, and no leaderboard score is available.

## Reproduce

The run used Python 3.14, the versions in `requirements.txt`, and the Apple M1 Pro GPU through PyTorch MPS. The course starter's CUDA trainer was adapted to run locally using the same GRPO objective and the official prompt and parser. Device and precision changes can change stochastic training and exact predictions.

1. Obtain the official **Project 2 Starter Kit** from Brightspace. Unpack it under `starter/` so that `starter/reward.py`, `starter/train.csv`, `starter/validation.csv` and `starter/test.csv` are available. The course files are available from the course site. `results/input_hashes.json` identifies the exact local inputs.
2. Install dependencies into a virtual environment, then run the full experiment.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python starter/reward.py
PYTHONPATH=starter TOKENIZERS_PARALLELISM=false python experiment.py run \
  --model Qwen/Qwen2.5-0.5B-Instruct --starter starter --output reproduction \
  --steps 150 --batch-size 16
```

To reproduce the exact local model snapshot, provide a directory containing the five files identified in `results/input_hashes.json` to `--model`. The run used the official Qwen mirror at [ModelScope](https://www.modelscope.cn/models/Qwen/Qwen2.5-0.5B-Instruct).

To run the selected checkpoint directly, substitute the value of `selected` from `results/selection.json` for `CHECKPOINT`:

```sh
PYTHONPATH=starter TOKENIZERS_PARALLELISM=false python experiment.py predict \
  --model Qwen/Qwen2.5-0.5B-Instruct --adapter adapters/CHECKPOINT \
  --data starter/test.csv --batch-size 16 --output reproduced_predictions
```

Inference uses a single greedy completion of up to 64 new tokens and the course answer parser. The input prompt contains the expression only. Training accepts labels only from the course training CSV.

## Credits

NYU's course starter supplies the prompt, answer parser and baseline settings. Method references include [LoRA](https://arxiv.org/abs/2106.09685), [DeepSeekMath / GRPO](https://arxiv.org/abs/2402.03300), and [TRL 0.18.1 GRPO documentation](https://huggingface.co/docs/trl/v0.18.1/en/grpo_trainer). [OpenAI Codex](https://openai.com/codex/) assisted with the implementation, local execution, analysis and reporting.
