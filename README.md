# Integer arithmetic with LoRA and GRPO

NYU CS-GY 6953 Deep Learning, Fall 2026, Project 2. The report compares six runs or checkpoints on all 300 validation questions. They cover frozen Qwen2.5-0.5B-Instruct, two cold-start GRPO reward settings, a supervised warm start, and two learning rates for GRPO continued from that warm start. The five trained configurations use 540,672 LoRA parameters. See [the executed analysis notebook](analysis.ipynb) and [the measured results](results/revision_summary.json).

## Files

- `experiment.py` runs the two cold-start comparisons and deterministic inference for every checkpoint.
- `warm_start.py` trains the supervised adapter and continues from its best validation checkpoint with starter-reward GRPO.
- `revised_results.py` verifies the saved validation metrics and selects the highest-scoring GRPO checkpoint.
- `analysis.ipynb` contains executed output and plots of answer-token loss and sampled reward.
- `results/` contains validation metrics, by-form accuracy, checkpoint comparisons, training logs and input hashes.
- `adapters/` contains both cold GRPO checkpoints, the selected SFT-only checkpoint and the selected checkpoint at each warm GRPO learning rate.
- `submission.csv` contains 600 model-generated test predictions. A separate inference run reproduced it byte for byte. The CSV was generated locally after the course Kaggle competition had closed, and leaderboard accuracy is unavailable.

## Run with the course files

The run used Python 3.14, the versions in `requirements.txt` and the Apple M1 Pro GPU through PyTorch MPS. The course starter's CUDA trainer was adapted to run locally using its prompt, parser, reward and GRPO objective.

Get the official **Project 2 Starter Kit** from Brightspace. Unpack it under `starter/`, with `reward.py`, `train.csv`, `validation.csv` and `test.csv` at that level. The data and answer parser are supplied by the course. `results/input_hashes.json` identifies the files used here.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
export PYTHONPATH=starter TOKENIZERS_PARALLELISM=false
python starter/reward.py

python experiment.py run --starter starter --output run --steps 150 --batch-size 16
python warm_start.py --starter starter --output warm_run \
  --rank 8 --targets q_proj v_proj --epochs 3 --sft-batch 16 --sft-lr 0.0002 \
  --grpo-steps 150 --batch-size 16
python warm_start.py --starter starter --from-sft warm_run/sft_adapter --output low_lr_run \
  --grpo-lr 0.000005 --grpo-steps 50 --grpo-schedule-steps 150 --batch-size 16
python revised_results.py --cold run --warm warm_run --low low_lr_run --output revision.json
```

Both training commands use the prescribed Qwen model by default. To reproduce the local model snapshot, download the five model files in `results/input_hashes.json` from the [official Qwen ModelScope mirror](https://www.modelscope.cn/models/Qwen/Qwen2.5-0.5B-Instruct), verify their hashes, and pass the containing directory as `--model` to both scripts. Device and precision changes can alter stochastic training and greedy outputs near ties.

## Reproduce the published test CSV

Replace `CHECKPOINT` with `selected` in `results/selection.json` and optionally pass the verified model snapshot through `--model`.

```sh
PYTHONPATH=starter TOKENIZERS_PARALLELISM=false python experiment.py predict \
  --adapter adapters/CHECKPOINT --data starter/test.csv --batch-size 16 \
  --output reproduced_predictions
```

Use `reproduced_predictions/predictions.csv` for comparison. Prediction uses one greedy completion of up to 64 new tokens and the course parser. The prompt receives only the expression. Warm-up uses the provided training answers as the supervised targets and masks the prompt from the loss. GRPO compares rollout outputs to the provided training labels. Validation is used only to compare and select checkpoints.

## Credits

NYU's course starter supplies the prompt, answer parser, data and baseline settings. Method references include [LoRA](https://arxiv.org/abs/2106.09685), [DeepSeekMath / GRPO](https://arxiv.org/abs/2402.03300) and [TRL 0.18.1 GRPO documentation](https://huggingface.co/docs/trl/v0.18.1/en/grpo_trainer). [OpenAI Codex](https://openai.com/codex/) assisted with implementation, local execution, analysis and reporting.
