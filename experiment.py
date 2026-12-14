"""Train and evaluate a local adaptation of the course Project 2 starter."""
import argparse
import csv
import json
import platform
import random
import time
from pathlib import Path

import peft
import torch
import transformers
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from reward import INVALID, messages, parse_answer

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
CAP = 1_000_000
SEED = 42
LEVELS = ("easy", "medium", "hard")


def read_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def load(model_path, device):
    tokenizer = AutoTokenizer.from_pretrained(model_path, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = torch.float32 if device.type == "cpu" else torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=dtype, attn_implementation="sdpa"
    ).to(device)
    return model, tokenizer


def inputs_for(tokenizer, rows, device):
    prompts = [
        tokenizer.apply_chat_template(messages(row["expression"]), tokenize=False,
                                      add_generation_prompt=True)
        for row in rows
    ]
    inputs = tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors="pt")
    return inputs.to(device)


def sync(device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


@torch.inference_mode()
def predict(model, tokenizer, rows, output, batch_size, device):
    model.eval()
    records = []
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        inputs = inputs_for(tokenizer, batch, device)
        tokens = model.generate(
            **inputs, do_sample=False, max_new_tokens=64, use_cache=True,
            pad_token_id=tokenizer.pad_token_id,
        )
        completions = tokenizer.batch_decode(
            tokens[:, inputs.input_ids.size(1):], skip_special_tokens=True
        )
        records.extend(
            {**row, "completion": completion, "prediction": parse_answer(completion)}
            for row, completion in zip(batch, completions, strict=True)
        )
        print(output.name, len(records), "/", len(rows), flush=True)
    write_json(output.with_suffix(".json"), records)
    with output.with_suffix(".csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["id", "answer"])
        writer.writeheader()
        writer.writerows(
            {"id": row["id"], "answer": row["prediction"]} for row in records
        )
    if "answer" not in rows[0]:
        return
    metrics = {}
    for level in ("all", *LEVELS):
        subset = [r for r in records if level == "all" or r["difficulty"] == level]
        metrics[level] = {
            "n": len(subset),
            "correct": sum(r["prediction"] == int(r["answer"]) for r in subset),
            "valid": sum(r["prediction"] != INVALID for r in subset),
        }
    write_json(output.with_suffix(".metrics.json"), metrics)
    print(output.name, metrics, flush=True)


@torch.no_grad()
def sample_group(model, tokenizer, rows, device):
    inputs = inputs_for(tokenizer, rows, device)
    sequences = model.generate(
        **inputs, do_sample=True, temperature=0.9, top_p=1.0, top_k=0,
        num_return_sequences=4, max_new_tokens=64, use_cache=True, repetition_penalty=1.0,
        pad_token_id=tokenizer.pad_token_id,
    )
    prompt_length = inputs.input_ids.shape[1]
    generated = sequences[:, prompt_length:]
    eos_ids = model.generation_config.eos_token_id
    eos_ids = eos_ids if isinstance(eos_ids, list) else [eos_ids]
    is_eos = torch.zeros_like(generated, dtype=torch.bool)
    for eos_id in eos_ids:
        is_eos |= generated.eq(eos_id)
    ended = is_eos.long().cumsum(dim=1)
    keep = (ended - is_eos.long()).eq(0)
    attention = torch.cat([inputs.attention_mask.repeat_interleave(4, dim=0), keep.long()], dim=1)
    positions = (attention.cumsum(dim=-1) - 1).clamp_min(0)
    texts = tokenizer.batch_decode(generated, skip_special_tokens=True)
    parsed = [parse_answer(text) for text in texts]
    return sequences, generated, keep, attention, positions, parsed


def completion_logprobs(model, sequences, generated, attention, positions):
    output = model(input_ids=sequences[:, :-1], attention_mask=attention[:, :-1],
                   position_ids=positions[:, :-1], use_cache=False,
                   logits_to_keep=generated.size(1))
    logits = output.logits.float() / 0.9
    return torch.log_softmax(logits, dim=-1).gather(-1, generated.unsqueeze(-1)).squeeze(-1)


def optimize(model, tokenizer, rows, optimizer, device, incorrect_reward):
    sequences, generated, keep, attention, positions, parsed = sample_group(
        model, tokenizer, rows, device
    )
    labels = [int(row["answer"]) for row in rows for _ in range(4)]
    correct = [pred == label for pred, label in zip(parsed, labels, strict=True)]
    valid = [pred != INVALID for pred in parsed]
    rewards = [1.0 if hit else incorrect_reward if has_answer else 0.0
               for hit, has_answer in zip(correct, valid, strict=True)]
    group = torch.tensor(rewards, dtype=torch.float32, device=device).reshape(-1, 4)
    advantage = ((group - group.mean(dim=1, keepdim=True)) /
                 (group.std(dim=1, keepdim=True) + 1e-4)).reshape(-1, 1)
    optimizer.zero_grad(set_to_none=True)
    for start in range(0, len(parsed), 2):
        sl = slice(start, start + 2)
        tensors = (sequences[sl], generated[sl], attention[sl], positions[sl])
        with torch.no_grad(), model.disable_adapter():
            reference = completion_logprobs(model, *tensors)
        log_probs = completion_logprobs(model, *tensors)
        # One on-policy iteration. The pre-update current policy is also the old policy.
        ratio = (log_probs - log_probs.detach()).exp()
        unclipped = ratio * advantage[sl]
        clipped = ratio.clamp(0.8, 1.2) * advantage[sl]
        delta = reference - log_probs
        kl = delta.expm1() - delta
        token_objective = torch.minimum(unclipped, clipped) - 0.02 * kl
        sequence_objective = (token_objective * keep[sl]).sum(1) / keep[sl].sum(1)
        (-sequence_objective.sum() / len(parsed)).backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(
        (p for p in model.parameters() if p.requires_grad), 1.0, error_if_nonfinite=True
    )
    optimizer.step()
    return {
        "reward": sum(rewards) / len(rewards),
        "sample_accuracy": sum(correct) / len(correct),
        "valid_fraction": sum(valid) / len(valid),
        "informative_groups": sum(len(set(rewards[i:i + 4])) > 1
                                  for i in range(0, len(rewards), 4)),
        "groups": len(rows),
        "completion_tokens": int(keep.sum().item()),
        "grad_norm": grad_norm.item(),
    }


def train(model_path, tokenizer, rows, output, tag, incorrect_reward, steps, device):
    torch.manual_seed(SEED)
    base = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.float32 if device.type == "cpu" else torch.float16,
        attn_implementation="sdpa"
    ).to(device)
    model = get_peft_model(base, LoraConfig(
        task_type="CAUSAL_LM", r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"],
        lora_dropout=0.0, bias="none",
    ))
    model.eval()  # Disable dropout for identical rollout and scoring distributions.
    trainable, total = model.get_nb_trainable_parameters()
    assert trainable == 540_672 and trainable <= CAP
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=2e-5, weight_decay=0.0)
    # Match the starter's default linear learning-rate decay.
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1 - step / steps)
    order = list(rows)
    random.Random(SEED).shuffle(order)
    order = order[:2 * steps]
    if len(order) != 2 * steps:
        raise ValueError("Requested more distinct training prompts than the course provides")
    stats = []
    peak = 0
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    for step in range(steps):
        pair = order[2 * step:2 * step + 2]
        row = optimize(model, tokenizer, pair, optimizer, device, incorrect_reward)
        scheduler.step()
        if device.type == "mps":
            peak = max(peak, torch.mps.driver_allocated_memory())
        stats.append({"step": step + 1, "prompt_ids": [r["id"] for r in pair], **row})
        if step == 0 or (step + 1) % 5 == 0 or step + 1 == steps:
            sync(device)
            elapsed = time.perf_counter() - started
            print(tag, step + 1, "/", steps, f"{elapsed:.1f}s", row, flush=True)
            write_json(output / "history.json", stats)
    sync(device)
    duration = time.perf_counter() - started
    model.save_pretrained(output / "adapter")
    config_path = output / "adapter" / "adapter_config.json"
    config = json.loads(config_path.read_text())
    config["base_model_name_or_path"] = MODEL
    write_json(config_path, config)
    write_json(output / "stats.json", {
        "tag": tag, "seed": SEED, "device": str(device), "host": platform.platform(),
        "torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__,
        "steps": steps, "trainable": trainable, "total_including_adapter": total,
        "partial_reward": incorrect_reward, "training_seconds": duration,
        "peak_step_end_mps_driver_bytes": peak,
    })
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["run", "predict"])
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--starter", type=Path, default=Path("starter"))
    parser.add_argument("--output", type=Path, default=Path("run"))
    parser.add_argument("--steps", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--adapter", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(6)
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else
                          "mps" if torch.backends.mps.is_available() else "cpu")
    print("Device:", device, flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    base, tokenizer = load(args.model, device)
    if args.mode == "predict":
        if args.data is None:
            parser.error("--data is required for predict")
        if args.adapter:
            base = PeftModel.from_pretrained(base, args.adapter)
        predict(base, tokenizer, read_rows(args.data), args.output / "predictions",
                args.batch_size, device)
        return
    validation = read_rows(args.starter / "validation.csv")
    training = read_rows(args.starter / "train.csv")
    test = read_rows(args.starter / "test.csv")
    assert all("answer" not in row for row in test)
    if not (args.output / "base_validation.metrics.json").exists():
        predict(base, tokenizer, validation, args.output / "base_validation",
                args.batch_size, device)
    del base
    for tag, partial in (("starter_reward", 0.1), ("exact_reward", 0.0)):
        destination = args.output / tag
        if (destination / "stats.json").exists():
            base, _ = load(args.model, device)
            model = PeftModel.from_pretrained(base, destination / "adapter")
        else:
            model = train(args.model, tokenizer, training, destination, tag, partial,
                          args.steps, device)
        if not (destination / "validation.metrics.json").exists():
            predict(model, tokenizer, validation, destination / "validation",
                    args.batch_size, device)
        del model
    selected = max(
        ("starter_reward", "exact_reward"),
        key=lambda tag: json.loads((args.output / tag / "validation.metrics.json")
                                   .read_text())["all"]["correct"]
    )
    write_json(args.output / "selection.json", {"selected": selected, "metric": "validation exact-match count"})
    base, _ = load(args.model, device)
    model = PeftModel.from_pretrained(base, args.output / selected / "adapter")
    predict(model, tokenizer, test, args.output / "submission", args.batch_size, device)


if __name__ == "__main__":
    main()
