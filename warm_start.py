"""Run supervised LoRA warm-up and a matched GRPO continuation on course data."""
import argparse
import gc
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model

from experiment import CAP, MODEL, load, optimize, predict, read_rows, sync, write_json
from reward import messages

SEED = 42


def encode_rows(rows, tokenizer):
    encoded = []
    for row in rows:
        prompt = tokenizer.apply_chat_template(
            messages(row["expression"]), tokenize=True, add_generation_prompt=True
        )
        reply = tokenizer.encode("FINAL: " + row["answer"], add_special_tokens=False)
        reply.append(tokenizer.eos_token_id)
        encoded.append((prompt, reply))
    return encoded


def answer_loss(model, batch, pad_id, device):
    width = max(len(prompt) + len(reply) for prompt, reply in batch)
    tail = max(len(reply) for _, reply in batch)
    tokens, masks, labels = [], [], []
    for prompt, reply in batch:
        left = width - len(prompt) - len(reply)
        tokens.append([pad_id] * left + prompt + reply)
        masks.append([0] * left + [1] * (len(prompt) + len(reply)))
        labels.append([-100] * (tail - len(reply)) + reply)
    tokens = torch.tensor(tokens, dtype=torch.long, device=device)
    attention = torch.tensor(masks, dtype=torch.long, device=device)
    positions = (attention.cumsum(dim=1) - 1).clamp_min(0)
    targets = torch.tensor(labels, dtype=torch.long, device=device)
    logits = model(
        input_ids=tokens[:, :-1], attention_mask=attention[:, :-1],
        position_ids=positions[:, :-1], use_cache=False, logits_to_keep=tail,
    ).logits.float()
    return F.cross_entropy(logits.flatten(0, 1), targets.reshape(-1), ignore_index=-100)


def checkpoint(model, folder):
    model.save_pretrained(folder)
    config = folder / "adapter_config.json"
    settings = json.loads(config.read_text())
    settings["base_model_name_or_path"] = MODEL
    write_json(config, settings)


def resource_bytes(device):
    if device.type == "mps":
        return int(torch.mps.driver_allocated_memory())
    if device.type == "cuda":
        return int(torch.cuda.max_memory_allocated())
    return 0


def sft(model, tokenizer, training, validation, args, device):
    encoded = encode_rows(training, tokenizer)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=args.sft_lr, weight_decay=0)
    rows_per_epoch = math.ceil(len(encoded) / args.sft_batch)
    total_steps = rows_per_epoch * args.epochs
    warmup = max(1, math.ceil(total_steps * 0.04))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: (step + 1) / warmup if step < warmup
        else 0.1 + 0.9 * (1 + math.cos(math.pi * (step - warmup) / (total_steps - warmup))) / 2
    )
    rng = random.Random(SEED)
    best = (-1, 0)
    history = []
    train_seconds = 0.0
    peak = 0
    for epoch in range(1, args.epochs + 1):
        order = list(range(len(encoded)))
        rng.shuffle(order)
        model.train()
        started = time.perf_counter()
        for offset in range(0, len(order), args.sft_batch):
            batch = [encoded[i] for i in order[offset:offset + args.sft_batch]]
            optimizer.zero_grad(set_to_none=True)
            loss = answer_loss(model, batch, tokenizer.pad_token_id, device)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            value = float(loss.detach())
            peak = max(peak, resource_bytes(device))
            history.append({"step": len(history) + 1, "epoch": epoch, "loss": value,
                            "grad_norm": float(grad_norm)})
            if len(history) % 25 == 0 or offset == 0:
                write_json(args.output / "sft_history.json", history)
                print("sft", epoch, "/", args.epochs, "step", len(history), "/", total_steps,
                      f"loss={value:.4f}", flush=True)
        sync(device)
        train_seconds += time.perf_counter() - started
        evaluation = args.output / f"sft_epoch_{epoch}"
        predict(model, tokenizer, validation, evaluation, args.batch_size, device)
        metrics = json.loads(evaluation.with_suffix(".metrics.json").read_text())
        count = metrics["all"]["correct"]
        if count > best[0]:
            best = count, epoch
            checkpoint(model, args.output / "sft_adapter")
    write_json(args.output / "sft_history.json", history)
    write_json(args.output / "sft_stats.json", {
        "trainable": sum(p.numel() for p in parameters), "steps": total_steps,
        "selected_epoch": best[1], "seconds": train_seconds, "peak_driver_bytes": peak,
        "rank": args.rank, "targets": args.targets, "epochs": args.epochs, "batch": args.sft_batch,
        "lr": args.sft_lr, "seed": SEED, "device": str(device),
    })


def grpo(model, tokenizer, training, validation, args, device):
    model.eval()
    torch.manual_seed(SEED)
    # Identical first 300 prompts to the earlier starter-reward comparison.
    order = list(training)
    random.Random(SEED).shuffle(order)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.grpo_lr, weight_decay=0)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: 1 - step / args.grpo_schedule_steps
    )
    history = []
    peak = 0
    best = (-1, 0)
    elapsed = 0
    started = time.perf_counter()
    for step in range(1, args.grpo_steps + 1):
        pair = order[(step - 1) * 2:step * 2]
        row = optimize(model, tokenizer, pair, optimizer, device, 0.1)
        scheduler.step()
        peak = max(peak, resource_bytes(device))
        history.append({"step": step, **row})
        if step % 5 == 0 or step == 1:
            write_json(args.output / "grpo_history.json", history)
            print("warm_grpo", step, "/", args.grpo_steps,
                  f"reward={row['reward']:.3f} sample_accuracy={row['sample_accuracy']:.3f}",
                  flush=True)
        if step % 50 == 0 or step == args.grpo_steps:
            sync(device)
            elapsed += time.perf_counter() - started
            evaluation = args.output / f"grpo_step_{step}"
            predict(model, tokenizer, validation, evaluation, args.batch_size, device)
            metrics = json.loads(evaluation.with_suffix(".metrics.json").read_text())
            count = metrics["all"]["correct"]
            if count > best[0]:
                best = count, step
                checkpoint(model, args.output / "grpo_adapter")
            started = time.perf_counter()
    write_json(args.output / "grpo_history.json", history)
    write_json(args.output / "grpo_stats.json", {
        "trainable": sum(p.numel() for p in params), "selected_step": best[1],
        "steps": args.grpo_steps, "seconds": elapsed, "peak_driver_bytes": peak,
        "lr": args.grpo_lr, "schedule_steps": args.grpo_schedule_steps,
        "rank": args.rank, "targets": args.targets, "seed": SEED, "device": str(device),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--starter", type=Path, default=Path("starter"))
    parser.add_argument("--output", type=Path, default=Path("warm_run"))
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--targets", nargs="+", default=["q_proj", "v_proj"])
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--sft-batch", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--sft-lr", type=float, default=2e-4)
    parser.add_argument("--grpo-steps", type=int, default=150)
    parser.add_argument("--grpo-lr", type=float, default=2e-5)
    parser.add_argument("--grpo-schedule-steps", type=int)
    parser.add_argument("--from-sft", type=Path, help="Skip SFT and start GRPO from this adapter")
    args = parser.parse_args()
    if not 1 <= args.grpo_steps <= 900:
        parser.error("--grpo-steps must use at most the 1,800 training prompts")
    args.grpo_schedule_steps = args.grpo_schedule_steps or args.grpo_steps
    if args.grpo_schedule_steps < args.grpo_steps:
        parser.error("--grpo-schedule-steps must cover all GRPO updates")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    torch.set_num_threads(6)
    device = torch.device("cuda" if torch.cuda.is_available() else
                          "mps" if torch.backends.mps.is_available() else "cpu")
    training = read_rows(args.starter / "train.csv")
    validation = read_rows(args.starter / "validation.csv")
    if args.from_sft is None and not (args.output / "sft_stats.json").exists():
        base, tokenizer = load(args.model, device)
        model = get_peft_model(base, LoraConfig(
            task_type="CAUSAL_LM", r=args.rank, lora_alpha=2 * args.rank,
            target_modules=args.targets, lora_dropout=0, bias="none",
        ))
        trainable, _ = model.get_nb_trainable_parameters()
        if not 0 < trainable <= CAP:
            raise ValueError(f"Parameter cap exceeded: {trainable:,}")
        print(f"SFT: {trainable:,} trainable parameters on {device}", flush=True)
        sft(model, tokenizer, training, validation, args, device)
        del model, base
        gc.collect()
    if not (args.output / "grpo_stats.json").exists():
        base, tokenizer = load(args.model, device)
        adapter = args.from_sft or args.output / "sft_adapter"
        model = PeftModel.from_pretrained(base, adapter, is_trainable=True)
        grpo(model, tokenizer, training, validation, args, device)


if __name__ == "__main__":
    main()
