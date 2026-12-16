"""从训练行构建字符表，按自回归验证 CER 选择完整双头模型。"""

import hashlib
import json
import math
import random
from dataclasses import asdict
from itertools import batched
from pathlib import Path

import torch
from filelock import FileLock
from PIL import Image

from ocrmd_data import Line, load_prepared
from ocrmd_evaluation.metrics import score
from ocrmd_models import HybridOCR, batch_images, batch_labels, build_tokenizer, line_tensor, save_checkpoint
from ocrmd_training import HybridOptions
from ocrmd_training.checkpoint import restore_snapshot, save_snapshot
from ocrmd_training.curves import write_curves
from ocrmd_utils import get_logger, write_json_atomic

logger = get_logger("training.hybrid")


def _images(root: Path, lines):
    rows = []
    for line in lines:
        with Image.open(root / line.name) as image:
            rows.append(line_tensor(image))
    return batch_images(rows)


def _sample(lines: list[Line], limit: int | None, seed: int) -> list[Line]:
    if limit is None:
        return lines
    indices = sorted(random.Random(seed).sample(range(len(lines)), min(limit, len(lines))))
    return [lines[i] for i in indices]


def _validate(model, tokenizer, lines, options, device):
    model.eval()
    edits = chars = finished = 0
    for batch in batched(lines, options.batch_size):
        images, lengths = _images(options.dataset, batch)
        predictions = model.predict(images.to(device), lengths.to(device))
        for line, (ids, ended) in zip(batch, predictions, strict=True):
            metrics = score(line.text, tokenizer.decode(ids))
            edits += metrics["edits"]
            chars += metrics["reference_chars"]
            finished += ended
    return dict(samples=len(lines), sequence_cer=edits / chars, edits=edits, reference_chars=chars, eos=finished)


def _fit(options, output, state, resume):
    device = state["device"]
    train, state["train_sha256"] = load_prepared(options.dataset, options.prepared, "train")
    validation, state["validation_sha256"] = load_prepared(options.dataset, options.prepared, "validation")
    if {line.name for line in train}.intersection(line.name for line in validation):
        raise ValueError("训练与验证清单含相同图片")
    train = _sample(train, options.limit, options.seed)
    validation = _sample(validation, options.validation_limit, options.seed)
    tokenizer = build_tokenizer(line.text for line in train)
    model = HybridOCR(tokenizer.get_vocab_size()).to(device)
    params = dict(model.named_parameters())
    steps = math.ceil(len(train) / options.batch_size) * options.epochs
    steps = min(steps, options.max_steps or steps)
    state.update(
        samples=len(train),
        vocab_size=tokenizer.get_vocab_size(),
        planned_steps=steps,
        trainable_parameters=sum(p.numel() for p in params.values()),
        trainable_names=list(params),
        tokenizer_sha256=hashlib.sha256(tokenizer.to_str().encode()).hexdigest(),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=options.learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)

    def save_progress():
        save_snapshot(output, state, params, optimizer, scheduler)
        write_json_atomic(output / "training.json", state)
        write_curves(output, state)

    if resume:
        restore_snapshot(output, state, params, optimizer, scheduler)
    else:
        (output / "selection.txt").write_text("".join(line.name + "\n" for line in train), encoding="utf-8")
    write_json_atomic(output / "training.json", state)
    for epoch in range(len(state["epochs"]), options.epochs):
        if state.get("early_stopped") or (state["epochs"] and state["epochs"][-1]["step"] >= steps):
            break
        order = list(train)
        random.Random(options.seed + epoch).shuffle(order)
        offset = state["samples_seen"] - epoch * len(train)
        model.train()
        for batch in batched(order[offset:], options.batch_size):
            if state["step"] >= steps:
                break
            images, lengths = _images(options.dataset, batch)
            targets = batch_labels([tokenizer.encode(line.text).ids for line in batch], lengths)
            optimizer.zero_grad(set_to_none=True)
            loss, ctc, attention = model(images.to(device), lengths.to(device), targets.to(device))
            if not torch.isfinite(loss):
                raise RuntimeError("双头训练损失非有限值")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            lr = optimizer.param_groups[0]["lr"]
            optimizer.step()
            scheduler.step()
            state["step"] += 1
            state["samples_seen"] += len(batch)
            step = state["step"]
            metrics = dict(
                step=step,
                epoch=epoch + 1,
                samples_seen=state["samples_seen"],
                loss=loss.item(),
                ctc_loss=ctc.item(),
                attention_loss=attention.item(),
                grad_norm=norm.item(),
                learning_rate=lr,
            )
            with (output / "steps.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(metrics) + "\n")
            logger.info("更新 %d/%d，CTC %.5f，交叉熵 %.5f", step, steps, ctc.item(), attention.item())
            if step == 1 or step % options.save_steps == 0 or step == steps or state["samples_seen"] % len(train) == 0:
                save_progress()

        summary = _validate(model, tokenizer, validation, options, device)
        step = state["step"]
        checkpoint = output / f"checkpoint-{step}"
        attempt = 1
        while checkpoint.exists():
            attempt += 1
            checkpoint = output / f"checkpoint-{step}-attempt-{attempt}"
        save_checkpoint(checkpoint, model, tokenizer)
        state["epochs"].append(dict(step=step, checkpoint=checkpoint.name, validation=summary))
        if summary["sequence_cer"] < state.get("best_cer", math.inf):
            state.update(best_cer=summary["sequence_cer"], best_checkpoint=checkpoint.name, stale_epochs=0)
        else:
            state["stale_epochs"] += 1
        if options.patience and state["stale_epochs"] >= options.patience:
            state["early_stopped"] = True
        save_progress()
        logger.info("验证 CER %.4f%%，最佳模型 %s", 100 * summary["sequence_cer"], state["best_checkpoint"])


def run(options: HybridOptions, *, resume: bool = False) -> dict:
    """独占训练目录，按完整优化步骤恢复参数、优化器和随机状态。"""
    device = options.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA 不可用")
    output = options.output.expanduser().resolve()
    if not resume:
        output.mkdir(parents=True, exist_ok=False)
    elif not (output / "resume.pt").is_file():
        raise ValueError("训练目录缺少 resume.pt")
    state = dict(
        arch="hybrid",
        status="running",
        options=json.loads(json.dumps(asdict(options), default=str)),
        step=0,
        samples_seen=0,
        epochs=[],
        device=device,
        dtype="torch.float32",
    )
    with FileLock(output / ".train.lock", timeout=0):
        if resume and json.loads((output / "training.json").read_text(encoding="utf-8"))["status"] == "complete":
            raise ValueError("训练已完成")
        torch.manual_seed(options.seed)
        try:
            _fit(options, output, state, resume)
            state["status"] = "complete"
        except (Exception, KeyboardInterrupt) as exc:
            state["status"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
            state["error"] = {"type": type(exc).__name__, "message": str(exc)}
            raise
        finally:
            if not resume or "resumed_from" in state:
                write_json_atomic(output / "training.json", state)
    return state
