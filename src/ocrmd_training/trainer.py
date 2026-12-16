"""单设备 LoRA SFT，按固定验证集的生成 CER 选择模型。

基于 allenai/olmocr 的 olmocr/train/train.py（Apache-2.0，提交
f7cfe4c22098b154c76b6ec950d1c0a464eecf8d）改写分轮采样、梯度累积、裁剪和调度。
"""

import gc
import hashlib
import json
import math
import random
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import AutoProcessor, get_scheduler, set_seed

from ocrmd_data import load_prepared
from ocrmd_evaluation import BenchmarkOptions, evaluate
from ocrmd_inference import ModelSpec
from ocrmd_inference.transformers_backend import generate_loaded
from ocrmd_training import TrainOptions
from ocrmd_training.batch import LineCollator, answer_loss
from ocrmd_training.model import export_merged, load_base, prepare_lora_model
from ocrmd_utils import get_logger, write_json_atomic

logger = get_logger("training")


def _validate(options, model, processor, device, checkpoint: Path, prompt_path: Path) -> dict:
    """复用评测协议，直接对当前内存中的 LoRA 模型做贪心生成。"""
    model.eval()
    with (checkpoint / "adapter_model.safetensors").open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    spec = ModelSpec(options.model.directory, options.model.repo_id, f"{options.model.revision}+lora:{digest}")
    report = evaluate(
        BenchmarkOptions(
            model=spec,
            dataset=options.dataset,
            output=checkpoint / "validation",
            prompt_path=prompt_path,
            task="文字识别",
            device=device,
            validation=options.prepared,
            limit=options.validation_limit,
            seed=options.seed if options.validation_limit else None,
        ),
        generator=lambda image, prompt, path, settings: generate_loaded(model, processor, image, prompt, settings),
    )
    if report["summary"]["failed"]:
        raise RuntimeError(f"验证出现失败样本，请检查 {checkpoint / 'validation/report.json'}")
    return report


def _fit(options: TrainOptions, output: Path, state: dict):
    device = state["device"]
    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    lines, fingerprint = load_prepared(options.dataset, options.prepared, "train")
    validation, validation_hash = load_prepared(options.dataset, options.prepared, "validation")
    if {line.name for line in lines}.intersection(line.name for line in validation):
        raise ValueError("训练与验证清单含相同图片")
    if options.limit is not None:
        lines = random.Random(options.seed).sample(lines, min(options.limit, len(lines)))
    state.update(train_sha256=fingerprint, validation_sha256=validation_hash, samples=len(lines), dtype=str(dtype))
    (output / "selection.txt").write_text("".join(line.name + "\n" for line in lines), encoding="utf-8")
    prompt_path = output / "prompt.txt"
    base = options.model.directory
    prompt = (base / "prompts/plain_ocr.txt").read_text(encoding="utf-8")
    if not prompt.strip():
        raise ValueError("文字识别提示词为空")
    prompt_path.write_text(prompt, encoding="utf-8")
    state["prompt_sha256"] = hashlib.sha256(prompt.encode()).hexdigest()
    state["chat_template_sha256"] = hashlib.sha256((base / "chat_template.jinja").read_bytes()).hexdigest()
    processor = AutoProcessor.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    model, trainable = prepare_lora_model(load_base(base, dtype).to(device), options)
    params = list(trainable.values())
    state.update(trainable_parameters=sum(p.numel() for p in params), trainable_names=list(trainable))
    collate = LineCollator(processor, options.dataset, prompt, model.generation_config.eos_token_id, options.max_length)
    steps_per_epoch = math.ceil(math.ceil(len(lines) / options.batch_size) / options.accumulation_steps)
    steps = steps_per_epoch * options.epochs
    if options.max_steps is not None:
        steps = min(steps, options.max_steps)
    state["planned_steps"] = steps
    write_json_atomic(output / "training.json", state)
    optimizer = AdamW(params, lr=options.learning_rate, weight_decay=0.0)
    scheduler = get_scheduler("linear", optimizer, num_warmup_steps=0, num_training_steps=steps)
    optimizer.zero_grad(set_to_none=True)
    best_cer = math.inf
    for epoch in range(options.epochs):
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        model.train()
        loader = DataLoader(
            lines,
            batch_size=options.batch_size,
            shuffle=True,
            collate_fn=collate,
            generator=torch.Generator().manual_seed(options.seed + epoch),
        )
        tokens = 0
        total_loss = 0.0
        for index, batch in enumerate(loader, 1):
            batch = {key: value.to(device) for key, value in batch.items()}
            loss, count = answer_loss(model, batch)
            if not torch.isfinite(loss) or count == 0:
                raise RuntimeError("训练损失非有限值或回答为空")
            loss.backward()
            tokens += count
            total_loss += loss.item()
            state["samples_seen"] += len(batch["input_ids"])
            if index % options.accumulation_steps and index < len(loader):
                continue

            # 用本次更新内的有效回答 token 总数归一化，包含末尾不足一组的微批次。
            for param in params:
                if param.grad is None:
                    raise RuntimeError("LoRA 参数未参与反向传播")
                param.grad.div_(tokens)
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True).item()
            if not norm:
                raise RuntimeError("LoRA 梯度为零，请检查回答监督和目标模块")
            lr = optimizer.param_groups[0]["lr"]
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            state["step"] += 1
            step = state["step"]
            metrics = dict(
                step=step,
                epoch=epoch + 1,
                samples_seen=state["samples_seen"],
                tokens=tokens,
                loss=total_loss / tokens,
                grad_norm=norm,
                learning_rate=lr,
            )
            with (output / "steps.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(metrics) + "\n")
            logger.info("更新 %d/%d，loss %.6f，梯度范数 %.6f", step, steps, total_loss / tokens, norm)
            total_loss = 0.0
            tokens = 0
            if step >= steps:
                break

        if device == "cuda":
            state["peak_train_cuda_bytes"] = max(
                state.get("peak_train_cuda_bytes", 0), torch.cuda.max_memory_allocated()
            )
        checkpoint = output / f"checkpoint-{step}"
        model.save_pretrained(checkpoint, save_embedding_layers=False)
        report = _validate(options, model, processor, device, checkpoint, prompt_path)
        if report["dataset"]["manifest_sha256"] != validation_hash:
            raise RuntimeError("训练期间验证清单发生变化")
        if state["epochs"] and report["protocol_sha256"] != state["epochs"][0]["protocol_sha256"]:
            raise RuntimeError("各轮验证协议不一致")
        summary = report["summary"]
        state["epochs"].append(dict(step=step, protocol_sha256=report["protocol_sha256"], validation=summary))
        if summary["sequence_cer"] < best_cer:
            best_cer = summary["sequence_cer"]
            state.update(best_checkpoint=checkpoint.name, best_cer=best_cer)
        write_json_atomic(output / "training.json", state)
        logger.info("验证 CER %.4f%%，当前最佳 %s", 100 * summary["sequence_cer"], state["best_checkpoint"])
        if state["step"] >= steps:
            break


def run(options: TrainOptions) -> dict:
    """记录训练与导出状态，失败和中断时保留已写出的适配器及指标。"""
    for name in (
        "batch_size",
        "epochs",
        "accumulation_steps",
        "rank",
        "alpha",
        "max_length",
        "limit",
        "validation_limit",
        "max_steps",
    ):
        value = getattr(options, name)
        if value is not None and value < 1:
            raise ValueError(f"{name} 必须大于零")
    if not math.isfinite(options.learning_rate) or options.learning_rate <= 0:
        raise ValueError("学习率必须为有限正数")
    device = options.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device not in {"cpu", "cuda"} or (device == "cuda" and not torch.cuda.is_available()):
        raise ValueError("训练设备不可用")
    output = options.output.expanduser().resolve()
    set_seed(options.seed)
    state = {
        "status": "running",
        "options": json.loads(json.dumps(asdict(options), default=str)),
        "device": device,
        "step": 0,
        "samples_seen": 0,
        "epochs": [],
        "versions": {name: version(name) for name in ("torch", "torchvision", "transformers", "peft", "accelerate")},
    }
    output.mkdir(parents=True, exist_ok=False)
    try:
        write_json_atomic(output / "training.json", state)
        _fit(options, output, state)
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
        export_merged(options.model.directory, output / state["best_checkpoint"], output / "merged")
        state["status"] = "complete"
    except (Exception, KeyboardInterrupt) as exc:
        state["status"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
        state["error"] = {"type": type(exc).__name__, "message": str(exc)}
        raise
    finally:
        write_json_atomic(output / "training.json", state)
    return state
