"""在完整更新边界原子保存训练进度，恢复前核对实验条件。"""

import pickle
import random
import re
from pathlib import Path

import torch

from ocrmd_training import HYBRID_PARAMETERS, PARAMETERS
from ocrmd_utils import replace_atomic


def save_snapshot(output: Path, state: dict, trainable: dict, optimizer, scheduler) -> None:
    """仅保存可训练权重，前一份快照在新文件完整写出前保持有效。"""
    payload = {
        "format": 1,
        "state": {**state, "saved_step": state["step"]},
        "weights": {key: value.detach() for key, value in trainable.items()},
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state() if state["device"] == "cuda" else None,
        "python_rng": random.getstate(),
        "metrics": (output / "steps.jsonl").read_text(encoding="utf-8"),
    }
    temporary = output / "resume.pt.tmp"
    torch.save(payload, temporary)
    replace_atomic(temporary, output / "resume.pt")
    state["saved_step"] = state["step"]


def restore_snapshot(output: Path, current: dict, trainable: dict, optimizer, scheduler) -> None:
    """核对清单和参数后恢复更新，撤回尚未纳入快照的日志尾部。"""
    try:
        snapshot = torch.load(output / "resume.pt", map_location="cpu", weights_only=True)
    except (pickle.UnpicklingError, EOFError) as exc:
        raise ValueError("无法读取训练快照") from exc
    if snapshot["format"] != 1:
        raise ValueError("不支持的训练快照格式")
    saved = snapshot["state"]
    if saved.get("arch") != current.get("arch"):
        raise ValueError("训练快照架构不一致")
    hybrid = current.get("arch") == "hybrid"
    for name in HYBRID_PARAMETERS if hybrid else PARAMETERS:
        if saved["options"][name] != current["options"][name]:
            raise ValueError(f"续训参数与原计划不一致：{name}")
    if not hybrid:
        for key in ("revision", "repo_id"):
            if saved["options"]["model"][key] != current["options"]["model"][key]:
                raise ValueError("续训基座与原计划不一致")
    inputs = ("tokenizer_sha256",) if hybrid else ("prompt_sha256", "chat_template_sha256")
    for key in (
        "train_sha256",
        "validation_sha256",
        *inputs,
        "planned_steps",
        "device",
        "dtype",
        "trainable_names",
    ):
        if saved[key] != current[key]:
            raise ValueError(f"续训条件已变化：{key}")
    if list(snapshot["weights"]) != list(trainable):
        raise ValueError("快照参数与训练模块不匹配")
    for row in saved["epochs"]:
        name = row["checkpoint"]
        if not re.fullmatch(r"checkpoint-\d+(?:-attempt-\d+)?", name) or (output / name).is_symlink():
            raise ValueError("快照中的模型目录无效")
    if saved["epochs"]:
        best = saved["best_checkpoint"]
        weights = "model.safetensors" if hybrid else "adapter_model.safetensors"
        if best not in {row["checkpoint"] for row in saved["epochs"]} or not (output / best / weights).is_file():
            raise ValueError("缺少已选中的最佳权重")
    with torch.no_grad():
        for name, param in trainable.items():
            param.copy_(snapshot["weights"][name])
    optimizer.load_state_dict(snapshot["optimizer"])
    scheduler.load_state_dict(snapshot["scheduler"])
    torch.set_rng_state(snapshot["rng"])
    if snapshot["cuda_rng"] is not None:
        torch.cuda.set_rng_state(snapshot["cuda_rng"])
    random.setstate(snapshot["python_rng"])
    saved["options"] = current["options"]
    saved["resumed_from"] = saved["step"]
    temporary = output / "steps.jsonl.tmp"
    temporary.write_text(snapshot["metrics"], encoding="utf-8")
    replace_atomic(temporary, output / "steps.jsonl")
    current.update(saved)


def prune_adapters(output: Path, state: dict, limit: int | None) -> None:
    """优先保留最佳权重，再按验证时间从近到远保留，其余仅清理权重文件。"""
    if limit is None:
        return
    keep = {state["best_checkpoint"]}
    for row in reversed(state["epochs"]):
        name = row["checkpoint"]
        if len(keep) < limit:
            keep.add(name)
        if name not in keep:
            (output / name / "adapter_model.safetensors").unlink(missing_ok=True)
