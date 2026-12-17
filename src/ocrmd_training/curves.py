"""从训练日志生成无需浏览器脚本或外部资源的 SVG 曲线。"""

import json
from pathlib import Path

from ocrmd_utils import replace_atomic


def _panel(x: int, y: int, title: str, color: str, points: list[tuple[int, float]], steps: int, unit="") -> str:
    parts = [
        f'<g transform="translate({x} {y})">',
        '<rect width="508" height="272" rx="12" fill="white"/>',
        f'<text x="24" y="36" font-size="18" font-weight="600">{title}</text>',
    ]
    if not points:
        return "".join(parts) + '<text x="184" y="156">等待首轮验证</text></g>'
    high = max(v for _, v in points) or 1
    last = points[-1][1]
    parts.append(f'<text x="484" y="36" text-anchor="end" fill="{color}" font-size="20">{last:.4g}{unit}</text>')
    for tick in range(5):
        top = 216 - 36 * tick
        parts.append(f'<path d="M92 {top} H484" stroke="#e0e7ed"/>')
        parts.append(f'<text x="82" y="{top + 5}" text-anchor="end">{high * tick / 4:.3g}{unit}</text>')
    for step in sorted({1, max(steps // 2, 1), steps}):
        left = 92 + (step - 1) * 392 / max(1, steps - 1)
        parts.append(f'<text x="{left}" y="246" text-anchor="middle">{step}</text>')
    coords = [(92 + (k - 1) * 392 / max(1, steps - 1), 216 - v / high * 144) for k, v in points]
    path = " ".join(f"{a:.2f},{b:.2f}" for a, b in coords)
    parts.append(f'<polyline points="{path}" fill="none" stroke="{color}" stroke-width="2" stroke-linejoin="round"/>')
    for a, b in coords if len(coords) <= 40 else coords[-1:]:
        parts.append(f'<circle cx="{a}" cy="{b}" r="3.5" fill="{color}"/>')
    return "".join(parts) + "</g>"


def write_curves(output: Path, state: dict) -> None:
    """以优化器更新次数为横轴，CER 仅在实际执行验证的位置绘点。"""
    rows = [json.loads(line) for line in (output / "steps.jsonl").read_text(encoding="utf-8").splitlines()]
    steps = rows[-1]["step"]
    architecture = "CNN + Transformer" if state.get("arch") == "hybrid" else "OvisOCR3"
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 676" width="1080" height="676" '
        'font-family="sans-serif" font-size="13" fill="#33465b">',
        '<rect width="1080" height="676" fill="#eef3f6"/>',
        f'<text x="24" y="44" font-size="24" font-weight="700">{architecture} · 手写行训练</text>',
        f'<text x="1056" y="44" text-anchor="end">横轴为优化器更新次数 · 已更新 {steps} 步 · 右上角为最新值</text>',
    ]
    for x, y, key, title, color in (
        (24, 76, "loss", "训练损失", "#135fbc"),
        (24, 368, "learning_rate", "学习率", "#7154bf"),
        (548, 368, "grad_norm", "裁剪前梯度范数", "#b25223"),
    ):
        parts.append(_panel(x, y, title, color, [(r["step"], r[key]) for r in rows], steps))
    cer = [(r["step"], r["validation"]["sequence_cer"] * 100) for r in state["epochs"]]
    parts.append(_panel(548, 76, "验证字符错误率 CER", "#007f6c", cer, steps, "%"))
    temporary = output / "curves.svg.tmp"
    temporary.write_text("\n".join(parts) + "\n</svg>\n", encoding="utf-8")
    replace_atomic(temporary, output / "curves.svg")
