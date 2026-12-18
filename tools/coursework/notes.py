"""准备按页完整盘点的笔记裁行候选、覆盖图与独立人工校对页。"""

import argparse
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_rows(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def prepare(original: Path, previous: Path, additions: Path, output: Path) -> None:
    """保留旧图与标签，新增候选只从冻结的测试页裁取。"""
    pages = {row["sample_id"]: row for row in read_rows(original / "samples.jsonl")}
    if set(pages) != {f"p{i:03d}" for i in range(22, 27)}:
        raise ValueError("来源必须为 p022–p026 五张测试页")
    output.mkdir(parents=True, exist_ok=False)
    for name in ("images", "references", "pages", "coverage"):
        (output / name).mkdir()
    shutil.copy2(additions, output / "additions.jsonl")
    for page, row in pages.items():
        if row["split"] != "test" or digest(original / row["image"]) != row["source_hash"]:
            raise ValueError(f"测试页来源或图像指纹异常：{page}")
        shutil.copy2(original / row["image"], output / "pages" / f"{page}.jpg")
    rows = read_rows(previous / "samples.jsonl")
    for row in rows:
        if row["source_hash"] != pages[row["source_page"]]["source_hash"] or row["split"] != "test":
            raise ValueError("旧裁行来源不属于冻结测试页")
        for field in ("image", "reference"):
            shutil.copy2(previous / row[field], output / row[field])
        row.update(category="text", cohort="original56", image_sha256=digest(output / row["image"]))
    for item in read_rows(additions):
        page = item["source_page"]
        row = pages[page]
        image = Image.open(output / "pages" / f"{page}.jpg").convert("RGB")
        left, top, right, bottom = item["bbox_preview"]
        if not (0 <= left < right <= 900 and 0 <= top < bottom <= 1200):
            raise ValueError("裁框不在 900 × 1200 预览范围内")
        box = [round(v * image.width / 900) for v in (left, top, right, bottom)]
        sample_id = item["sample_id"]
        picture, reference = f"images/{sample_id}.png", f"references/{sample_id}.txt"
        image.crop(box).save(output / picture)
        (output / reference).write_text(item["text"], encoding="utf-8")
        rows.append(
            dict(
                sample_id=sample_id,
                split="test",
                image=picture,
                reference=reference,
                source_page=page,
                source_hash=row["source_hash"],
                bbox_xyxy=box,
                document_id=row["document_id"],
                review_status="ai_draft",
                reference_sha256=digest(output / reference),
                image_sha256=digest(output / picture),
                category=item["category"],
                cohort="additional",
                annotation_note=item.get("note", ""),
            )
        )
    rows.sort(key=lambda row: row["sample_id"])
    if len({row["sample_id"] for row in rows}) != len(rows):
        raise ValueError("样本编号重复")
    write_rows(output / "samples.jsonl", rows)
    for page in pages:
        image = Image.open(output / "pages" / f"{page}.jpg").convert("RGB")
        image.thumbnail((900, 1200))
        draw = ImageDraw.Draw(image)
        for row in rows:
            if row["source_page"] != page:
                continue
            box = [round(v / 3.36) for v in row["bbox_xyxy"]]
            color = "#008060" if row["cohort"] == "original56" else "#c04400"
            draw.rectangle(box, outline=color, width=2)
            draw.text((box[0], max(0, box[1] - 12)), row["sample_id"], fill=color)
        image.save(output / "coverage" / f"{page}.jpg")
    audit = {
        "samples": len(rows),
        "pages": dict(Counter(row["source_page"] for row in rows)),
        "categories": dict(Counter(row["category"] for row in rows)),
        "reference_status": "ai_draft",
        "manifest_sha256": digest(output / "samples.jsonl"),
        "scope": "五张测试页的可辨认手写文字、图中文字标签、公式与可辨划改；不等于图形结构评测。",
        "excluded": ["纸张预印的 Date、页边刻度与 KOKUYO 品牌", "纸背透字", "无文字的箭头、坐标线与数据点图形"],
        "limitations": "覆盖范围经过 AI 逐页盘点，未获人工完整性确认；书写者未知，五页此前已用于探索分析。",
    }
    (output / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=False, indent=2))


def review(source: Path, output: Path) -> None:
    """复制可移动的校对资料，默认盲转录，可由用户选择 AI 初稿辅助。"""
    output.mkdir(parents=True, exist_ok=False)
    shutil.copytree(source, output / "data")
    rows = read_rows(source / "samples.jsonl")
    for row in rows:
        row["ai_draft"] = (source / row.pop("reference")).read_text(encoding="utf-8")
        row["image"] = "data/" + row["image"]
        row["page"] = f"data/pages/{row['source_page']}.jpg"
        row["coverage"] = f"data/coverage/{row['source_page']}.jpg"
    payload = json.dumps(rows, ensure_ascii=False).replace("<", "\\u003c")
    template = (ROOT / "tools/coursework/review.html").read_text(encoding="utf-8")
    template = template.replace("__ROWS__", payload).replace("__COUNT__", str(len(rows)))
    template = template.replace("__FINGERPRINT__", json.dumps(hashlib.sha256(payload.encode()).hexdigest()))
    (output / "index.html").write_text(template, encoding="utf-8")
    print(output / "index.html")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path)
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--additions", type=Path)
    parser.add_argument("--review", type=Path, help="为已有裁行目录生成便携校对页")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.review:
        review(args.review, args.output)
    elif all((args.original, args.previous, args.additions)):
        prepare(args.original, args.previous, args.additions, args.output)
    else:
        parser.error("准备裁行需指定 original、previous、additions；生成校对页使用 review")


if __name__ == "__main__":
    main()
