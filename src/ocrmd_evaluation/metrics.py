"""严格字符序列评分与手写行标点加权评分。"""

import re

HANDWRITING_VERSION = "handwriting-punctuation-v1"
_WIDTH = str.maketrans("，．：；！？（）", ",.:;!?()")
_PUNCTUATION = frozenset(",.:;!?()，．：；！？（）、。")
_PROTECTED = re.compile(
    r"`[^`]*`|\$[^$]*\$"  # 显式代码与公式
    r"|(?<=[a-zA-Z0-9_])[,，、.．。:：;；](?=[a-zA-Z0-9_])"  # 数值及标识符间的分隔符
    r"|(?<!\d)[.．](?=\d)"  # 省略整数部分的小数
    r"|(?<=[a-zA-Z_0-9])[（(][^()（）]*[)）]"  # 单层函数调用
)


def normalize(text: str) -> str:
    """移除空白，不纠错、不删除结构标记或改写模型输出。"""
    return "".join(text.split())


def _alignment(reference: str, prediction: str) -> tuple[int, int, int, int, int]:
    """返回距离、替换、删除、插入及涉及标点的编辑数。等代价时依次优先对角、删除、插入。"""
    previous = [(0, 0, 0, 0, 0)]
    for j, char in enumerate(prediction, 1):
        previous.append((j, 0, 0, j, previous[-1][4] + (char in _PUNCTUATION)))
    for i, left in enumerate(reference, 1):
        current = [(i, 0, i, 0, previous[0][4] + (left in _PUNCTUATION))]
        for j, right in enumerate(prediction, 1):
            diagonal, above, before = previous[j - 1], previous[j], current[-1]
            if left == right:
                current.append(diagonal)
            elif diagonal[0] <= min(above[0], before[0]):
                d, sub, delete, insert, punct = diagonal
                current.append(
                    (d + 1, sub + 1, delete, insert, punct + (left in _PUNCTUATION or right in _PUNCTUATION))
                )
            elif above[0] <= before[0]:
                d, sub, delete, insert, punct = above
                current.append((d + 1, sub, delete + 1, insert, punct + (left in _PUNCTUATION)))
            else:
                d, sub, delete, insert, punct = before
                current.append((d + 1, sub, delete, insert + 1, punct + (right in _PUNCTUATION)))
        previous = current
    return previous[-1]


def edit_distance(reference: str, prediction: str) -> int:
    """计算单位代价 Levenshtein 距离。"""
    return _alignment(reference, prediction)[0]


def _units(text: str) -> list[tuple[str, str, float]]:
    """为每个字符保留原字、宽度归一形式与插删代价。技术片段中的标点全价计分。"""
    protected = {i for match in _PROTECTED.finditer(text) for i in range(*match.span())}
    return [
        (c, c.translate(_WIDTH), 0.5) if c in _PUNCTUATION and i not in protected else (c, c, 1.0)
        for i, c in enumerate(text)
    ]


def _weighted_distance(reference: str, prediction: str) -> float:
    """独立求加权最短编辑路径，避免沿用严格对齐导致替换与插删选择错误。"""
    if reference == prediction:
        return 0.0
    target = _units(prediction)
    previous = [0.0]
    for _, _, gap in target:
        previous.append(previous[-1] + gap)
    for left, a, deletion in _units(reference):
        current = [previous[0] + deletion]
        for j, (right, b, insertion) in enumerate(target, 1):
            cost = 1.0
            if left == right:
                cost = 0.0
            elif deletion == insertion == 0.5:
                if a == b:
                    cost = 0.0
                elif a + b in (",、", "、,"):
                    cost = 0.25
                elif a + b in (".。", "。."):
                    cost = 0.5
            current.append(min(previous[j - 1] + cost, previous[j] + deletion, current[-1] + insertion))
        previous = current
    return previous[-1]


def score(reference: str, prediction: str, *, handwriting: bool = True) -> dict:
    """严格 CER 与加权 CER 共用去空白后的原始参考字符数。"""
    reference, prediction = normalize(reference), normalize(prediction)
    if not reference:
        raise ValueError("参考序列不能为空")
    distance, substitutions, deletions, insertions, punct = _alignment(reference, prediction)
    metrics = {
        "edits": distance,
        "substitutions": substitutions,
        "deletions": deletions,
        "insertions": insertions,
        "reference_chars": len(reference),
        "prediction_chars": len(prediction),
        "sequence_cer": distance / len(reference),
        "normalized_edit_distance": distance / max(len(reference), len(prediction)),
        "exact_match": reference == prediction,
    }
    if handwriting:
        weighted = _weighted_distance(reference, prediction)
        count = sum(char in _PUNCTUATION for char in reference)
        metrics.update(
            weighted_edits=weighted,
            weighted_cer=weighted / len(reference),
            punctuation_edits=punct,
            reference_punctuation=count,
            punctuation_error_rate=punct / count if count else None,
        )
    return metrics


def summarize(rows: list[dict]) -> dict:
    """在线评测与离线重算共用全局分母，保留无标点行中的误插入。"""
    count = len(rows)
    totals = {
        key: sum(row[key] for row in rows)
        for key in ("edits", "reference_chars", "substitutions", "deletions", "insertions")
    }
    summary = {
        **totals,
        "samples": count,
        "complete": sum(row["status"] == "complete" for row in rows),
        "partial": sum(row["status"] == "partial" for row in rows),
        "failed": sum(row["status"] == "failed" for row in rows),
        "sequence_cer": totals["edits"] / totals["reference_chars"],
        "mean_normalized_edit_distance": sum(row["normalized_edit_distance"] for row in rows) / count,
        "exact_match_rate": sum(row["exact_match"] for row in rows) / count,
    }
    summary["completion_rate"] = summary["complete"] / count
    if "weighted_edits" not in rows[0]:
        return summary
    weighted = sum(row["weighted_edits"] for row in rows)
    punctuation = sum(row["reference_punctuation"] for row in rows)
    errors = sum(row["punctuation_edits"] for row in rows)
    return {
        **summary,
        "weighted_edits": weighted,
        "weighted_cer": weighted / totals["reference_chars"],
        "reference_punctuation": punctuation,
        "punctuation_edits": errors,
        "punctuation_error_rate": errors / punctuation if punctuation else None,
    }
