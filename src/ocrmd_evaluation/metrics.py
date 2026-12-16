"""字符序列评分；只忽略 Unicode 空白，保留标点、大小写及 Markdown 标记。"""


def normalize(text: str) -> str:
    """移除空白，不纠错、不删除结构标记或改写模型输出。"""
    return "".join(text.split())


def _alignment(reference: str, prediction: str) -> tuple[int, int, int, int]:
    """两行动态规划，返回距离、替换、删除、插入数。等代价时依次优先对角、删除、插入。"""
    previous = [(j, 0, 0, j) for j in range(len(prediction) + 1)]
    for i, left in enumerate(reference, 1):
        current = [(i, 0, i, 0)]
        for j, right in enumerate(prediction, 1):
            diagonal, above, before = previous[j - 1], previous[j], current[-1]
            if left == right:
                current.append(diagonal)
            elif diagonal[0] <= min(above[0], before[0]):
                d, sub, delete, insert = diagonal
                current.append((d + 1, sub + 1, delete, insert))
            elif above[0] <= before[0]:
                d, sub, delete, insert = above
                current.append((d + 1, sub, delete + 1, insert))
            else:
                d, sub, delete, insert = before
                current.append((d + 1, sub, delete, insert + 1))
        previous = current
    return previous[-1]


def edit_distance(reference: str, prediction: str) -> int:
    """计算单位代价 Levenshtein 距离。"""
    return _alignment(reference, prediction)[0]


def score(reference: str, prediction: str) -> dict:
    reference, prediction = normalize(reference), normalize(prediction)
    if not reference:
        raise ValueError("参考序列不能为空")
    distance, substitutions, deletions, insertions = _alignment(reference, prediction)
    return {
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
