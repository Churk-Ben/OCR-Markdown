"""字符序列评分；只忽略 Unicode 空白，保留标点、大小写及 Markdown 标记。"""


def normalize(text: str) -> str:
    """移除空白，不纠错、不删除结构标记或改写模型输出。"""
    return "".join(text.split())


def edit_distance(reference: str, prediction: str) -> int:
    """使用两行动态规划计算单位代价 Levenshtein 距离。"""
    if len(reference) < len(prediction):
        reference, prediction = prediction, reference
    previous = list(range(len(prediction) + 1))
    for i, left in enumerate(reference, 1):
        current = [i]
        for j, right in enumerate(prediction, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (left != right)))
        previous = current
    return previous[-1]


def score(reference: str, prediction: str) -> dict:
    reference, prediction = normalize(reference), normalize(prediction)
    if not reference:
        raise ValueError("参考序列不能为空")
    distance = edit_distance(reference, prediction)
    return {
        "edits": distance,
        "reference_chars": len(reference),
        "prediction_chars": len(prediction),
        "sequence_cer": distance / len(reference),
        "normalized_edit_distance": distance / max(len(reference), len(prediction)),
        "exact_match": reference == prediction,
    }
