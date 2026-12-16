"""逐 Unicode 码点切分，不清洗文本。PAD 同时作为 CTC 空白。"""

from collections.abc import Iterable

from tokenizers import Tokenizer, decoders, models, pre_tokenizers

PAD, BOS, EOS, UNK = range(4)
SPECIAL = ("[PAD]", "[BOS]", "[EOS]", "[UNK]")


def build_tokenizer(texts: Iterable[str]) -> Tokenizer:
    """仅用训练标注建立可复现的字符词表，不将特殊符号字面量合并。"""
    chars = sorted({char for text in texts for char in text})
    if not chars:
        raise ValueError("训练字符表为空")
    vocab = {token: i for i, token in enumerate((*SPECIAL, *chars))}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token=SPECIAL[UNK]))
    tokenizer.pre_tokenizer = pre_tokenizers.Split("", behavior="isolated")
    tokenizer.decoder = decoders.Fuse()
    return tokenizer
