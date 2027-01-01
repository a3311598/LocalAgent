"""从零实现的分词器与特征编码器（仅依赖 NumPy）。

设计要点：
- 中文按单字切分，英文/数字按连续段切分，适配中英混合指令。
- 特征 = 词元词袋（归一化） + 字符 bigram 哈希（固定维度，hash trick）。
  不使用任何第三方分词库或预训练词表，词表完全由自建语料统计产生。
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from typing import Dict, List, Optional

import numpy as np

_TOKEN_RE = re.compile(r"[a-zA-Z0-9_./\-]+|[\u4e00-\u9fff]")
_PUNCT_RE = re.compile(r"[\s，。！？、,.!?;:：；\"'“”‘’()（）\[\]【】~～]+")

UNIGRAM_DIM = 256
BIGRAM_DIM = 1024
MAX_VOCAB = 4000


def tokenize(text: str) -> List[str]:
    """中文逐字、英文数字整段切分，统一小写。"""
    text = _PUNCT_RE.sub(" ", text or "")
    return [t.lower() for t in _TOKEN_RE.findall(text)]


def bigrams(text: str) -> List[str]:
    """连续字符 2-gram（保留中文语序信息）。"""
    s = _PUNCT_RE.sub("", text or "").lower()
    return [s[i : i + 2] for i in range(len(s) - 1)]


def _hash_bucket(s: str, dim: int) -> int:
    """稳定哈希（FNV-1a 变体），不依赖 Python 的随机 hash seed。"""
    h = 2166136261
    for ch in s.encode("utf-8"):
        h ^= ch
        h = (h * 16777619) & 0xFFFFFFFF
    return h % dim


class Tokenizer:
    def __init__(self, vocab: Optional[Dict[str, int]] = None,
                 unigram_dim: int = UNIGRAM_DIM, bigram_dim: int = BIGRAM_DIM):
        self.vocab: Dict[str, int] = vocab or {}
        self.unigram_dim = unigram_dim
        self.bigram_dim = bigram_dim
        self.dim = len(self.vocab) + unigram_dim + bigram_dim

    @classmethod
    def fit(cls, texts: List[str], max_vocab: int = MAX_VOCAB,
            unigram_dim: int = UNIGRAM_DIM, bigram_dim: int = BIGRAM_DIM) -> "Tokenizer":
        counter = Counter()
        for t in texts:
            counter.update(tokenize(t))
        # 稳定排序：按频次降序，频次相同按字典序，保证可复现
        items = sorted(counter.items(), key=lambda kv: (-kv[1], kv[0]))[:max_vocab]
        vocab = {tok: i for i, (tok, _) in enumerate(items)}
        return cls(vocab, unigram_dim, bigram_dim)

    def encode(self, text: str) -> np.ndarray:
        """返回分段 L2 归一化后的特征向量，shape=(dim,)。

        三段：词元词袋 + 字符 unigram 哈希（OOV 兜底）+ 字符 bigram 哈希（语序）。
        """
        vec = np.zeros(self.dim, dtype=np.float32)
        v = len(self.vocab)
        toks = tokenize(text)
        if toks:
            for tok in toks:
                idx = self.vocab.get(tok)
                if idx is not None:
                    vec[idx] += 1.0
            n = math.sqrt(float(np.dot(vec[:v], vec[:v])))
            if n > 0:
                vec[:v] /= n

        clean = _PUNCT_RE.sub("", text or "").lower()
        for ch in clean:
            vec[v + _hash_bucket(ch, self.unigram_dim)] += 1.0
        seg1 = vec[v : v + self.unigram_dim]
        n1 = math.sqrt(float(np.dot(seg1, seg1)))
        if n1 > 0:
            seg1 /= n1

        b = v + self.unigram_dim
        for bg in bigrams(text):
            vec[b + _hash_bucket(bg, self.bigram_dim)] += 1.0
        seg2 = vec[b:]
        n2 = math.sqrt(float(np.dot(seg2, seg2)))
        if n2 > 0:
            seg2 /= n2
        return vec

    def encode_batch(self, texts: List[str]) -> np.ndarray:
        return np.stack([self.encode(t) for t in texts], axis=0)

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(
                {"vocab": self.vocab, "unigram_dim": self.unigram_dim,
                 "bigram_dim": self.bigram_dim},
                f,
                ensure_ascii=False,
                indent=2,
            )

    @classmethod
    def load(cls, path: str) -> "Tokenizer":
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        return cls(d["vocab"], d.get("unigram_dim", UNIGRAM_DIM),
                   d.get("bigram_dim", BIGRAM_DIM))
