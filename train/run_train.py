"""从零训练 LocalAgent 专用小模型。

用法：
    /usr/bin/python3 train/run_train.py

产出：
    model/weights.npz     训练后的网络权重（几 MB）
    model/vocab.json      自建词表
    model/metrics.json    训练过程与验证集评估
"""
from __future__ import annotations

import json
import os
import sys
import time
import warnings

import numpy as np

# macOS Accelerate BLAS 在 float32 matmul 上会发出假阳性 "divide by zero in matmul"，
# 已验证前向/反向与最终权重全部有限，这里仅过滤该条 BLAS 提示。
warnings.filterwarnings("ignore", message=r".*encountered in matmul")

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)

from train.corpus import INTENTS, TEMPLATES, TOOLS, build_corpus, split_grouped  # noqa: E402
from train.model import MiniNet  # noqa: E402
from train.tokenizer import Tokenizer  # noqa: E402

MODEL_DIR = os.path.join(BASE, "model")


def main():
    t0 = time.time()
    samples = build_corpus()
    train_s, val_s = split_grouped(samples)
    print("语料: 总 %d | 训练 %d | 验证 %d（按句式组划分）" % (len(samples), len(train_s), len(val_s)))

    tok = Tokenizer.fit([s["text"] for s in samples])
    print("词表: %d 词 | 特征维度: %d" % (len(tok.vocab), tok.dim))

    labels = {"intent": INTENTS, "tool": TOOLS, "template": TEMPLATES}
    l2i = {k: {v: i for i, v in enumerate(vs)} for k, vs in labels.items()}

    def encode_set(ds):
        X = tok.encode_batch([s["text"] for s in ds])
        y = {k: np.array([l2i[k][s[k]] for s in ds], dtype=np.int64) for k in labels}
        return X, y

    Xtr, ytr = encode_set(train_s)
    Xva, yva = encode_set(val_s)

    net = MiniNet(tok.dim, len(INTENTS), len(TOOLS), len(TEMPLATES), h1=64, h2=32)
    net.idx2label = labels
    print("开始训练（纯 NumPy 手写反向传播 + Adam）...")
    history = net.fit(Xtr, ytr, epochs=90, batch_size=32, lr=0.003, weight_decay=3e-3)

    tr_acc = net.accuracy(Xtr, ytr)
    va_acc = net.accuracy(Xva, yva)
    print("\n=== 验证集评估（未见过的句式组）===")
    for k in labels:
        print("  %-9s train %.3f | val %.3f" % (k, tr_acc[k], va_acc[k]))
    print("  全头同时正确 train %.3f | val %.3f" % (tr_acc["all"], va_acc["all"]))

    os.makedirs(MODEL_DIR, exist_ok=True)
    wpath = os.path.join(MODEL_DIR, "weights.npz")
    vpath = os.path.join(MODEL_DIR, "vocab.json")
    mpath = os.path.join(MODEL_DIR, "metrics.json")
    net.save(wpath, labels)
    tok.save(vpath)
    metrics = {
        "samples": {"total": len(samples), "train": len(train_s), "val": len(val_s)},
        "vocab_size": len(tok.vocab),
        "feature_dim": tok.dim,
        "architecture": "D->64(tanh)->32(tanh)->3 heads (intent/tool/template)",
        "epochs": 90,
        "lr": 0.003,
        "weight_decay": 0.003,
        "history": history,
        "train_accuracy": tr_acc,
        "val_accuracy": va_acc,
        "weights_size_bytes": os.path.getsize(wpath),
        "train_seconds": round(time.time() - t0, 2),
    }
    with open(mpath, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    print("\n=== 样例推理 ===")
    for text in ["你好", "现在几点了", "算一下 12*3+5", "扫描本机 agent", "列出 agent", "你有什么功能"]:
        p = net.predict(tok.encode(text))
        print("  %-14s => intent=%s(%.2f) tool=%s(%.2f) tpl=%s(%.2f)" % (
            text, p["intent"][0], p["intent"][1], p["tool"][0], p["tool"][1],
            p["template"][0], p["template"][1]))
    print("\n已保存: %s (%.2f MB)" % (wpath, os.path.getsize(wpath) / 1e6))
    print("用时 %.2f 秒" % metrics["train_seconds"])


if __name__ == "__main__":
    main()
