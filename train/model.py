"""从零实现的多任务神经网络（纯 NumPy，无 PyTorch / TensorFlow）。

结构：
    x(D) -> Linear(D,H1) -> tanh -> Linear(H1,H2) -> tanh -> 三个分类头
    head_intent   : chat / tool / agent / system
    head_tool     : 具体工具名（非工具调用时为 none）
    head_template : 受控回复模板（非对话时为 none）

反向传播与 Adam 优化器全部手写，权重保存为 .npz。
"""
from __future__ import annotations

import math
import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np

# macOS Accelerate BLAS 在 float32 matmul 上会发出假阳性 "divide by zero in matmul"，
# 已验证前向/反向与权重全部有限；仅过滤该条 BLAS 提示。
warnings.filterwarnings("ignore", message=r".*encountered in matmul")


def softmax(logits: np.ndarray) -> np.ndarray:
    z = np.clip(logits, -30.0, 30.0)
    z = z - np.max(z, axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=1, keepdims=True)


def cross_entropy(probs: np.ndarray, y: np.ndarray) -> float:
    eps = 1e-9
    return float(-np.mean(np.sum(y * np.log(probs + eps), axis=1)))


def one_hot(indices: np.ndarray, n: int) -> np.ndarray:
    out = np.zeros((len(indices), n), dtype=np.float32)
    out[np.arange(len(indices)), indices] = 1.0
    return out


class MiniNet:
    def __init__(self, dim: int, n_intent: int, n_tool: int, n_template: int,
                 h1: int = 128, h2: int = 64, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.dim = dim
        self.sizes = {
            "intent": n_intent,
            "tool": n_tool,
            "template": n_template,
        }
        # Xavier 初始化（tanh 激活），避免初始激活饱和导致梯度爆炸
        self.params: Dict[str, np.ndarray] = {
            "W1": (rng.standard_normal((dim, h1)) * np.sqrt(1.0 / dim)).astype(np.float32),
            "b1": np.zeros(h1, dtype=np.float32),
            "W2": (rng.standard_normal((h1, h2)) * np.sqrt(1.0 / h1)).astype(np.float32),
            "b2": np.zeros(h2, dtype=np.float32),
            "Wi": (rng.standard_normal((h2, n_intent)) * np.sqrt(1.0 / h2)).astype(np.float32),
            "bi": np.zeros(n_intent, dtype=np.float32),
            "Wt": (rng.standard_normal((h2, n_tool)) * np.sqrt(1.0 / h2)).astype(np.float32),
            "bt": np.zeros(n_tool, dtype=np.float32),
            "Wr": (rng.standard_normal((h2, n_template)) * np.sqrt(1.0 / h2)).astype(np.float32),
            "br": np.zeros(n_template, dtype=np.float32),
        }
        self.m = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.t = 0

    def _hidden(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        p = self.params
        z1 = x @ p["W1"] + p["b1"]
        a1 = np.tanh(z1)
        z2 = a1 @ p["W2"] + p["b2"]
        a2 = np.tanh(z2)
        return z1, a1, a2

    def forward(self, x: np.ndarray) -> Dict[str, np.ndarray]:
        _, _, a2 = self._hidden(x)
        p = self.params
        return {
            "intent": softmax(a2 @ p["Wi"] + p["bi"]),
            "tool": softmax(a2 @ p["Wt"] + p["bt"]),
            "template": softmax(a2 @ p["Wr"] + p["br"]),
        }

    def backward(self, x: np.ndarray, probs: Dict[str, np.ndarray],
                 targets: Dict[str, np.ndarray], weights: Dict[str, float],
                 lr: float = 0.003, weight_decay: float = 1e-3) -> float:
        p = self.params
        z1, a1, a2 = self._hidden(x)
        batch = len(x)

        d_a2 = np.zeros_like(a2)
        loss = 0.0
        grads: Dict[str, np.ndarray] = {}
        for head, wname, bname in (
            ("intent", "Wi", "bi"),
            ("tool", "Wt", "bt"),
            ("template", "Wr", "br"),
        ):
            prob = probs[head]
            loss += weights[head] * cross_entropy(prob, targets[head])
            d_logits = weights[head] * (prob - targets[head]) / batch
            grads[wname] = a2.T @ d_logits + weight_decay * p[wname]
            grads[bname] = np.sum(d_logits, axis=0)
            d_a2 += d_logits @ p[wname].T

        d_z2 = d_a2 * (1.0 - a2 * a2)
        grads["W2"] = a1.T @ d_z2 + weight_decay * p["W2"]
        grads["b2"] = np.sum(d_z2, axis=0)
        d_a1 = d_z2 @ p["W2"].T
        d_z1 = d_a1 * (1.0 - a1 * a1)
        grads["W1"] = x.T @ d_z1 + weight_decay * p["W1"]
        grads["b1"] = np.sum(d_z1, axis=0)

        # 全局梯度范数裁剪，防止偶发数值发散
        norm = math.sqrt(sum(float(np.sum(g * g)) for g in grads.values()))
        if norm > 5.0:
            scale = 5.0 / (norm + 1e-8)
            grads = {k: g * scale for k, g in grads.items()}

        self.t += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        for k, g in grads.items():
            self.m[k] = b1 * self.m[k] + (1 - b1) * g
            self.v[k] = b2 * self.v[k] + (1 - b2) * (g * g)
            m_hat = self.m[k] / (1 - b1 ** self.t)
            v_hat = self.v[k] / (1 - b2 ** self.t)
            p[k] -= lr * m_hat / (np.sqrt(v_hat) + eps)
        return loss

    def fit(self, X: np.ndarray, y_idx: Dict[str, np.ndarray], epochs: int = 200,
            batch_size: int = 32, lr: float = 0.003, weight_decay: float = 1e-3,
            verbose: bool = True) -> List[Dict]:
        weights = {"intent": 1.0, "tool": 1.0, "template": 0.8}
        n = len(X)
        rng = np.random.default_rng(123)
        history: List[Dict] = []
        for ep in range(1, epochs + 1):
            perm = rng.permutation(n)
            total = 0.0
            nb = 0
            for start in range(0, n, batch_size):
                idx = perm[start : start + batch_size]
                xb = X[idx]
                tg = {k: one_hot(y_idx[k][idx], self.sizes[k]) for k in self.sizes}
                pr = self.forward(xb)
                total += self.backward(xb, pr, tg, weights, lr=lr, weight_decay=weight_decay)
                nb += 1
            if verbose and (ep == 1 or ep % 20 == 0 or ep == epochs):
                acc = self.accuracy(X, y_idx)
                history.append({"epoch": ep, "loss": round(total / nb, 4), "acc": acc["all"]})
                print("  epoch %3d | loss %.4f | train acc(all) %.3f" % (ep, total / nb, acc["all"]))
        return history

    def accuracy(self, X: np.ndarray, y_idx: Dict[str, np.ndarray]) -> Dict[str, float]:
        pr = self.forward(X)
        out = {}
        for k in self.sizes:
            pred = np.argmax(pr[k], axis=1)
            out[k] = float(np.mean(pred == y_idx[k]))
        out["all"] = float(np.mean(
            [np.argmax(pr[k], axis=1) == y_idx[k] for k in self.sizes]
        ))
        return out

    def predict(self, x: np.ndarray) -> Dict[str, Tuple[str, float]]:
        """x 为单条特征向量 shape=(dim,)；返回 {head: (label, confidence)}。"""
        p = self.forward(x[None, :])
        return {k: (self.idx2label[k][int(np.argmax(v[0]))], float(np.max(v[0])))
                for k, v in p.items()}

    def expand_tools(self, new_labels: List[str]) -> List[str]:
        """为 tool 分类头动态追加类别（扩展输出神经元，不改输入维度）。

        新输出神经元采用保守负偏置初始化（-1.5），避免未训练前抢占旧工具概率。
        返回扩展后的完整 tool 标签列表。
        """
        labels = list(self.idx2label["tool"])
        add = [lb for lb in new_labels if lb not in labels]
        if not add:
            return labels
        old_wt = self.params["Wt"]
        old_bt = self.params["bt"]
        h2 = old_wt.shape[0]
        rng = np.random.default_rng(1000 + len(labels))
        k = len(add)
        new_wt = np.zeros((h2, old_wt.shape[1] + k), dtype=np.float32)
        new_bt = np.full(old_bt.shape[0] + k, 0.0, dtype=np.float32)
        new_wt[:, :old_wt.shape[1]] = old_wt
        new_bt[:old_bt.shape[0]] = old_bt
        new_wt[:, old_wt.shape[1]:] = (
            rng.standard_normal((h2, k)) * (np.sqrt(1.0 / h2) * 0.6)
        ).astype(np.float32)
        new_bt[old_bt.shape[0]:] = -1.5
        self.params["Wt"], self.params["bt"] = new_wt, new_bt
        self.m["Wt"], self.v["Wt"] = np.zeros_like(new_wt), np.zeros_like(new_wt)
        self.m["bt"], self.v["bt"] = np.zeros_like(new_bt), np.zeros_like(new_bt)
        self.sizes["tool"] = len(labels) + k
        labels.extend(add)
        self.idx2label["tool"] = labels
        return labels

    def clone(self) -> "MiniNet":
        c = MiniNet(self.dim, self.sizes["intent"], self.sizes["tool"], self.sizes["template"],
                    h1=self.params["W1"].shape[1], h2=self.params["W2"].shape[1])
        c.params = {k: v.copy() for k, v in self.params.items()}
        c.idx2label = {k: list(v) for k, v in self.idx2label.items()}
        c.sizes = dict(self.sizes)
        return c

    def save(self, path: str, idx2label: Dict[str, List[str]]) -> None:
        payload = dict(self.params)
        for k, labels in idx2label.items():
            payload["labels_" + k] = np.array(labels, dtype=np.str_)
        np.savez_compressed(path, **payload)

    @classmethod
    def load(cls, path: str) -> Tuple["MiniNet", Dict[str, List[str]]]:
        d = np.load(path, allow_pickle=False)
        idx2label = {}
        for k in ("intent", "tool", "template"):
            idx2label[k] = [str(x) for x in d["labels_" + k].tolist()]
        dim = int(d["W1"].shape[0])
        h1 = int(d["W1"].shape[1])
        h2 = int(d["W2"].shape[1])
        net = cls(
            dim,
            len(idx2label["intent"]),
            len(idx2label["tool"]),
            len(idx2label["template"]),
            h1=h1,
            h2=h2,
        )
        for k in net.params:
            net.params[k] = d[k].astype(np.float32)
        net.idx2label = idx2label
        return net, idx2label
