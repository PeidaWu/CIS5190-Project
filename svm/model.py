"""Headline n-grams and standalone inference for the regularized linear SVM."""

import numpy as np
import torch
from sklearn.feature_extraction import FeatureHasher


DIM = 2**21
HASHER = FeatureHasher(n_features=DIM, input_type="dict", alternate_sign=False, dtype=np.float32)
FUNCTIONS = frozenset("a an the this that these those how who why what which when where to for with by on in at of from over under amid as if it they their his her he she and or but into after before about says is are was were has have will would not".split())


def features(text):
    words = text.split()
    if not words:
        return {}
    first, last = words[0], words[-1]
    shapes = [w if w in FUNCTIONS else "*" for w in words]
    result = {"u/" + w: 1.1 for w in words}
    for i, w in enumerate(words):
        if i:
            result["b/" + words[i - 1] + " " + w] = 1.0
        if i >= 2:
            result["t/" + " ".join(words[i-2:i+1])] = .72
            result["s/" + "/".join(shapes[i-2:i+1])] = .85
    marked = "^" + text + "$"
    for size in (3, 4, 5):
        for i in range(len(marked) - size + 1):
            result[marked[i:i+size]] = .34
    for width in (1, 2, 3):
        result["prefix/" + " ".join(words[:width])] = 1.
        result["suffix/" + " ".join(words[-width:])] = 1.15
    for width in (1, 2, 3, 4, 5, 6):
        result["lastchars/" + last[-width:]] = .8
    for name, value, bins in (("chars", len(text), (1, 3, 6, 12)),
                               ("words", len(words), (1, 2)), ("endlen", len(last), (1, 3)),
                               ("function", sum(w in FUNCTIONS for w in words), (1, 2))):
        for width in bins:
            result[f"{name}/{width}/{value // width}"] = 1.0
    result[f"endlen_chars/{len(last)}/{len(text)//5}"] = 1.0
    result["edge/" + first + "/" + ("full" if last in FUNCTIONS else "other")] = .6
    return result


def matrix(texts):
    return HASHER.transform(features(text) for text in texts)


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("sparse_weight", torch.zeros(DIM, dtype=torch.float32))
        self.register_buffer("sparse_bias", torch.zeros((), dtype=torch.float64))

    def decision_function(self, texts):
        if not len(texts):
            return np.empty(0, dtype=np.float64)
        return np.asarray(matrix(texts) @ self.sparse_weight.numpy(), dtype=np.float64) + self.sparse_bias.item()

    def predict(self, texts):
        return ["NBC" if x >= 0 else "FoxNews" for x in self.decision_function(texts)]
