"""RoBERTa headline classifier (LoRA fine-tuned, adapters merged) in plain PyTorch, with two optional parts.

The leaderboard has no `transformers`, so this file re-implements what inference needs:
  - GPT-2/RoBERTa byte-level BPE tokenizer (vocab.json and merges.txt live in model.pt as uint8 buffers)
  - RoBERTa encoder + RobertaClassificationHead, parameter names identical to Hugging Face's
    RobertaForSequenceClassification, so the merged state dict loads directly.
Optional parts, switched on by the constants below:
  - WIDE_BITS > 0: a linear SVM over hashed headline n-grams, trained on scraped Fox and NBC headlines.
    Its margin decides where it is WIDE_GATE or more; below that the encoder's score is added with weight
    DEEP_COEF (Model.decision_function).
  - LOOKUP_SIZE > 0: an exact-match table of scraped headlines.
export.py fills in the constants below for the trained model.
"""
import hashlib
import json
import re
import warnings

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

# --- filled in by export.py ---
CONFIG = {"vocab_size": 50265, "hidden": 768, "layers": 6, "heads": 12, "intermediate": 3072, "max_positions": 514, "num_labels": 8}
VOCAB_BYTES = 898823
MERGES_BYTES = 456318
QUANTIZE = False  # chosen by train_colab.py
# --- filled in by full_crawl/build_lookup_submission.py (0 = no exact-match table) ---
LOOKUP_SIZE = 0
# --- filled in by full_crawl/build_wide_submission.py (0 = no n-gram part) ---
WIDE_BITS = 0  # the n-gram part hashes its features into 2**WIDE_BITS weights
DEEP_COEF = 0.0  # the n-gram margin gets DEEP_COEF x the encoder score added
DEEP_CLIP = 4.0  # the encoder score is clipped to +-DEEP_CLIP first
WIDE_GATE = 0.0  # the encoder is asked only below this n-gram margin; at DEEP_COEF x DEEP_CLIP or more it could not change the answer
# ------------------------------
MAX_TOKENS = 64
LABELS = ("FoxNews", "NBC")
# With 8 output classes the model was trained on publisher x section labels (URL section, seen only in training
# links): Fox ordinary / sports / live, NBC ordinary / video / shopping / slideshow / election. Publisher of each.
SECTION_PUBLISHER = (0, 0, 0, 1, 1, 1, 1, 1)
BOS, PAD, EOS, UNK = 0, 1, 2, 3
# GPT-2 pre-tokenizer. Python's re has no \p{L}/\p{N}; [^\W\d_] and \d stand in for them. Inputs from
# preprocess.py contain only letters and single spaces, where both patterns split identically.
_PIECES = re.compile(r"""'s|'t|'re|'ve|'m|'ll|'d| ?[^\W\d_]+| ?\d+| ?[^\s\w]+|\s+(?!\S)|\s+""")


def _bytes_to_unicode():
    keep = [*range(ord("!"), ord("~") + 1), *range(ord("\xa1"), ord("\xac") + 1), *range(ord("\xae"), ord("\xff") + 1)]
    chars = keep[:]
    extra = 0
    for b in range(256):
        if b not in keep:
            keep.append(b)
            chars.append(256 + extra)
            extra += 1
    return {b: chr(c) for b, c in zip(keep, chars)}


class ByteBPE:
    def __init__(self, vocab_json, merges_txt):
        self.encoder = json.loads(vocab_json.decode("utf-8"))
        merges = [tuple(line.split()) for line in merges_txt.decode("utf-8").splitlines()
                  if line and not line.startswith("#version")]
        self.ranks = {pair: i for i, pair in enumerate(merges)}
        self.byte_map = _bytes_to_unicode()
        self.cache = {}

    def _bpe(self, piece):
        word = list(piece)
        while len(word) > 1:
            pairs = {(word[i], word[i + 1]) for i in range(len(word) - 1)}
            best = min(pairs, key=lambda p: self.ranks.get(p, float("inf")))
            if best not in self.ranks:
                break
            merged, i = [], 0
            while i < len(word):
                if i < len(word) - 1 and (word[i], word[i + 1]) == best:
                    merged.append(word[i] + word[i + 1])
                    i += 2
                else:
                    merged.append(word[i])
                    i += 1
            word = merged
        return word

    def encode(self, text):
        ids = [BOS]
        for piece in _PIECES.findall(text):
            if piece not in self.cache:
                mapped = "".join(self.byte_map[b] for b in piece.encode("utf-8"))
                self.cache[piece] = [self.encoder.get(t, UNK) for t in self._bpe(mapped)]
            ids.extend(self.cache[piece])
        return ids[:MAX_TOKENS - 1] + [EOS]


def headline_key(text):
    """Signed 64-bit key of a preprocessed headline, for the exact-match table."""
    return int.from_bytes(hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest(), "little", signed=True)


FUNCTIONS = frozenset("a an the this that these those how who why what which when where to for with by on in at of from over under amid as if it they their his her he she and or but into after before about says is are was were has have will would not".split())


def ngram_features(text):
    """Input of the n-gram part (same as target95_sparse_runtime.features): word 1-3-grams, character 3-5-grams,
    function-word patterns, first / last words, word endings and length buckets, each with a fixed value."""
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


def publisher_score(logits):
    """log P(NBC) - log P(Fox). Section classes are summed per publisher (log-sum-exp of their logits)."""
    if logits.shape[1] == 2:
        return logits[:, 1] - logits[:, 0]
    nbc = torch.tensor(SECTION_PUBLISHER, dtype=torch.bool)
    return torch.logsumexp(logits[:, nbc], 1) - torch.logsumexp(logits[:, ~nbc], 1)


def _linear(n_in, n_out):
    return nn.Linear(n_in, n_out)


def _layer(h, inter):
    return nn.ModuleDict({
        "attention": nn.ModuleDict({
            "self": nn.ModuleDict({"query": _linear(h, h), "key": _linear(h, h), "value": _linear(h, h)}),
            "output": nn.ModuleDict({"dense": _linear(h, h), "LayerNorm": nn.LayerNorm(h, eps=1e-5)}),
        }),
        "intermediate": nn.ModuleDict({"dense": _linear(h, inter)}),
        "output": nn.ModuleDict({"dense": _linear(inter, h), "LayerNorm": nn.LayerNorm(h, eps=1e-5)}),
    })


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        c = CONFIG
        h = c["hidden"]
        self.heads = c["heads"]
        self.roberta = nn.ModuleDict({
            "embeddings": nn.ModuleDict({
                "word_embeddings": nn.Embedding(c["vocab_size"], h, padding_idx=PAD),
                "position_embeddings": nn.Embedding(c["max_positions"], h, padding_idx=PAD),
                "token_type_embeddings": nn.Embedding(1, h),
                "LayerNorm": nn.LayerNorm(h, eps=1e-5),
            }),
            "encoder": nn.ModuleDict({"layer": nn.ModuleList(_layer(h, c["intermediate"]) for _ in range(c["layers"]))}),
        })
        self.classifier = nn.ModuleDict({"dense": _linear(h, h), "out_proj": _linear(h, c["num_labels"])})
        self.register_buffer("tok_vocab", torch.zeros(VOCAB_BYTES, dtype=torch.uint8))
        self.register_buffer("tok_merges", torch.zeros(MERGES_BYTES, dtype=torch.uint8))
        # Exact-match table over scraped training headlines: sorted keys (headline_key) and publisher (0 Fox, 1 NBC).
        # Headlines scraped under both publishers are left out, so the encoder decides them.
        self.register_buffer("lookup_keys", torch.zeros(LOOKUP_SIZE, dtype=torch.long))
        self.register_buffer("lookup_labels", torch.zeros(LOOKUP_SIZE, dtype=torch.uint8))
        # N-gram part: a linear SVM over hashed headline n-grams, margin = wide_weight . ngram_features + wide_bias.
        self.register_buffer("wide_weight", torch.zeros(2 ** WIDE_BITS if WIDE_BITS else 0, dtype=torch.float32))
        self.register_buffer("wide_bias", torch.zeros((), dtype=torch.float32))
        self._hasher = None
        self._tokenizer = None
        self._quantized = False
        self.eval()

    def _prepare(self):
        """Runs once, after the backend has loaded model.pt."""
        if QUANTIZE and not self._quantized:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                torch.ao.quantization.quantize_dynamic(self.roberta["encoder"], {nn.Linear}, dtype=torch.qint8, inplace=True)
            self._quantized = True

    def tokenizer(self):
        if self._tokenizer is None:
            self._tokenizer = ByteBPE(self.tok_vocab.numpy().tobytes(), self.tok_merges.numpy().tobytes())
        return self._tokenizer

    def logits_from_ids(self, rows):
        batch, length = len(rows), max(len(r) for r in rows)
        ids = torch.full((batch, length), PAD, dtype=torch.long)
        for i, r in enumerate(rows):
            ids[i, :len(r)] = torch.tensor(r, dtype=torch.long)
        mask = ids.ne(PAD)
        positions = torch.cumsum(mask, 1) * mask + PAD  # RoBERTa: positions start after padding_idx
        emb = self.roberta["embeddings"]
        x = emb["word_embeddings"](ids) + emb["position_embeddings"](positions) + emb["token_type_embeddings"].weight[0]
        x = emb["LayerNorm"](x)
        keep = mask[:, None, None, :]
        heads, size = self.heads, x.shape[-1] // self.heads
        for layer in self.roberta["encoder"]["layer"]:
            att = layer["attention"]
            q, k, v = (att["self"][n](x).view(batch, length, heads, size).transpose(1, 2) for n in ("query", "key", "value"))
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=keep).transpose(1, 2).reshape(batch, length, -1)
            x = att["output"]["LayerNorm"](x + att["output"]["dense"](a))
            hidden = F.gelu(layer["intermediate"]["dense"](x))
            x = layer["output"]["LayerNorm"](x + layer["output"]["dense"](hidden))
        cls = torch.tanh(self.classifier["dense"](x[:, 0]))
        return self.classifier["out_proj"](cls)

    def lookup(self, texts):
        """Publisher of each text in the exact-match table: 0 Fox, 1 NBC, -1 not in the table."""
        if self.lookup_keys.numel() == 0:
            return torch.full((len(texts),), -1, dtype=torch.long)
        keys = torch.tensor([headline_key(t) for t in texts], dtype=torch.long)
        idx = torch.searchsorted(self.lookup_keys, keys).clamp(max=self.lookup_keys.numel() - 1)
        found = self.lookup_keys[idx].eq(keys) & keys.ne(headline_key(""))
        return torch.where(found, self.lookup_labels[idx].long(), torch.full_like(keys, -1))

    def wide_margin(self, texts):
        """SVM margin of the n-gram part."""
        if self._hasher is None:
            from sklearn.feature_extraction import FeatureHasher
            self._hasher = FeatureHasher(n_features=2 ** WIDE_BITS, input_type="dict", alternate_sign=False, dtype=np.float32)
        x = self._hasher.transform(ngram_features(t) for t in texts)
        return torch.from_numpy(np.asarray(x @ self.wide_weight.numpy(), dtype=np.float32)) + self.wide_bias

    @torch.inference_mode()
    def decision_function(self, texts):
        """Score > 0 means NBC.

        Encoder only (WIDE_BITS = 0): log P(NBC) - log P(Fox).
        With the n-gram part: its SVM margin, plus DEEP_COEF x the clipped encoder score where the margin is below
        WIDE_GATE. The encoder is run only for those headlines.
        Headlines in the exact-match table (LOOKUP_SIZE > 0) get +-20 and skip both.
        """
        texts = [str(t) for t in texts]
        if not texts:
            return torch.zeros(0)
        self._prepare()
        known = self.lookup(texts)
        scores = known.float() * 40.0 - 20.0
        ask = [i for i, k in enumerate(known.tolist()) if k < 0]  # headlines the encoder is asked about
        if WIDE_BITS and ask:
            scores[ask] = self.wide_margin([texts[i] for i in ask])
            ask = [i for i in ask if abs(float(scores[i])) < WIDE_GATE]
        if ask:
            tok = self.tokenizer()
            deep = publisher_score(self.logits_from_ids([tok.encode(texts[i]) for i in ask]).float())
            scores[ask] = scores[ask] + DEEP_COEF * deep.clamp(-DEEP_CLIP, DEEP_CLIP) if WIDE_BITS else deep
        return scores

    def predict(self, texts):
        return [LABELS[int(s >= 0)] for s in self.decision_function(list(texts)).tolist()]

    def forward(self, texts):
        return self.predict(texts)
