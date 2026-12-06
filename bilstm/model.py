"""BiLSTM + attention headline classifier in plain PyTorch: the network of roberta_lora/train_lstm.py.

Every word of the headline is embedded twice: a word embedding (words seen at least twice in training; all others
share one "unknown" vector) and a character CNN over its letters (widths 2-5, max-pooled, one highway layer), so a
word never seen in training still gets a vector from its spelling. A 2-layer bidirectional LSTM reads the headline;
attention pooling and max pooling over its states feed the classifier.
With 8 output classes the model was trained on publisher x section labels (URL section, seen only in training
links): Fox ordinary / sports / live, NBC ordinary / video / shopping / slideshow / election. The publisher score
sums each publisher's section probabilities.
The vocabulary lives in model.pt as uint8 buffers. export_lstm.py fills in the constants below.
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

# --- filled in by export_lstm.py ---
SIZES = {"words": 35081, "chars": 28, "word_dim": 200, "char_dim": 32, "hidden": 256, "layers": 2, "classes": 8}
WORD_BYTES = 284450
CHAR_BYTES = 26
# ------------------------------------
MAX_WORDS, MAX_CHARS = 40, 16  # longer headlines and words are cut, as in training
FILTERS = ((2, 64), (3, 96), (4, 128), (5, 128))  # character CNN: (width, channels)
LABELS = ("FoxNews", "NBC")
SECTION_PUBLISHER = (0, 0, 0, 1, 1, 1, 1, 1)
BATCH = 256


def publisher_score(logits):
    """log P(NBC) - log P(Fox). Section classes are summed per publisher (log-sum-exp of their logits)."""
    if logits.shape[1] == 2:
        return logits[:, 1] - logits[:, 0]
    nbc = torch.tensor(SECTION_PUBLISHER, dtype=torch.bool)
    return torch.logsumexp(logits[:, nbc], 1) - torch.logsumexp(logits[:, ~nbc], 1)


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        s = SIZES
        self.word = nn.Embedding(s["words"], s["word_dim"], padding_idx=0)
        self.char = nn.Embedding(s["chars"], s["char_dim"], padding_idx=0)
        self.convs = nn.ModuleList(nn.Conv1d(s["char_dim"], n, w, padding=w - 1) for w, n in FILTERS)
        d = sum(n for _, n in FILTERS)
        self.gate, self.lift = nn.Linear(d, d), nn.Linear(d, d)  # highway layer over the character features
        self.lstm = nn.LSTM(s["word_dim"] + d, s["hidden"], s["layers"], batch_first=True, bidirectional=True)
        self.attention = nn.Linear(2 * s["hidden"], 1)
        # index 2 was dropout in training; Identity keeps the parameter names head.0 and head.3
        self.head = nn.Sequential(nn.Linear(4 * s["hidden"], 2 * s["hidden"]), nn.ReLU(), nn.Identity(),
                                  nn.Linear(2 * s["hidden"], s["classes"]))
        # Vocabulary: words one per line (id = line number + 2), characters as one string (id = position + 2).
        # Id 0 is padding, id 1 an unknown word or character.
        self.register_buffer("vocab_words", torch.zeros(WORD_BYTES, dtype=torch.uint8))
        self.register_buffer("vocab_chars", torch.zeros(CHAR_BYTES, dtype=torch.uint8))
        self._ids = None
        self.eval()

    def _vocabulary(self):
        if self._ids is None:
            words = self.vocab_words.numpy().tobytes().decode("utf-8").split("\n")
            chars = self.vocab_chars.numpy().tobytes().decode("utf-8")
            self._ids = ({w: i + 2 for i, w in enumerate(words)}, {c: i + 2 for i, c in enumerate(chars)}, {})
        return self._ids

    def encode(self, texts):
        """-> word ids (n x T), character ids (n x T x MAX_CHARS), lengths in words (at least 1)."""
        word_id, char_id, spelled = self._vocabulary()
        rows = [t.split()[:MAX_WORDS] or ["?"] for t in texts]
        length = torch.tensor([len(r) for r in rows], dtype=torch.long)
        words = np.zeros((len(rows), int(length.max())), np.int64)
        chars = np.zeros((len(rows), int(length.max()), MAX_CHARS), np.int64)
        for i, row in enumerate(rows):
            for j, w in enumerate(row):
                words[i, j] = word_id.get(w, 1)
                got = spelled.get(w)
                if got is None:
                    got = np.zeros(MAX_CHARS, np.int64)
                    ids = [char_id.get(c, 1) for c in w[:MAX_CHARS]]
                    got[:len(ids)] = ids
                    spelled[w] = got
                chars[i, j] = got
        return torch.from_numpy(words), torch.from_numpy(chars), length

    def logits(self, words, chars, lengths):
        b, t, k = chars.shape
        c = self.char(chars.reshape(b * t, k)).transpose(1, 2)
        c = torch.cat([F.relu(conv(c)).amax(2) for conv in self.convs], 1)
        g = torch.sigmoid(self.gate(c))
        c = g * F.relu(self.lift(c)) + (1 - g) * c
        x = torch.cat([self.word(words), c.reshape(b, t, -1)], 2)
        h, _ = self.lstm(pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False))
        h, _ = pad_packed_sequence(h, batch_first=True, total_length=t)
        mask = torch.arange(t)[None, :] < lengths[:, None]
        a = self.attention(h).squeeze(2).masked_fill(~mask, float("-inf")).softmax(1)
        pooled = torch.cat([(a.unsqueeze(2) * h).sum(1), h.masked_fill(~mask.unsqueeze(2), float("-inf")).amax(1)], 1)
        return self.head(pooled)

    @torch.inference_mode()
    def decision_function(self, texts):
        """Score > 0 means NBC: log P(NBC) - log P(Fox)."""
        texts = [str(t) for t in texts]
        if not texts:
            return torch.zeros(0)
        out = [publisher_score(self.logits(*self.encode(texts[i:i + BATCH])).float()) for i in range(0, len(texts), BATCH)]
        return torch.cat(out)

    def predict(self, texts):
        return [LABELS[int(s >= 0)] for s in self.decision_function(list(texts)).tolist()]

    def forward(self, texts):
        return self.predict(texts)
