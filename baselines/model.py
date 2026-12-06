"""Standalone CPU-compatible inference for the three Project B baselines."""
from torch import nn
import torch
from torch.nn.utils.rnn import pack_padded_sequence, pad_sequence


PAD, UNK = 0, 1
LABELS = ("foxnews", "nbcnews")
OUTPUT_LABELS = ("FoxNews", "NBC")
MAX_LENGTH = 64
DIM = 64


class HeadlineModel(nn.Module):
    def __init__(self, kind, vocabulary):
        super().__init__()
        self.kind = kind
        self.vocabulary = vocabulary
        size = len(vocabulary) + 2
        if kind == "naive_bayes":
            self.register_buffer("log_likelihood", torch.zeros(size, 2))
            self.register_buffer("log_prior", torch.zeros(2))
            return
        self.embedding = nn.Embedding(size, DIM, padding_idx=PAD)
        if kind == "lstm":
            self.encoder = nn.LSTM(DIM, DIM, batch_first=True, bidirectional=True)
            output_dim = DIM * 2
        elif kind == "transformer":
            self.position = nn.Embedding(MAX_LENGTH, DIM)
            layer = nn.TransformerEncoderLayer(DIM, 4, DIM * 2, dropout=0.1,
                                               batch_first=True, activation="gelu")
            self.encoder = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
            output_dim = DIM
        else:
            raise ValueError(f"Unknown model: {kind}")
        self.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(output_dim, 2))

    def encode(self, text):
        words = text.split()
        if self.kind != "naive_bayes":
            words = words[:MAX_LENGTH]
        return torch.tensor([self.vocabulary.get(w, UNK) for w in words] or [UNK],
                            dtype=torch.long)

    def forward(self, ids):
        if self.kind == "naive_bayes":
            return self.log_likelihood[ids].sum(1) + self.log_prior
        mask = ids.ne(PAD)
        embedded = self.embedding(ids)
        if self.kind == "lstm":
            packed = pack_padded_sequence(embedded, mask.sum(1).cpu(), batch_first=True,
                                          enforce_sorted=False)
            _, (hidden, _) = self.encoder(packed)
            pooled = torch.cat((hidden[-2], hidden[-1]), dim=1)
        else:
            positions = torch.arange(ids.size(1), device=ids.device)
            encoded = self.encoder(embedded + self.position(positions),
                                   src_key_padding_mask=~mask)
            pooled = (encoded * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
        return self.classifier(pooled)

    @torch.inference_mode()
    def predict(self, batch):
        if isinstance(batch, str):
            batch = [batch]
        if len(batch) == 0:
            return []
        self.eval()
        device = next(self.buffers() if self.kind == "naive_bayes" else self.parameters()).device
        ids = pad_sequence([self.encode(text) for text in batch], batch_first=True)
        return [OUTPUT_LABELS[i] for i in self(ids.to(device)).argmax(1).tolist()]


# The exporter appends get_model() with the fitted vocabulary to this file.
