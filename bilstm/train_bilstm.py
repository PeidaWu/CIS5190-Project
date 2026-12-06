"""BiLSTM + attention, trained from scratch, then packaged for the leaderboard (model.py, preprocess.py and
model.pt of this folder).

The submitted model (run on a Colab T4):
    python bilstm/train_bilstm.py --epochs 20
It writes bilstm/out/submission/ (model.py, preprocess.py, model.pt), metrics.json, scores.npz and bilstm.pt.

Input layer as in ELMo: every word gets a word embedding (words seen at least --min-count times in training) joined
with a character CNN over its letters (widths 2-5, max-pooled, one highway layer), so a word never seen in training
still gets a vector from its spelling. ELMo itself, a language model pre-trained on a billion words, is not used:
the leaderboard backend has no allennlp to load it.
A 2-layer bidirectional LSTM reads the headline. Attention pooling and max pooling over its states feed a small
classifier over 8 publisher x URL-section classes (the `format` column of the data files); the publisher score
sums each publisher's section probabilities.

Training data: the scraped headlines (data/scraped_headlines.csv) + the course's train headlines, repeated
--course-repeat times. The network with the best accuracy on the course's dev part over the epochs is kept, then
scored on dev / test, the 2026 panel and the chronological panel, with the accuracy on the headlines that the
scraped data contains and on the others.
Packaging: this folder's model.py with the new sizes filled in, and model.pt with the weights and the vocabulary.
The packaged model is loaded the way the course evaluator loads it (Model(), then the tensors of model.pt whose
names and shapes match) and has to reproduce the scores of the trained network.
"""
import argparse
import csv
import importlib.util
import json
import math
import random
import re
import shutil
import sys
import time
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
RUN = "scraped"  # name of the run in metrics.json and scores.npz
MAX_WORDS, MAX_CHARS = 40, 16
FILTERS = ((2, 64), (3, 96), (4, 128), (5, 128))  # character CNN: (width, channels)
# URL section of a training link: Fox ordinary / sports / live, NBC ordinary / video / shopping / slideshow /
# election, and the publisher each belongs to. Same constant as model.py.
SECTION_PUBLISHER = (0, 0, 0, 1, 1, 1, 1, 1)
SETS = (("course_dev", "dev"), ("course_test", "test"), ("panel_2026", None), ("chrono_512", None))


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--hidden", type=int, default=256, help="LSTM units per direction")
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--word-dim", type=int, default=200)
    p.add_argument("--char-dim", type=int, default=32)
    p.add_argument("--dropout", type=float, default=0.25)
    p.add_argument("--word-dropout", type=float, default=0.05, help="share of known words trained as unknown")
    p.add_argument("--min-count", type=int, default=2)
    p.add_argument("--course-repeat", type=int, default=4)
    p.add_argument("--labels", default="section", choices=["publisher", "section"])
    p.add_argument("--limit", type=int, default=0, help="debug: use only this many scraped rows")
    p.add_argument("--seed", type=int, default=5190)
    p.add_argument("--out", default=str(HERE / "out"))
    return p.parse_args()


def read(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def target(label, section, args):
    """Training target: the publisher, or with --labels section the publisher x section class."""
    label, section = int(label), int(section)
    assert SECTION_PUBLISHER[section] == label, (label, section)
    return section if args.labels == "section" else label


def publisher(t, args):
    """Publisher (0 Fox, 1 NBC) of a training target."""
    return SECTION_PUBLISHER[t] if args.labels == "section" else t


def publisher_score(logits):
    """log P(NBC) - log P(Fox). Section classes are summed per publisher (log-sum-exp of their logits)."""
    if logits.shape[1] == 2:
        return logits[:, 1] - logits[:, 0]
    nbc = torch.tensor(SECTION_PUBLISHER, dtype=torch.bool, device=logits.device)
    return torch.logsumexp(logits[:, nbc], 1) - torch.logsumexp(logits[:, ~nbc], 1)


def scraped_rows(args):
    """(headline, training target) of every scraped headline, in the row order of the submitted run: the headlines
    of the listing-page crawl (first = 1) first, then the others. Only the shuffles depend on the order."""
    rows = read(DATA / "scraped_headlines.csv")
    rows = [r for r in rows if r["first"] == "1"] + [r for r in rows if r["first"] != "1"]
    return [(r["text"], target(r["label"], r["format"], args)) for r in rows]


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def accuracy(s, y):
    y = np.asarray(y)
    pred = (s >= 0).astype(int)
    return {"n": int(len(y)), "acc": float(np.mean(pred == y)),
            "fox_acc": float(np.mean(pred[y == 0] == 0)), "nbc_acc": float(np.mean(pred[y == 1] == 1))}


def crawl_split(s, y, texts, known):
    """Accuracy on the headlines that the scraped data contains (`known`) and on the others."""
    inside = np.array([t in known for t in texts], bool)
    ok = (np.asarray(s) >= 0) == (np.asarray(y) == 1)
    return {"in_crawl": float(inside.mean()), "acc_in_crawl": float(ok[inside].mean()) if inside.any() else None,
            "acc_not_in_crawl": float(ok[~inside].mean()) if (~inside).any() else None}


class Vocabulary:
    """Word ids (0 padding, 1 unknown) and character ids (0 padding, 1 unknown) of the training headlines."""

    def __init__(self, texts, min_count):
        counts = Counter(w for t in texts for w in t.split())
        self.word = {w: i + 2 for i, w in enumerate(sorted(w for w, n in counts.items() if n >= min_count))}
        self.char = {c: i + 2 for i, c in enumerate(sorted(set("".join(counts))))}
        self.cache = {}

    def spell(self, w):
        got = self.cache.get(w)
        if got is None:
            got = np.zeros(MAX_CHARS, np.uint8)
            ids = [self.char.get(c, 1) for c in w[:MAX_CHARS]]
            got[:len(ids)] = ids
            self.cache[w] = got
        return got

    def encode(self, texts):
        """-> word ids (n x MAX_WORDS), character ids (n x MAX_WORDS x MAX_CHARS), lengths in words (at least 1)."""
        n = len(texts)
        words = np.zeros((n, MAX_WORDS), np.int64)
        chars = np.zeros((n, MAX_WORDS, MAX_CHARS), np.uint8)
        length = np.ones(n, np.int64)
        for i, t in enumerate(texts):
            toks = t.split()[:MAX_WORDS] or ["?"]
            length[i] = len(toks)
            for j, w in enumerate(toks):
                words[i, j] = self.word.get(w, 1)
                chars[i, j] = self.spell(w)
        return words, chars, length


class Net(nn.Module):
    def __init__(self, n_words, n_chars, n_out, args):
        super().__init__()
        self.word = nn.Embedding(n_words, args.word_dim, padding_idx=0)
        self.char = nn.Embedding(n_chars, args.char_dim, padding_idx=0)
        self.convs = nn.ModuleList(nn.Conv1d(args.char_dim, n, w, padding=w - 1) for w, n in FILTERS)
        d = sum(n for _, n in FILTERS)
        self.gate, self.lift = nn.Linear(d, d), nn.Linear(d, d)  # highway layer over the character features
        self.drop = nn.Dropout(args.dropout)
        self.lstm = nn.LSTM(args.word_dim + d, args.hidden, args.layers, batch_first=True, bidirectional=True,
                            dropout=args.dropout if args.layers > 1 else 0.0)
        self.attention = nn.Linear(2 * args.hidden, 1)
        self.head = nn.Sequential(nn.Linear(4 * args.hidden, 2 * args.hidden), nn.ReLU(), nn.Dropout(args.dropout),
                                  nn.Linear(2 * args.hidden, n_out))

    def forward(self, words, chars, lengths):
        b, t, k = chars.shape
        c = self.char(chars.reshape(b * t, k)).transpose(1, 2)
        c = torch.cat([F.relu(conv(c)).amax(2) for conv in self.convs], 1)
        g = torch.sigmoid(self.gate(c))
        c = g * F.relu(self.lift(c)) + (1 - g) * c
        x = self.drop(torch.cat([self.word(words), c.reshape(b, t, -1)], 2))
        h, _ = self.lstm(pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False))
        h, _ = pad_packed_sequence(h, batch_first=True, total_length=t)
        mask = torch.arange(t, device=words.device)[None, :] < lengths[:, None]
        a = self.attention(h).squeeze(2).masked_fill(~mask, float("-inf")).softmax(1)
        pooled = torch.cat([(a.unsqueeze(2) * h).sum(1), h.masked_fill(~mask.unsqueeze(2), float("-inf")).amax(1)], 1)
        return self.head(self.drop(pooled))


@torch.no_grad()
def scores(net, vocab, texts, device, batch=1024):
    """NBC-minus-Fox score per text."""
    net.eval()
    words, chars, length = vocab.encode(texts)
    out = []
    for i in range(0, len(texts), batch):
        n = torch.from_numpy(length[i:i + batch]).to(device)
        t = int(n.max())
        logits = net(torch.from_numpy(words[i:i + batch, :t]).to(device),
                     torch.from_numpy(chars[i:i + batch, :t]).to(device).long(), n)
        out.append(publisher_score(logits.float()).cpu().numpy())
    net.train()
    return np.concatenate(out) if out else np.zeros(0)


def export(run):
    """Package <run>/bilstm.pt as <run>/submission/ and <run>/submission_bilstm.zip, and check the package against
    the scores the training run saved."""
    saved = torch.load(run / "bilstm.pt", map_location="cpu")
    words, chars, a = saved["words"], saved["chars"], saved["args"]
    assert all("\n" not in w for w in words) and all(len(c) == 1 for c in chars)
    word_bytes, char_bytes = "\n".join(words).encode("utf-8"), "".join(chars).encode("utf-8")
    state = {k: v.detach().cpu().float() for k, v in saved["state"].items()}
    sizes = {"words": len(words) + 2, "chars": len(chars) + 2, "word_dim": a["word_dim"], "char_dim": a["char_dim"],
             "hidden": a["hidden"], "layers": a["layers"], "classes": state["head.3.weight"].shape[0]}
    assert state["word.weight"].shape == (sizes["words"], sizes["word_dim"])

    folder = run / "submission"
    folder.mkdir(parents=True, exist_ok=True)
    src = (HERE / "model.py").read_text(encoding="utf-8")
    for pattern, value in ((r"^SIZES = .*$", f"SIZES = {json.dumps(sizes)}"),
                           (r"^WORD_BYTES = .*$", f"WORD_BYTES = {len(word_bytes)}"),
                           (r"^CHAR_BYTES = .*$", f"CHAR_BYTES = {len(char_bytes)}")):
        src, n = re.subn(pattern, value, src, count=1, flags=re.M)
        assert n == 1, pattern
    (folder / "model.py").write_text(src, encoding="utf-8", newline="\n")
    shutil.copyfile(HERE / "preprocess.py", folder / "preprocess.py")
    state["vocab_words"] = torch.frombuffer(bytearray(word_bytes), dtype=torch.uint8).clone()
    state["vocab_chars"] = torch.frombuffer(bytearray(char_bytes), dtype=torch.uint8).clone()
    torch.save(state, folder / "model.pt")

    # Same as the course evaluator: instantiate, then load the tensors whose names and shapes match.
    spec = importlib.util.spec_from_file_location("exported_bilstm", folder / "model.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["exported_bilstm"] = module
    spec.loader.exec_module(module)
    model = module.Model()
    own = model.state_dict()
    model.load_state_dict({k: v for k, v in state.items() if k in own and own[k].shape == v.shape}, strict=False)
    model.eval()
    missing = set(own) - set(state)
    assert not missing, f"model.pt lacks {sorted(missing)}"

    course = read(DATA / "course.csv")
    variant, metrics = next(iter(json.loads((run / "metrics.json").read_text(encoding="utf-8"))["runs"].items()))
    reference = np.load(run / "scores.npz")
    report = {}
    for key, part in SETS:
        rows = [r for r in course if r["split"] == part] if part else read(DATA / f"{key}.csv")
        s = model.decision_function([r["text"] for r in rows]).numpy()
        ref = reference[f"{variant}_{key}"]
        acc = accuracy(s, [int(r["label"]) for r in rows])["acc"]
        report[key] = {"accuracy": acc, "largest_score_difference": float(np.abs(s - ref).max()),
                       "sign_agreement": float(np.mean((s >= 0) == (ref >= 0)))}
        assert report[key]["sign_agreement"] == 1.0 and abs(acc - metrics[key]["acc"]) < 1e-9, (key, report[key])
    labels = model.predict([r["text"] for r in course[:5]])
    assert all(x in module.LABELS for x in labels)
    report["model_pt_mb"] = round((folder / "model.pt").stat().st_size / 2**20, 1)
    (folder / "export_check.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with zipfile.ZipFile(run / "submission_bilstm.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for name in ("model.py", "preprocess.py", "model.pt"):
            z.write(folder / name, name)
    print(json.dumps(report, indent=1))
    print("Done:", run / "submission_bilstm.zip", (run / "submission_bilstm.zip").stat().st_size, "bytes")


def main():
    args = parse()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device", device, torch.cuda.get_device_name(0) if device.type == "cuda" else "", flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    course = read(DATA / "course.csv")
    split = {s: [(r["text"], int(r["label"]), r["format"]) for r in course if r["split"] == s]
             for s in ("train", "dev", "test")}
    sets = {"course_dev": split["dev"], "course_test": split["test"],
            "panel_2026": [(r["text"], int(r["label"])) for r in read(DATA / "panel_2026.csv")],
            "chrono_512": [(r["text"], int(r["label"])) for r in read(DATA / "chrono_512.csv")]}
    ext = scraped_rows(args)
    if args.limit:
        ext = random.Random(args.seed).sample(ext, args.limit)
    rows = ext + [(t, target(y, f, args)) for t, y, f in split["train"]] * args.course_repeat
    print(f"=== {len(ext)} scraped + {len(split['train'])} course x{args.course_repeat}", flush=True)

    seed_all(args.seed)
    t0 = time.time()
    vocab = Vocabulary([t for t, _ in rows], args.min_count)
    words, chars, length = (torch.from_numpy(a).to(device) for a in vocab.encode([t for t, _ in rows]))
    classes = torch.tensor([y for _, y in rows], device=device)
    net = Net(len(vocab.word) + 2, len(vocab.char) + 2, len(SECTION_PUBLISHER) if args.labels == "section" else 2,
              args).to(device)
    print(f"vocabulary: {len(vocab.word)} words seen {args.min_count}+ times, {len(vocab.char)} characters; "
          f"{sum(p.numel() for p in net.parameters()) / 1e6:.1f}M parameters; encoded in {time.time() - t0:.0f}s", flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    per_epoch = math.ceil(len(rows) / args.batch)
    total = per_epoch * args.epochs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=total, pct_start=0.1)
    rng = torch.Generator().manual_seed(args.seed)
    dev_texts, dev_y = [x[0] for x in split["dev"]], [x[1] for x in split["dev"]]
    history, best, best_state, step = [], None, None, 0
    net.train()
    for epoch in range(1, args.epochs + 1):
        order = torch.randperm(len(rows), generator=rng).to(device)
        seen, loss_sum, right = 0, 0.0, 0
        for i in range(0, len(rows), args.batch):
            idx = order[i:i + args.batch]
            n = length[idx]
            t = int(n.max())
            w = words[idx, :t]
            if args.word_dropout:
                w = w.masked_fill((torch.rand(w.shape, device=device) < args.word_dropout) & (w > 1), 1)
            logits = net(w, chars[idx, :t].long(), n)
            loss = F.cross_entropy(logits, classes[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            seen += len(idx)
            loss_sum += loss.item() * len(idx)
            right += int((logits.argmax(1) == classes[idx]).sum())
            if step % 200 == 0:
                print(f"[bilstm] step {step}/{total} loss {loss.item():.4f} {time.time() - t0:.0f}s", flush=True)
        s = scores(net, vocab, dev_texts, device)
        acc = accuracy(s, dev_y)["acc"]
        dev_loss = float(np.mean(np.logaddexp(0, s) - np.asarray(dev_y) * s))
        history.append({"step": step, "epoch": epoch, "dev_acc": acc, "dev_loss": dev_loss,
                        "train_loss": loss_sum / seen, "train_section_acc": right / seen})
        print(f"[bilstm] eval step {step}: epoch {epoch} dev acc {acc:.4f} loss {dev_loss:.4f}; training loss "
              f"{loss_sum / seen:.4f}, section accuracy {right / seen:.4f}", flush=True)
        if best is None or (acc, -dev_loss) > (best["dev_acc"], -best["dev_loss"]):
            best = history[-1]
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)

    res = {"external_rows": len(ext), "history": history, "best_step": best["step"], "total_steps": total,
           "minutes": round((time.time() - t0) / 60, 1), "words": len(vocab.word),
           "parameters": sum(p.numel() for p in net.parameters())}
    known = {t for t, _ in ext}
    sample = random.Random(0).sample(ext, min(20000, len(ext)))
    res["crawl_sample"] = accuracy(scores(net, vocab, [t for t, _ in sample], device),
                                   [publisher(t, args) for _, t in sample])
    dump = {}
    for key, items in sets.items():
        s = scores(net, vocab, [x[0] for x in items], device)
        dump[f"{RUN}_{key}"] = s
        res[key] = {**accuracy(s, [x[1] for x in items]),
                    **crawl_split(s, [x[1] for x in items], [x[0] for x in items], known)}
    print(json.dumps({k: res[k] for k in ("best_step", "crawl_sample", *sets)}, indent=1), flush=True)
    (out / "metrics.json").write_text(json.dumps({"args": vars(args), "runs": {RUN: res}}, indent=2), encoding="utf-8")
    np.savez(out / "scores.npz", **dump)
    torch.save({"state": best_state, "words": sorted(vocab.word, key=vocab.word.get),
                "chars": sorted(vocab.char, key=vocab.char.get), "args": vars(args)}, out / "bilstm.pt")
    export(out)


if __name__ == "__main__":
    main()
