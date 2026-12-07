"""Trains the three baselines (multinomial Naive Bayes, BiLSTM, Transformer encoder) on the data and the split of the
leaderboard models, and scores them on the course's dev and test headlines.

    python baselines/train_baselines.py --data full       # all scraped headlines (second round of the report)
    python baselines/train_baselines.py --data listing    # only the listing-page crawl, first = 1 (first round)

Training set: the scraped headlines plus the course's train links. Headlines that are also in dev or test stay in
training, as for the leaderboard models, so accuracy is also given separately for the dev+test headlines that the
scraped data contains and for the others. Dev picks the epoch.

Settings: vocabulary of at most 20,000 words that occur at least twice, batch 256, AdamW 1e-3, 10 epochs, seed 519026,
at most 4 threads.

Writes each model as a leaderboard package (model.py, preprocess.py, model.pt) to out/<data>/<model>/ and the scores
to out/<data>/results.json.
"""
import argparse
from collections import Counter
from copy import deepcopy
import csv
import json
from pathlib import Path
import shutil
import time

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader

from model import HeadlineModel
from preprocess import headline


HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
KINDS = ("naive_bayes", "lstm", "transformer")


def remove_ambiguous(examples):
    frequencies = Counter(text for text, _ in examples)
    return [(text, label) for text, label in examples if frequencies[text] == 1]


def vocabulary_for(train):
    counts = Counter(word for text, _ in train for word in text.split())
    words = [w for w, n in counts.most_common(20000) if n >= 2]
    if not words:
        raise ValueError("Training vocabulary is empty after the minimum count of two")
    return {word: idx for idx, word in enumerate(words, start=2)}


def batch_examples(examples):
    ids, labels = zip(*examples)
    return pad_sequence(ids, batch_first=True), torch.tensor(labels)


def make_loader(model, rows, batch_size, shuffle=False):
    encoded = [(model.encode(text), label) for text, label in rows]
    return DataLoader(encoded, batch_size=batch_size, shuffle=shuffle, collate_fn=batch_examples)


@torch.inference_mode()
def accuracy(model, loader, device):
    model.eval()
    correct = 0
    for ids, labels in loader:
        predictions = model(ids.to(device)).argmax(1).cpu()
        correct += (predictions == labels).sum().item()
    return correct / len(loader.dataset)


def fit_naive_bayes(model, train):
    # Add-one multinomial word probabilities. Drop unknown words during scoring.
    counts = np.ones((len(model.vocabulary), 2), dtype=np.float64)
    docs = np.zeros(2)
    for text, label in train:
        docs[label] += 1
        for word in text.split():
            idx = model.vocabulary.get(word)
            if idx is not None:
                counts[idx - 2, label] += 1
    model.log_likelihood[2:].copy_(torch.from_numpy(np.log(counts / counts.sum(axis=0))))
    model.log_prior.copy_(torch.from_numpy(np.log(docs / docs.sum())))


def train_model(kind, vocab, train, val, args):
    torch.manual_seed(args.seed)
    model = HeadlineModel(kind, vocab)
    device = "cpu" if kind == "naive_bayes" else args.device
    validation = make_loader(model, val, args.batch_size)
    if kind == "naive_bayes":
        fit_naive_bayes(model, train)
        return model, [accuracy(model, validation, device)]

    model.to(device)
    loader = make_loader(model, train, args.batch_size, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss_fn = torch.nn.CrossEntropyLoss()
    scores = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        for ids, labels in loader:
            optimizer.zero_grad()
            loss_fn(model(ids.to(device)), labels.to(device)).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        score = accuracy(model, validation, device)
        if not scores or score > max(scores):
            best = deepcopy(model.state_dict())
        scores.append(score)
        print(f"{kind} epoch {epoch}: validation accuracy {score:.4f}", flush=True)
    model.load_state_dict(best)
    return model.cpu(), scores


def export(model, directory):
    # The package the leaderboard takes: model.py with the fitted vocabulary in get_model(), preprocess.py, model.pt.
    directory.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(HERE / "preprocess.py", directory / "preprocess.py")
    implementation = (HERE / "model.py").read_text(encoding="utf-8")
    factory = f"\ndef get_model():\n    return HeadlineModel({model.kind!r}, {model.vocabulary!r})\n"
    (directory / "model.py").write_text(implementation + factory, encoding="utf-8")
    torch.save(model.state_dict(), directory / "model.pt")


def read(path):
    with open(path, encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


@torch.inference_mode()
def predicted(model, rows, batch_size):
    model.eval()
    return np.concatenate([model(ids).argmax(1).numpy() for ids, _ in make_loader(model, rows, batch_size)])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", choices=("full", "listing"), required=True)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--seed", type=int, default=519026)
    args = ap.parse_args()
    args.device = "cpu"
    torch.set_num_threads(min(4, torch.get_num_threads()))
    start = time.time()
    out = HERE / "out" / args.data
    out.mkdir(parents=True, exist_ok=True)

    scraped = read(DATA / "scraped_headlines.csv")
    if args.data == "listing":
        scraped = [r for r in scraped if r["first"] == "1"]
    course = read(DATA / "course.csv")
    known = {r["text"] for r in scraped}

    # Training examples: the headline of the link, the label from the publisher, one row per (headline, label),
    # headlines found under both publishers removed.
    train = {(headline(r["url"]), int(r["label"])) for r in scraped}
    train |= {(headline(r["url"]), int(r["label"])) for r in course if r["split"] == "train"}
    train = remove_ambiguous(sorted(t for t in train if t[0]))

    held = [r for r in course if r["split"] in ("dev", "test")]
    rows = [(headline(r["url"]), int(r["label"])) for r in held]
    y = np.array([label for _, label in rows])
    dev = np.array([r["split"] == "dev" for r in held])
    inside = np.array([r["text"] in known for r in held])
    val = [row for row, d in zip(rows, dev) if d]
    print(f"{args.data}: {len(scraped):,} scraped headlines; train {len(train):,} "
          f"{dict(Counter(label for _, label in train))}; dev {dev.sum()}, test {(~dev).sum()}; "
          f"{inside.sum()} of {len(held)} dev+test headlines are in the scraped data", flush=True)

    vocab = vocabulary_for(train)
    results = []
    for kind in KINDS:
        model, scores = train_model(kind, vocab, train, val, args)
        ok = predicted(model, rows, args.batch_size) == y
        assert abs(ok[dev].mean() - max(scores)) < 1e-9, (kind, ok[dev].mean(), scores)
        r = {"model": kind, "data": args.data, "n_train": len(train),
             "best_epoch": None if kind == "naive_bayes" else 1 + int(np.argmax(scores)),
             "dev_by_epoch": [float(s) for s in scores],
             "dev": float(ok[dev].mean()), "test": float(ok[~dev].mean()), "dev+test": float(ok.mean()),
             "in": float(ok[inside].mean()), "out": float(ok[~inside].mean()),
             "n_in": int(inside.sum()), "n_out": int((~inside).sum())}
        results.append(r)
        print(f"{kind}: dev {r['dev']:.4f}  test {r['test']:.4f}  dev+test {r['dev+test']:.4f}  "
              f"in the scraped data {r['in']:.4f}  not in it {r['out']:.4f}  ({time.time() - start:.0f} s)",
              flush=True)
        (out / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
        export(model, out / kind)


if __name__ == "__main__":
    main()
