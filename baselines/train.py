"""Train and compare headline classifiers on common Project B splits."""
import argparse
from collections import Counter
from copy import deepcopy
import csv
import io
from pathlib import Path
import shutil
import sys
import tempfile
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader

from model import HeadlineModel, LABELS
from preprocess import headline, outlet


HERE = Path(__file__).resolve().parent
KINDS = ("naive_bayes", "lstm", "transformer")


def read_rows(file):
    rows = csv.DictReader(file)
    if "url" not in (rows.fieldnames or []):
        raise ValueError("Expected a url column")
    for row in rows:
        if row.get("format") and row["format"] != "article":
            continue
        url = row["url"]
        text = headline(url)
        if not text:
            continue
        source = outlet(url)
        provided = (row.get("source") or row.get("label") or "").casefold().replace(" ", "")
        if provided == "nbc":
            provided = "nbcnews"
        if provided and (provided not in LABELS or (source and provided != source)):
            raise ValueError(f"Unrecognized or conflicting source label at CSV line {rows.line_num}")
        if not (source or provided):
            raise ValueError(f"Missing source label at CSV line {rows.line_num}")
        yield text, LABELS.index(source or provided)


def load_data(paths, crawl_zip=None):
    examples = set()
    for path in paths:
        with path.open(encoding="utf-8-sig", newline="") as file:
            examples.update(read_rows(file))
    if crawl_zip:
        with zipfile.ZipFile(crawl_zip) as archive:
            for name in ("fox_headlines.csv", "nbc_headlines.csv"):
                with archive.open(name) as entry, io.TextIOWrapper(entry, encoding="utf-8-sig") as file:
                    examples.update(read_rows(file))
    return sorted(examples)


def remove_ambiguous(examples):
    frequencies = Counter(text for text, _ in examples)
    return [(text, label) for text, label in examples if frequencies[text] == 1]


def split_data(args, course=None):
    if args.team_split:
        return team_split(args, course)
    rows = load_data(args.train_csv, args.crawl_zip)
    if args.val_csv:
        groups = [rows, load_data([args.val_csv]), load_data([args.test_csv])]
        seen = set()
        for group in groups:
            texts = {text for text, _ in group}
            if seen.intersection(texts):
                raise ValueError("Normalized headlines overlap across the supplied splits")
            seen.update(texts)
        return [remove_ambiguous(group) for group in groups]
    rows = remove_ambiguous(rows)
    def split(group, fraction):
        return train_test_split(group, test_size=fraction, random_state=args.seed,
                                stratify=[label for _, label in group])
    train, holdout = split(rows, 0.3)
    val, test = split(holdout, 0.5)
    return train, val, test


def team_split(args, course=None):
    """Recreate the exploratory article holdout before making a validation split."""
    import pandas as pd
    sys.path.insert(0, str(HERE.parent / "exploratory" / "src"))
    from run_analysis import clean, slug, SEED

    with zipfile.ZipFile(args.crawl_zip) as archive:
        raw = pd.concat([pd.read_csv(archive.open(name)) for name in
                         ("fox_headlines.csv", "nbc_headlines.csv")], ignore_index=True)
    articles = raw[(raw.format == "article") & (raw.title_source == "listing_anchor")].copy()
    articles["slug"] = articles.url.map(slug).map(clean)
    articles["title"] = articles.page_title.map(clean)
    articles = articles[articles.slug.ne("") & articles.title.ne("")]
    # Exactly reproduce the team's exclusion of duplicates in either representation.
    long = articles[["slug", "title"]].stack().reset_index()
    long.columns = ["article", "field", "text"]
    pairs = long[["article", "text"]].drop_duplicates()
    articles = articles.drop(index=pairs.loc[pairs.text.duplicated(keep=False), "article"].unique())
    n = articles.groupby("source").size().min()
    train, test = [], []
    for label, source in enumerate(LABELS):
        urls = articles.loc[articles.source == source, "url"].sample(n=n, random_state=SEED).sort_values()
        train_urls, test_urls = train_test_split(urls, test_size=0.2, random_state=SEED)
        train.extend((url, label) for url in train_urls)
        test.extend((url, label) for url in test_urls)
    train, val = train_test_split(train, test_size=0.1, random_state=args.seed,
                                 stratify=[label for _, label in train])
    train = [(headline(url), label) for url, label in train]
    extra = load_data(args.train_csv)
    if course:
        starter = load_data([course.directory / "url_train.csv"])
        extra.extend(starter)
        exclude = {text for text, _ in starter}
        val = course.prepare_holdout("val", [url for url, _ in val], exclude)
        test = course.prepare_holdout("test", [url for url, _ in test], exclude)
    else:
        val = [(headline(url), label) for url, label in val]
        test = [(headline(url), label) for url, label in test]
    holdout_text = {text for text, _ in val + test}
    if {text for text, _ in val} & {text for text, _ in test}:
        raise ValueError("Normalization introduced validation/test overlap")
    # Additional course rows, when available, can enter only the training partition.
    train = remove_ambiguous(sorted(set(train) | set(extra)))
    train = [(text, label) for text, label in train if text and text not in holdout_text]
    return train, val, test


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
    directory.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(HERE / "preprocess.py", directory / "preprocess.py")
    implementation = (HERE / "model.py").read_text(encoding="utf-8")
    factory = f"\ndef get_model():\n    return HeadlineModel({model.kind!r}, {model.vocabulary!r})\n"
    (directory / "model.py").write_text(implementation + factory, encoding="utf-8")
    torch.save(model.state_dict(), directory / "model.pt")


def write_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def plot_history(rows, path):
    fig, ax = plt.subplots()
    styles = {"course_checkpoint": ("Course baseline (provided weights)", "#6b7280", ":"),
              "naive_bayes": ("Multinomial Naive Bayes", "#29806e", "--"),
              "lstm": ("BiLSTM", "#245d9c", "-"),
              "transformer": ("Transformer encoder", "#b35b24", "-")}
    epochs = set()
    for kind, (name, color, style) in styles.items():
        points = [r for r in rows if r["model"] == kind]
        if not points:
            continue
        scores = [float(p["validation_accuracy"]) for p in points]
        if points[0]["epoch"] == "":
            ax.axhline(scores[0], label=name, color=color, linestyle=style)
        else:
            x = [int(p["epoch"]) for p in points]
            epochs.update(x)
            ax.plot(x, scores, marker="o", color=color, label=name)
    ax.set(xlabel="Neural training epoch", ylabel="Validation accuracy",
           title="Fox News vs. NBC News from URL headlines", xticks=sorted(epochs))
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-csv", type=Path, nargs="+", default=[])
    parser.add_argument("--crawl-zip", type=Path)
    parser.add_argument("--template-zip", type=Path,
                        help="Include the starter set and evaluate the provided reference checkpoint")
    parser.add_argument("--team-split", action="store_true",
                        help="Use the exploratory project's held-out article IDs")
    parser.add_argument("--val-csv", type=Path)
    parser.add_argument("--test-csv", type=Path)
    parser.add_argument("--out", type=Path, default=HERE / "outputs")
    parser.add_argument("--seed", type=int, default=519026)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", choices=["cpu", "cuda"],
                        default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if not args.train_csv and not args.crawl_zip:
        parser.error("Pass --train-csv or --crawl-zip")
    if args.team_split and (not args.crawl_zip or args.val_csv or args.test_csv):
        parser.error("--team-split requires --crawl-zip and generates its own holdouts")
    if args.template_zip and not args.team_split:
        parser.error("Use --template-zip with --team-split for a starter-disjoint holdout")
    if bool(args.val_csv) != bool(args.test_csv):
        parser.error("Pass both --val-csv and --test-csv for fixed splits")
    if min(args.epochs, args.batch_size) < 1:
        parser.error("Epoch and batch counts must be positive")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    with tempfile.TemporaryDirectory() as temporary:
        from course_template import CourseTemplate
        course = CourseTemplate(args.template_zip, temporary) if args.template_zip else None
        run(args, course)


def run(args, course):
    train, val, test = split_data(args, course)
    for name, rows in zip(("train", "validation", "test"), (train, val, test)):
        counts = Counter(LABELS[label] for _, label in rows)
        if len(counts) != 2:
            raise ValueError(f"Both classes must occur in {name}")
        print(f"{name}: {len(rows)} headlines, {dict(counts)}")
    vocab = vocabulary_for(train)
    args.out.mkdir(parents=True, exist_ok=True)
    models, histories = {}, {}
    for kind in KINDS:
        models[kind], histories[kind] = train_model(kind, vocab, train, val, args)
    winner = max(KINDS, key=lambda kind: max(histories[kind]))
    export(models[winner], args.out / "submission")

    metrics, curves = [], []
    if course:
        ref_val, _ = course.score(course.directory, "val")
        ref_test, _ = course.score(course.directory, "test")
        metrics.append(dict(model="course_checkpoint", best_epoch="", validation_accuracy=ref_val,
                            test_accuracy=ref_test, n_train="", n_validation=len(val),
                            n_test=len(test), seed="", selected=False))
        curves.append(dict(model="course_checkpoint", epoch="", validation_accuracy=ref_val))
    for kind in KINDS:
        scores = histories[kind]
        single_fit = kind == "naive_bayes"
        model = models[kind]
        test_acc = accuracy(model, make_loader(model, test, args.batch_size), "cpu")
        if course and kind == winner:
            deployed_acc, seconds = course.score(args.out / "submission", "test")
            if abs(deployed_acc - test_acc) > 1e-10:
                raise RuntimeError(f"Export accuracy {deployed_acc} differs from internal {test_acc}")
            write_rows(args.out / "submission_check.csv",
                       [dict(model=winner, examples=len(test), accuracy=deployed_acc,
                             cpu_inference_seconds=seconds, batch_size=32)])
        metrics.append(dict(model=kind, best_epoch="" if single_fit else 1 + int(np.argmax(scores)),
                            validation_accuracy=max(scores), test_accuracy=test_acc,
                            n_train=len(train), n_validation=len(val), n_test=len(test),
                            seed=args.seed, selected=(kind == winner)))
        print(f"{kind}: best validation {max(scores):.4f}, held-out test {test_acc:.4f}")
        for epoch, score in enumerate(scores, 1):
            curves.append(dict(model=kind, epoch="" if single_fit else epoch, validation_accuracy=score))
    write_rows(args.out / "metrics.csv", metrics)
    write_rows(args.out / "validation_history.csv", curves)
    plot_history(curves, args.out / "validation_accuracy.png")
    print(f"Selected by validation accuracy: {winner}. Exported to {args.out / 'submission'}")


if __name__ == "__main__":
    main()
