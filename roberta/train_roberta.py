"""Fine-tune RoBERTa on a GPU, then export a leaderboard submission in plain PyTorch (model.py, preprocess.py and
model.pt of this folder).

The submitted model (run on a Colab T4, after `pip install transformers`):
    python roberta/train_roberta.py --model distilroberta-base --labels section --full-ft --lr 4e-5 --epochs 10 --no-refit --quantize off
It writes roberta/out/submission/ (model.py, preprocess.py, model.pt), metrics.json and scores.npz.

What it does
1. Selection run: train on the scraped headlines (data/scraped_headlines.csv) + the course's train headlines
   (oversampled --course-repeat times), evaluate on the course's dev part every --eval-every steps, keep the best
   checkpoint, then report dev / test, the 2026 panel and the chronological panel. For every evaluation set it also
   reports accuracy on the headlines that the scraped data contains and on the others, and accuracy on a sample of
   the scraped data.
2. Without --no-refit: a final run with all course headlines, stopped at the same point of the schedule as the
   selection run's best checkpoint. The submitted model used --no-refit, so its dev and test numbers are those of
   the packaged weights.
3. Export: write model.pt (fp16) and a model.py (this folder's model.py with the new sizes filled in), and check
   that the exported model reproduces the Hugging Face tokenizer exactly and the trained model's predictions. The
   leaderboard backend has no `transformers`, so model.py holds its own RoBERTa and byte-level BPE tokenizer.

--labels section trains on 8 publisher x URL-section classes instead of 2 publishers. The section (Fox ordinary /
sports / live, NBC ordinary / video / shopping / slideshow / election) is visible in training links but removed
from leaderboard links, so it is used only as a finer training target; prediction sums each publisher's section
probabilities.
--full-ft fine-tunes all weights; without it LoRA adapters are trained (needs `pip install peft`) and merged.
--balance draws equal numbers of Fox and NBC scraped rows each epoch. --format-weights draws each section's scraped
rows sqrt(course share / scraped share) times per epoch (clipped to 0.35-8). With neither, every row is trained on
once per epoch, which the submitted model used.
--select-only stops after the selection run.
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
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
RUN = "scraped"  # name of the run in metrics.json and scores.npz
LABELS = ("FoxNews", "NBC")
# URL section of a training link (the `format` column of the data files): Fox ordinary / sports / live, NBC ordinary /
# video / shopping / slideshow / election, and the publisher each belongs to. Same constant as model.py.
SECTION_PUBLISHER = (0, 0, 0, 1, 1, 1, 1, 1)


def publisher_score(logits):
    """log P(NBC) - log P(Fox). Section classes are summed per publisher (log-sum-exp of their logits)."""
    if logits.shape[1] == 2:
        return logits[:, 1] - logits[:, 0]
    nbc = torch.tensor(SECTION_PUBLISHER, dtype=torch.bool, device=logits.device)
    return torch.logsumexp(logits[:, nbc], 1) - torch.logsumexp(logits[:, ~nbc], 1)


def target(label, section, args):
    """Training target: the publisher, or with --labels section the publisher x section class."""
    label, section = int(label), int(section)
    assert SECTION_PUBLISHER[section] == label, (label, section)
    return section if args.labels == "section" else label


def publisher(t, args):
    """Publisher (0 Fox, 1 NBC) of a training target."""
    return SECTION_PUBLISHER[t] if args.labels == "section" else t


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="roberta-base")
    p.add_argument("--balance", action="store_true",
                   help="each epoch, downsample the larger publisher's scraped rows to the smaller one's count "
                        "(fresh sample per epoch); course rows are always used")
    p.add_argument("--format-weights", action="store_true",
                   help="each epoch, draw a section's scraped rows sqrt(course share / scraped share) times, "
                        "clipped to 0.35-8 (needs --labels section; replaces --balance)")
    p.add_argument("--epochs", type=float, default=2.0)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=None, help="default 3e-4 for LoRA, 2e-5 for --full-ft")
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--alpha", type=int, default=32)
    p.add_argument("--full-ft", action="store_true", help="fine-tune all weights instead of LoRA")
    p.add_argument("--course-repeat", type=int, default=4, help="oversampling of course titles")
    p.add_argument("--eval-every", type=int, default=400)
    p.add_argument("--max-len", type=int, default=64)
    p.add_argument("--no-refit", action="store_true", help="export the selection model instead of refitting")
    p.add_argument("--labels", default="publisher", choices=["publisher", "section"],
                   help="section: train on 8 publisher x URL-section classes (sections are visible in training links "
                        "only) and predict the publisher by summing its section probabilities")
    p.add_argument("--select-only", action="store_true", help="stop after the selection run: no refit, no export")
    p.add_argument("--quantize", default="auto", choices=["auto", "on", "off"])
    p.add_argument("--limit", type=int, default=0, help="debug: use only this many scraped rows")
    p.add_argument("--seed", type=int, default=5190)
    p.add_argument("--out", default=str(HERE / "out"))
    return p.parse_args()


def read(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def scraped_rows(args):
    """(headline, training target) of every scraped headline, in the row order of the submitted runs: the headlines
    of the listing-page crawl (first = 1) first, then the others. Only the shuffles depend on the order."""
    rows = read(DATA / "scraped_headlines.csv")
    rows = [r for r in rows if r["first"] == "1"] + [r for r in rows if r["first"] != "1"]
    return [(r["text"], target(r["label"], r["format"], args)) for r in rows]


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model(args, device):
    from transformers import AutoModelForSequenceClassification
    n = len(SECTION_PUBLISHER) if args.labels == "section" else 2
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=n)
    if not args.full_ft:
        from peft import LoraConfig, get_peft_model
        config = LoraConfig(task_type="SEQ_CLS", r=args.rank, lora_alpha=args.alpha, lora_dropout=0.1,
                            target_modules=r".*\.layer\.\d+\.(attention\.self\.(query|key|value)"
                                           r"|attention\.output\.dense|intermediate\.dense|output\.dense)")
        model = get_peft_model(model, config)
        model.print_trainable_parameters()
    return model.to(device)


@torch.no_grad()
def scores(model, tok, texts, device, max_len, batch=512):
    """NBC-minus-Fox logit per text."""
    model.eval()
    out = []
    for i in range(0, len(texts), batch):
        enc = tok(texts[i:i + batch], truncation=True, max_length=max_len, padding=True, return_tensors="pt").to(device)
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(**enc).logits.float()
        out.append(publisher_score(logits).cpu().numpy())
    model.train()
    return np.concatenate(out) if out else np.zeros(0)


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


def epoch_sampler(rows, n_external, args):
    """Returns (epoch size, function rng -> shuffled indices for one epoch). rows[:n_external] are scraped rows.
    With --balance the larger publisher's scraped rows are downsampled to the smaller one's count, with a fresh
    sample every epoch; course rows (rows[n_external:]) are always all used.
    With --format-weights each section's scraped rows are drawn at the SVM's importance weight
    (train_svm.importance): sqrt(course share / scraped share), clipped to 0.35-8."""
    if args.format_weights:
        assert args.labels == "section", "--format-weights needs --labels section (the target is the section)"
        k = len(SECTION_PUBLISHER)
        section = np.array([rows[i][1] for i in range(n_external)])
        e = np.bincount(section, minlength=k).astype(float)
        c = np.bincount([t for _, t in rows[n_external:]], minlength=k) / max(1, args.course_repeat)
        rate = np.sqrt(((c + .5) / (c.sum() + 4)) / ((e + .5) / (e.sum() + 4))).clip(.35, 8)
        pools = [np.flatnonzero(section == s).tolist() for s in range(k)]
        take = [int(round(rate[s] * len(pools[s]))) for s in range(k)]
        course = list(range(n_external, len(rows)))
        print("format weights: " + ", ".join(f"section {s}: {len(pools[s])} x {rate[s]:.2f} -> {take[s]}"
                                             for s in range(k) if pools[s]) + f"; + {len(course)} course rows")

        def weighted(rng):
            idx = list(course)
            for pool, n in zip(pools, take):
                if pool:
                    idx += pool * (n // len(pool)) + rng.sample(pool, n % len(pool))
            rng.shuffle(idx)
            return idx
        return sum(take) + len(course), weighted
    if not args.balance:
        def plain(rng):
            idx = list(range(len(rows)))
            rng.shuffle(idx)
            return idx
        return len(rows), plain
    pubs = ([], [])
    for i in range(n_external):
        pubs[publisher(rows[i][1], args)].append(i)
    n = min(map(len, pubs))
    course = list(range(n_external, len(rows)))
    print(f"balance: scraped Fox {len(pubs[0])} / NBC {len(pubs[1])} -> {n} each per epoch, + {len(course)} course rows")

    def order(rng):
        idx = rng.sample(pubs[0], n) + rng.sample(pubs[1], n) + course
        rng.shuffle(idx)
        return idx
    return 2 * n + len(course), order


def train(args, tok, rows, device, dev=None, stop_frac=None, tag="", n_external=0):
    """rows: list of (text, target), target from target(); the first n_external are scraped rows (for --balance).
    Returns (model, history, best_step, total_steps)."""
    seed_all(args.seed)
    model = build_model(args, device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    from transformers import get_linear_schedule_with_warmup
    epoch_size, epoch_order = epoch_sampler(rows, n_external, args)
    per_epoch = math.ceil(epoch_size / args.batch)
    total = max(1, round(per_epoch * args.epochs))
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * total), total)
    stop_at = total if stop_frac is None else max(1, round(stop_frac * total))
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    rng = random.Random(args.seed)
    history, best, best_state, step, t0 = [], None, None, 0, time.time()
    model.train()
    while step < stop_at:
        order = epoch_order(rng)
        for i in range(0, len(order), args.batch):
            batch = [rows[j] for j in order[i:i + args.batch]]
            texts, targets = [t for t, _ in batch], [lab for _, lab in batch]
            enc = tok(texts, truncation=True, max_length=args.max_len, padding=True, return_tensors="pt").to(device)
            y = torch.tensor(targets, device=device)
            with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                logits = model(**enc).logits.float()
                loss = F.cross_entropy(logits, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            if step % 100 == 0:
                print(f"[{tag}] step {step}/{stop_at} loss {loss.item():.4f} {time.time() - t0:.0f}s", flush=True)
            if dev is not None and (step % args.eval_every == 0 or step == stop_at):
                s = scores(model, tok, dev[0], device, args.max_len)
                acc = accuracy(s, dev[1])["acc"]
                dev_loss = float(np.mean(np.logaddexp(0, s) - np.asarray(dev[1]) * s))
                history.append({"step": step, "epoch": round(step / per_epoch, 3), "dev_acc": acc, "dev_loss": dev_loss})
                print(f"[{tag}] eval step {step}: dev acc {acc:.4f} loss {dev_loss:.4f}", flush=True)
                if best is None or (acc, -dev_loss) > (best["dev_acc"], -best["dev_loss"]):
                    best = history[-1]
                    best_state = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
            if step >= stop_at:
                break
    if best_state is not None:
        with torch.no_grad():
            named = dict(model.named_parameters())
            for n, v in best_state.items():
                named[n].copy_(v)
    return model, history, (best or {"step": step})["step"], total


def merged_model(model, args):
    return model if args.full_ft else model.merge_and_unload()


def load_template(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def evaluator_load(module, weights):
    """Same as the course evaluator: instantiate, then load tensors whose names and shapes match."""
    model = module.Model()
    sd = torch.load(weights, map_location="cpu")
    target = model.state_dict()
    model.load_state_dict({k: v for k, v in sd.items() if k in target and isinstance(v, torch.Tensor)
                           and target[k].shape == v.shape}, strict=False)
    model.eval()
    return model


def export(merged, args, folder, quantize):
    from huggingface_hub import hf_hub_download
    folder.mkdir(parents=True, exist_ok=True)
    cfg = merged.config
    assert cfg.type_vocab_size == 1 and cfg.hidden_act == "gelu" and abs(cfg.layer_norm_eps - 1e-5) < 1e-12
    vocab = Path(hf_hub_download(args.model, "vocab.json")).read_bytes()
    merges = Path(hf_hub_download(args.model, "merges.txt")).read_bytes()
    config = {"vocab_size": cfg.vocab_size, "hidden": cfg.hidden_size, "layers": cfg.num_hidden_layers,
              "heads": cfg.num_attention_heads, "intermediate": cfg.intermediate_size,
              "max_positions": cfg.max_position_embeddings, "num_labels": cfg.num_labels}
    src = (HERE / "model.py").read_text(encoding="utf-8")
    for pattern, value in ((r"^CONFIG = .*$", f"CONFIG = {json.dumps(config)}"),
                           (r"^VOCAB_BYTES = .*$", f"VOCAB_BYTES = {len(vocab)}"),
                           (r"^MERGES_BYTES = .*$", f"MERGES_BYTES = {len(merges)}"),
                           (r"^QUANTIZE = .*$", f"QUANTIZE = {bool(quantize)}  # chosen by train_roberta.py")):
        src, n = re.subn(pattern, value.replace("\\", "\\\\"), src, count=1, flags=re.M)
        assert n == 1, pattern
    (folder / "model.py").write_text(src, encoding="utf-8")
    shutil.copyfile(HERE / "preprocess.py", folder / "preprocess.py")
    template = load_template(folder / "model.py", "exported_model_shapes").Model().state_dict()
    hf = merged.state_dict()
    state = {}
    for k, v in template.items():
        # buffers of model.py that this export leaves empty: the tokenizer files (filled below) and the
        # optional exact-match table and n-gram part, which the submitted model does not use
        if k.startswith(("tok_", "lookup_", "wide_")):
            continue
        assert k in hf and hf[k].shape == v.shape, f"missing or mismatched {k}"
        state[k] = hf[k].detach().to("cpu", torch.float16)
    state["tok_vocab"] = torch.frombuffer(bytearray(vocab), dtype=torch.uint8).clone()
    state["tok_merges"] = torch.frombuffer(bytearray(merges), dtype=torch.uint8).clone()
    torch.save(state, folder / "model.pt")
    return folder


def main():
    args = parse()
    if args.lr is None:
        args.lr = 2e-5 if args.full_ft else 3e-4
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device", device, torch.cuda.get_device_name(0) if device.type == "cuda" else "")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    course = read(DATA / "course.csv")
    split = {s: [(r["text"], int(r["label"]), r["format"]) for r in course if r["split"] == s] for s in ("train", "dev", "test")}
    panel = [(r["text"], int(r["label"])) for r in read(DATA / "panel_2026.csv")]
    # Team's sealed chronological test (published 2026-11-26..12-02, after every training row): evaluation only.
    chrono = [(r["text"], int(r["label"]), r["format"]) for r in read(DATA / "chrono_512.csv")] \
        if (DATA / "chrono_512.csv").exists() else []
    dev = ([t for t, _, _ in split["dev"]], [y for _, y, _ in split["dev"]])
    ext = scraped_rows(args)
    if args.limit:
        ext = ext[:args.limit]
    metrics = {"args": vars(args), "runs": {}}
    dump = {}  # score of every evaluation headline, in the order of its CSV (course.csv: within its split) -> out/scores.npz

    rows = ext + [(t, target(y, f, args)) for t, y, f in split["train"]] * args.course_repeat
    print(f"\n=== selection run: {len(ext)} scraped + {len(split['train'])} course x{args.course_repeat}")
    t0 = time.time()
    model, history, best_step, total = train(args, tok, rows, device, dev=dev, tag=RUN, n_external=len(ext))
    res = {"external_rows": len(ext), "history": history, "best_step": best_step, "total_steps": total,
           "minutes": round((time.time() - t0) / 60, 1)}
    known = {t for t, _ in ext}
    sample = random.Random(0).sample(ext, min(20000, len(ext)))
    res["crawl_sample"] = accuracy(scores(model, tok, [t for t, _ in sample], device, args.max_len),
                                   [publisher(t, args) for _, t in sample])
    for name, items in (("course_dev", split["dev"]), ("course_test", split["test"]), ("panel_2026", panel),
                        ("chrono_512", chrono)):
        if not items:
            continue
        s = scores(model, tok, [x[0] for x in items], device, args.max_len)
        dump[f"{RUN}_{name}"] = s
        res[name] = {**accuracy(s, [x[1] for x in items]),
                     **crawl_split(s, [x[1] for x in items], [x[0] for x in items], known)}
        if name in ("course_dev", "course_test", "chrono_512"):
            fmt = np.array([str(x[2]) for x in items])
            y = np.array([x[1] for x in items])
            res[name + "_by_format"] = {f: {"n": int((fmt == f).sum()),
                                            "acc": float(np.mean((s[fmt == f] >= 0) == y[fmt == f]))}
                                        for f in sorted(set(fmt.tolist()))}
    metrics["runs"][RUN] = res
    print(json.dumps({k: res[k] for k in ("best_step", "crawl_sample", "course_dev", "course_test", "panel_2026",
                                          "chrono_512") if k in res}, indent=1), flush=True)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    np.savez(out / "scores.npz", **dump)

    if args.select_only:
        print("Done (--select-only):", out / "metrics.json", out / "scores.npz")
        return
    if args.no_refit:
        final = model
    else:
        del model
        torch.cuda.empty_cache()
        rows = ext + [(t, target(y, f, args)) for s in ("train", "dev", "test")
                      for t, y, f in split[s]] * args.course_repeat
        print(f"\n=== final run with all course titles, stop at {best_step}/{total}")
        final, _, _, _ = train(args, tok, rows, device, stop_frac=best_step / total, tag="final", n_external=len(ext))
    merged = merged_model(final, args).float().eval()

    # Reference predictions from the trained Hugging Face model (fp32).
    check_texts = dev[0] + [t for t, _, _ in split["test"]] + [t for t, _ in panel]
    check_y = dev[1] + [y for _, y, _ in split["test"]] + [y for _, y in panel]
    ref = scores(merged.to(device), tok, check_texts, device, args.max_len)
    # The exported model never saw these two sets, so they stay clean after a refit.
    metrics["final_model"] = {}
    for name, items in (("panel_2026", panel), ("chrono_512", chrono)):
        if items:
            dump[f"final_{name}"] = scores(merged, tok, [x[0] for x in items], device, args.max_len)
            metrics["final_model"][name] = accuracy(dump[f"final_{name}"], [x[1] for x in items])
    np.savez(out / "scores.npz", **dump)
    print("final model:", json.dumps(metrics["final_model"]), flush=True)
    merged = merged.cpu()

    folder = export(merged, args, out / "submission", quantize=False)
    module = load_template(folder / "model.py", "exported_model")
    # 1. tokenizer parity on every evaluation title and 20k training titles
    sample = check_texts + random.Random(0).sample([t for t, _ in ext], min(20000, len(ext)))
    sd = torch.load(folder / "model.pt", map_location="cpu")
    bpe = module.ByteBPE(sd["tok_vocab"].numpy().tobytes(), sd["tok_merges"].numpy().tobytes())
    del sd
    bad = [t for t in sample if bpe.encode(t) != tok(t, truncation=True, max_length=args.max_len)["input_ids"]]
    assert not bad, f"tokenizer mismatch on {len(bad)} titles, e.g. {bad[:3]}"
    # 2. prediction parity of the exported fp16 model, as the evaluator loads it (fp32 and int8)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    exported = {}
    for q in (False, True):
        module.QUANTIZE = q
        m = evaluator_load(module, folder / "model.pt")
        exported[q] = np.concatenate([m.decision_function(check_texts[i:i + 32]).numpy() for i in range(0, len(check_texts), 32)])
    agree = {q: float(np.mean((exported[q] >= 0) == (ref >= 0))) for q in exported}
    accs = {q: accuracy(exported[q], check_y)["acc"] for q in exported}
    print("prediction agreement with the trained HF model:", agree, "accuracy:", accs, flush=True)
    assert agree[False] >= 0.995, "exported fp32 model disagrees with the trained model"
    quantize = {"on": True, "off": False}.get(args.quantize, accs[False] - accs[True] <= 0.003 and agree[True] >= 0.99)
    if quantize:
        export(merged, args, folder, quantize=True)
    metrics["export"] = {"quantize": quantize, "agreement": {str(k): v for k, v in agree.items()},
                         "accuracy_on_check_set": {str(k): v for k, v in accs.items()},
                         "check_set": "course dev + course test + panel_2026 (final model trained on course dev/test unless --no-refit)",
                         "tokenizer_checked_titles": len(sample), "model_pt_mb": round((folder / "model.pt").stat().st_size / 2**20, 1)}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    shutil.copyfile(out / "metrics.json", folder / "metrics.json")
    with zipfile.ZipFile(out / "submission_roberta.zip", "w", zipfile.ZIP_STORED) as z:
        for name in ("model.py", "preprocess.py", "model.pt", "metrics.json"):
            z.write(folder / name, name)
    print(json.dumps(metrics["export"], indent=1))
    print("Done:", out / "submission_roberta.zip")


if __name__ == "__main__":
    main()
