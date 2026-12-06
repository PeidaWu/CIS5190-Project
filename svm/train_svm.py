"""Train the n-gram SVM and package it for the leaderboard (model.py, preprocess.py and model.pt of this folder).

    python svm/train_svm.py            # scraped headlines + the course's train part; reports dev and test
    python svm/train_svm.py --final    # scraped headlines + all course links -> svm/out/ (model.py, preprocess.py, model.pt)

Features (model.py): word 1-3-grams, character 3-5-grams, first and last words, word endings, length bins and
function-word patterns of the headline, hashed into 2^21 columns.
Model: LinearSVC (C 0.15) on those columns, each column first scaled by how unevenly the two publishers use it
(a naive-Bayes log ratio).
Row weights: the scraped headlines are reweighted toward the course data's mix of sections (and of headlines dated
before 2023); a course headline counts 8 times.
"""
import argparse
import csv
import shutil
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from scipy import sparse
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction import FeatureHasher
from sklearn.svm import LinearSVC
from sklearn.utils.sparsefuncs import inplace_column_scale

import model as svm_model  # model.py of this folder: the features and the class the leaderboard loads

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
BITS = 21


def read(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def hashed(texts):
    hasher = FeatureHasher(n_features=2**BITS, input_type="dict", alternate_sign=False, dtype=np.float32)
    return sparse.vstack([hasher.transform(svm_model.features(t) for t in texts[i:i + 20000])
                          for i in range(0, len(texts), 20000)], format="csr")


def importance(ext_cell, course_cell):
    """Scraped rows reweighted toward the course data's mix, course rows at 8.
    A cell is the section (0-7), plus 8 for a headline dated before 2023."""
    e = np.bincount(ext_cell, minlength=16).astype(float)
    c = np.bincount(course_cell, minlength=16).astype(float)
    ratio = ((c + .5) / (c.sum() + 4)) / ((e + .5) / (e.sum() + 4))
    return np.r_[np.sqrt(ratio).clip(.35, 8)[ext_cell], np.full(len(course_cell), 8.)]


def fit(x, y, weight, c, max_iter=1200):
    """NB-scaled LinearSVC. x (float32 CSR) is changed in place. Returns weights, bias, iterations."""
    w32 = weight.astype(np.float32)
    pos, neg = w32 * (y == 1), w32 * (y == 0)
    ratio = np.abs(np.log((x.T @ pos + 1.5) / (x.T @ neg + 1.5) * (neg.sum() / pos.sum())))
    scale = (.65 + np.minimum(ratio, 3.0)).astype(np.float32)
    inplace_column_scale(x, scale)
    x = x.astype(np.float64)  # liblinear's input type
    model = LinearSVC(C=c, dual=True, tol=.001, max_iter=max_iter, random_state=5190)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)  # a capped fit is reported through its iteration count
        model.fit(x, y, sample_weight=weight)
    return (model.coef_[0] * scale).astype(np.float32), float(model.intercept_[0]), int(model.n_iter_)


def margins(x, model):
    return np.asarray(x @ model[0], dtype=np.float64) + model[1]


def package(model, out, course_text, trained):
    """Writes model.py, preprocess.py and model.pt, then loads them the way the course evaluator does (Model(), then
    the tensors of model.pt whose names and shapes match) and compares the scores with the training-time margins."""
    out.mkdir(parents=True, exist_ok=True)
    assert svm_model.DIM == 2**BITS
    for name in ("model.py", "preprocess.py"):
        shutil.copy(HERE / name, out / name)
    torch.save({"sparse_weight": torch.from_numpy(model[0]),
                "sparse_bias": torch.tensor(model[1], dtype=torch.float64)}, out / "model.pt")
    loaded = svm_model.Model()
    state = torch.load(out / "model.pt", map_location="cpu")
    target = loaded.state_dict()
    loaded.load_state_dict({k: v for k, v in state.items() if k in target and target[k].shape == v.shape}, strict=False)
    gap = np.abs(loaded.decision_function(course_text) - trained).max()
    assert gap < 1e-3, "the packaged model does not reproduce the trained margins"
    print(f"wrote {out} (model.pt {(out / 'model.pt').stat().st_size / 1e6:.1f} MB); largest difference from the "
          f"training-time margins {gap:.1e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", action="store_true", help="fit on the scraped headlines + all course links and package")
    ap.add_argument("--C", type=float, default=0.15)
    ap.add_argument("--max-iter", type=int, default=1200, help="liblinear passes over the data")
    ap.add_argument("--out", type=Path, default=HERE / "out")
    args = ap.parse_args()

    t0 = time.perf_counter()
    scraped = read(DATA / "scraped_headlines.csv")
    text = [r["text"] for r in scraped]
    lab = np.array([int(r["label"]) for r in scraped], np.int32)
    old = np.array([0 < int(r["year"]) < 2023 for r in scraped])
    cell = np.array([int(r["format"]) for r in scraped]) + 8 * old
    course = read(DATA / "course.csv")
    course_text = [r["text"] for r in course]
    course_y = np.array([int(r["label"]) for r in course], np.int32)
    old_title = {text[i] for i in np.flatnonzero(old)}
    course_cell = np.array([int(r["format"]) + 8 * (r["text"] in old_title) for r in course])
    split = np.array([r["split"] for r in course])
    pool_x, course_x = hashed(text), hashed(course_text)
    print(f"{len(text):,} scraped headlines ({int(lab.sum()):,} NBC, {int(old.sum()):,} dated before 2023), "
          f"{len(course):,} course headlines; features {pool_x.shape}, {pool_x.nnz / 1e6:.0f}M non-zeros; "
          f"{time.perf_counter() - t0:.0f}s", flush=True)

    rows = np.arange(len(course)) if args.final else np.flatnonzero(split == "train")
    t1 = time.perf_counter()
    x = sparse.vstack((pool_x, course_x[rows]), format="csr")
    model = fit(x, np.r_[lab, course_y[rows]], importance(cell, course_cell[rows]), args.C, args.max_iter)
    del x
    s = margins(course_x, model)
    print(f"C={args.C:g}: {model[2]} iterations, {time.perf_counter() - t1:.0f}s; accuracy on the scraped headlines "
          f"{((margins(pool_x, model) >= 0) == lab).mean():.4f}", flush=True)
    if args.final:
        print(f"all {len(course):,} course headlines are in training: accuracy {((s >= 0) == course_y).mean():.4f}")
        package(model, args.out, course_text, s)
        return
    ok = (s >= 0) == course_y
    known = set(text)
    inside = np.array([t in known for t in course_text])
    for name, m in (("dev", split == "dev"), ("test", split == "test"), ("dev+test", split != "train")):
        print(f"{name:8} {int(m.sum()):5} headlines: accuracy {ok[m].mean():.4f} | in the scraped data "
              f"{inside[m].mean():.3f}: {ok[m & inside].mean():.4f} | not in it: {ok[m & ~inside].mean():.4f}")
    panel = read(DATA / "panel_2026.csv")
    s_panel = margins(hashed([r["text"] for r in panel]), model)
    print(f"panel_2026 {len(panel)} headlines: accuracy "
          f"{((s_panel >= 0) == np.array([int(r['label']) for r in panel])).mean():.4f}")
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez(args.out / "eval_margins.npz", course=s, panel_2026=s_panel)


if __name__ == "__main__":
    main()
