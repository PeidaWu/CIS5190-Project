"""Use the course-supplied Project B reference weights and evaluator unchanged."""
import csv
import importlib.util
from pathlib import Path
from zipfile import ZipFile

from preprocess import headline


def import_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class CourseTemplate:
    def __init__(self, archive, directory):
        self.directory = Path(directory)
        files = ("url_train.csv", "eval_project_b.py", "tested baseline/model.pt",
                 "tested baseline/model.py", "tested baseline/preprocess.py")
        with ZipFile(archive) as z:
            for filename in files:
                matches = [p for p in z.namelist() if not p.startswith("__MACOSX/")
                           and (p == filename or p.endswith("/" + filename))]
                if len(matches) != 1:
                    raise ValueError(f"Missing or ambiguous template member: {filename}")
                (self.directory / Path(filename).name).write_bytes(z.read(matches[0]))
        self.evaluator = import_file("course_evaluator", self.directory / "eval_project_b.py")
        self.holdouts = {}

    def prepare_holdout(self, name, urls, exclude):
        # Apply the instructor's actual hidden-input transformation before scoring.
        path = self.directory / (name + ".csv")
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["url"])
            writer.writerows([url] for url in urls)
        labels, hidden = self.evaluator._hide_answers(str(path))
        try:
            with open(hidden, encoding="utf-8", newline="") as f:
                links = [r["url"] for r in csv.DictReader(f)]
        finally:
            Path(hidden).unlink()
        if len(links) != len(urls):
            raise ValueError("Course evaluator dropped a labeled holdout URL")
        kept = [(link, label) for url, link, label in zip(urls, links, labels)
                if headline(url) not in exclude and headline(link) not in exclude]
        hidden_csv = self.directory / (name + "_hidden.csv")
        with hidden_csv.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["url"])
            writer.writerows([link] for link, _ in kept)
        self.holdouts[name] = hidden_csv, [label for _, label in kept]
        return [(headline(link), ("FoxNews", "NBC").index(label)) for link, label in kept]

    def score(self, directory, split):
        ev = self.evaluator
        model = ev._instantiate_model(import_file("eval_model", directory / "model.py"))
        model = ev._load_checkpoint(model, str(directory / "model.pt"))
        inputs, _ = import_file("eval_preprocess", directory / "preprocess.py").prepare_data(
            str(self.holdouts[split][0]))
        labels = self.holdouts[split][1]
        preds, seconds, _ = ev._predict_in_batches(model, list(inputs), batch_size=32)
        if len(preds) != len(labels):
            raise ValueError("Submission must predict one label per input")
        return ev.accuracy_robust(preds, labels), seconds
