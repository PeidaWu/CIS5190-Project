"""Convert either a publisher URL or a blinded leaderboard slug to headline words."""

import csv
import html
import re
from urllib.parse import unquote, urlsplit


def headline(url):
    parts = urlsplit(url.strip()).path.rstrip("/").split("/")
    tail = re.sub(r"\.(html?|shtml|php)$", "", unquote(parts[-1]), flags=re.I)
    words = [w for w in re.split(r"[-_]+", tail) if w and not re.search(r"\d", w)]
    return " ".join(re.findall(r"[^\W\d_]+", html.unescape(" ".join(words)).lower()))


def prepare_data(csv_path):
    with open(csv_path, newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if "url" not in (reader.fieldnames or ()):
            raise ValueError("Expected a CSV with a url column")
        return [headline(row["url"] or "") for row in reader], []
