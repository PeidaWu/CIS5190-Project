"""Project B input contract. Each input row yields exactly one headline."""
import csv
import html
import re
from urllib.parse import unquote, urlsplit


LABELS = ("foxnews", "nbcnews")
COURSE_LABEL = {"foxnews": "FoxNews", "nbcnews": "NBC"}


def parsed_url(value):
    value = (value or "").strip()
    if re.match(r"^(?:[\w-]+\.)+(?:com|net|org)(?:/|$)", value, re.I):
        value = "//" + value
    return urlsplit(value)


def outlet(value):
    host = (parsed_url(value).hostname or "").lower().rstrip(".")
    for source in LABELS:
        domain = source + ".com"
        if host == domain or host.endswith("." + domain):
            return source
    return None


def headline(value):
    path = parsed_url(value).path.rstrip("/")
    slug = path.rsplit("/", 1)[-1].rsplit(".", 1)[0]
    slug = unquote(html.unescape(slug.replace("-", " ").replace("_", " ")))
    slug = " ".join(word for word in slug.split() if not any(c.isdigit() for c in word))
    slug = html.unescape(slug).casefold().replace("’", "").replace("'", "")
    slug = " ".join(word for word in slug.split() if not any(c.isdigit() for c in word))
    return " ".join(w for w in re.findall(r"[^\W_]+", slug)
                    if w not in {"fox", "foxnews", "nbc", "nbcnews"})


def prepare_data(csv_path):
    with open(csv_path, encoding="utf-8-sig", newline="") as file:
        rows = csv.DictReader(file)
        if "url" not in (rows.fieldnames or []):
            raise ValueError("Expected a CSV with a url column")
        urls = [row["url"] for row in rows]
    labels = [outlet(url) for url in urls]
    return [headline(url) for url in urls], [COURSE_LABEL[s] for s in labels] if all(labels) else []
