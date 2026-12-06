"""Listing-page crawl: Fox News and NBC News links with the headline each site shows for them.

    python crawl/crawl_pages.py fox
    python crawl/crawl_pages.py nbc
    python crawl/crawl_pages.py fox --limit 500 --live-pages 40 --output sample.csv        # a small sample
    python crawl/crawl_pages.py nbc --years 2025 --target 4000 --video-target 0            # a small sample

Python 3.9+, standard library only. Both commands follow robots.txt, keep a minimum interval between requests and
save finished pages in SQLite, so an interrupted run resumes. They write crawl/raw/fox_headlines.csv and
crawl/raw/nbc_headlines.csv; `crawl_links.py merge` puts them into the dataset.

fox   The archive phase follows the year, month and day links of foxnews.com/html-sitemap for 2024-2026 and reads
      the visible text of the story links. The live phase follows archive stories and newsletters to rolling
      coverage and takes the H1 of each live page. --from-archive and --from-live rebuild the CSV offline from the
      files a crawl saved.
nbc   Follows the links of nbcnews.com/archive through the year, month and pagination pages of the article and
      video archives and keeps the visible text of each link. --from-archive replays a saved crawl file offline.
      The targets count collected links before headline deduplication.

Columns of both CSVs: url, source, format, page_title (the visible headline), title_source, slug_text (the link
reduced to its headline), discovered_from (the page that holds the link), fetched_utc, html_sha256 (of that page).
Each CSV keeps one row for each group of identical links, page titles or slug texts. A fresh run can differ from
ours, because the publishers edit their pages.
"""
import argparse
import calendar
import csv
import gzip
import hashlib
import html
import json
import re
import sqlite3
import sys
import tempfile
import time
import unicodedata
from collections import Counter, defaultdict, deque
from contextlib import closing
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from html import unescape
from html.parser import HTMLParser
from http.client import HTTPException
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.error import HTTPError, URLError
from urllib.parse import unquote, urldefrag, urljoin, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener
from urllib.robotparser import RobotFileParser

RAW = Path(__file__).resolve().parent / "raw"  # default folder of the outputs and of the SQLite files


# --------------------------------------------------------------------------------------------------------------------
# Shared by the two crawls
# --------------------------------------------------------------------------------------------------------------------
FOX = "www.foxnews.com"
NBC = "www.nbcnews.com"
AGENT = "CIS5190-HeadlineCrawler/1.0"
FIELDS = ("url", "source", "format", "page_title", "title_source", "slug_text",
          "discovered_from", "fetched_utc", "html_sha256")


def site_url(url, host=FOX):
    try:
        parts = urlsplit(url)
        if (parts.scheme not in ("http", "https") or parts.hostname not in (host, host.removeprefix("www."))
                or parts.username or parts.password or parts.port is not None
                or any(ch.isspace() or ord(ch) < 32 for ch in parts.path)):
            return ""
        return "https://" + host + (parts.path.rstrip("/") or "/")
    except ValueError:
        return ""


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class SiteRedirect(HTTPRedirectHandler):
    def __init__(self, host, allowed):
        super().__init__()
        self.host, self.allowed = host, allowed

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        target = urljoin(req.full_url, newurl)
        if not site_url(target, self.host) or not self.allowed(target):
            raise ValueError("redirect outside crawl scope")
        return super().redirect_request(req, fp, code, msg, headers, target)


def read_page(opener, url, *, robots=False):
    request = Request(url, headers={"User-Agent": AGENT, "Accept": "text/plain" if robots else "text/html",
                                    "Accept-Encoding": "gzip"})
    with opener.open(request, timeout=18) as response:
        final = response.geturl()
        if not robots and response.status != 200:
            raise ValueError(f"unexpected response {response.status}")
        if not robots and response.headers.get_content_type() not in ("text/html", "application/xhtml+xml"):
            raise ValueError("not an HTML response")
        limit = 10 * 1024 * 1024
        if response.headers.get("Content-Encoding", "").lower() == "gzip":
            with gzip.GzipFile(fileobj=response) as stream:
                body = stream.read(limit + 1)
        else:
            body = response.read(limit + 1)
        if len(body) > limit:
            raise ValueError("HTML exceeds size limit")
        return final, response.status, body, response.headers.get_content_charset() or "utf-8"


def rules_for(host):
    url = "https://" + host + "/robots.txt"
    opener = build_opener(SiteRedirect(host, lambda target: urlsplit(target).path == "/robots.txt"))
    rules = RobotFileParser(url)
    try:
        _, _, data, _ = read_page(opener, url, robots=True)
        rules.parse(data.decode("utf-8-sig", errors="replace").splitlines())
    except HTTPError as exc:
        if exc.code not in (404, 410):
            raise
        rules.parse([])
    return rules


def retry_delay(headers):
    raw = headers.get("Retry-After", "") if headers else ""
    if raw.isdigit():
        return max(3, int(raw))
    try:
        return max(3, parsedate_to_datetime(raw).timestamp() - time.time())
    except (TypeError, ValueError):
        return 15


def headline(url):
    parts = urlsplit(url.strip()).path.rstrip("/").split("/")
    tail = re.sub(r"\.(html?|shtml|php)$", "", unquote(parts[-1]), flags=re.I)
    words = [w for w in re.split(r"[-_]+", tail) if w and not re.search(r"\d", w)]
    return " ".join(re.findall(r"[^\W\d_]+", html.unescape(" ".join(words)).lower()))


# --------------------------------------------------------------------------------------------------------------------
# fox: foxnews.com/html-sitemap and live pages
# --------------------------------------------------------------------------------------------------------------------
ENTRY = "https://www.foxnews.com/html-sitemap"
CALENDAR = re.compile(r"/html-sitemap/(202[456])(?:/([a-z]+)(?:/(\d{1,2}))?)?", re.I)
ARCHIVE_FIELDS = (*FIELDS[:6], "listing_url", *FIELDS[7:])
LIVE_FIELDS = (*FIELDS[:6], "published", "discovered_from", "fetched_url", "fetched_utc",
               "http_status", "html_sha256", "canonical_source")
FOX_SECTIONS = set("us politics world sports outkick-sports health lifestyle opinion media science "
                   "tech entertainment food-drink travel real-estate auto faith-values live-news "
                   "great-outdoors deals elections weather".split())
TOPICS = (
    ("briefing", r"\b(?:top headlines|morning briefing|fox news first)\b"),
    ("international", r"\b(?:iran|hormuz|tehran|ceasefire|hostages)\b"),
    ("politics", r"\b(?:election|debate|primaries|primary|midterms?|confirmation|hearing|supreme court)\b"),
    ("breaking", r"\b(?:active shooter|assassination|manhunt|hurricane|mass shooting|trial|verdict)\b"),
    ("other", r"\b(?:artemis|super bowl|world cup|stock market|nasdaq|dow jones)\b"),
)


def fox_story_kind(url):
    parts = urlsplit(url).path.strip("/").split("/")
    if len(parts) != 2 or len(parts[1].split("-")) < 3 or parts[0] not in FOX_SECTIONS:
        return ""
    return "live" if parts[0] == "live-news" else "article"


def title_key(text):
    return " ".join(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold()))


class ArchivePage(HTMLParser):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.children = {}
        self.stories = {}
        self.article = ""
        self.text = []

    def handle_starttag(self, tag, attrs):
        if tag != "a":
            return
        values = dict(attrs)
        url = site_url(urljoin(self.base, values.get("href") or ""), FOX)
        match = CALENDAR.fullmatch(urlsplit(url).path)
        if match:
            depth = sum(v is not None for v in match.groups())
            self.children[url] = depth
        self.article = ""
        self.text = []
        if "article-list__link" in (values.get("class") or "").split() and fox_story_kind(url):
            self.article = url

    def handle_data(self, data):
        if self.article:
            self.text.append(data)

    def handle_endtag(self, tag):
        if tag == "a" and self.article:
            title = " ".join("".join(self.text).split())
            if title and len(title_key(title).split()) >= 2:
                self.stories[self.article] = title
            self.article = ""
            self.text = []


def add_page(db, url, level, parent):
    rank = hashlib.sha256(("fox-archive-v1|" + url).encode()).hexdigest()
    db.execute("INSERT OR IGNORE INTO pages(url,level,parent,rank) VALUES(?,?,?,?)", (url, level, parent, rank))


def export_archive(db, path):
    temp = path.with_suffix(".csv.tmp")
    with temp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(ARCHIVE_FIELDS)
        for url, kind, title, slug, listing, stamp, digest in db.execute(
                "SELECT s.url,s.kind,s.title,s.slug,p.final_url,p.stamp,p.digest "
                "FROM stories s JOIN pages p ON s.listing=p.url ORDER BY s.url"):
            writer.writerow((url, "foxnews", kind, title, "listing_anchor", slug, listing, stamp, digest))
    temp.replace(path)


def crawl_archive(data, target, max_pages, delay, start_day=None):
    data.mkdir(parents=True, exist_ok=True)
    output = data / "fox_archive_headlines.csv"
    with sqlite3.connect(data / "fox_archive.sqlite3") as db:
        db.executescript("""
            CREATE TABLE IF NOT EXISTS pages(url TEXT PRIMARY KEY, level INTEGER, parent TEXT, rank TEXT,
                state TEXT DEFAULT 'pending', final_url TEXT, stamp TEXT, digest TEXT, raw_count INTEGER);
            CREATE INDEX IF NOT EXISTS todo ON pages(state,level,rank);
            CREATE TABLE IF NOT EXISTS stories(url TEXT PRIMARY KEY, kind TEXT, title TEXT,
                title_key TEXT UNIQUE, slug TEXT UNIQUE, listing TEXT);
        """)
        add_page(db, start_day or ENTRY, 3 if start_day else 0, "")
        db.commit()
        total = db.execute("SELECT count(*) FROM stories").fetchone()[0]
        if total >= target:
            export_archive(db, output)
            return
        rules = rules_for(FOX)
        allowed = lambda url: rules.can_fetch(AGENT, url)
        opener = build_opener(SiteRedirect(FOX, allowed))
        rate = rules.request_rate(AGENT)
        interval = max(delay, rules.crawl_delay(AGENT) or 0, rate.seconds / rate.requests if rate and rate.requests else 0)
        next_request = time.monotonic() + interval
        for _ in range(max_pages):
            if start_day:
                entry = db.execute("SELECT url,level FROM pages WHERE url=? AND state='pending'", (start_day,)).fetchone()
            else:
                entry = db.execute("SELECT url,level FROM pages WHERE state='pending' ORDER BY level,rank LIMIT 1").fetchone()
            if not entry or total >= target:
                break
            url, level = entry
            if not allowed(url):
                db.execute("UPDATE pages SET state='robots' WHERE url=?", (url,))
                db.commit()
                continue
            for attempt in range(3):
                time.sleep(max(0, next_request-time.monotonic()))
                next_request = time.monotonic() + interval
                try:
                    final, _, body, charset = read_page(opener, url)
                    break
                except HTTPError as err:
                    if err.code in (403, 404, 410):
                        db.execute("UPDATE pages SET state=? WHERE url=?", ("http_" + str(err.code), url))
                        db.commit()
                        body = None
                        break
                    if err.code not in (429, 500, 502, 503, 504) or attempt == 2:
                        export_archive(db, output)
                        raise
                    time.sleep(retry_delay(err.headers))
                except (URLError, TimeoutError, OSError, HTTPException):
                    if attempt == 2:
                        export_archive(db, output)
                        raise
                    time.sleep(2 ** (attempt + 1))
            if body is None:
                continue
            parser = ArchivePage(final)
            parser.feed(body.decode(charset, errors="replace"))
            parser.close()
            for link, depth in parser.children.items():
                if depth == level + 1:
                    add_page(db, link, depth, url)
            if level == 3:
                for link, title in parser.stories.items():
                    slug = headline(link)
                    if slug:
                        db.execute("INSERT OR IGNORE INTO stories VALUES (?,?,?,?,?,?)",
                                   (link, fox_story_kind(link), title, title_key(title), slug, url))
            db.execute("UPDATE pages SET state='done',final_url=?,stamp=?,digest=?,raw_count=? WHERE url=?",
                       (final, now(), hashlib.sha256(body).hexdigest(), len(parser.stories), url))
            db.commit()
            total = db.execute("SELECT count(*) FROM stories").fetchone()[0]
            if level == 3:
                print(f"{url}  {len(parser.stories)} linked titles, {total} unique total", flush=True)
            elif level < 2:
                print(f"{url}  discovered {sum(d==level+1 for d in parser.children.values())} child pages", flush=True)
        export_archive(db, output)
        print(f"Saved {total} unique listing titles to {output}", flush=True)


def _clean(value):
    return " ".join(unescape(value).split()) if isinstance(value, str) else ""


def _http(base, href):
    if not isinstance(href, str) or not href.strip() or href.lstrip().startswith("#"):
        return ""
    try:
        url = urldefrag(urljoin(base, href.strip()))[0]
        parsed = urlsplit(url)
        return url if parsed.scheme in {"http", "https"} and parsed.hostname else ""
    except ValueError:
        return ""


def _identity(url):
    parsed = urlsplit(url)
    return (parsed.hostname or "").removeprefix("www.").lower(), parsed.path.rstrip("/")


class _Page(HTMLParser):
    def __init__(self):
        super().__init__()
        self.base = ""
        self.canonical = ""
        self.meta = {}
        self.links = {}
        self.schemas = []
        self.h1s = []
        self.h1 = None
        self.ld = None

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        href = a.get("href")
        if tag == "a" and href:
            self.links.setdefault(href, None)
        elif tag == "link" and href and "canonical" in (a.get("rel") or "").lower().split():
            self.canonical = self.canonical or href
        elif tag == "base" and href:
            self.base = self.base or href
        elif tag == "meta":
            key = (a.get("property") or a.get("name") or "").lower()
            if key and a.get("content"):
                self.meta.setdefault(key, _clean(a["content"]))
        elif tag == "script" and (a.get("type") or "").lower().split(";")[0].strip() == "application/ld+json":
            self.ld = []
        elif tag == "h1":
            self.h1 = []

    def handle_data(self, value):
        if self.ld is not None:
            self.ld.append(value)
        elif self.h1 is not None:
            self.h1.append(value)

    def handle_endtag(self, tag):
        if tag == "script" and self.ld is not None:
            try:
                self.schemas.append(json.loads("".join(self.ld)))
            except (ValueError, RecursionError):
                pass
            self.ld = None
        elif tag == "h1" and self.h1 is not None:
            title = _clean("".join(self.h1))
            if title:
                self.h1s.append(title)
            self.h1 = None


def _schema_types(node):
    values = node.get("@type", [])
    if isinstance(values, str):
        values = [values]
    if not isinstance(values, list):
        return set()
    return {v.rsplit("/", 1)[-1].rsplit(":", 1)[-1].lower() for v in values if isinstance(v, str)}


def _schema_nodes(root):
    """Only consider document entities, not itemListElement, live updates or related stories."""
    if isinstance(root, list):
        for item in root:
            yield from _schema_nodes(item)
    elif isinstance(root, dict):
        yield root
        if "@graph" in root:
            yield from _schema_nodes(root["@graph"])
        if _schema_types(root) & {"webpage", "itempage", "ampwebpage"}:
            yield from _schema_nodes(root.get("mainEntity"))


def _reference(value, base):
    if isinstance(value, dict):
        value = value.get("@id") or value.get("url")
    if isinstance(value, str) and value.startswith("#"):
        return base
    return _http(base, value)


def parse_page(html, base_url):
    """Parse UTF-8 HTML bytes or a decoded string. Empty fields indicate absent metadata."""
    page = _Page()
    page.feed(html.decode("utf-8", "replace") if isinstance(html, bytes) else html)
    page.close()
    base = _http(base_url, page.base) or base_url
    meta = page.meta
    canonical = _http(base, page.canonical)
    canonical_source = "link[rel=canonical]" if canonical else ""
    if not canonical:
        canonical = _http(base, meta.get("og:url"))
        canonical_source = "og:url" if canonical else ""
    target = _identity(canonical or base_url)
    nodes = [n for schema in page.schemas for n in _schema_nodes(schema)]
    collection = any(_schema_types(n) & {"collectionpage", "searchresultspage"} for n in nodes)
    og_type = meta.get("og:type", "").lower()
    og_article = og_type in ("article", "video", "video.other", "video.episode")
    candidates = []
    for node in nodes:
        types = _schema_types(node)
        if not any(t.endswith("article") or t in {"liveblogposting", "blogposting", "videoobject"}
                   for t in types):
            continue
        # An embedded video or related entity may declare its own article URL.
        references = [_reference(node.get(k), base) for k in ("mainEntityOfPage", "url", "@id")]
        known = [ref for ref in references if ref]
        if known and not any(_identity(ref) == target for ref in known):
            continue
        if collection and not og_article:
            continue
        if types == {"videoobject"} and og_type == "website" and node.get("mainEntityOfPage") is None:
            continue
        title = _clean(node.get("headline")) or _clean(node.get("name"))
        candidates.append((bool(known), "videoobject" not in types, title in page.h1s, title, node))
    primary = max(candidates, key=lambda row: row[:3]) if candidates else None
    og_title = meta.get("og:title", "")
    if primary:
        node_title, node = primary[3:]
    else:
        node_title, node = "", {}
    h1 = next((h for h in page.h1s if h in (node_title, og_title)), "")
    h1 = h1 or (page.h1s[0] if page.h1s else "")
    title = h1 or node_title or og_title
    title_source = "h1" if h1 else "jsonld" if node_title else "og:title" if og_title else ""
    published = (_clean(node.get("datePublished")) or _clean(node.get("uploadDate")) or
                 meta.get("article:published_time", "") or meta.get("datepublished", "") or
                 meta.get("parsely-pub-date", "") or meta.get("dc.date.issued", ""))
    article = bool(primary or og_article or (published and h1 and not collection and og_type != "website"))
    links = list(dict.fromkeys(url for href in page.links if (url := _http(base, href))))
    return dict(title=title, title_source=title_source, canonical=canonical, canonical_source=canonical_source,
                published=published, links=links, is_article=article)


def ranked_sources(archive_records):
    # Prefer recent event dates outside the old archive, and give each day
    # and beat a turn before requesting further reports on the same story.
    groups = defaultdict(list)
    for r in archive_records:
        url = site_url(r["url"], FOX)
        if not url or r["title_source"] != "listing_anchor" or fox_story_kind(url) != "article":
            continue
        listing = site_url(r["listing_url"], FOX)
        date_path = urlsplit(listing).path.lower().split("/")
        if len(date_path) != 5 or date_path[1] != "html-sitemap":
            continue
        recent = date_path[2] == "2026" and date_path[3] not in {"january", "february", "march", "april"}
        title = r["page_title"].casefold()
        for topic, pattern in TOPICS:
            if re.search(pattern, title):
                key = (not recent, listing, topic)
                section = urlsplit(url).path.split("/")[1]
                score = (section not in {"us", "world", "politics"}, hashlib.sha256(url.encode()).digest())
                groups[key].append((score, url))
                break
    ranked = []
    for (older, listing, topic), group in groups.items():
        for repeat, (_, url) in enumerate(sorted(group)):
            rank = hashlib.sha256((listing + "|" + topic).encode()).hexdigest()
            # First cover each recent date's international reporting and daily
            # briefing, followed by other beats and then repeated candidates.
            tier = int(older) * 4 + int(topic not in {"briefing", "international"})
            ranked.append(((repeat, tier, rank), url, listing))
    return [(u, parent) for _, u, parent in sorted(ranked)]


def export_live(db, dest):
    with NamedTemporaryFile("w", dir=dest.parent, encoding="utf-8", newline="", delete=False) as f:
        tmp = Path(f.name)
        w = csv.DictWriter(f, fieldnames=LIVE_FIELDS)
        w.writeheader()
        for (record,) in db.execute("SELECT record FROM live ORDER BY url"):
            w.writerow(json.loads(record))
    tmp.replace(dest)


def crawl_live(data, max_pages, delay, briefings_only=False):
    with closing(sqlite3.connect(data / "live_extra.sqlite3")) as db:
        db.executescript("""
            CREATE TABLE IF NOT EXISTS queue(url TEXT PRIMARY KEY,parent TEXT,priority INTEGER,
                status TEXT DEFAULT 'pending',attempts INTEGER DEFAULT 0,final_url TEXT,digest TEXT,stamp TEXT);
            CREATE INDEX IF NOT EXISTS fetch_order ON queue(status,priority);
            CREATE TABLE IF NOT EXISTS live(url TEXT PRIMARY KEY,record TEXT NOT NULL);
        """)
        with (data / "fox_archive_headlines.csv").open(encoding="utf-8-sig", newline="") as archive:
            for i, (url, listing) in enumerate(ranked_sources(csv.DictReader(archive))):
                db.execute("""
                    INSERT INTO queue(url,parent,priority) VALUES(?,?,?)
                    ON CONFLICT(url) DO UPDATE SET priority = min(queue.priority, excluded.priority)
                    WHERE queue.status = 'pending'
                """, (url, listing, i + 10))
        db.commit()
        if max_pages == 0:
            export_live(db, data / "live_extra_raw.csv")
            return
        rules = rules_for(FOX)
        def allowed(url):
            return rules.can_fetch(AGENT, url)
        rate = rules.request_rate(AGENT)
        spacing = max(delay, rules.crawl_delay(AGENT) or 0, rate.seconds/rate.requests if rate and rate.requests else 0)
        next_at = time.monotonic()+spacing
        opener = build_opener(SiteRedirect(FOX, allowed))
        requested = 0
        fetchable = "status='pending'"
        if briefings_only:
            # The daily newsletter links to multiple events. Follow its actual
            # hrefs, including links from one day's live blog to another.
            fetchable += """ AND (priority=0 OR url LIKE '%top-headlines%' OR
                url LIKE '%morning-briefing%' OR url LIKE '%fox-news-first%')"""
        while requested < max_pages:
            entry = db.execute(f"SELECT url,parent,attempts FROM queue WHERE {fetchable} ORDER BY priority,url LIMIT 1").fetchone()
            if not entry:
                break
            url, parent, attempts = entry
            if not allowed(url):
                with db:
                    db.execute("UPDATE queue SET status='robots' WHERE url=?", (url,))
                continue
            time.sleep(max(0, next_at-time.monotonic()))
            next_at = time.monotonic()+spacing
            requested += 1
            stamp = now()
            final, digest = "", ""
            try:
                final, status_code, body, charset = read_page(opener, url)
                digest = hashlib.sha256(body).hexdigest()
                page = parse_page(body.decode(charset, errors="replace"), final)
                canonical = site_url(page["canonical"] or final, FOX)
                status = "referrer"
                if fox_story_kind(url) == "live":
                    status = "unconfirmed"
                    if (fox_story_kind(canonical) == "live" and page["is_article"] and page["title_source"] == "h1"
                            and headline(canonical) and page["title"]):
                        row = dict(url=canonical, source="foxnews", format="live", page_title=page["title"],
                                   title_source="h1", slug_text=headline(canonical), published=page["published"],
                                   discovered_from=parent, fetched_url=final, fetched_utc=stamp, http_status=status_code,
                                   html_sha256=digest, canonical_source=page["canonical_source"])
                        db.execute("INSERT OR IGNORE INTO live VALUES(?,?)", (canonical, json.dumps(row)))
                        status = "live"
                for href in page["links"]:
                    target = site_url(href, FOX)
                    if (target and target not in {canonical, url} and
                            fox_story_kind(target) == "live"):
                        db.execute("INSERT OR IGNORE INTO queue(url,parent,priority) VALUES(?,?,0)", (target, final))
            except HTTPError as exc:
                status = "http_" + str(exc.code)
                if exc.code in (429, 500, 502, 503, 504) and attempts < 2:
                    status = "pending"
                    next_at = time.monotonic()+retry_delay(exc.headers)
            except (URLError, OSError, HTTPException) as exc:
                status = "pending" if attempts < 2 else type(exc).__name__
                next_at = time.monotonic()+max(spacing, 2**attempts)
            except (ValueError, LookupError):
                status = "invalid_page"
            db.execute("UPDATE queue SET status=?,attempts=attempts+1,final_url=?,digest=?,stamp=? WHERE url=?",
                       (status, final, digest, stamp, url))
            db.commit()
            if requested % 25 == 0:
                export_live(db, data / "live_extra_raw.csv")
                n = db.execute("SELECT count(*) FROM live").fetchone()[0]
                print(f"{requested} requests, {n} confirmed live pages", flush=True)
        export_live(db, data / "live_extra_raw.csv")
        print(dict(db.execute("SELECT status,count(*) FROM queue GROUP BY status")), flush=True)


def read_evidence(path, expected_title_source):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        for row in reader:
            parent = row.get("discovered_from") or row.get("listing_url") or ""
            url = site_url(row["url"])
            kind = fox_story_kind(url)
            if (not url or not kind or row["source"] != "foxnews" or kind != row["format"]
                    or row["title_source"] != expected_title_source or not title_key(row["page_title"])
                    or not row["slug_text"] or row["slug_text"] != headline(url)
                    or not site_url(parent) or not row["fetched_utc"]
                    or not re.fullmatch(r"[a-f0-9]{64}", row["html_sha256"])):
                raise ValueError(f"Invalid Fox record in {path} at line {reader.line_num}")
            if expected_title_source == "h1":
                if kind != "live" or row.get("http_status", "200") != "200":
                    raise ValueError(f"Unverified live H1 at {path}:{reader.line_num}")
            row.update(url=url, discovered_from=parent)
            yield {key: row[key] for key in FIELDS}


def export_headlines(archive, live, output):
    rows = list(read_evidence(archive, "listing_anchor"))
    if live:
        rows.extend(read_evidence(live, "h1"))
    # Union all matching keys before selecting a representative. A live H1
    # outranks a listing anchor; sorting the remaining ties makes export stable.
    parents = list(range(len(rows)))

    def root(i):
        while i != parents[i]:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    owners = {}
    for i, row in enumerate(rows):
        for key in (("url", row["url"]), ("title", title_key(row["page_title"])), ("slug", row["slug_text"])):
            previous = owners.setdefault(key, i)
            parents[root(i)] = root(previous)
    chosen = {}
    for i, row in sorted(enumerate(rows), key=lambda pair: (pair[1]["title_source"] != "h1",
                                                             pair[1]["url"], pair[1]["discovered_from"])):
        chosen.setdefault(root(i), row)
    result = sorted(chosen.values(), key=lambda row: row["url"])
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf-8", newline="", dir=output.parent, delete=False) as stream:
        temporary = Path(stream.name)
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(result)
    temporary.replace(output)
    counts = Counter(row["format"] for row in result)
    print(f"{output}: {len(result):,} unique headlines ({counts['article']:,} articles, {counts['live']:,} live)")


def crawl_fox():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=RAW / "fox_headlines.csv")
    parser.add_argument("--cache-dir", type=Path, default=RAW / "fox_crawl")
    parser.add_argument("--limit", type=int, default=53000, help="Target unique archive stories, checked after each day")
    parser.add_argument("--max-pages", type=int, default=1140, help="Archive page budget per run")
    parser.add_argument("--live-pages", type=int, default=480, help="Live pages and discovery article requests per run")
    parser.add_argument("--delay", type=float, default=0.9, help="Minimum seconds between requests")
    parser.add_argument("--archive-day", help="Start from one Fox daily HTML archive URL for a small sample")
    parser.add_argument("--from-archive", type=Path, help="Export offline from an existing archive crawl CSV")
    parser.add_argument("--from-live", type=Path, help="Add a verified live crawl CSV to the offline export")
    args = parser.parse_args()
    if args.limit < 1 or args.max_pages < 1 or args.live_pages < 0 or args.delay < 0:
        parser.error("Expected a positive archive target and budget and nonnegative live pages and delay")
    start_day = site_url(args.archive_day or "")
    if args.archive_day:
        match = CALENDAR.fullmatch(urlsplit(start_day).path)
        if not match or not match.group(3):
            parser.error("--archive-day needs a Fox HTML daily archive URL for 2024-2026")
    if args.from_live and not args.from_archive:
        parser.error("--from-live requires --from-archive")
    archive = args.from_archive or (args.cache_dir / "fox_archive_headlines.csv")
    live = args.from_live if args.from_archive else (args.cache_dir / "live_extra_raw.csv")
    if args.output.resolve() in {p.resolve() for p in (archive, live) if p}:
        parser.error("--output must differ from the raw snapshot paths")
    if not args.from_archive:
        crawl_archive(args.cache_dir, args.limit, args.max_pages, args.delay, start_day)
        first_budget = min(260, args.live_pages)
        crawl_live(args.cache_dir, first_budget, args.delay)
        if args.live_pages > first_budget:
            crawl_live(args.cache_dir, args.live_pages - first_budget, args.delay, briefings_only=True)
    export_headlines(archive, live, args.output)


# --------------------------------------------------------------------------------------------------------------------
# nbc: nbcnews.com/archive
# --------------------------------------------------------------------------------------------------------------------
ROOT = "https://" + NBC + "/archive"
ARCHIVE_PAGE = re.compile(r"/archive/(articles|videos)/[0-9]{4}/[a-z]+(?:/[0-9]+)?/?")
NBC_ID = re.compile(r"-(?:(?:rcna|ncna|n|wbna|rcn)\d+|\d{8,})$", re.I)
MONTHS = {name.lower(): i for i, name in enumerate(calendar.month_name) if name}


def nbc_story_kind(url):
    parts = urlsplit(url).path.strip("/").split("/")
    if (len(parts) < 2 or len(parts[-1].split("-")) < 3 or not NBC_ID.search(parts[-1])
            or parts[0] in {"information", "subscribe", "account", "advertise"}):
        return ""
    if "live-blog" in parts or "live-updates" in parts:
        return "live"
    return "video" if "video" in parts else "article"


class ArchiveHTML(HTMLParser):
    def __init__(self):
        super().__init__()
        self.href = ""
        self.title = []
        self.in_month = False
        self.found_month = False
        self.story = False
        self.links = []

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        if tag == "main":
            self.in_month = "MonthPage" in (values.get("class") or "").split()
            self.found_month |= self.in_month
        elif tag == "a":
            self.href = values.get("href") or ""
            self.story = self.in_month
            self.title = []

    def handle_data(self, value):
        if self.href:
            self.title.append(value)

    def handle_endtag(self, tag):
        if tag == "a" and self.href:
            self.links.append((self.href, " ".join("".join(self.title).split()), self.story))
            self.href = ""
            self.title = []
        elif tag == "main":
            self.in_month = False


class Archive:
    def __init__(self, db, delay):
        self.db = db
        self.delay = delay
        self.opener = None
        self.rules = None
        self.next_request = 0.

    def fetch(self, url):
        if self.rules is None:
            self.rules = rules_for(NBC)
            self.opener = build_opener(SiteRedirect(NBC, lambda u: self.rules.can_fetch(AGENT, u)))
            self.delay = max(self.delay, self.rules.crawl_delay(AGENT) or 0.)
            rate = self.rules.request_rate(AGENT)
            if rate and rate.requests:
                self.delay = max(self.delay, rate.seconds / rate.requests)
            self.next_request = time.monotonic() + self.delay
        if not self.rules.can_fetch(AGENT, url):
            raise ValueError(f"robots.txt excludes {url}")
        for attempt in range(3):
            time.sleep(max(0., self.next_request - time.monotonic()))
            self.next_request = time.monotonic() + self.delay
            try:
                return read_page(self.opener, url)
            except HTTPError as exc:
                if exc.code not in (429, 500, 502, 503, 504) or attempt == 2:
                    raise
                self.next_request = max(self.next_request, time.monotonic() + retry_delay(exc.headers))
            except (URLError, OSError, HTTPException):
                if attempt == 2:
                    raise
                self.next_request = time.monotonic() + 2 ** (attempt + 1)

    def visit(self, url, parent=None):
        cached = self.db.execute("SELECT links FROM pages WHERE url=?", (url,)).fetchone()
        if cached:
            return json.loads(cached[0])
        final, _, body, charset = self.fetch(url)
        parser = ArchiveHTML()
        parser.feed(body.decode(charset, errors="replace"))
        parser.close()
        if ARCHIVE_PAGE.fullmatch(urlsplit(url).path) and not parser.found_month:
            raise ValueError(f"NBC archive listing markup missing on {url}")
        digest = hashlib.sha256(body).hexdigest()
        fetched = now()
        links, stories = {}, {}
        for href, title, in_month in parser.links:
            absolute = site_url(urljoin(final, href), NBC)
            if not absolute:
                continue
            if urlsplit(absolute).path.startswith("/archive"):
                links[absolute] = None
            if not in_month or not title:
                continue
            canonical = absolute
            kind = nbc_story_kind(canonical)
            slug = headline(canonical)
            if kind and slug and canonical not in stories:
                stories[canonical] = (canonical, "nbcnews", kind, title, "listing_anchor", slug, final, fetched, digest)
        with self.db:
            self.db.execute("INSERT INTO pages VALUES(?,?,?,?,?,?,?)",
                            (url, final, parent, fetched, digest, len(stories), json.dumps(list(links))))
            self.db.executemany("INSERT OR IGNORE INTO stories VALUES(?,?,?,?,?,?,?,?,?)", stories.values())
        print(f"{url}: {len(stories):,} article anchors", flush=True)
        return list(links)


def discover_months(archive, years, category):
    root_links = archive.visit(ROOT)
    by_year = {}
    for year in years:
        year_path = f"/archive/{category}/{year}"
        year_url = next((u for u in root_links if urlsplit(u).path.rstrip("/") == year_path), None)
        if not year_url:
            continue
        links = archive.visit(year_url, ROOT)
        months = {}
        for u in links:
            path = urlsplit(u).path.rstrip("/")
            month = path.rsplit("/", 1)[-1]
            if month in MONTHS and path == year_path + "/" + month:
                months[MONTHS[month]] = u
        by_year[year_url] = months
    # Rotate months by quarter across years so a bounded crawl covers multiple time periods.
    order = [1, 7, 4, 10, 2, 8, 5, 11, 3, 9, 6, 12]
    result = []
    for m in order:
        for offset, (year_url, months) in enumerate(by_year.items()):
            month = (m - 1 + 4 * offset) % 12 + 1
            if month in months:
                result.append((year_url, months[month]))
    return result


def collect_category(archive, category, years, target):
    def total():
        return archive.db.execute("SELECT count(*) FROM stories WHERE listing_url LIKE ?",
                                  (ROOT + "/" + category + "/%",)).fetchone()[0]

    if total() >= target:
        return
    months = discover_months(archive, years, category)
    if not months:
        raise ValueError(f"No requested year/month links found in NBC {category}")
    for parent, month in months:
        pending = deque([(month, parent)])
        seen = {month}
        page_pattern = re.escape(urlsplit(month).path.rstrip("/")) + r"/[1-9][0-9]*/?"
        while pending:
            url, referred_by = pending.popleft()
            links = archive.visit(url, referred_by)
            for other in links:
                if other not in seen and re.fullmatch(page_pattern, urlsplit(other).path):
                    seen.add(other)
                    pending.append((other, url))
        count = total()
        if count >= target:
            break
    print(f"{count:,} unique URLs in NBC {category}", flush=True)


def clean_record(row):
    url = site_url(row["url"], NBC)
    listing = site_url(row.get("discovered_from") or row.get("listing_url") or "", NBC)
    kind = nbc_story_kind(url)
    text = headline(url)
    title = row["page_title"].strip()
    if (row["source"] != "nbcnews" or not kind or kind != row["format"]
            or not ARCHIVE_PAGE.fullmatch(urlsplit(listing).path)
            or not text or text != row["slug_text"] or not title
            or row["title_source"] != "listing_anchor"
            or not re.fullmatch(r"[a-f0-9]{64}", row["html_sha256"])
            or datetime.fromisoformat(row["fetched_utc"]).utcoffset() is None):
        raise ValueError(f"Invalid NBC archive evidence for {row['url']!r}")
    return (url, "nbcnews", kind, title, "listing_anchor", text, listing,
            row["fetched_utc"], row["html_sha256"])


def deduplicate(records):
    # Join transitive matches on URL, visible headline or the cleaned URL text.
    # The earliest sorted record provides the representative for each group.
    records.sort()
    parents = list(range(len(records)))
    owners = {}

    def root(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    for index, row in enumerate(records):
        title = " ".join(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", row[3]).casefold()))
        for key in (("url", row[0]), ("title", title), ("slug", row[5])):
            previous = owners.setdefault(key, index)
            left, right = root(index), root(previous)
            if left != right:
                parents[max(left, right)] = min(left, right)
    return [row for i, row in enumerate(records) if root(i) == i]


def write_output(rows, output):
    records = deduplicate([clean_record(row) for row in rows])
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp_dir:
        tmp = Path(temp_dir) / "headlines.csv"
        with tmp.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(FIELDS)
            writer.writerows(records)
        tmp.replace(output)
    print(f"Saved {len(records):,} NBC headlines to {output}", dict(Counter(row[2] for row in records)))


def crawl_nbc():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--from-archive", type=Path, help="Replay a previously crawled NBC archive CSV offline")
    parser.add_argument("--output", type=Path, default=RAW / "nbc_headlines.csv")
    parser.add_argument("--cache", type=Path, default=RAW / "nbc_archive.sqlite3",
                        help="SQLite cache for a live crawl; use a new cache for a separate date range")
    parser.add_argument("--target", type=int, default=53000, help="Minimum article-archive URLs before deduplication")
    parser.add_argument("--video-target", type=int, default=3000, help="Minimum video-archive URLs before deduplication")
    parser.add_argument("--years", nargs="+", type=int, default=[2024, 2025, 2026])
    parser.add_argument("--delay", type=float, default=1.0, help="Minimum interval in seconds between requests")
    args = parser.parse_args()
    if args.target < 0 or args.video_target < 0 or args.delay < 0:
        parser.error("Targets and delay must be nonnegative")
    if args.from_archive:
        if args.from_archive.resolve() == args.output.resolve():
            parser.error("Choose an output path different from the input snapshot")
        with args.from_archive.open(encoding="utf-8-sig", newline="") as stream:
            write_output(csv.DictReader(stream), args.output)
        return
    if args.output.resolve() == args.cache.resolve():
        parser.error("Choose separate paths for the SQLite cache and output CSV")
    args.cache.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(args.cache)) as db:
        db.executescript("""
            CREATE TABLE IF NOT EXISTS pages(url TEXT PRIMARY KEY, final_url TEXT, parent TEXT,
                fetched_utc TEXT, html_sha256 TEXT, story_count INTEGER, links TEXT);
            CREATE TABLE IF NOT EXISTS stories(url TEXT PRIMARY KEY, source TEXT, format TEXT, page_title TEXT,
                title_source TEXT, slug_text TEXT, listing_url TEXT, fetched_utc TEXT, html_sha256 TEXT);
        """)
        archive = Archive(db, args.delay)
        collect_category(archive, "articles", args.years, args.target)
        collect_category(archive, "videos", args.years, args.video_target)
        db.row_factory = sqlite3.Row
        rows = db.execute("SELECT * FROM stories ORDER BY url")
        write_output((dict(row) for row in rows), args.output)


# --------------------------------------------------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------------------------------------------------
COMMANDS = {"fox": crawl_fox, "nbc": crawl_nbc}

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        sys.exit(f"usage: python {Path(__file__).name} {{{' | '.join(COMMANDS)}}} [options]    (-h lists the options)")
    sys.argv[0] += " " + sys.argv[1]
    COMMANDS[sys.argv.pop(1)]()
