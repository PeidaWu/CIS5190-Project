"""Link lists of the two sites, the merge of every crawl output into the one scraped dataset, and the split of the
course's links.

    python crawl/crawl_links.py links          # Fox XML sitemap pages, NBC RSS feeds, the Top News list of NBC links
    python crawl/crawl_links.py nbc-formats    # NBC video links from the Top News list, NBC Select section pages
    python crawl/crawl_links.py fox-live       # Fox News live blogs
    python crawl/crawl_links.py fox-sitemap    # every link of Fox News' XML article sitemap, with its date
    python crawl/crawl_links.py nbc-sitemap    # every link of NBC News' XML sitemaps, with its date
    python crawl/crawl_links.py merge          # all outputs -> data/scraped_headlines.csv
    python crawl/crawl_links.py split          # data/url_train.csv -> data/course.csv (train / dev / test)

Python 3.10+, standard library only. The first five commands write to crawl/raw/. Run `links` before `nbc-formats`,
which leaves out the links that `links` already has.

The Top News list is not our crawl. It is a public collection of NBC links: Derek Willis and Gaurav Sood, Top News:
URLs from News Feeds of Major National News Sites, https://github.com/notnews/top_news (CC BY 4.0).

merge
1. Reads the link files of CRAWLS in order (the two CSVs of crawl_pages.py among them). Each link is reduced to its
   headline with preprocess.headline, the same function the leaderboard models use.
2. Keeps one row per headline: the first link that has it. A headline found under both publishers is dropped.
3. Adds the year the publisher's XML sitemap gives as the link's last modification (0 if the sitemap does not list
   it). The two sitemap lists (DATES) are used only for this year and for step 2; they add no rows.

Columns of data/scraped_headlines.csv
    url         the link
    text        its headline, as the models see it
    label       0 Fox News, 1 NBC News (the website of the link)
    format      section of the link, 0-7 (training_format below): Fox ordinary / sports / live, NBC ordinary /
                video / shopping / slideshow / election. The two neural models are trained on these 8 classes.
    year        last-modified year from the publisher's XML sitemap, 0 if unknown
    first       1 if the link's headline is in the listing-page crawl (crawl_pages.py), else 0
    source      where the link of the row was found:
                listing_pages     the publishers' HTML sitemap and archive pages (crawl_pages.py)
                fox_xml_sitemap   Fox News' XML article sitemap (links)
                fox_live_sitemap  Fox News' XML sitemap of live blogs (fox-live)
                nbc_rss           NBC News' RSS feeds (links)
                nbc_select_pages  NBC Select section pages (nbc-formats)
                top_news          the Top News list (links, nbc-formats)
    page_title  the headline shown on the listing page, where a crawl recorded one

split
data/url_train.csv is the file the course provides (4,800 links). Reduced to headlines it has 4,670 different
headlines. Two headlines belong to one story when they are equal or share at least 70% of their word pairs; a story
goes to one part only. Target shares: train 65%, dev 15%, test 20%, per publisher. The seed is fixed.
Columns of data/course.csv: url, text (headline), label (0 Fox News, 1 NBC News), split, format.
"""
import argparse
import calendar
import csv
import gzip
import hashlib
import json
import random
import re
import sys
import time
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timezone
from email.utils import parsedate_to_datetime
from html.parser import HTMLParser
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urljoin, urlsplit
from urllib.request import Request, urlopen
from urllib.robotparser import RobotFileParser

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "svm"))  # preprocess.py is the same file in the three model folders
from preprocess import headline  # noqa: E402

RAW = HERE / "raw"  # the crawl commands write here, and merge reads from here
DATA = HERE.parent / "data"
OUT = DATA / "scraped_headlines.csv"


# --------------------------------------------------------------------------------------------------------------------
# links: Fox XML sitemap pages, NBC RSS feeds, the Top News list
# --------------------------------------------------------------------------------------------------------------------
FIELDS = ("url", "source", "date", "date_kind", "provenance")
FOX_SITEMAP = "https://www.foxnews.com/sitemap.xml?type=articles&page={}"
FOX_PAGES = (3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47)
NBC_ARCHIVE = (
    "https://raw.githubusercontent.com/notnews/top_news/"
    "e5f513bba0bdb1c687895e3b94ab47eda75fd4a0/nbc_urls.json"
)
NBC_FEED = "https://feeds.nbcnews.com/nbcnews/public/{}"
NBC_CATEGORIES = ("news", "world", "politics", "health", "business")
NBC_ID = re.compile(r"-(?:rcna|ncna|n|rcn|wbna)\d+/?$", re.IGNORECASE)


def fetch(url):
    request = Request(url, headers={"User-Agent": "CIS5190-course-project/1.0"})
    for attempt in range(3):
        try:
            with urlopen(request, timeout=45) as response:
                return response.read()
        except HTTPError as error:
            if error.code not in (429, 500, 502, 503, 504) or attempt == 2:
                raise
            time.sleep(max(4 ** attempt, int(error.headers.get("Retry-After", 0))))
        except (URLError, TimeoutError):
            if attempt == 2:
                raise
            time.sleep(4 ** attempt)


def url_key(url, host):
    parts = urlsplit(url)
    if parts.hostname not in (host, "www." + host):
        return None
    path = parts.path.rstrip("/")
    if path.count("/") < 2 or len(path.rsplit("/", 1)[-1].split("-")) < 3:
        return None
    return "https://www." + host + path


def fox_articles():
    articles = {}
    for page in FOX_PAGES:
        sitemap = FOX_SITEMAP.format(page)
        root = ET.fromstring(fetch(sitemap))
        for entry in root.findall("{*}url"):
            url = url_key(entry.findtext("{*}loc", ""), "foxnews.com")
            if url:
                date = entry.findtext("{*}lastmod", "")[:10]
                articles[url] = (url, "foxnews", date, "sitemap_last_modified", sitemap)
        print(f"Fox page {page}: {len(articles):,} distinct URLs", flush=True)
        time.sleep(1.2)
    return articles


def nbc_article_url(url):
    key = url_key(url, "nbcnews.com")
    if key and NBC_ID.search(key) and "/video/" not in key and "/slideshow/" not in key:
        return key
    return None


def nbc_articles():
    articles = {}
    for item in json.loads(fetch(NBC_ARCHIVE)):
        url = nbc_article_url(item)
        if url:
            # This snapshot records URLs, without publication dates.
            articles[url] = (url, "nbcnews", "", "", NBC_ARCHIVE)
    print(f"NBC historical RSS archive: {len(articles):,} distinct articles", flush=True)
    for category in NBC_CATEGORIES:
        feed = NBC_FEED.format(category)
        root = ET.fromstring(fetch(feed))
        for entry in root.findall("./channel/item"):
            url = nbc_article_url(entry.findtext("link", ""))
            if url:
                date = parsedate_to_datetime(entry.findtext("pubDate")).date().isoformat()
                articles[url] = (url, "nbcnews", date, "rss_publication", feed)
        print(f"NBC feed {category}: {len(articles):,} distinct URLs", flush=True)
        time.sleep(1.2)
    return articles


def collect_links():
    with ThreadPoolExecutor(max_workers=2) as pool:
        fox = pool.submit(fox_articles)
        nbc = pool.submit(nbc_articles)
        rows = [*fox.result().values(), *nbc.result().values()]
    RAW.mkdir(exist_ok=True, parents=True)
    destination = RAW / "publisher_urls.csv"
    temp = destination.with_suffix(".csv.tmp")
    with temp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(FIELDS)
        writer.writerows(rows)
    temp.replace(destination)
    info = {
        "collected_utc": datetime.now(timezone.utc).isoformat(),
        "counts_by_source": dict(Counter(row[1] for row in rows)),
        "counts_by_provenance": dict(Counter(row[4] for row in rows)),
        "nbc_archive_attribution": "Derek Willis and Gaurav Sood, Top News: URLs from News Feeds of Major National News Sites (CC BY 4.0), https://github.com/notnews/top_news",
        "nbc_archive_snapshot_utc": "2026-09-11T00:39:57Z",
        "date_notes": "Fox dates are sitemap modification dates. Live NBC dates are publication dates. The historical NBC archive provides no per-URL dates.",
    }
    (RAW / "collection.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(info["counts_by_source"], flush=True)


# --------------------------------------------------------------------------------------------------------------------
# nbc-formats: NBC video links from the Top News list, NBC Select section pages
# --------------------------------------------------------------------------------------------------------------------
SELECT = "https://www.nbcnews.com/select"
VIDEO_ID = re.compile(r"-\d{8,}/?$")
SELECT_CATEGORY = re.compile(r"/select/[a-z-]+/?$")


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = set()

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            href = dict(attrs).get("href")
            if href:
                self.links.add(href)


def select_links(page):
    parser = Links()
    parser.feed(fetch(page).decode("utf-8"))
    urls = {urljoin(page, href) for href in parser.links}
    return {url for url in urls if urlsplit(url).hostname == "www.nbcnews.com"}


def collect_nbc_formats():
    original = RAW / "publisher_urls.csv"
    with original.open(encoding="utf-8", newline="") as handle:
        excluded = {r["url"] for r in csv.DictReader(handle)}
    rows = {}
    for item in json.loads(fetch(NBC_ARCHIVE)):
        url = url_key(item, "nbcnews.com")
        if url and "/video/" in url and VIDEO_ID.search(url) and url not in excluded:
            rows[url] = (url, "nbcnews", "", "", NBC_ARCHIVE)
    print(f"NBC archive: {len(rows):,} new video headline URLs", flush=True)
    first_page = select_links(SELECT)
    categories = {
        "https://www.nbcnews.com" + urlsplit(url).path.rstrip("/")
        for url in first_page
        if SELECT_CATEGORY.fullmatch(urlsplit(url).path)
    }
    unavailable = {}
    for page in [SELECT, *sorted(categories)]:
        if page == SELECT:
            links = first_page
        else:
            time.sleep(1.2)
            try:
                links = select_links(page)
            except HTTPError as error:
                if error.code not in (404, 410):
                    raise
                unavailable[page] = error.code
                continue
        for link in sorted(links):
            url = nbc_article_url(link)
            if url and "/select/" in url and url not in excluded:
                rows.setdefault(url, (url, "nbcnews", "", "", page))
        print(f"{page}: {len(rows):,} new URLs total", flush=True)
    dest = RAW / "publisher_formats.csv"
    temp = dest.with_suffix(".csv.tmp")
    with temp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(FIELDS)
        writer.writerows(rows.values())
    temp.replace(dest)
    metadata = {
        "collected_utc": datetime.now(timezone.utc).isoformat(),
        "counts_by_provenance": dict(Counter(r[4] for r in rows.values())),
        "unavailable_index_pages": unavailable,
        "nbc_archive_attribution": "Derek Willis and Gaurav Sood, Top News: URLs from News Feeds of Major National News Sites (CC BY 4.0), https://github.com/notnews/top_news",
        "date_notes": "The archive URLs and Select index entries provide no per-URL publication dates.",
        "overlap": "Exact canonical URL matches with publisher_urls.csv excluded.",
    }
    (RAW / "collection_formats.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


# --------------------------------------------------------------------------------------------------------------------
# fox-live: Fox News live blogs
# --------------------------------------------------------------------------------------------------------------------
LIVE_SITEMAP = "https://www.foxnews.com/sitemap.xml?type=liveblogs"
INDEX_ROOT = "https://data.commoncrawl.org/cc-index/collections"
# Public crawl snapshots, including different seasons across the live-blog archive.
COMMON_CRAWLS = ("2026-43", "2026-25", "2025-47", "2025-30", "2025-13", "2024-51",
          "2024-30", "2024-10", "2023-50", "2023-23", "2022-49", "2022-21")
PREFIX = b"com,foxnews)/live-news/"
WAYBACK_CAPTURES = ("20260501000742", "20251101004327", "20240301153522", "20231101044244")
RECENT_SEEDS = (
    "https://www.foxnews.com/live-news/us-iran-peace-deal-nuclear-talks-postponed-israel-lebanon-conflict-june-19",
    "https://www.foxnews.com/live-news/2026-midterm-elections-news-analysis-races-11-3-2026",
    "https://www.foxnews.com/live-news/election-day-results-11-3-2026",
)
MONTHS = {v.lower(): i for months in (calendar.month_name, calendar.month_abbr)
          for i, v in enumerate(months) if i}


def get_landing_url(raw_url):
    parts = urlsplit(raw_url)
    if parts.hostname not in {"www.foxnews.com", "foxnews.com"}:
        return None
    segments = parts.path.strip("/").split("/")
    if len(segments) != 2 or segments[0] != "live-news" or not segments[1]:
        return None
    segments[1] = segments[1].removesuffix(".amp")
    return "https://www.foxnews.com/" + "/".join(segments)


def event_date(url):
    slug = urlsplit(url).path.rsplit("/", 1)[-1].lower()
    numbers = re.search(r"(?:^|-)(\d{1,2})-(\d{1,2})-(20\d{2})(?:-|$)", slug)
    text_month = re.search(r"(?:^|-)(" + "|".join(MONTHS) + r")-(\d{1,2})-(20\d{2})(?:-|$)", slug)
    if numbers:
        month, day, year = map(int, numbers.groups())
    elif text_month:
        month, day, year = MONTHS[text_month[1]], int(text_month[2]), int(text_month[3])
    else:
        return ""
    try:
        return date(year, month, day).isoformat()
    except ValueError:
        return ""


class LivePage(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []
        self.published = ""

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        if tag == "a" and values.get("href"):
            self.links.append(values["href"])
        if tag == "meta" and values.get("property", values.get("name")) in {"article:published_time", "dc.date"}:
            self.published = values.get("content", "")[:10]


def byte_range(url, start, end):
    request = Request(url, headers={"User-Agent": "CIS5190-course-project/1.0",
                                    "Range": f"bytes={start}-{end}"})
    with urlopen(request, timeout=35) as response:
        match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
        if not match or int(match[1]) != start or int(match[2]) != min(end, int(match[3]) - 1):
            raise ValueError(f"Invalid byte range from {url}: {response.headers.get('Content-Range')}")
        return response.read(), int(match[3])


def archive_snapshot(crawl):
    """Read only the Common Crawl index blocks covering the publisher's live-blog prefix."""
    base = f"{INDEX_ROOT}/CC-MAIN-{crawl}/indexes"
    locator = base + "/cluster.idx"
    _, size = byte_range(locator, 0, 100)
    low, high = 0, size
    while high - low > 96_000:
        mid = (low + high) // 2
        sample, _ = byte_range(locator, mid, min(size - 1, mid + 3071))
        key = sample.splitlines()[1].split(b" ", 1)[0]
        if key < PREFIX:
            low = mid
        else:
            high = mid
    chunk, _ = byte_range(locator, max(0, low - 30_000), min(size - 1, high + 65_000))
    blocks = [line.split(b"\t") for line in chunk.splitlines()[1:-1]]
    keys = [b[0].split(b" ", 1)[0] for b in blocks]
    first = next(i for i, key in enumerate(keys) if key >= PREFIX)
    past = next(i for i, key in enumerate(keys) if key >= PREFIX[:-1] + b"0")
    rows = {}
    for block in blocks[first - 1:past]:
        _, shard, offset, length = block[:4]
        start = int(offset)
        compressed, _ = byte_range(base + "/" + shard.decode(), start, start + int(length) - 1)
        for line in gzip.decompress(compressed).splitlines():
            key, stamp, data = line.split(b" ", 2)
            if key.startswith(PREFIX):
                rec = json.loads(data)
                if rec.get("status") == "200" and rec.get("mime") == "text/html":
                    url = get_landing_url(rec["url"])
                    if url:
                        s = stamp.decode()
                        day = f"{s[:4]}-{s[4:6]}-{s[6:8]}"
                        rows.setdefault(url, (url, "foxnews", day, "crawl_capture", locator))
    print(f"CC-MAIN-{crawl}: {len(rows)} landing URLs", flush=True)
    return rows


def sitemap_rows(response, origin):
    root = ET.fromstring(response)
    if root.tag.rsplit("}", 1)[-1] != "urlset":
        raise ValueError("Expected a Fox live-blog URL sitemap")
    rows = {}
    entries = root.findall("{*}url")
    for entry in entries:
        url = get_landing_url(entry.findtext("{*}loc", ""))
        if url:
            day = entry.findtext("{*}lastmod", "")[:10]
            rows[url] = (url, "foxnews", day, "sitemap_last_modified", origin)
    return rows, len(entries)


def collect_fox_live():
    response = fetch(LIVE_SITEMAP)
    rows, entry_count = sitemap_rows(response, LIVE_SITEMAP)
    direct_count = len(rows)
    archive_details = {}
    for stamp in WAYBACK_CAPTURES:
        origin = f"https://web.archive.org/web/{stamp}id_/{LIVE_SITEMAP}"
        archived = fetch(origin)
        found, n = sitemap_rows(archived, origin)
        archive_details[stamp] = {"sitemap_entries": n, "sha256": hashlib.sha256(archived).hexdigest()}
        for url, record in found.items():
            rows.setdefault(url, record)
        time.sleep(.5)
    with ThreadPoolExecutor(max_workers=3) as pool:
        for additions in pool.map(archive_snapshot, COMMON_CRAWLS):
            for url, record in additions.items():
                rows.setdefault(url, record)
    for origin in RECENT_SEEDS:
        canonical = get_landing_url(origin)
        parser = LivePage()
        parser.feed(fetch(origin).decode("utf-8"))
        rows[canonical] = (canonical, "foxnews", parser.published,
                           "page_published" if parser.published else "", origin)
        for href in parser.links:
            url = get_landing_url(urljoin(origin, href))
            if url:
                rows.setdefault(url, (url, "foxnews", "", "", origin))
        time.sleep(.5)
    if not rows:
        raise ValueError("No live-blog landing URLs returned by the publisher or its archive")
    RAW.mkdir(parents=True, exist_ok=True)
    destination = RAW / "fox_live.csv"
    temp = destination.with_suffix(".csv.tmp")
    with temp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow((*FIELDS, "url_event_date"))
        writer.writerows((*rows[url], event_date(url)) for url in sorted(rows))
    temp.replace(destination)
    counts = Counter(map(headline, rows))
    dates = sorted(r[2] for r in rows.values() if r[2] and r[3] == "sitemap_last_modified")
    captures = sorted(r[2] for r in rows.values() if r[3] == "crawl_capture")
    metadata = {
        "collected_utc": datetime.now(timezone.utc).isoformat(),
        "sitemap": LIVE_SITEMAP,
        "sitemap_sha256": hashlib.sha256(response).hexdigest(),
        "csv_sha256": hashlib.sha256(destination.read_bytes()).hexdigest(),
        "sitemap_entries": entry_count,
        "archived_sitemaps": archive_details,
        "direct_sitemap_live_urls": direct_count,
        "common_crawl_snapshots": list(COMMON_CRAWLS),
        "unique_live_landing_urls": len(rows),
        "unique_nonempty_normalized_titles": len(counts) - ("" in counts),
        "empty_title_rows": counts.get("", 0),
        "repeated_nonempty_title_groups": sum(n > 1 for title, n in counts.items() if title),
        "last_modified_range": [dates[0], dates[-1]] if dates else [],
        "last_modified_year_counts": dict(sorted(Counter(d[:4] for d in dates).items())),
        "capture_range": [captures[0], captures[-1]] if captures else [],
        "origin_counts": dict(Counter(r[4] for r in rows.values())),
        "date_notes": "Crawl capture and sitemap last-modified dates are distinguished from page publication metadata. url_event_date is filled only for an explicit complete date in the slug.",
    }
    manifest = RAW / "collection_fox_live.json"
    temp = manifest.with_suffix(".json.tmp")
    temp.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    temp.replace(manifest)
    print(json.dumps(metadata, indent=2))


# --------------------------------------------------------------------------------------------------------------------
# fox-sitemap, nbc-sitemap: every link of the XML sitemaps, with its date
# --------------------------------------------------------------------------------------------------------------------
AGENT = "CIS5190-HeadlineCrawler/1.0 (course project)"
FOX_INDEX = "https://www.foxnews.com/sitemap.xml"
NS = "{http://www.sitemaps.org/schemas/sitemap/0.9}"


def fetch_fox_sitemap(url, tries=4):
    for attempt in range(tries):
        try:
            with urlopen(Request(url, headers={"User-Agent": AGENT, "Accept-Encoding": "gzip"}), timeout=60) as r:
                data = r.read()
                return gzip.decompress(data) if r.headers.get("Content-Encoding") == "gzip" else data
        except Exception as e:  # noqa: BLE001
            if attempt == tries - 1:
                raise
            print(f"  retry {attempt + 1} for {url}: {e}")
            time.sleep(5 * (attempt + 1))


def page_number(loc):
    return int(parse_qs(urlsplit(loc).query).get("page", ["1"])[0])


def crawl_fox_sitemap():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", default="", help="range like 1-50; default all article pages in the index")
    ap.add_argument("--delay", type=float, default=1.5, help="seconds between requests")
    args = ap.parse_args()

    robots = RobotFileParser("https://www.foxnews.com/robots.txt")
    robots.read()
    assert robots.can_fetch(AGENT, FOX_INDEX), "robots.txt disallows the sitemap for this agent"

    index = ET.fromstring(fetch_fox_sitemap(FOX_INDEX))
    locs = [e.text.strip() for e in index.iter(NS + "loc")
            if "type=articles&page=" in e.text or e.text.strip().endswith("type=articles")]
    if args.pages:
        lo, hi = map(int, args.pages.split("-"))
        locs = [l for l in locs if lo <= page_number(l) <= hi]
    out_dir = RAW / "pages" / "fox"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"{len(locs)} article sitemap pages")

    for i, loc in enumerate(sorted(locs, key=page_number)):
        path = out_dir / f"articles_{page_number(loc):04d}.csv"
        if path.exists():
            continue
        assert robots.can_fetch(AGENT, loc), loc
        root = ET.fromstring(fetch_fox_sitemap(loc))
        rows = [(u.findtext(NS + "loc", "").strip(), u.findtext(NS + "lastmod", "").strip()) for u in root.iter(NS + "url")]
        tmp = path.with_suffix(".tmp")
        with open(tmp, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows(rows)
        tmp.replace(path)
        print(f"[{i + 1}/{len(locs)}] page {page_number(loc)}: {len(rows)} urls, lastmod {rows[-1][1][:10] if rows else '-'}"
              f"..{rows[0][1][:10] if rows else '-'}")
        time.sleep(args.delay)

    seen = {}
    for path in sorted(out_dir.glob("articles_*.csv")):
        page = int(path.stem.split("_")[1])
        for url, lastmod in csv.reader(open(path, encoding="utf-8")):
            seen.setdefault(url, (lastmod, page))
    with open(RAW / "fox_sitemap_urls.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["url", "lastmod", "sitemap_page"])
        for url, (lastmod, page) in seen.items():
            w.writerow([url, lastmod, page])
    print(f"wrote {len(seen)} unique urls to fox_sitemap_urls.csv")


NBC_SITE = "https://www.nbcnews.com"
NBC_CACHE = RAW / "pages" / "nbc"


def fetch_nbc_sitemap(url, tries=4):
    for attempt in range(tries):
        try:
            with urlopen(Request(url, headers={"User-Agent": AGENT, "Accept-Encoding": "gzip"}), timeout=60) as r:
                data = r.read()
            return gzip.decompress(data) if data[:2] == b"\x1f\x8b" else data
        except Exception as e:  # noqa: BLE001
            if attempt == tries - 1:
                print(f"  giving up on {url}: {e}")
                return None
            print(f"  retry {attempt + 1} for {url}: {e}")
            time.sleep(5 * (attempt + 1))


def local_name(tag):
    return tag.rsplit("}", 1)[-1]


def parse_sitemap(data):
    """Return ('index', [child sitemap urls]) or ('urlset', [(url, lastmod)])."""
    root = ET.fromstring(data)
    kind = local_name(root.tag)
    items = []
    for node in root:
        fields = {local_name(c.tag): (c.text or "").strip() for c in node}
        if fields.get("loc"):
            items.append(fields["loc"] if kind == "sitemapindex" else (fields["loc"], fields.get("lastmod", "")))
    return ("index" if kind == "sitemapindex" else "urlset"), items


def crawl_nbc_sitemap():
    ap = argparse.ArgumentParser()
    ap.add_argument("--delay", type=float, default=1.5, help="seconds between requests")
    ap.add_argument("--max-files", type=int, default=0, help="stop after fetching this many new sitemap files (0 = all)")
    args = ap.parse_args()

    robots_txt = fetch_nbc_sitemap(NBC_SITE + "/robots.txt").decode("utf-8", "replace")
    robots = RobotFileParser()
    robots.parse(robots_txt.splitlines())
    starts = re.findall(r"(?im)^\s*sitemap:\s*(\S+)", robots_txt)
    print("start sitemaps:", starts)
    NBC_CACHE.mkdir(parents=True, exist_ok=True)

    queue, done, fetched, urls = deque(starts), set(), 0, {}
    while queue:
        sm = queue.popleft()
        if sm in done:
            continue
        done.add(sm)
        path = NBC_CACHE / (hashlib.sha1(sm.encode()).hexdigest() + ".xml")
        if path.exists():
            data = path.read_bytes()
        else:
            if not robots.can_fetch(AGENT, sm):
                print("  robots.txt excludes", sm)
                continue
            if args.max_files and fetched >= args.max_files:
                break
            data = fetch_nbc_sitemap(sm)
            fetched += 1
            time.sleep(args.delay)
            if data is None:
                continue
            path.write_bytes(data)
        try:
            kind, items = parse_sitemap(data)
        except ET.ParseError as e:
            print("  not XML:", sm, e)
            continue
        if kind == "index":
            queue.extend(i for i in items if i not in done)
        else:
            for u, lastmod in items:
                urls.setdefault(u, (lastmod, sm))
        print(f"[{len(done)} done, {len(queue)} queued, {fetched} fetched] {kind:6} {len(items):>6}  {sm}")

    with open(RAW / "nbc_sitemap_urls.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["url", "lastmod", "sitemap"])
        for u, (lastmod, sm) in urls.items():
            w.writerow([u, lastmod, sm])
    print(f"wrote {len(urls)} unique urls to nbc_sitemap_urls.csv")


# --------------------------------------------------------------------------------------------------------------------
# merge: every crawl output -> data/scraped_headlines.csv
# --------------------------------------------------------------------------------------------------------------------
csv.field_size_limit(10**8)
# (file in the raw folder, command that writes it, 1 = listing-page crawl)
CRAWLS = (("publisher_urls.csv", "crawl_links.py links", 0),
          ("publisher_formats.csv", "crawl_links.py nbc-formats", 0),
          ("fox_headlines.csv", "crawl_pages.py fox", 1),
          ("nbc_headlines.csv", "crawl_pages.py nbc", 1),
          ("archive_headlines.csv", "an earlier, smaller run of the listing-page crawl", 0),
          ("fox_live.csv", "crawl_links.py fox-live", 0))
OPTIONAL = ("archive_headlines.csv",)  # adds 3 headlines; skipped if the file is not there
# Read only to date a headline and to see whether the other publisher has it too.
DATES = ("fox_sitemap_urls.csv", "nbc_sitemap_urls.csv")


def publisher(url):
    host = re.sub(r"^https?://", "", url.strip().lower()).split("/")[0]
    return 0 if host.endswith("foxnews.com") else 1 if host.endswith("nbcnews.com") else -1


def training_format(url, publisher):
    """Section of a link whose publisher is 0 (Fox) or 1 (NBC): 0 Fox ordinary, 1 Fox sports, 2 Fox live,
    3 NBC ordinary, 4 NBC video, 5 NBC shopping, 6 NBC slideshow, 7 NBC election. The leaderboard's links have no
    section, so it is used only as a training target."""
    path = urlsplit(url).path.lower().strip("/").split("/")[:-1]
    section = path[0] if path else ""
    if publisher == 0:
        if section == "live-news":
            return 2
        return int(section in {"sports", "outkick-sports"})
    if "video" in path or section in {"now", "nightly-news-netcast"}:
        return 4
    if section == "select":
        return 5
    if section == "slideshow":
        return 6
    if any(re.fullmatch(r"(?:19|20)\d{2}-(?:primary-)?elections?", part) for part in path):
        return 7
    return 3


def source(rel, row):
    """Where a link was found: the file it is in, and for the files of `links` and `nbc-formats` the page they
    recorded."""
    seen = row.get("provenance") or ""
    if "notnews/top_news" in seen:
        return "top_news"
    if "feeds.nbcnews.com" in seen:
        return "nbc_rss"
    if rel.endswith("publisher_formats.csv"):
        return "nbc_select_pages"
    if rel.endswith("fox_live.csv"):
        return "fox_live_sitemap"
    if rel.endswith("publisher_urls.csv"):
        return "fox_xml_sitemap"
    return "listing_pages"


def merge(raw, crawls=CRAWLS, dates=DATES):
    """headline -> [url, label (-1: under both publishers), format, latest sitemap month, first, page_title, source],
    in the order the headlines are first met."""
    rows = {}
    for rel, first, training in [(c[0], c[2], True) for c in crawls] + [(rel, 0, False) for rel in dates]:
        if rel in OPTIONAL and not (raw / rel).exists():
            continue
        links = 0
        with open(raw / rel, encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                url = (r.get("url") or "").strip()
                lab, text = publisher(url), headline(url)
                if lab < 0 or not text:
                    continue
                links += 1
                month = (r.get("lastmod") or "")[:7]
                cur = rows.get(text)
                if cur is None:
                    if training:
                        rows[text] = [url, lab, training_format(url, lab), month, first, r.get("page_title") or "",
                                      source(rel, r)]
                    continue
                if cur[1] != lab:
                    cur[1] = -1
                cur[3] = max(cur[3], month)
                cur[4] |= first
                if training and not cur[5]:
                    cur[5] = r.get("page_title") or ""
        print(f"{rel:28} {links:>9,} links, {len(rows):>8,} headlines so far", flush=True)
    return rows


def build_dataset():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, default=RAW, help="folder that holds the crawl outputs")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    rows = merge(args.raw)
    kept = Counter()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["url", "text", "label", "format", "year", "first", "source", "page_title"])
        for text, (url, lab, fmt, month, first, title, found) in rows.items():
            if lab < 0:
                kept["dropped: under both publishers"] += 1
                continue
            year = int(month[:4]) if month[:4].isdigit() else 0
            w.writerow([url, text, lab, fmt, year, first, found, title])
            kept["rows"] += 1
            kept["Fox" if lab == 0 else "NBC"] += 1
            kept["in the listing-page crawl"] += first
            kept["with a listing headline"] += bool(title)
            kept["dated before 2023"] += 0 < year < 2023
            kept[f"source {found}"] += 1
            kept[f"source {found}, not in the listing-page crawl"] += 1 - first
    print(dict(kept))
    print("wrote", args.out)


# --------------------------------------------------------------------------------------------------------------------
# split: data/url_train.csv -> data/course.csv
# --------------------------------------------------------------------------------------------------------------------
SEED = 5190
MONTH = re.compile(r"\b(january|february|march|april|may|june|july|august|september|october|november|december)\b")


def label_from_url(url):
    host = (urlsplit(url).hostname or "").removeprefix("www.")
    return {"foxnews.com": 0, "nbcnews.com": 1}[host]


def signature(text):
    words = MONTH.sub("@month", text).split()
    return set(zip(words, words[1:]))


class StoryIndex:
    """Identify exact matches or titles with at least 70% bigram Jaccard overlap."""

    def __init__(self):
        self.by_text = {}
        self.by_pair = defaultdict(list)
        self.signatures = []

    def matches(self, text):
        pairs = signature(text)
        matches = set()
        if text in self.by_text:
            matches.add(self.by_text[text])
        counts = Counter(i for p in pairs for i in self.by_pair.get(p, ()))
        for i, common in counts.items():
            other = self.signatures[i]
            if common >= 2 and common / (len(pairs) + len(other) - common) >= 0.70:
                matches.add(i)
        return matches

    def add(self, text):
        i = len(self.signatures)
        pairs = signature(text)
        self.signatures.append(pairs)
        self.by_text[text] = i
        for pair in pairs:
            self.by_pair[pair].append(i)


def split_course():
    with (DATA / "url_train.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = {}
        for row in csv.DictReader(stream):
            url = row["url"]
            text, label = headline(url), label_from_url(url)
            if text in rows and rows[text]["label"] != label:
                raise ValueError(f"Conflicting course labels for {text!r}")
            rows[text] = dict(url=url, text=text, label=label)
    items = list(rows.values())
    story = StoryIndex()
    parents = list(range(len(items)))

    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    for i, row in enumerate(items):
        for j in story.matches(row["text"]):
            parents[root(j)] = i
        story.add(row["text"])
    groups = defaultdict(list)
    for i, row in enumerate(items):
        groups[root(i)].append(row)
    rng = random.Random(SEED)
    counts = {s: Counter() for s in ["train", "dev", "test"]}
    totals = Counter(row["label"] for row in items)
    fractions = {"train": .65, "dev": .15, "test": .20}
    ordered = list(groups.values())
    rng.shuffle(ordered)
    for group in sorted(ordered, key=len, reverse=True):
        label = group[0]["label"]
        split = min(fractions, key=lambda s: counts[s][label] / (fractions[s] * totals[label]))
        for row in group:
            row["split"] = split
            counts[split][row["label"]] += 1
    for row in items:
        row["format"] = training_format(row["url"], row["label"])
    with (DATA / "course.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["url", "text", "label", "split", "format"])
        writer.writeheader()
        writer.writerows(items)
    print(sorted(Counter((r["split"], r["label"]) for r in items).items()))


# --------------------------------------------------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------------------------------------------------
COMMANDS = {"links": collect_links, "nbc-formats": collect_nbc_formats, "fox-live": collect_fox_live,
            "fox-sitemap": crawl_fox_sitemap, "nbc-sitemap": crawl_nbc_sitemap, "merge": build_dataset,
            "split": split_course}
NO_OPTIONS = ("links", "nbc-formats", "fox-live")  # these start crawling at once

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        sys.exit(f"usage: python {Path(__file__).name} {{{' | '.join(COMMANDS)}}} [options]")
    command = sys.argv.pop(1)
    if command in NO_OPTIONS and len(sys.argv) > 1:
        sys.exit(f"{command} takes no options")
    sys.argv[0] += " " + command
    COMMANDS[command]()
