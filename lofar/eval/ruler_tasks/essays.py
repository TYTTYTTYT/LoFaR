"""PaulGrahamEssays.json, the essay haystack of RULER and of the 4-needle task, built from pinned sources.

The sources file (data/ruler/essay_sources.tsv) has one line per essay, in build order, with four tab-separated fields: file name,
kind, URL, sha256 of the essay text (UTF-8).  The kinds are

    repo   a text file of a GitHub repository at a fixed commit (raw.githubusercontent.com)
    html   a paulgraham.com page as stored by the Wayback Machine at a fixed timestamp; the "id_" form of the URL returns the
           archived response as it was, without banner or rewritten links

Pages are converted to text the way RULER's download_paulgraham_essay.py does it (BeautifulSoup, the first <font> element,
html2text).  The essay texts are concatenated in the order of the sources file and written as {"text": ...}.  The sha256 of every
essay text and of the written file are checked.

    python -m lofar.eval.ruler_tasks.essays PaulGrahamEssays.json [--sources essay_sources.tsv] [--cache raw_cache]

The hashes were made with html2text 2025.4.15 and beautifulsoup4 4.15.0 (requirements.txt).
"""
import argparse
import email.utils
import gzip
import hashlib
import http.client
import json
import os
import platform
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

import bs4
import html2text

SOURCES = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))), "data", "ruler", "essay_sources.tsv")
# sha256 of the file that json.dump({"text": text}, f) writes
EXPECTED_SHA256 = "84182e903f902f119881e3a227394011fb95aff40f1baa79e496c2e3bca0f7fa"

USER_AGENT = "Mozilla/5.0 (compatible; python-urllib)"
ARCHIVE_HOST = "web.archive.org"
ARCHIVE_PAUSE = 4.0        # seconds between two requests to the Wayback Machine
TRIES = 8                  # per URL
FIRST_WAIT = 15.0          # seconds before the second try; doubles up to MAX_WAIT
MAX_WAIT = 300.0
TIMEOUT = 120

_last_archive_request = [0.0]


def _log(message):
    print(message, flush=True)


def read_sources(sources_tsv):
    """[(name, kind, url, sha256)] in build order."""
    sources = []
    with open(sources_tsv, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            line = line.rstrip("\n")
            if not line or line.startswith("#"):
                continue
            fields = line.split("\t")
            if len(fields) != 4 or fields[1] not in ("repo", "html"):
                raise ValueError(f"{sources_tsv} line {n}: expected name, kind (repo or html), URL, sha256")
            sources.append(tuple(fields))
    return sources


class _OtherSnapshot(Exception):
    """The Wayback Machine answered with the snapshot of another time."""


def _memento_time(headers):
    """Time of the snapshot served (14 digits, UTC) from the Memento-Datetime header, or None."""
    value = headers.get("Memento-Datetime")
    try:
        return email.utils.parsedate_to_datetime(value).strftime("%Y%m%d%H%M%S")
    except (TypeError, ValueError):
        return None


def _request(url):
    """One GET.  Returns the body, uncompressed when the server sent it as gzip."""
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
        body = r.read()
        if r.headers.get("Content-Encoding", "").lower() == "gzip":
            body = gzip.decompress(body)
        final_url = r.geturl()
        served = _memento_time(r.headers)
    # The Wayback Machine can answer with the snapshot nearest to the timestamp asked for: always
    # when there is none of that time (by a redirect), now and then also when there is one.  The
    # time of the snapshot served is in the final URL and in the Memento-Datetime header.
    m = re.match(r"https?://web\.archive\.org/web/(\d{14})id_/", url)
    if m and ("/web/" + m.group(1) not in final_url or served not in (None, m.group(1))):
        raise _OtherSnapshot(f"snapshot {served or final_url} instead of {m.group(1)}")
    return body


def fetch(url, cache_dir=None, pause=ARCHIVE_PAUSE, log=_log):
    """Body of url.  With cache_dir, the body is read from there when present and stored there after
    a download.  Requests to the Wayback Machine are made one at a time, at least pause seconds apart.
    HTTP 429 / 5xx, network errors and answers with another snapshot than the one asked for are
    tried again after a wait that doubles each time."""
    path = None
    if cache_dir is not None:
        os.makedirs(cache_dir, exist_ok=True)
        path = os.path.join(cache_dir, urllib.parse.quote(url, safe=""))
        if os.path.exists(path):
            with open(path, "rb") as f:
                return f.read()
    archive = urllib.parse.urlsplit(url).netloc == ARCHIVE_HOST
    wait = FIRST_WAIT
    for attempt in range(1, TRIES + 1):
        if archive:
            since = time.monotonic() - _last_archive_request[0]
            if since < pause:
                time.sleep(pause - since)
        try:
            body = _request(url)
            break
        except urllib.error.HTTPError as e:
            if e.code != 429 and e.code < 500:
                raise RuntimeError(f"HTTP {e.code} for {url}") from e
            reason = f"HTTP {e.code}"
            retry_after = e.headers.get("Retry-After", "") if e.headers else ""
            if retry_after.isdigit():
                wait = max(wait, min(float(retry_after), MAX_WAIT))
        except (OSError, http.client.HTTPException) as e:     # timeouts, dropped connections, short bodies
            reason = f"{type(e).__name__}: {e}"
        except _OtherSnapshot as e:
            reason = str(e)
        finally:
            if archive:
                _last_archive_request[0] = time.monotonic()
        if attempt == TRIES:
            raise RuntimeError(f"download failed after {TRIES} tries: {url} ({reason})")
        log(f"  {reason} for {url}; next try in {wait:.0f} s")
        time.sleep(wait)
        wait = min(2 * wait, MAX_WAIT)
    if path is not None:
        tmp = path + ".part"
        with open(tmp, "wb") as f:
            f.write(body)
        os.replace(tmp, path)
    return body


def _universal_newlines(text):
    # The original build wrote every essay to a file and read it back in text mode, which turns
    # "\r\n" and "\r" into "\n".
    return text.replace("\r\n", "\n").replace("\r", "\n")


def repo_to_text(raw):
    return _universal_newlines(raw.decode("utf-8"))


def html_to_text(raw):
    # RULER's script decodes the page with the "unicode_escape" codec: Latin-1 plus backslash escapes.
    # The only backslashes of the listed pages are three "\." in a script of the page footer, which
    # is no escape and stays as it is, so the codec gives the same text as Latin-1, but with a
    # deprecation warning.  (The pages are ASCII apart from a few Windows-1252 bytes in 17 of them.)
    content = raw.decode("latin-1")
    # The reference file was made with a Python whose html.parser reads <xmp> as an ordinary element.
    # CPython 3.9.25, 3.10.20, 3.11.15, 3.12.13, 3.13.10, 3.14.1 and later (and patched system
    # Pythons) read its content as raw text instead: no tags and no character references in it.
    # Renaming the element to one that no parser knows gives the older reading on every Python.
    content = re.sub(r"(?i)<(/?)xmp\b", r"<\1xmp_", content)
    soup = bs4.BeautifulSoup(content, "html.parser")
    # the settings of RULER's script (reference_links is not an option of html2text; it has no effect)
    converter = html2text.HTML2Text()
    converter.ignore_images = True
    converter.ignore_tables = True
    converter.escape_all = True
    converter.reference_links = False
    converter.mark_code = False
    return _universal_newlines(converter.handle(str(soup.find("font"))))


def _versions():
    return (f"python {platform.python_version()}, html2text {'.'.join(map(str, html2text.__version__))}, "
            f"beautifulsoup4 {bs4.__version__}")


def build(out_path, sources_tsv, cache_dir=None, pause=ARCHIVE_PAUSE, log=_log):
    """Download (or read from cache_dir), convert, check and write the essays file.

    out_path is written only when the sha256 of every essay text and of the whole file are the
    expected ones; otherwise RuntimeError is raised and out_path is left untouched."""
    sources = read_sources(sources_tsv)
    log(f"{len(sources)} sources; {_versions()}")
    t0 = time.time()
    texts, wrong = [], []
    for k, (name, kind, url, expected) in enumerate(sources, 1):
        raw = fetch(url, cache_dir, pause, log)
        text = repo_to_text(raw) if kind == "repo" else html_to_text(raw)
        got = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if got != expected:
            wrong.append(f"{name}: sha256 {got}, expected {expected} ({url})")
        texts.append(text)
        if k % 20 == 0 or k == len(sources):
            log(f"  {k}/{len(sources)} sources, {time.time() - t0:.0f} s")
    if wrong:
        raise RuntimeError(
            f"{len(wrong)} of {len(sources)} essay texts differ from the sources file:\n  "
            + "\n  ".join(wrong)
            + f"\nThis run: {_versions()}.  The hashes were made with html2text 2025.4.15 and "
              "beautifulsoup4 4.15.0.  With these versions, delete the cached responses of the essays "
              "listed and run again.")
    tmp = out_path + ".part"
    with open(tmp, "w") as f:
        json.dump({"text": "".join(texts)}, f)
    with open(tmp, "rb") as f:
        got = hashlib.sha256(f.read()).hexdigest()
    if got != EXPECTED_SHA256:
        os.remove(tmp)
        raise RuntimeError(f"every essay text is right but the file has sha256 {got}, expected "
                           f"{EXPECTED_SHA256}: the sources file does not list the essays of the "
                           "reference file in its order")
    os.replace(tmp, out_path)
    log(f"wrote {out_path}: sha256 {got} (as expected), {time.time() - t0:.0f} s")
    return got


def main(argv=None):
    ap = argparse.ArgumentParser(description="Rebuild PaulGrahamEssays.json from pinned sources.")
    ap.add_argument("out", help="path of the JSON file to write")
    ap.add_argument("--sources", default=SOURCES, help="sources file (default: data/ruler/essay_sources.tsv of the repository)")
    ap.add_argument("--cache", default=None, help="directory that keeps the downloaded responses")
    ap.add_argument("--pause", type=float, default=ARCHIVE_PAUSE,
                    help="seconds between two requests to the Wayback Machine (default: %(default)s)")
    args = ap.parse_args(argv)
    try:
        build(args.out, args.sources, args.cache, args.pause)
    except RuntimeError as e:
        sys.exit(f"error: {e}")


if __name__ == "__main__":
    main()
