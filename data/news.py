"""Text that Qwen3 cannot have read: Wikinews articles written after it came out (April 2025).

    python3 data/news.py          fetch the revisions listed in news.json again, and write news_zh.txt and news_en.txt
    python3 data/news.py --list   choose the articles again (Wikinews has been closed since May 2026)

The text of Wikinews is under CC BY 4.0, see SOURCE.md. Only paragraphs are kept: no headings, lists or sources.
"""

import html
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
SINCE = "2025-06-01T00:00:00Z"
PUBLISHED = {"zh": "Category:已发布", "en": "Category:Published"}
ENOUGH = {"zh": 36_000, "en": 90_000}  # characters
SKIP = re.compile("頭條|头条|天氣|新聞|新闻|Wikinews|interview|專訪|采访")  # lists of headlines, and news about Wikinews


def ask(language, **question):
    question |= {"format": "json", "formatversion": "2"}
    # Fifty Chinese titles are too long for an address, so the question goes into the body.
    request = urllib.request.Request(f"https://{language}.wikinews.org/w/api.php",
                                     data=urllib.parse.urlencode(question).encode(),
                                     headers={"User-Agent": "nano-tensa-data/1.0"})
    while True:
        time.sleep(2)
        try:
            with urllib.request.urlopen(request) as answer:
                return json.load(answer)
        except urllib.error.HTTPError as error:
            if error.code != 429:
                raise
            time.sleep(int(error.headers.get("Retry-After") or 30))  # asked to slow down


def newest(language, titles):
    """The newest source of up to 50 pages: {revision: (title, source, whether it was published)}."""
    more = {"rvprop": "ids|content", "rvslots": "main", "prop": "revisions|categories", "cllimit": "max"}
    found = {}
    for page in ask(language, action="query", **more, titles="|".join(titles))["query"].get("pages", []):
        named = {category["title"] for category in page.get("categories", [])}
        for revision in page.get("revisions", []):
            text = revision["slots"]["main"]["content"]
            found[revision["revid"]] = (page["title"], text, PUBLISHED[language] in named)
    return found


def size(text):
    """About how many characters the paragraphs of a page have, from its source."""
    text = re.sub(r"(?s)<ref.*?</ref>|\{\{[^{}]*\}\}|\[\[[^\[\]]*:[^\[\]]*\]\]", "", text)
    return sum(len(line) for line in text.split("\n") if line[:1] not in "=*#|:;!{}<")


def paragraphs(language, revision):
    page = ask(language, action="parse", oldid=revision, prop="text")["parse"]["text"]
    page = re.sub(r"(?s)<(style|script|table|sup|figure)\b.*?</\1>", "", page)
    shortest = 30 if language == "zh" else 80
    found = []
    for paragraph in re.findall(r"(?s)<p\b[^>]*>(.*?)</p>", page):
        text = html.unescape(re.sub(r"<[^>]+>", "", paragraph))
        found.append(re.sub(r"\s+", " ", text).strip())
    return [text for text in found if len(text) >= shortest]


def choose(language):
    created, more = {}, {}
    while True:
        page = ask(language, action="query", list="logevents", leaction="create/create", lenamespace="0", ledir="newer",
                   lestart=SINCE, lelimit="500", leprop="title|timestamp", **more)
        for event in page["query"]["logevents"]:
            if not SKIP.search(event.get("title", "頭條")):
                created[event["title"]] = event["timestamp"][:10]
        more = page.get("continue")
        if not more:
            break
    # The newest first: the further away from the model, the better.
    titles, chosen, characters = sorted(created, key=lambda title: (created[title], title), reverse=True), [], 0
    for at in range(0, len(titles), 50):
        for revision, (title, text, published) in newest(language, titles[at:at + 50]).items():
            if published and size(text) >= 300 and characters < ENOUGH[language]:
                characters += size(text)
                chosen.append({"title": title, "written": created[title], "revision": revision})
        if characters >= ENOUGH[language]:
            break
    return chosen


if __name__ == "__main__":
    listed = HERE / "news.json"
    if "--list" in sys.argv:
        chosen = {language: choose(language) for language in PUBLISHED}
        rows = [f' "{language}": [\n' + ",\n".join("  " + json.dumps(a, ensure_ascii=False) for a in articles) + "\n ]"
                for language, articles in chosen.items()]
        listed.write_text("{\n" + ",\n".join(rows) + "\n}\n", encoding="utf8")
    for language, articles in json.loads(listed.read_text(encoding="utf8")).items():
        # One article a line, its paragraphs one after the other.
        lines = [" ".join(paragraphs(language, article["revision"])) for article in articles]
        assert all(lines), "an article came back empty"
        (HERE / f"news_{language}.txt").write_text("\n".join(lines) + "\n", encoding="utf8")
        print(language, len(lines), "articles,", sum(map(len, lines)), "characters")
