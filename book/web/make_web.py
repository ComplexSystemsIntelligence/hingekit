# ruff: noqa: E501
"""Build the web edition of the book from the LaTeX source.

The chapters are converted with tex4ht exactly as for the EPUB edition (see
book/epub/make_epub.py: same staging, same e-book preamble, MathML formulas,
SVG algorithm boxes and TikZ figures, PNG figures of the example scripts).
The pages are then laid out as a reading site in the look of the hingekit
documentation: one page per chapter, the table of contents on the left, the
sections of the chapter on the right, previous/next links, and next to every
figure of an example script a link that opens the script as a notebook in
Google Colab.

Requirements: as for the EPUB (book/figures, cover/cover.pdf, tex4ht, biber,
dvisvgm, poppler-utils) plus beautifulsoup4.

Usage: python book/web/make_web.py  ->  book/_build_web/site/ (served as /book/)
"""

from __future__ import annotations

import html
import json
import pathlib
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

from bs4 import BeautifulSoup

HERE = pathlib.Path(__file__).resolve().parent
BOOK = HERE.parent
sys.path.insert(0, str(BOOK / "epub"))
import make_epub as ep  # noqa: E402

STAGE = BOOK / "_build_web"
SITE = STAGE / "site"
REPO = "ComplexSystemsIntelligence/hingekit"
COLAB = f"https://colab.research.google.com/github/{REPO}/blob/gh-pages/notebooks/auto_examples"
XREF = json.loads((BOOK / "crossref.json").read_text(encoding="utf-8"))
TITLE = "Hinging Hyperplanes in Python"
SUBTITLE = "The hingekit toolbox"


# --------------------------------------------------------------------------- build
def stage() -> None:
    if STAGE.exists():
        shutil.rmtree(STAGE)
    STAGE.mkdir()
    for name in ["chapters", "tables", "bib", "cover"]:
        if (BOOK / name).exists():
            shutil.copytree(BOOK / name, STAGE / name)
    shutil.copy(BOOK / "references.bib", STAGE)
    for extra in ["numbers.tex", "benchmark_rmse.tex", "benchmark_time.tex", "api_appendix.tex",
                  "api_reference.tex"]:
        shutil.copy(BOOK / extra, STAGE)
    shutil.copytree(BOOK / "worked", STAGE / "worked")
    for tex in (STAGE / "worked").glob("*.tex"):
        tex.write_text(ep.tex4ht_safe(tex.read_text()))
    for tex in (STAGE / "chapters").glob("*.tex"):
        tex.write_text(ep.tex4ht_safe(tex.read_text()))
    (STAGE / "preamble_epub.tex").write_text(ep.make_preamble())
    main = ep.make_main().replace("This EPUB edition", "This web edition")
    (STAGE / "main_web.tex").write_text(main)
    (STAGE / "main_web.mk4").write_text((BOOK / "epub" / "main_epub.mk4").read_text())
    cfg = (BOOK / "epub" / "epub.cfg").read_text()
    cfg = "\n".join(line for line in cfg.splitlines() if "CoverMetadata" not in line and "AddCss" not in line)
    (STAGE / "web.cfg").write_text(cfg.replace(r"\Preamble{xhtml,mathml}", r"\Preamble{xhtml,mathml,html5,2}"))
    ep.STAGE = STAGE  # figure_png writes into the stage of the module
    with ThreadPoolExecutor(2) as ex:
        list(ex.map(ep.figure_png, sorted((BOOK / "figures").rglob("*.pdf"))))
    subprocess.run(["pdftocairo", "-png", "-f", "1", "-l", "1", "-scale-to-x", "520", "-scale-to-y", "-1",
                    "-singlefile", str(BOOK / "cover" / "cover.pdf"), str(STAGE / "cover")], check=True)
    res = subprocess.run(["make4ht", "-c", "web.cfg", "-e", "main_web.mk4", "main_web.tex"], cwd=STAGE)
    if res.returncode != 0:  # undefined citations of the first pass count as "errors" for make4ht
        if not (STAGE / "main_web.html").exists():
            raise SystemExit(f"make4ht failed with exit status {res.returncode}")
        print(f"warning: make4ht exited with status {res.returncode}; using its output")


# --------------------------------------------------------------------------- layout
def slug(text: str) -> str:
    text = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return "-".join(text.split("-")[:5])


def page_list() -> list[dict]:
    """Pages in reading order with their new file names and titles."""
    n_ch = len(list(STAGE.glob("main_webch*.html")))
    n_ap = len(list(STAGE.glob("main_webap*.html")))
    order = ["main_webli1.html"] + [f"main_webch{i}.html" for i in range(1, n_ch + 1)] + \
        [f"main_webap{i}.html" for i in range(1, n_ap + 1)] + ["main_webli2.html"]
    pages = []
    for old in order:
        soup = BeautifulSoup((STAGE / old).read_text(encoding="utf-8"), "lxml")
        head = soup.find(["h2"], class_=re.compile("chapterHead|likechapterHead|appendixHead"))
        mark = head.find("span", class_="titlemark") if head else None
        number = ""
        if mark:
            number = mark.get_text(" ", strip=True).replace("Chapter", "").replace("Appendix", "").strip()
            mark.extract()
        title = head.get_text(" ", strip=True) if head else old
        name = f"{number.lower()}-{slug(title)}.html" if number else f"{slug(title)}.html"
        if number.isdigit():
            name = f"{int(number):02d}-{slug(title)}.html"
        pages.append({"old": old, "new": name, "number": number, "title": title})
    return pages


def nav_html(pages: list[dict], current: str | None) -> str:
    items = []
    for p in pages:
        num = f"<span class='num'>{p['number']}</span>" if p["number"] else "<span class='num'></span>"
        cls = " class='current'" if p["new"] == current else ""
        items.append(f"<li{cls}><a href='{p['new']}'>{num}{html.escape(p['title'])}</a></li>")
    return "<nav class='toc' aria-label='Contents'><p class='toc-title'>Contents</p><ol>" + "".join(items) + \
        "</ol></nav>"


def header_html() -> str:
    return (
        "<header class='topbar'><a class='brand' href='index.html'><img src='logo.svg' alt='' width='34' "
        f"height='34' /><span><b>{TITLE}</b><small>{SUBTITLE}</small></span></a>"
        "<nav class='toplinks'><a href='../'>Documentation</a><a href='../auto_examples/index.html'>Examples</a>"
        "<a href='../hingekit-book.pdf'>PDF</a><a href='../hingekit-book.epub'>EPUB</a>"
        f"<a href='https://github.com/{REPO}'>GitHub</a>"
        "<a class='hub' href='https://complexsystemsintelligence.github.io/#textbooks'>All textbooks</a></nav></header>")


FOOTER = ("<footer class='foot'>© 2026 Tamás Kenesei, János Abonyi · "
          "licensed under "
          "<a href='https://creativecommons.org/licenses/by/4.0/'>CC BY 4.0</a> · "
          "web edition of the book, generated from the same LaTeX source as the "
          "<a href='../hingekit-book.pdf'>PDF</a> · software: "
          f"<a href='https://github.com/{REPO}'>hingekit</a> (MIT) · "
          "<code>pip install hingekit</code></footer>")


BASE = "https://complexsystemsintelligence.github.io/hingekit/book/"
DESCRIPTION = ("Open-access book on hinging hyperplanes in Python with the hingekit toolbox: "
               "identification of hinges, trees, sums, convex and adaptive piecewise-linear models, prior "
               "knowledge as constraints, exact analysis of linear regions, fuzzy rule bases, dynamic models, "
               "model predictive control, and deployment, with runnable examples.")

# Bibliographic metadata of the book (Google Scholar inclusion guidelines: citation_* tags on the
# landing page, https://scholar.google.com/intl/en/scholar/inclusion.html; schema.org Book for search).
SCHOLAR_META = f"""<meta name="citation_title" content="{TITLE}: {SUBTITLE}" />
<meta name="citation_author" content="Kenesei, Tamás" />
<meta name="citation_author_institution" content="University of Pannonia, Veszprém, Hungary" />
<meta name="citation_author" content="Abonyi, János" />
<meta name="citation_author_institution" content="University of Pannonia, Veszprém, Hungary" />
<meta name="citation_author_orcid" content="0000-0001-8593-1493" />
<meta name="citation_publication_date" content="2026/12/12" />
<meta name="citation_publisher" content="University of Pannonia, Complex Systems Intelligence" />
<meta name="citation_language" content="en" />
<meta name="citation_pdf_url" content="https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf" />
<meta name="citation_doi" content="10.5281/zenodo.25146451" />
<meta name="citation_abstract_html_url" content="{BASE}" />
<meta name="citation_keywords" content="hinging hyperplanes; piecewise linear models; ReLU; regression tree; interpretability; fuzzy rule base; system identification; model predictive control; Python" />
<meta name="DC.rights" content="CC BY 4.0" />
<script type="application/ld+json">
{{"@context": "https://schema.org", "@type": "Book", "name": "{TITLE}", "alternativeHeadline": "{SUBTITLE}",
 "author": [{{"@type": "Person", "name": "Tamás Kenesei",
   "affiliation": {{"@type": "CollegeOrUniversity", "name": "University of Pannonia"}}}},
   {{"@type": "Person", "name": "János Abonyi", "sameAs": "https://orcid.org/0000-0001-8593-1493",
   "affiliation": {{"@type": "CollegeOrUniversity", "name": "University of Pannonia"}}}}],
 "datePublished": "2026-12-12", "inLanguage": "en", "bookFormat": "https://schema.org/EBook", "numberOfPages": 62,
 "isAccessibleForFree": true, "license": "https://creativecommons.org/licenses/by/4.0/",
 "url": "{BASE}",
 "publisher": {{"@type": "Organization", "name": "University of Pannonia, Complex Systems Intelligence"}},
 "description": "{DESCRIPTION}",
 "encoding": [{{"@type": "MediaObject", "encodingFormat": "application/pdf", "contentUrl": "https://complexsystemsintelligence.github.io/hingekit/hingekit-book.pdf"}},
   {{"@type": "MediaObject", "encodingFormat": "application/epub+zip", "contentUrl": "https://complexsystemsintelligence.github.io/hingekit/hingekit-book.epub"}}]}}
</script>
"""


def wrap(title: str, body: str, left: str, right: str, extra_class: str = "", page: str = "index.html",
         head_extra: str = "") -> str:
    canonical = BASE if page == "index.html" else BASE + page
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>{html.escape(title)} · {TITLE}</title>
<meta name="description" content="{html.escape(DESCRIPTION)}" />
<meta name="author" content="Tamás Kenesei, János Abonyi" />
<link rel="canonical" href="{canonical}" />
<meta property="og:title" content="{html.escape(title)} · {TITLE}" />
<meta property="og:type" content="book" />
<meta property="og:url" content="{canonical}" />
<meta property="og:image" content="{BASE}cover.png" />
<meta property="og:description" content="{html.escape(DESCRIPTION)}" />
{head_extra}<link rel="icon" href="../_static/favicon.png" />
<link rel="stylesheet" href="main_web.css" />
<link rel="stylesheet" href="web.css" />
</head>
<body class="{extra_class}">
{header_html()}
<div class="layout">
<aside class="left">{left}</aside>
<main class="content">
{body}
</main>
<aside class="right">{right}</aside>
</div>
{FOOTER}
</body>
</html>
"""


def worked_links(soup: BeautifulSoup, number: str) -> None:
    """Anchor the worked example of a chapter and link it to its gallery page and notebook."""
    if not number.isdigit():
        return
    scripts = sorted((BOOK.parent / "examples" / "book").glob(f"ch{int(number):02d}_*.py"))
    for head in soup.find_all("h3", class_=re.compile("sectionHead")):
        if "Worked example" not in head.get_text(" ", strip=True) or not scripts:
            continue
        head["id"] = "worked-example"
        stem = scripts[0].stem
        box = soup.new_tag("p", attrs={"class": "runbox"})
        box.append(BeautifulSoup(
            f"<a class='colab' href='{COLAB}/book/{stem}.ipynb'>Open in Colab</a>"
            f"<a href='../auto_examples/book/{stem}.html'>This example in the gallery, with its notebook and "
            f"script: <code>{stem}.py</code></a>", "html.parser"))
        head.insert_after(box)


def _api_anchor(soup: BeautifulSoup, name: str, text: str):
    entry = XREF[name]
    link = soup.new_tag("a", attrs={"class": "api", "href": "../" + entry["api"].split("/hingekit/", 1)[1],
                                    "title": f"{entry['module']}.{name} in the API reference"})
    link.string = text
    return link


CALL_RE = re.compile(r"\b((?:hk|hingekit|plotting|constraints|analysis|interpret|processes|datasets)\.)([A-Za-z_]\w*)")


def api_links(soup: BeautifulSoup) -> None:
    """Link the names of the package, in the text and in the listings, to the API reference."""
    for span in soup.find_all("span", class_=re.compile(r"^ec-lmt[tk]")):
        if span.find_parent(["a", "h2", "h3", "h4"]) or span.find("span"):
            continue
        text = span.get_text()
        bare = text.strip().removeprefix("hk.")
        if bare in XREF:
            before = span.find_previous(string=True)
            in_listing = span.find_parent(class_=re.compile("lstlisting")) is not None
            if not in_listing or (before is not None and str(before).rstrip().endswith(".")):
                span.wrap(_api_anchor(soup, bare, ""))
            continue
        if not CALL_RE.search(text):
            continue
        pieces, last = [], 0
        for match in CALL_RE.finditer(text):
            if match.group(2) not in XREF:
                continue
            pieces += [text[last:match.start(2)], _api_anchor(soup, match.group(2), match.group(2))]
            last = match.end(2)
        if pieces:
            span.clear()
            for piece in [*pieces, text[last:]]:
                span.append(piece)


def tidy(soup: BeautifulSoup) -> None:
    for div in soup.find_all("div", class_="crosslinks"):
        div.decompose()
    for img in soup.find_all("img"):
        if img.get("src", "").startswith("figures/"):
            for attr in ("width", "height"):
                img.attrs.pop(attr, None)
            img["class"] = "exfig"
            fig = img.find_parent("figure")
            cap = fig.find("span", class_="id") if fig else None
            img["alt"] = cap.get_text(strip=True).rstrip(".") if cap else ""
        elif img.get("src", "").endswith(".svg") and "algobox" not in img.get("class", []):
            fig = img.find_parent("figure")
            cap = fig.find("span", class_="id") if fig else None
            img["alt"] = cap.get_text(strip=True).rstrip(".") if cap else "Diagram"


def build_site() -> None:
    if SITE.exists():
        shutil.rmtree(SITE)
    SITE.mkdir()
    pages = page_list()
    rename = {p["old"]: p["new"] for p in pages}
    rename["main_web.html"] = "index.html"
    href_re = re.compile(r"\b(main_web(?:ch\d+|ap\d+|li\d+)?\.html)")

    for i, p in enumerate(pages):
        text = (STAGE / p["old"]).read_text(encoding="utf-8")
        text = href_re.sub(lambda m: rename.get(m.group(1), m.group(1)), text)
        text = ep.html_fixes(text)
        soup = BeautifulSoup(text, "lxml")
        tidy(soup)
        worked_links(soup, p["number"])
        api_links(soup)
        body = soup.body
        sections = []
        for h in body.find_all("h3", class_=re.compile("sectionHead|likesectionHead")):
            anchor = h.find("a", id=True)
            if anchor:
                sections.append(f"<li><a href='#{anchor['id']}'>{html.escape(h.get_text(' ', strip=True))}</a></li>")
        right = ("<nav class='onpage' aria-label='On this page'><p class='toc-title'>On this page</p><ul>"
                 + "".join(sections) + "</ul></nav>") if sections else ""
        prev_p = pages[i - 1] if i > 0 else None
        next_p = pages[i + 1] if i + 1 < len(pages) else None
        pager = "<nav class='pager'>"
        pager += (f"<a class='prev' href='{prev_p['new']}'><small>Previous</small>{html.escape(prev_p['title'])}</a>"
                  if prev_p else "<a class='prev' href='index.html'><small>Previous</small>Title page</a>")
        pager += (f"<a class='next' href='{next_p['new']}'><small>Next</small>{html.escape(next_p['title'])}</a>"
                  if next_p else "<span></span>")
        pager += "</nav>"
        content = body.decode_contents() + pager
        title = f"{p['number']} {p['title']}".strip()
        (SITE / p["new"]).write_text(wrap(title, content, nav_html(pages, p["new"]), right, page=p["new"]),
                                     encoding="utf-8")

    # title page with the cover, the links and the full table of contents
    front = BeautifulSoup(ep.html_fixes((STAGE / "main_web.html").read_text(encoding="utf-8")), "lxml")
    imprint = ""
    for p in front.body.find_all("p"):
        t = p.get_text(" ", strip=True)
        if t.startswith(("©", "Software:", "The research", "This web edition")):
            imprint += str(p)
    toc_items = []
    for p in pages:
        num = f"<span class='num'>{p['number']}</span>" if p["number"] else "<span class='num'></span>"
        toc_items.append(f"<li><a href='{p['new']}'>{num}{html.escape(p['title'])}</a></li>")
    index = f"""<section class="hero">
<img class="cover" src="cover.png" alt="Cover of {TITLE}" width="260" />
<div>
<p class="kicker">Open book · version 1.0 · December 2026</p>
<h1>{TITLE}</h1>
<p class="sub">{SUBTITLE}</p>
<p class="author">Tamás Kenesei · János Abonyi<br />University of Pannonia, Veszprém</p>
<p class="lead">A hinge is the maximum of two hyperplanes: two linear models and the line along which one
takes over from the other. It is the smallest nonlinear model that is still made of linear ones, and, under the
name of the rectified linear unit, the building block of today's neural networks. This book follows hinge models
through their life: how one hinge is found, how hinges are combined into trees, sums, convex and adaptive models
and classifiers, how prior knowledge is built in as exact constraints, how a fitted model is analysed region by
region and read as fuzzy rules, how it models and controls a dynamic process, and what it takes to keep it in
use, each with the <code>hingekit</code> Python package. Every figure of a computed result is produced with the
package.</p>
<p class="buttons"><a class="main" href="{pages[1]['new']}">Start reading</a><a href="../hingekit-book.pdf">PDF</a>
<a href="../hingekit-book.epub">EPUB</a><a href="../">Software documentation</a></p>
</div>
</section>
<h2 class="toc-head">Contents</h2>
<ol class="fulltoc">{''.join(toc_items)}</ol>
<div class="imprint">{imprint}</div>"""
    (SITE / "index.html").write_text(wrap("Title page", index, nav_html(pages, None), "", "home",
                                          head_extra=SCHOLAR_META), encoding="utf-8")
    chapters_file = BOOK / "chapters.json"
    chapters = json.loads(chapters_file.read_text(encoding="utf-8"))
    by_number = {p["number"]: p for p in pages}
    for chapter in chapters:
        chapter["web"] = by_number[str(chapter["n"])]["new"]
        chapter["title"] = by_number[str(chapter["n"])]["title"]
    chapters_file.write_text(json.dumps(chapters, indent=1, ensure_ascii=False), encoding="utf-8")
    (BOOK / "web_pages.json").write_text(json.dumps(
        [{"number": p["number"], "title": p["title"], "file": p["new"]} for p in pages], indent=1,
        ensure_ascii=False), encoding="utf-8")
    urls = [BASE] + [BASE + p["new"] for p in pages]
    (SITE / "sitemap.xml").write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
        + "".join(f"<url><loc>{u}</loc></url>\n" for u in urls) + "</urlset>\n", encoding="utf-8")

    for f in STAGE.glob("main_web*.svg"):
        shutil.copy(f, SITE)
    shutil.copytree(STAGE / "figures", SITE / "figures",
                    ignore=shutil.ignore_patterns("*.pdf", "*.bb", "*.xbb"))
    css = (STAGE / "main_web.css").read_text()
    css = css.replace("body{ margin:1em auto; max-width:80ch; padding:0 .62em; }", "")
    (SITE / "main_web.css").write_text(css)
    shutil.copy(STAGE / "cover.png", SITE)
    shutil.copy(HERE / "web.css", SITE)
    shutil.copy(HERE / "logo.svg", SITE)
    print(f"{SITE}: {len(pages) + 1} pages")


if __name__ == "__main__":
    if "--layout-only" not in sys.argv:
        stage()
    build_site()
    sys.path.insert(0, str(HERE))
    import new_tab  # noqa: E402  program links open in a new browser tab
    new_tab.process(SITE)
