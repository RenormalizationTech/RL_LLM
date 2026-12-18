"""Build the GitHub Pages site from the research markdown and validate its links."""

import html
import re
import shutil
from pathlib import Path
from urllib.parse import unquote, urlsplit

import markdown
from latex2mathml.converter import convert

DOCS = Path("docs")
OUT = Path("build/pages")
REPO = "https://github.com/RenormalizationTech/RL_LLM"
GROUPS = {
    "Overview": {
        "index": "Report",
        "theory": "Theory",
        "benchmarks": "Benchmarks and data",
    },
    "Methods": {
        "physics": "Physics and data sources",
        "learning": "Learning and rewards",
    },
    "Studies": {
        "sft_experiments": "Supervised learning",
        "sft_multifamily": "Multi-task fine-tuning",
        "rlvr_experiments": "Verifiable rewards",
        "rlaif": "AI feedback",
        "p1_reserved_inference": "Answer budgets",
    },
    "Resources": {"references": "Citations and sources"},
}
PAGES = {key: name for group in GROUPS.values() for key, name in group.items()}
ASSETS = Path(__file__).parent


def link(match):
    url = match.group(1)
    path, marker, fragment = url.partition("#")
    if path.startswith("../"):
        target = Path(path[3:])
        if not target.exists():
            raise ValueError(url)
        kind = "tree" if target.is_dir() else "blob"
        path = f"{REPO}/{kind}/main/{target}"
    elif path.endswith(".md") and not path.startswith("https:"):
        path = path[:-3] + ".html"
    return f'href="{path}{marker}{fragment}"'


def render(stem):
    source = (DOCS / f"{stem}.md").read_text()
    # The archived protocol is read verbatim by the original experiment validators.
    source = re.sub(r"(?s)<!-- Frozen study record\..*?-->", "", source)
    # Keep TeX intact in GitHub Markdown and render MathML without browser scripts.
    equations = []

    def placeholder(match):
        equations.append(convert(match.group(1).strip(), display="block"))
        return f"REPORTMATH{len(equations)}END"

    source = re.sub(r"(?ms)^\$\$\n(.+?)^\$\$$", placeholder, source)
    converter = markdown.Markdown(
        extensions=["tables", "fenced_code", "toc", "sane_lists"],
        extension_configs={"toc": {"separator": "-"}},
    )
    body = converter.convert(source)
    for i, equation in enumerate(equations, start=1):
        body = body.replace(
            f"<p>REPORTMATH{i}END</p>",
            f'<div class="equation" tabindex="0">{equation}</div>',
        )
    if "REPORTMATH" in body:
        raise ValueError(f"{stem}: display equations need their own paragraph")
    body = re.sub(r'href="([^"]+)"', link, body)
    body = body.replace("<table>", '<div class="scroll" tabindex="0"><table>').replace(
        "</table>", "</table></div>"
    )
    body = re.sub(r'<img ([^>]+)src="([^"]+)"([^>]*)>', r'<a href="\2">\g<0></a>', body)
    title = converter.toc_tokens[0]["name"]
    contents = "".join(
        f'<a href="#{t["id"]}">{t["name"]}</a>'
        for t in converter.toc_tokens[0]["children"]
        if t["level"] == 2
    )
    nav = ""
    for group, pages in GROUPS.items():
        links = "".join(
            f'<a href="{key}.html" {"aria-current=page" if stem == key else ""}>{name}</a>'
            for key, name in pages.items()
        )
        nav += f'<div><strong>{group}</strong>{links}</div>'
    sidebar = f'<nav aria-label="Research pages">{nav}</nav>'
    sidebar += f'<div class="toc"><strong>On this page</strong>{contents}</div>'
    # Native disclosure keeps the compact menu accessible without JavaScript.
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.unescape(title)} · Physics RL</title><link rel="stylesheet" href="report.css"></head>
<body><header><div><a class="brand" href="index.html"><span>ψ</span> Physics RL</a>
<a href="{REPO}">GitHub ↗</a></div></header>
<div class="layout">
<aside>{sidebar}</aside>
<details class="menu"><summary>Browse research · {PAGES[stem]}</summary>{sidebar}</details>
<main><article>{body}</article>
<footer><a href="{REPO}/blob/main/docs/{stem}.md">Markdown source ↗</a>
<a href="#">Back to top ↑</a></footer></main></div>
</body></html>"""


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ASSETS / "report.css", OUT / "report.css")
    shutil.copytree(DOCS / "figures", OUT / "figures", dirs_exist_ok=True)
    for stem in PAGES:
        (OUT / f"{stem}.html").write_text(render(stem))
    for page in OUT.glob("*.html"):
        for raw in re.findall(r'(?:href|src)="([^"]+)"', page.read_text()):
            url = urlsplit(raw)
            if url.scheme:
                continue
            target = OUT / unquote(url.path) if url.path else page
            if not target.is_file() or (
                url.fragment and f'id="{url.fragment}"' not in target.read_text()
            ):
                raise ValueError(f"{page}: broken link {raw}")


if __name__ == "__main__":
    build()
