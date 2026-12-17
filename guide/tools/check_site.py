"""Check website navigation, themes, links, and downloadable content."""
import argparse
import ast
import json
import re
import sys
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "guide"))
from check_notebooks import CASES
from prepare import notebook_code_options

from jaxcmr.examples import _EXAMPLE_FILES


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []
        self.ids = set()
        self.contents = set()
        self.sidebar = []
        self.themes = {}
        self.theme_switch = False

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        classes = attrs.get("class", "").split()
        if "id" in attrs:
            self.ids.add(attrs["id"])
        if tag == "button" and "quarto-color-scheme-toggle" in classes:
            self.theme_switch = True
        if tag == "link" and attrs.get("id") == "quarto-bootstrap":
            self.themes[attrs["data-mode"]] = attrs["href"]
        if tag == "a" and "sidebar-link" in classes and "href" in attrs:
            self.sidebar.append(attrs["href"])
        if tag == "a" and "data-scroll-target" in attrs:
            self.contents.add(unquote(urlsplit(attrs["href"]).fragment))
        for key in (["href"] if tag in ["a", "link"] else ["src"] if tag in ["img", "script"] else []):
            if attrs.get(key):
                self.links.append(attrs[key])


def check_opening(name, raw, page):
    """Keep standalone links and parameter rows in sync with the runnable notebook."""
    cells = json.loads(raw)["cells"]
    front = "".join(cells[0]["source"])
    opening = "".join(cells[1]["source"])
    url = f"https://colab.research.google.com/github/githubpsyche/jaxcmr/blob/main/{name}"
    assert f"href: {url}" in front, f"Missing Colab code link in {name}"
    intro = opening.split("## Parameters", 1)[0]
    setup = "https://githubpsyche.github.io/jaxcmr/colab-setup.html"
    assert f"]({url})" in intro, f"Missing standalone Colab link in {name}"
    assert f"]({setup})" in intro, f"Missing Colab setup link in {name}"
    assert page.read_text(encoding="utf-8").count(f'href="{url}"') >= 2, name
    if name.startswith("templates/"):
        (config,) = (cell for cell in cells if "parameters" in cell["metadata"].get("tags", []))
    else:
        config = next(cell for cell in cells if cell["cell_type"] == "code")
    settings = []
    for node in ast.parse("".join(config["source"])).body:
        if isinstance(node, ast.Assign):
            settings.extend(t.id for t in node.targets if isinstance(t, ast.Name))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            settings.append(node.target.id)
    rows = re.findall(r"^\|\s*`(\w+)`\s*\|", opening, re.MULTILINE)
    assert rows == settings, f"Parameter table differs from settings in {name}"


def check(site):
    notebook_code_options()
    reference_sidebar = None
    site_themes = None
    for item in CASES:
        name = item["path"]
        raw = (ROOT / name).read_bytes()
        download = Path(name).name if name.startswith("templates/") else Path(name).relative_to("guide")
        assert (site / "downloads" / download).read_bytes() == raw, name
        if name.startswith("templates/"):
            assert (ROOT / "guide" / name).read_bytes() == raw, name
            check_opening(name, raw, site / Path(name).with_suffix(".html"))
        elif name == "guide/tutorials/data-preparation.ipynb":
            check_opening(name, raw, site / "tutorials/data-preparation.html")
    for example in (ROOT / "guide/examples/results").glob("*/*"):
        if example.suffix in (".csv", ".json"):
            target = site / "templates" / example.relative_to(ROOT / "guide/examples")
            assert target.read_bytes() == example.read_bytes(), example
    for name in [*_EXAMPLE_FILES, "data/fits/README.md"]:
        assert (site / "templates" / name).read_bytes() == (ROOT / name).read_bytes(), name
    broken = []
    anchors = {}
    section_links = []
    for path in site.rglob("*.html"):
        parser = Links()
        parser.feed(path.read_text(encoding="utf-8"))
        assert parser.theme_switch and parser.themes.keys() == {"light", "dark"}, f"Missing theme controls: {path}"
        themes = {mode: (path.parent / href).resolve() for mode, href in parser.themes.items()}
        if site_themes is None:
            site_themes = themes
        assert themes == site_themes, f"Inconsistent theme stylesheets: {path}"
        anchors[path.resolve()] = parser.ids
        missing = parser.contents - parser.ids
        assert not missing, f"Missing contents targets in {path}: {sorted(missing)}"
        if path.parent == site / "reference":
            if reference_sidebar is None:
                reference_sidebar = parser.sidebar
            assert parser.sidebar and parser.sidebar == reference_sidebar, f"Inconsistent API sidebar: {path}"
        for link in parser.links:
            if link.startswith("https://colab.research.google.com/github/githubpsyche/jaxcmr/"):
                prefix = "https://colab.research.google.com/github/githubpsyche/jaxcmr/blob/main/"
                assert link.startswith(prefix), f"Unexpected Colab target: {link}"
                assert (ROOT / unquote(link[len(prefix):].split("?")[0])).is_file(), link
            url = urlsplit(link)
            assert url.scheme != "colab", f"Unresolved Colab link: {link}"
            if url.scheme or url.netloc:
                continue
            target = path
            if url.path:
                base = site if url.path.startswith("/") else path.parent
                target = base / unquote(url.path.lstrip("/"))
            if not target.exists():
                broken.append(f"{path.relative_to(site)} -> {link}")
            elif url.fragment and target.suffix == ".html":
                section_links.append((path, link, target, unquote(url.fragment)))
    # A working page URL can still lead to the wrong method or API entry.
    for path, link, target, section in section_links:
        if section not in anchors.get(target.resolve(), set()):
            broken.append(f"{path.relative_to(site)} -> {link}")
    if broken:
        raise ValueError("Broken local links:\n" + "\n".join(sorted(set(broken))))
    print(f"Verified {len(CASES)} notebook downloads, supplied inputs, local links, contents targets, themes and API navigation.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("site", type=Path)
    check(parser.parse_args().site)
