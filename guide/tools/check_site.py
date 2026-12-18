"""Check website navigation, themes, links, and downloadable content."""
import argparse
import ast
import base64
import json
import re
import sys
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit
from zipfile import ZipFile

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
        self.current_section = None
        self.main_links = []
        self.figures = {}
        self.in_main = False
        self.themes = {}
        self.theme_switch = False

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        classes = attrs.get("class", "").split()
        if tag == "main":
            self.in_main = True
        if self.in_main and tag == "img" and "figure-img" in classes:
            self.figures[attrs["src"]] = attrs.get("alt")
        if tag == "a" and "href" in attrs:
            if "nav-link" in classes and attrs.get("aria-current") == "page":
                self.current_section = attrs["href"]
            if self.in_main:
                self.main_links.append(attrs["href"])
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

    def handle_endtag(self, tag):
        if tag == "main":
            self.in_main = False


def check_homepage(links):
    """The contents retain the Library Guide chapters, API groups and modelling notebooks."""
    import yaml

    website = yaml.safe_load((ROOT / "guide/_quarto.yml").read_text())["website"]
    sidebars = {bar["title"]: bar["contents"] for bar in website["sidebar"]}
    targets = [url.removeprefix("./") for url in links]
    landing, chapters, reference = sidebars["Library Guide"]
    assert chapters["section"] == "How JAXCMR works"
    assert reference["section"] == "Functions and classes"
    assert len(chapters["contents"]) == 7 and len(reference["contents"]) == 5
    groups = [
        [item["href"] for item in website["navbar"]["left"]],
        [landing, chapters["href"], *chapters["contents"], reference["href"],
         *(item["href"] for item in reference["contents"])],
    ]
    for group in groups:
        expected = [re.sub(r"\.(qmd|ipynb)$", ".html", url) for url in group]
        missing = set(expected) - set(targets)
        assert not missing, f"Homepage links missing: {sorted(missing)}"
        assert [url for url in targets if url in expected] == expected, expected
    for item in CASES:
        path = Path(item["path"])
        if path.parent == Path("templates") and item["profile"] != "analysis":
            assert path.with_suffix(".html").as_posix() in targets, path


def check_template_methods(site, pages):
    """A method and its runnable notebook should point to each other in this build."""
    for page in (site / "analyses").glob("*.html"):
        figures = pages[page.resolve()].figures
        assert figures and all(figures.values()), f"Missing figure or alt text: {page}"
    for item in CASES:
        source = Path(item["path"])
        if source.parent != Path("templates"):
            continue
        path = site / source.with_suffix(".html")
        page = pages[path.resolve()]
        assert page.current_section == "../templates.html", f"Incorrect template navigation: {source}"
        links = set(page.main_links)
        if item["profile"] == "analysis":
            assert "../analyses/intervals.html" in links, f"Missing interval method: {source}"
            links.discard("../analyses/intervals.html")
            links.discard("../analyses/index.html")
        methods = [
            (path.parent / urlsplit(link).path).resolve() for link in links
            if link.startswith(("../analyses/", "../fitting/", "../evaluation/"))
        ]
        assert methods, f"Missing local method link: {source}"
        if item["profile"] == "analysis":
            image = f"../templates/results/{source.stem}/example.png"
            assert any(image in pages[m].figures for m in methods), f"Missing example for {source}"
        assert any(
            f"../templates/{path.name}" in pages[method].main_links
            for method in methods
        ), f"Missing return link from method to {source}"


def check_opening(name, raw, page):
    """Keep standalone links and parameter rows in sync with the runnable notebook."""
    cells = json.loads(raw)["cells"]
    front = "".join(cells[0]["source"])
    opening = "".join(cells[1]["source"])
    url = f"https://colab.research.google.com/github/githubpsyche/jaxcmr/blob/main/{name}"
    assert f"href: {url}" in front, f"Missing Colab code link in {name}"
    intro = opening.split("| Parameter |", 1)[0]
    setup = "https://githubpsyche.github.io/jaxcmr/colab-setup.html"
    assert f"]({url})" in intro, f"Missing standalone Colab link in {name}"
    assert f"]({setup})" in intro, f"Missing Colab setup link in {name}"
    assert page.read_text(encoding="utf-8").count(f'href="{url}"') >= 2, name
    if name.startswith("templates/"):
        assert "## Parameters" not in intro, f"Redundant heading in {name}"
        assert 'id="parameters"' in page.read_text(encoding="utf-8"), name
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


def check_outputs(raw, page):
    """Compare saved notebook output with the rendered page without running the analysis."""
    code = [cell for cell in json.loads(raw)["cells"] if cell["cell_type"] == "code"]
    assert all(cell["execution_count"] is not None for cell in code), f"Unrun cell in {page}"
    outputs = [output for cell in code for output in cell["outputs"]]
    assert outputs and all(o["output_type"] != "error" for o in outputs), page
    html = page.read_text(encoding="utf-8")
    assert 'class="cell-output ' in html, f"No rendered output in {page}"
    if page.stem in {"fitting", "simulation", "parameter_shifting", "model_comparison"} and page.parent.name == "templates":
        assert 'href="#example-results"' in html, f"Missing results link in {page}"
        assert html.count('id="example-results" class="cell-output ') == 1, page
    figures = [base64.b64decode("".join(o["data"]["image/png"]))
               for o in outputs if "image/png" in o.get("data", {})]
    images = re.findall(r'<img src="([^"]*figure-html/[^"]+\.png)"', html)
    assert figures == [(page.parent / image).read_bytes() for image in images], page


def check(site):
    notebook_code_options()
    library_sidebar = None
    site_themes = None
    for item in CASES:
        name = item["path"]
        raw = (ROOT / name).read_bytes()
        download = Path(name).name if name.startswith("templates/") else Path(name).relative_to("guide")
        assert (site / "downloads" / download).read_bytes() == raw, name
        # The full holdout analysis is deferred and the spreadsheet example uses private inputs.
        if item["profile"] not in ("loo", "spreadsheet"):
            relative = Path(name.removeprefix("guide/"))
            check_outputs(raw, site / relative.with_suffix(".html"))
        if name.startswith("templates/"):
            assert (ROOT / "guide" / name).read_bytes() == raw, name
            check_opening(name, raw, site / Path(name).with_suffix(".html"))
        elif name == "guide/tutorials/data-preparation.ipynb":
            check_opening(name, raw, site / "tutorials/data-preparation.html")
    chapters = sorted((ROOT / "guide/overview").glob("*.ipynb"))
    downloads = site / "downloads/overview"
    for chapter in chapters:
        assert (downloads / chapter.name).read_bytes() == chapter.read_bytes(), chapter
    assert (downloads / "evaluation.ipynb").read_bytes() == (downloads / "fitting.ipynb").read_bytes()
    for example in (ROOT / "guide/examples/results").glob("*/*"):
        if example.suffix in (".csv", ".json", ".txt"):
            target = site / "templates" / example.relative_to(ROOT / "guide/examples")
            assert target.read_bytes() == example.read_bytes(), example
    for name in [*_EXAMPLE_FILES, "data/fits/README.md"]:
        assert (site / "templates" / name).read_bytes() == (ROOT / name).read_bytes(), name
    # A working download link can still deliver an older fit or a flattened archive.
    with ZipFile(site / "downloads/JAXCMR-example-inputs.zip") as inputs:
        expected = {name for name in _EXAMPLE_FILES if name.startswith("data/examples/")}
        expected.add("data/Dupertuys2026.mat")
        assert sorted(inputs.namelist()) == sorted(expected)
        for name in expected:
            assert inputs.read(name) == (ROOT / name).read_bytes(), name
    broken = []
    pages = {}
    section_links = []
    for path in site.rglob("*.html"):
        parser = Links()
        parser.feed(path.read_text(encoding="utf-8"))
        assert parser.theme_switch and parser.themes.keys() == {"light", "dark"}, f"Missing theme controls: {path}"
        themes = {mode: (path.parent / href).resolve() for mode, href in parser.themes.items()}
        if site_themes is None:
            site_themes = themes
        assert themes == site_themes, f"Inconsistent theme stylesheets: {path}"
        pages[path.resolve()] = parser
        missing = parser.contents - parser.ids
        assert not missing, f"Missing contents targets in {path}: {sorted(missing)}"
        if path.parent in (site / "overview", site / "reference"):
            assert parser.current_section == "../overview/index.html", f"Incorrect section link: {path}"
            if library_sidebar is None:
                library_sidebar = parser.sidebar
            assert parser.sidebar and parser.sidebar == library_sidebar, f"Inconsistent Library Guide sidebar: {path}"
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
        if target.resolve() not in pages or section not in pages[target.resolve()].ids:
            broken.append(f"{path.relative_to(site)} -> {link}")
    if broken:
        raise ValueError("Broken local links:\n" + "\n".join(sorted(set(broken))))
    home = pages[(site / "index.html").resolve()].main_links
    check_homepage(home)
    for target in home:
        if target.removeprefix("./").startswith(("overview/", "reference/")):
            assert "../" + target.removeprefix("./") in library_sidebar, target
    check_template_methods(site, pages)
    print(
        f"Verified {len(pages)} pages, {len(CASES) + len(chapters)} notebook downloads, supplied inputs, "
        "local links, template methods, contents targets, themes and Library Guide navigation."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("site", type=Path)
    check(parser.parse_args().site)
