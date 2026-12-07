"""The project site has to stay in step with the README, the package and the demo glue."""
import importlib.util
import json
import re
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAGE = (ROOT / "index.html").read_text(encoding="utf-8")
SCRIPTS = {path.name: path.read_text(encoding="utf-8") for path in sorted((ROOT / "site").glob("*.js"))}
VIEWS = ["dashboard", "federation", "prediction", "explain", "trust", "results", "about"]


def load_demo():
    spec = importlib.util.spec_from_file_location("fedtrustx_site_demo_for_page", ROOT / "site" / "demo.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Page(HTMLParser):
    """Collects what the tests need from index.html: ids, views, links, and the choices of the form."""

    def __init__(self):
        super().__init__()
        self.ids, self.views, self.nav, self.icons, self.symbols = [], [], [], set(), set()
        self.select = None
        self.options, self.rules, self.numbers = {}, [], {}

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if "id" in a:
            self.ids.append(a["id"])
        if tag == "section" and "view" in (a.get("class") or "").split():
            self.views.append((a.get("data-view"), a.get("id"), a.get("aria-labelledby")))
        if tag == "a" and a.get("data-view"):
            self.nav.append((a["data-view"], a.get("href")))
        if tag == "symbol":
            self.symbols.add(a["id"])
        if tag == "use":
            self.icons.add(a["href"].lstrip("#"))
        if tag == "select":
            self.select = a.get("id")
            self.options[self.select] = []
        elif tag == "option" and self.select:
            self.options[self.select].append(a.get("value"))
        elif tag == "input" and a.get("name") == "rule":
            self.rules.append(a.get("value"))
        elif tag == "input" and a.get("type") == "number":
            self.numbers[a.get("id")] = (int(a["min"]), int(a["max"]), int(a["value"]))

    handle_startendtag = handle_starttag

    def handle_endtag(self, tag):
        if tag == "select":
            self.select = None


def parsed():
    page = Page()
    page.feed(PAGE)
    return page


def test_results_table_on_the_site_is_the_one_in_the_readme():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    rows = [line for line in readme.splitlines() if line.startswith("| ") and "±" in line]
    assert len(rows) == 6
    for line in rows:
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        expected = '<th scope="row">' + cells[0] + "</th>" + "".join('<td class="num">' + c + "</td>" for c in cells[1:])
        assert expected in PAGE, cells[0]
    for sentence in ("It mostly left honest hospitals alone.", "So for now FedTrustX is a safe aggregation rule with an audit log.",
                     "No real data yet.", "Each round every hospital sends its update, and the server does five things."):
        assert sentence in readme and sentence in PAGE, sentence


def test_form_only_offers_settings_the_demo_understands():
    demo = load_demo()
    page = parsed()
    assert set(page.options["attack"]) <= set(demo.ATTACKS)
    assert set(page.options["partition"]) == set(demo.PARTITIONS)
    assert page.rules == list(demo.RULES)
    defaults = {name: value for name, (_, _, value) in page.numbers.items()}
    defaults.update(attack=page.options["attack"][0], partition=page.options["partition"][0], rules=page.rules)
    assert defaults == demo.DEFAULT_SETTINGS                             # the stored sample run is the run the form starts with
    for name in ("sites", "rounds", "seed"):                              # the ends of each number field pass through unchanged
        low, high, _ = page.numbers[name]
        assert demo.settings({name: low})[name] == low and demo.settings({name: high})[name] == high
        assert demo.settings({name: low - 1})[name] == low and demo.settings({name: high + 1})[name] == high


def test_every_view_has_a_link_a_title_and_a_route():
    page = parsed()
    assert [view for view, _, _ in page.views] == VIEWS
    assert page.nav == [(view, "#/" + view) for view in VIEWS]
    for view, ident, title in page.views:
        assert ident == "view-" + view and title == "title-" + view and title in page.ids
    routes = re.search(r"const VIEWS = \{(.*?)\};", SCRIPTS["app.js"], flags=re.S).group(1)
    assert re.findall(r"^\s*([a-z]+):", routes, flags=re.M) == VIEWS
    assert len(page.ids) == len(set(page.ids))


def test_scripts_find_the_parts_of_the_page_they_fill():
    page = parsed()
    wanted = set()
    for source in SCRIPTS.values():
        wanted.update(re.findall(r'\$\("([a-z-]+)"\)', source))
    wanted.discard("title-")
    assert wanted and wanted <= set(page.ids), sorted(wanted - set(page.ids))
    for marker in ('class="picker" data-scope="prediction"', 'class="picker" data-scope="explain"', "rounds-chart", "rounds-legend", "run-button"):
        assert marker in PAGE, marker


def test_every_icon_is_in_the_sprite():
    page = parsed()
    assert page.icons <= page.symbols, sorted(page.icons - page.symbols)
    named = set()
    for source in SCRIPTS.values():
        for call in re.findall(r"\bicon\(([^()]*)\)", source):
            named.update(re.findall(r'"([a-z0-9-]+)"', call))
        named.update(re.findall(r'\b(?:empty|box|stat|moment)\(\s*"([a-z0-9-]+)"', source))
        named.update(re.findall(r'icon: "([a-z0-9-]+)"', source))
    assert len(named) > 15 and {"i-" + name for name in named} <= page.symbols, sorted(named)


def test_worker_loads_every_module_the_simulator_imports():
    listed = set(re.findall(r'"([a-z_]+\.py)"', SCRIPTS["worker.js"]))
    package = {path.name for path in (ROOT / "src" / "fedtrustx").glob("*.py")}
    assert listed == package - {"torch_model.py"}
    for name in listed:                                                 # nothing that is loaded may need PyTorch
        source = (ROOT / "src" / "fedtrustx" / name).read_text(encoding="utf-8")
        assert not re.search(r"^\s*(from|import)\s+\.?torch", source, flags=re.M), name


def test_scripts_import_only_files_that_exist():
    for name, source in SCRIPTS.items():
        for target in re.findall(r'from "\./([a-z-]+\.js)"', source):
            assert target in SCRIPTS, (name, target)
    assert 'src="site/app.js"' in PAGE and 'href="site/style.css"' in PAGE


def test_site_files_exist_and_jekyll_is_switched_off():
    for name in ("index.html", ".nojekyll", "site/style.css", "site/demo.py", "site/sample-run.json", "site/fonts/inter-latin.woff2",
                 "site/fonts/OFL.txt", "site/LICENSE-lucide.txt"):
        assert (ROOT / name).is_file(), name
    style = (ROOT / "site" / "style.css").read_text(encoding="utf-8")
    assert 'url("fonts/inter-latin.woff2")' in style and style.count("{") == style.count("}")
    events = json.loads((ROOT / "site" / "sample-run.json").read_text(encoding="utf-8"))["events"]
    assert events[0]["type"] == "setup" and events[-1]["type"] == "finished"


def test_the_site_says_on_every_view_that_the_data_are_made_up():
    assert PAGE.count("Synthetic data") >= 3                              # sidebar, top bar and the About view
    assert "There is no patient data in this project" in PAGE
    for word in ("homomorphic", "Homomorphic", "biometric", "Biometric", "Live federation"):
        assert word not in PAGE and all(word not in source for source in SCRIPTS.values()), word
