"""The project page has to stay in step with the README, the package and the demo glue."""
import importlib.util
import re
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAGE = (ROOT / "index.html").read_text(encoding="utf-8")


def load_demo():
    spec = importlib.util.spec_from_file_location("fedtrustx_site_demo_for_page", ROOT / "site" / "demo.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Form(HTMLParser):
    """Collects the choices the form on the page offers."""

    def __init__(self):
        super().__init__()
        self.select = None
        self.options = {}
        self.rules = []
        self.numbers = {}

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "select":
            self.select = a.get("id")
            self.options[self.select] = []
        elif tag == "option" and self.select:
            self.options[self.select].append(a.get("value"))
        elif tag == "input" and a.get("name") == "rule":
            self.rules.append(a.get("value"))
        elif tag == "input" and a.get("type") == "number":
            self.numbers[a.get("id")] = (int(a["min"]), int(a["max"]), int(a["value"]))

    def handle_endtag(self, tag):
        if tag == "select":
            self.select = None


def test_results_table_on_the_page_is_the_one_in_the_readme():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    rows = [line for line in readme.splitlines() if line.startswith("| ") and "±" in line]
    assert len(rows) == 6
    for line in rows:
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        expected = '<th scope="row">' + cells[0] + "</th>" + "".join("<td>" + c + "</td>" for c in cells[1:])
        assert expected in PAGE, cells[0]


def test_form_only_offers_settings_the_demo_understands():
    demo = load_demo()
    form = Form()
    form.feed(PAGE)
    assert set(form.options["attack"]) <= set(demo.ATTACKS)
    assert set(form.options["partition"]) == set(demo.PARTITIONS)
    assert form.rules == list(demo.RULES)
    defaults = {name: value for name, (_, _, value) in form.numbers.items()}
    defaults.update(attack=form.options["attack"][0], partition=form.options["partition"][0])
    chosen = demo.settings(defaults)
    assert {key: chosen[key] for key in defaults} == defaults          # the defaults pass through unchanged
    for name in ("sites", "rounds", "seed"):                            # and so do the ends of each number field
        low, high, _ = form.numbers[name]
        assert demo.settings({name: low})[name] == low and demo.settings({name: high})[name] == high
        assert demo.settings({name: low - 1})[name] == low and demo.settings({name: high + 1})[name] == high


def test_worker_loads_every_module_the_simulator_imports():
    worker = (ROOT / "site" / "worker.js").read_text(encoding="utf-8")
    listed = set(re.findall(r'"([a-z_]+\.py)"', worker))
    package = {path.name for path in (ROOT / "src" / "fedtrustx").glob("*.py")}
    assert listed == package - {"torch_model.py"}
    for name in listed:                                                 # nothing that is loaded may need PyTorch
        source = (ROOT / "src" / "fedtrustx" / name).read_text(encoding="utf-8")
        assert not re.search(r"^\s*(from|import)\s+\.?torch", source, flags=re.M), name


def test_page_files_exist_and_jekyll_is_switched_off():
    for name in ("index.html", ".nojekyll", "site/app.js", "site/worker.js", "site/style.css", "site/demo.py"):
        assert (ROOT / name).is_file(), name
    assert 'src="site/app.js"' in PAGE and 'href="site/style.css"' in PAGE
