import pytest

from locallens.extract import extract_all, extract_html

PAGE = b"""<html><head><title>Site | Town</title></head><body>
<nav><a>Home</a><a>Departments</a></nav>
<div class="cookie-banner">We use cookies</div>
<main>
  <h1>Walnut Street Widening</h1>
  <p>The project widens Walnut Street to four lanes.</p>
  <h2>Schedule</h2>
  <ul><li>Construction begins in spring 2026.</li></ul>
</main>
<footer>Copyright</footer>
</body></html>"""


def test_extract_html_keeps_main_content_with_sections():
    title, blocks = extract_html(PAGE)
    assert title == "Walnut Street Widening"
    assert [b["text"] for b in blocks] == [
        "The project widens Walnut Street to four lanes.",
        "Construction begins in spring 2026.",
    ]
    assert blocks[0]["section"] == ""          # h1 is the title, not a section
    assert blocks[1]["section"] == "Schedule"


def test_extract_html_drops_boilerplate():
    _, blocks = extract_html(PAGE)
    text = " ".join(b["text"] for b in blocks)
    assert "cookies" not in text and "Copyright" not in text and "Departments" not in text


CIVICPLUS = b"""<html><body><nav class="siteNav"><a>Residents</a></nav>
<div id="page" role="main"><h1>Water &amp; Sewer Projects</h1>
<ol class="breadCrumbs"><li>Home</li></ol>
<nav class="widget dynamicSubpage"><ol>
  <li class="megaMenuItem widgetItem">
    <div class="widgetTitle"><a href="/1744/x">Big Branch Pump Station</a></div>
    <p class="widgetDesc">A regional sewer solution for the Big Branch basin.</p>
  </li>
</ol></nav>
<nav class="pageLinks"><ul><li><a>Related link</a></li></ul></nav>
</div></body></html>"""


def test_civicplus_subpage_widgets_are_kept_with_titles():
    title, blocks = extract_html(CIVICPLUS)
    assert title == "Water & Sewer Projects"
    assert [(b["section"], b["text"]) for b in blocks] == [
        ("Big Branch Pump Station", "A regional sewer solution for the Big Branch basin."),
    ]


def test_clean_title_strips_file_type_markers():
    from locallens.extract import clean_title
    assert clean_title("Bike Apex: The Comprehensive Bicycle Plan (PDF)") == "Bike Apex: The Comprehensive Bicycle Plan"
    assert clean_title("Apex Quick Reference Map PDF") == "Apex Quick Reference Map"
    assert clean_title("  Downtown   Plan ") == "Downtown Plan"


def test_extract_all_refuses_without_meta(tmp_path):
    out = tmp_path / "documents.jsonl"
    out.write_text("keep me\n")
    with pytest.raises(FileNotFoundError):
        extract_all(raw_dir=tmp_path / "raw", out=out, log=lambda *_: None)
    assert out.read_text() == "keep me\n"
