from locallens.collect import (PoliteSession, _kind, _linked_docs, doc_id_for, interleave_by_host,
                               read_seeds, town_for)


class FakeResp:
    def __init__(self, status, text=""):
        self.status_code, self.text = status, text
        self.ok = 200 <= status < 300


class FakeHTTP:
    def __init__(self, robots):
        self.robots, self.headers = robots, {}

    def get(self, url, timeout=None):
        return self.robots


def make_session(resp):
    s = PoliteSession(min_delay=0)
    s.http = FakeHTTP(resp)
    return s


def test_host_returning_403_for_robots_is_disallowed():
    assert not make_session(FakeResp(403)).allowed("https://x.gov/page")


def test_missing_robots_allows_everything():
    assert make_session(FakeResp(404)).allowed("https://x.gov/page")


def test_robots_rules_are_obeyed():
    s = make_session(FakeResp(200, "User-agent: *\nDisallow: /private/\n"))
    assert s.allowed("https://x.gov/public/plan.pdf")
    assert not s.allowed("https://x.gov/private/plan.pdf")


def test_linked_docs_resolves_relative_and_documentcenter_links():
    html = ('<a href="docs/plan.pdf#p2">Corridor  Plan</a><a href="/about">About</a>'
            '<a href="/DocumentCenter/View/123/Fact-Sheet">Fact Sheet</a>'
            '<a href="https://other.gov/x.pdf">Elsewhere</a>')
    assert _linked_docs(html, "https://x.gov/projects/") == [
        ("https://x.gov/projects/docs/plan.pdf", "Corridor Plan"),
        ("https://x.gov/DocumentCenter/View/123/Fact-Sheet", "Fact Sheet"),
    ]


def test_kind_uses_content_type_and_rejects_unsupported():
    assert _kind("application/pdf", "https://x.gov/DocumentCenter/View/1") == "pdf"
    assert _kind("text/html; charset=utf-8", "https://x.gov/a") == "html"
    assert _kind("image/jpeg", "https://x.gov/DocumentCenter/View/2") is None


def test_town_for_known_and_unknown_hosts():
    assert town_for("https://www.hollyspringsnc.gov/2001/x") == "Holly Springs"
    assert town_for("https://www.apexnc.org/917/x") == "Apex"
    assert town_for("https://example.org/a") == "example.org"


def test_interleave_by_host_alternates():
    seeds = [("https://a.gov/1", ""), ("https://a.gov/2", ""), ("https://b.gov/1", "")]
    assert [u for u, _ in interleave_by_host(seeds)] == ["https://a.gov/1", "https://b.gov/1", "https://a.gov/2"]


def test_read_seeds_parses_category_and_comments(tmp_path):
    p = tmp_path / "seeds.txt"
    p.write_text("# comment\nhttps://a.gov/x roads\nhttps://a.gov/y\n")
    assert read_seeds(p) == [("https://a.gov/x", "roads"), ("https://a.gov/y", "")]


def test_doc_id_is_stable():
    assert doc_id_for("https://a.gov/x") == doc_id_for("https://a.gov/x")
