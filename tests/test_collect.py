from locallens.collect import PoliteSession, _linked_pdfs, doc_id_for, read_seeds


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


def test_linked_pdfs_resolves_relative_links():
    html = '<a href="docs/plan.pdf#p2">Plan</a><a href="/about">About</a>'
    assert _linked_pdfs(html, "https://x.gov/projects/") == ["https://x.gov/projects/docs/plan.pdf"]


def test_read_seeds_parses_category_and_comments(tmp_path):
    p = tmp_path / "seeds.txt"
    p.write_text("# comment\nhttps://a.gov/x roads\nhttps://a.gov/y\n")
    assert read_seeds(p) == [("https://a.gov/x", "roads"), ("https://a.gov/y", "")]


def test_doc_id_is_stable():
    assert doc_id_for("https://a.gov/x") == doc_id_for("https://a.gov/x")
