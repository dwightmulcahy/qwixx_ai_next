import threading
from html.parser import HTMLParser
from http.server import ThreadingHTTPServer
from urllib.request import urlopen

from qwixx_ai.distributed import Handler


class PageParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.headings = []
        self.links = []
        self.description = None

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "h1":
            self.headings.append(tag)
        if tag == "a":
            self.links.append(attrs.get("href"))
        if tag == "meta" and attrs.get("name") == "description":
            self.description = attrs.get("content")


def test_public_about_without_authentication_or_javascript():
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with urlopen(f"http://127.0.0.1:{server.server_port}/about", timeout=5) as response:
            assert response.status == 200
            assert response.headers.get_content_type() == "text/html"
            page = response.read().decode()
        parser = PageParser()
        parser.feed(page)
        assert parser.headings == ["h1"]
        assert parser.description
        assert "/" in parser.links
        assert "Challenge the champion" in page
        assert "<script" not in page
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_search_engine_discovery():
    from xml.etree import ElementTree

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}"
    try:
        with urlopen(base + "/robots.txt", timeout=5) as response:
            assert response.headers.get_content_type() == "text/plain"
            robots = response.read().decode()
        assert "Disallow: /api/" in robots
        assert "Sitemap: https://qwixx.dwights.dev/sitemap.xml" in robots
        with urlopen(base + "/sitemap.xml", timeout=5) as response:
            assert response.headers.get_content_type() == "application/xml"
            root = ElementTree.fromstring(response.read())
        ns = {"s": "http://www.sitemaps.org/schemas/sitemap/0.9"}
        assert {node.text for node in root.findall("s:url/s:loc", ns)} == {
            "https://qwixx.dwights.dev/",
            "https://qwixx.dwights.dev/about",
        }
        with urlopen(base + "/about", timeout=5) as response:
            assert '<link rel="canonical" href="https://qwixx.dwights.dev/about">' in response.read().decode()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
