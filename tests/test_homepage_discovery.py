from http.server import ThreadingHTTPServer
from threading import Thread
from urllib.request import urlopen
from html.parser import HTMLParser

from qwixx_ai.distributed import Handler


def test_homepage_discovery():
    class Parser(HTMLParser):
        def __init__(self):
            super().__init__()
            self.links = []
            self.meta = {}

        def handle_starttag(self, tag, attrs):
            attrs = dict(attrs)
            if tag in ("a", "link"):
                self.links.append((tag, attrs.get("rel"), attrs.get("href")))
            if tag == "meta":
                self.meta[attrs.get("property", attrs.get("name"))] = attrs.get("content")

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            base = f"http://127.0.0.1:{server.server_port}"
            with urlopen(base + "/", timeout=5) as response:
                parser = Parser()
                parser.feed(response.read().decode())
            assert ("a", None, "/about") in parser.links
            assert ("link", "canonical", "https://qwixx.dwights.dev/") in parser.links
            assert parser.meta["og:url"] == "https://qwixx.dwights.dev/"
            assert parser.meta["og:title"] == parser.meta["twitter:title"]
            with urlopen(base + "/about", timeout=5) as response:
                assert response.status == 200
        finally:
            server.shutdown()
            thread.join(timeout=5)
