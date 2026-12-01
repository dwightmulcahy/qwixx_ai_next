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
            assert parser.meta["twitter:card"] == "summary_large_image"
            assert parser.meta["og:image"] == parser.meta["twitter:image"] == "https://qwixx.dwights.dev/social-preview.png"
            with urlopen(base + "/social-preview.png", timeout=5) as response:
                import struct
                assert response.headers.get_content_type() == "image/png"
                image = response.read()
                assert image[:8] == bytes.fromhex("89504e470d0a1a0a")
                assert struct.unpack(">II", image[16:24]) == (1200, 630)
            with urlopen(base + "/about", timeout=5) as response:
                assert response.status == 200
                about = Parser()
                about.feed(response.read().decode())
                assert about.meta["og:image"] == parser.meta["og:image"]
        finally:
            server.shutdown()
            thread.join(timeout=5)
