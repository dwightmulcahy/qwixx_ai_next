import http.client
import threading
from http.server import ThreadingHTTPServer
from unittest.mock import Mock

import pytest

from qwixx_ai import distributed


@pytest.mark.parametrize("path", ["/api/auth/request", "/api/auth/verify", "/api/admin"])
@pytest.mark.parametrize("body", ["[]", "null", "42", "{", '"string"'])
def test_invalid_json_objects_rejected(monkeypatch, path, body):
    handler = distributed.Handler
    coord = Mock()
    monkeypatch.setattr(handler, "coord", coord)
    monkeypatch.setattr(handler, "limited", lambda self: False)
    monkeypatch.setattr(distributed, "ADMIN_TOKEN", "test-admin")
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            conn = http.client.HTTPConnection(*server.server_address, timeout=3)
            try:
                conn.request("POST", path, body, {
                    "Content-Type": "application/json",
                    "X-Admin-Token": "test-admin",
                })
                response = conn.getresponse()
                assert response.status == 400
                response.read()
                assert not coord.mock_calls
            finally:
                conn.close()
        finally:
            server.shutdown()
            thread.join(timeout=3)
