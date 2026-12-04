import io
from email.message import Message

import pytest
from qwixx_ai.distributed import Handler


@pytest.mark.parametrize('headers,body', [([('Content-Length','2'),('Content-Length','2')], b'{}'), ([('Transfer-Encoding','chunked'),('Content-Length','2')], b'{}'), ([('Content-Length','+2')], b'{}'), ([('Content-Length','3')], b'{}'), ([('Content-Length','2401')], b'['*1200+b'0'+b']'*1200)])
def test_invalid_framing(headers, body):
    handler = Handler.__new__(Handler)
    handler.headers = Message()
    for key, value in headers:
        handler.headers[key] = value
    handler.rfile = io.BytesIO(body)
    with pytest.raises(ValueError):
        handler.read_json_body()


def test_valid_framing():
    handler = Handler.__new__(Handler)
    handler.headers = Message()
    handler.headers['Content-Length'] = '2'
    handler.rfile = io.BytesIO(b'{}')
    assert handler.read_json_body() == {}
