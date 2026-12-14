from email.message import Message
from io import BytesIO
from unittest.mock import Mock

import pytest
from qwixx_ai import distributed


@pytest.mark.parametrize("body, lengths, transfer, valid", [
    (b'{}', ['2'], None, True),
    (b'[]', ['2'], None, False),
    (b'{}', ['2', '2'], None, False),
    (b'{}', ['2'], 'chunked', False),
    (b'{}', ['3'], None, False),
    (b'{}', ['350001'], None, False),
    (b'{}', [], None, False),
    (b'[' * 2000, ['2000'], None, False),
])
def test_training_submission_framing(monkeypatch, body, lengths, transfer, valid):
    monkeypatch.setattr(distributed, 'BROWSER_TRAINING_ENABLED', True)
    handler = distributed.Handler.__new__(distributed.Handler)
    handler.path = '/api/submit'
    handler.client_address = ('192.0.2.5', 1234)
    handler.headers = Message()
    for length in lengths:
        handler.headers['Content-Length'] = length
    if transfer:
        handler.headers['Transfer-Encoding'] = transfer
    handler.rfile = BytesIO(body)
    handler.coord = Mock()
    handler.limited = Mock(return_value=False)
    handler.authorized_worker = Mock(return_value=True)
    handler.reply = Mock()
    handler.do_POST()
    if valid:
        handler.coord.accept.assert_called_once_with({}, peer='192.0.2.5')
        handler.reply.assert_called_once_with(handler.coord.accept.return_value)
    else:
        handler.coord.accept.assert_not_called()
        assert handler.reply.call_args.args[1] == 400
