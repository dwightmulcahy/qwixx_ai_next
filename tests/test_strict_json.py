from email.message import Message
from io import BytesIO

import pytest

from qwixx_ai.distributed import Handler, parse_move


@pytest.mark.parametrize("body", [b'{"x":1,"x":2}', b'{"x":{"x":1,"x":2}}',
                                  b'{"v":NaN}', b'{"v":Infinity}', b'{"v":1e900}',
                                  b'{"v":1.0}', b'{"v":"\xff"}'])
def test_ambiguous_request(body):
    handler = Handler.__new__(Handler)
    handler.headers = Message()
    handler.headers['Content-Length'] = str(len(body))
    handler.rfile = BytesIO(body)
    with pytest.raises(ValueError, match="Invalid JSON"):
        handler.read_json_body()


@pytest.mark.parametrize("action", [[True, 4, False], [1, 4, 1], [0, 13, True],
                                    [4, 3, False], [1, 2], "abc", {}])
def test_invalid_move(action):
    with pytest.raises(ValueError, match="Invalid move"):
        parse_move({"session_id": "abc123", "action": action})


def test_session_and_action():
    for sid in (None, [], "", "a" * 65, "../x", "é"):
        with pytest.raises(ValueError, match="identifier"):
            parse_move({"session_id": sid})
    assert parse_move({"session_id": "abc"}) == ("abc", None)
    assert parse_move({"session_id": "abc", "action": [3, 2, True]}) == ("abc", (3, 2, True))
