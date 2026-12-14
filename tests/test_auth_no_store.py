import io
from unittest.mock import Mock

import pytest
from qwixx_ai import distributed


@pytest.mark.parametrize('path', ['/api/auth/verify', '/api/auth/logout'])
def test_auth_response_no_store(monkeypatch, path):
    handler = distributed.Handler.__new__(distributed.Handler)
    handler.path = path
    handler.headers = {}
    handler.coord = Mock()
    handler.coord.player_stats.verify_code.return_value = {'token': 'test', 'player': {}}
    handler.limited = lambda: False
    handler.read_json_body = lambda **kwargs: {}
    handler.auth_token = lambda: 'test'
    handler.send_response = Mock()
    handler.send_header = Mock()
    handler.end_headers = Mock()
    handler.wfile = io.BytesIO()
    handler.do_POST()
    handler.send_response.assert_called_once_with(200)
    handler.send_header.assert_any_call('Cache-Control', 'no-store')
    handler.send_header.assert_any_call('Content-Type', 'application/json')
    if path == '/api/auth/verify':
        handler.coord.player_stats.verify_code.assert_called_once_with(None, None, previous_token='test')
    else:
        handler.coord.player_stats.logout.assert_called_once_with('test')
    cookie, = [args[1] for args, _ in handler.send_header.call_args_list if args[0] == 'Set-Cookie']
    assert 'HttpOnly' in cookie and 'SameSite=Lax' in cookie and 'Path=/' in cookie
    assert 'Domain=' not in cookie
    assert ('Max-Age=0' if path.endswith('logout') else 'Max-Age=2592000') in cookie
    assert b'test' not in handler.wfile.getvalue()
