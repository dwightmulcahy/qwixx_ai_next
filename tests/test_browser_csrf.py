from email.message import Message
from unittest.mock import Mock

import pytest
from qwixx_ai import distributed


@pytest.mark.parametrize('origin,site,allowed', [(None,None,True), ('https://qwixx.dwights.dev','same-origin',True), ('https://evil.example',None,False), ('null',None,False), (None,'cross-site',False), (None,'same-site',False)])
def test_browser_origin(monkeypatch, origin, site, allowed):
    monkeypatch.setattr(distributed, 'PUBLIC_ORIGIN', 'https://qwixx.dwights.dev')
    handler = distributed.Handler.__new__(distributed.Handler)
    handler.headers = Message()
    if origin is not None:
        handler.headers['Origin'] = origin
    if site is not None:
        handler.headers['Sec-Fetch-Site'] = site
    assert handler.browser_post_allowed() is allowed


@pytest.mark.parametrize('path', ['/api/auth/request','/api/auth/verify','/api/auth/logout','/reset','/move','/undo-step1'])
def test_cross_origin_rejected_before_mutation(path):
    handler = distributed.Handler.__new__(distributed.Handler)
    handler.path = path
    handler.headers = Message()
    handler.headers['Origin'] = 'https://evil.example'
    handler.coord = Mock()
    handler.reply = Mock()
    handler.do_POST()
    handler.reply.assert_called_once_with({'error':'Cross-origin request forbidden'},403)
    assert not handler.coord.mock_calls


@pytest.mark.parametrize('origin,site,host,allowed', [
    ('http://homenas.lan:8765', 'same-origin', 'homenas.lan:8765', True),
    ('http://homenas.lan:8765', 'cross-site', 'homenas.lan:8765', False),
    ('http://homenas.lan:8765', None, 'homenas.lan:8765', False),
    ('http://evil.example', 'same-origin', 'homenas.lan:8765', False),
    ('http://homenas.lan:8765', 'same-origin', None, False),
])
def test_direct_http_origin(origin, site, host, allowed):
    handler = distributed.Handler.__new__(distributed.Handler)
    handler.headers = Message()
    handler.headers['Origin'] = origin
    if site is not None:
        handler.headers['Sec-Fetch-Site'] = site
    if host is not None:
        handler.headers['Host'] = host
    assert handler.browser_post_allowed() is allowed
