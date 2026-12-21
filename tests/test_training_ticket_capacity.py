from email.message import Message
from unittest.mock import Mock

from qwixx_ai import distributed


def test_training_ticket_capacity_returns_service_unavailable(monkeypatch):
    monkeypatch.setattr(distributed, 'BROWSER_TRAINING_ENABLED', True)
    handler = distributed.Handler.__new__(distributed.Handler)
    handler.path = '/api/job'
    handler.headers = Message()
    handler.client_address = ('192.0.2.1', 1234)
    handler.coord = Mock()
    handler.coord.ticket.side_effect = ValueError('Too many outstanding tickets')
    handler.limited = Mock(return_value=False)
    handler.authorized_worker = Mock(return_value=True)
    handler.reply = Mock()
    handler.do_GET()
    handler.reply.assert_called_once_with(
        {'error': 'Training ticket capacity exhausted; retry shortly'}, 503)


def test_peer_ticket_quota_and_expiry(monkeypatch):
    import random
    import threading
    import pytest

    monkeypatch.setattr(distributed.time, 'time', lambda: 1000.0)
    coord = distributed.Coordinator.__new__(distributed.Coordinator)
    coord.lock = threading.Lock()
    coord.pending = {}
    coord.rng = random.Random(1)
    coord.version = 1
    for _ in range(100):
        coord.ticket('peer-a')
    with pytest.raises(ValueError, match='for peer'):
        coord.ticket('peer-a')
    assert coord.ticket('peer-b')['ticket'] in coord.pending
    token = next(iter(coord.pending))
    seed, _, peer = coord.pending[token]
    coord.pending[token] = (seed, 99.0, peer)
    assert coord.ticket('peer-a')['ticket'] in coord.pending
    assert token not in coord.pending


def test_peer_mismatch_does_not_consume_ticket(monkeypatch):
    import random
    import threading
    import pytest

    coord = distributed.Coordinator.__new__(distributed.Coordinator)
    coord.lock = threading.Lock()
    coord.pending = {}
    coord.rng = random.Random(1)
    coord.version = 1
    token = coord.ticket('peer-a')['ticket']
    data = {'ticket': token, 'moves': []}
    with pytest.raises(ValueError, match='Invalid submission'):
        coord.accept(dict(data, reward=100), peer='peer-a')
    for peer in (None, 'peer-b'):
        with pytest.raises(ValueError, match='unknown ticket'):
            coord.accept(data, peer=peer)
    assert token in coord.pending
    with pytest.raises(ValueError, match='Incomplete game'):
        coord.accept(data, peer='peer-a')
    assert token not in coord.pending
    with pytest.raises(ValueError, match='unknown ticket'):
        coord.accept(data, peer='peer-a')


def test_browser_worker_requires_live_session_and_account_quota(monkeypatch):
    monkeypatch.setattr(distributed, 'WORKER_TOKEN', '')
    handler = distributed.Handler.__new__(distributed.Handler)
    handler.headers = {'Cookie': 'qwixx_auth=first'}
    handler.client_address = ('192.0.2.1', 80)
    handler.rate_buckets = {}
    handler.coord = Mock()
    handler.coord.player_stats.authenticate.return_value = None
    assert not handler.authorized_worker()
    handler.coord.player_stats.authenticate.return_value = 'player'
    assert handler.authorized_worker()
    owner = handler.worker_peer()
    assert 'first' not in str(owner)
    for _ in range(600):
        assert not handler.worker_quota_exceeded()
    handler.headers = {'Cookie': 'qwixx_auth=second'}
    assert handler.authorized_worker()
    assert handler.worker_peer() != owner
    handler.client_address = ('192.0.2.2', 80)
    assert handler.worker_quota_exceeded()
    monkeypatch.setattr(distributed, 'WORKER_TOKEN', 'restricted')
    assert not handler.authorized_worker()
