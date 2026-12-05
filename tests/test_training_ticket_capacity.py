from unittest.mock import Mock

from qwixx_ai import distributed


def test_training_ticket_capacity_returns_service_unavailable(monkeypatch):
    monkeypatch.setattr(distributed, 'BROWSER_TRAINING_ENABLED', True)
    handler = distributed.Handler.__new__(distributed.Handler)
    handler.path = '/api/job'
    handler.coord = Mock()
    handler.coord.ticket.side_effect = ValueError('Too many outstanding tickets')
    handler.limited = Mock(return_value=False)
    handler.authorized_worker = Mock(return_value=True)
    handler.reply = Mock()
    handler.do_GET()
    handler.reply.assert_called_once_with(
        {'error': 'Training ticket capacity exhausted; retry shortly'}, 503)
