import threading

import pytest
from qwixx_ai import distributed


@pytest.fixture
def handler(monkeypatch):
    monkeypatch.setattr(distributed.time, 'monotonic', lambda: 100.0)
    h = distributed.Handler.__new__(distributed.Handler)
    h.rate_lock = threading.Lock()
    h.rate_buckets = {}
    h.rate_bucket_capacity = 2
    h.client_address = ('new', 1234)
    return h


@pytest.mark.parametrize('category', ['general', 'training', 'game'])
def test_capacity_rejects_new_keys_without_evicting_active_quotas(handler, category):
    handler.rate_buckets.update({('a', 'general'): [99.0], ('b', 'game'): [99.0]})
    assert handler._rate_limited(category, 2)
    assert len(handler.rate_buckets) == 2
    assert ('new', category) not in handler.rate_buckets


def test_capacity_reclaims_expired_keys(handler):
    handler.rate_buckets.update({('a', 'general'): [40.0], ('b', 'game'): [99.0]})
    assert not handler.limited()
    assert handler.rate_buckets == {('b', 'game'): [99.0], ('new', 'general'): [100.0]}


def test_existing_client_retains_quota_at_capacity(handler):
    handler.rate_buckets.update({('new', 'game'): [99.0], ('b', 'game'): [99.0]})
    handler.game_limit_per_minute = 2
    assert not handler.game_limited()
    assert handler.game_limited()
    assert len(handler.rate_buckets) == 2


def test_training_and_general_quotas_are_independent(handler):
    handler.rate_buckets[('new', 'general')] = [99.0] * 120
    assert handler.limited()
    assert not handler.limited(training=True)
    assert handler.rate_buckets[('new', 'training')] == [100.0]
