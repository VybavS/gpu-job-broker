from datetime import datetime, timedelta, timezone

import pytest

from broker.clock import SimClock
from broker.costs import node_cost
from broker.models import NodeState
from broker.provider import CapacityUnavailable, FakeProvider, NodeLimitReached

START = datetime(2025, 3, 3, tzinfo=timezone.utc)


def make_provider(**settings):
    """A provider with no random problems unless a test asks for them."""
    settings = {"never_ready_rate": 0, "outage_rate": 0, **settings}
    return FakeProvider(SimClock(START), **settings)


def minutes(n):
    return timedelta(minutes=n)


def test_node_becomes_ready_after_4_to_8_minutes():
    delays = set()
    for seed in range(200):
        provider = make_provider(seed=seed)
        node = provider.launch_node("gpu-s")
        assert node.state is NodeState.STARTING and node.ready_at is None
        provider.clock.advance(minutes(60))
        provider.refresh()
        assert node.state is NodeState.READY
        delays.add(node.ready_at - START)
    assert minutes(4) <= min(delays) < minutes(5)
    assert minutes(7) < max(delays) <= minutes(8)


def test_node_that_never_becomes_ready_fails_and_bills_15_minutes():
    provider = make_provider(never_ready_rate=1)
    node = provider.launch_node("gpu-l")
    provider.clock.advance(minutes(14))
    provider.refresh()
    assert node.state is NodeState.STARTING

    provider.clock.advance(minutes(60))  # noticed late, but recorded at 15 minutes
    provider.refresh()
    assert node.state is NodeState.FAILED
    assert node.ended_at == START + minutes(15)
    assert node_cost(node, provider.clock.now) == pytest.approx(8.50 / 4)
    assert provider.alive_nodes() == []


def test_about_3_percent_of_launches_never_become_ready():
    provider = FakeProvider(SimClock(START), outage_rate=0)
    for _ in range(3000):
        node = provider.launch_node("gpu-s")
        provider.clock.advance(minutes(20))
        provider.terminate_node(node.id)
    failed = sum(n.state is NodeState.FAILED for n in provider.nodes.values())
    assert 0.02 < failed / 3000 < 0.04


def test_capacity_problems_last_a_while_then_clear():
    provider = make_provider(outage_rate=1)
    with pytest.raises(CapacityUnavailable):
        provider.launch_node("gpu-s")
    length = provider.outage_until - START
    assert minutes(5) <= length <= minutes(30)

    provider.outage_rate = 0  # no new outage, but the current one continues
    provider.clock.advance(length - timedelta(seconds=1))
    with pytest.raises(CapacityUnavailable):
        provider.launch_node("gpu-l")
    assert provider.nodes == {}  # refused launches are never billed

    provider.clock.advance(timedelta(seconds=1))
    assert provider.launch_node("gpu-s").state is NodeState.STARTING


def test_at_most_10_nodes_alive():
    provider = make_provider()
    nodes = [provider.launch_node("gpu-s") for _ in range(10)]
    with pytest.raises(NodeLimitReached):
        provider.launch_node("gpu-s")
    provider.terminate_node(nodes[0].id)
    provider.launch_node("gpu-s")


@pytest.mark.parametrize("alive_minutes, cost", [(3, 0.75), (10, 0.75), (60, 4.50)])
def test_billing_is_per_second_with_10_minute_minimum(alive_minutes, cost):
    provider = make_provider()
    node = provider.launch_node("gpu-m")
    provider.clock.advance(minutes(alive_minutes))
    provider.terminate_node(node.id)
    assert node_cost(node, provider.clock.now) == pytest.approx(cost)


def test_billing_stops_at_termination_even_if_repeated():
    provider = make_provider()
    node = provider.launch_node("gpu-s")
    provider.clock.advance(minutes(30))
    provider.terminate_node(node.id)
    provider.clock.advance(minutes(30))
    provider.terminate_node(node.id)
    assert node_cost(node, provider.clock.now) == pytest.approx(0.50)


def test_terminating_while_starting_cancels_startup():
    provider = make_provider()
    node = provider.launch_node("gpu-s")
    provider.terminate_node(node.id)
    provider.clock.advance(minutes(60))
    provider.refresh()
    assert node.state is NodeState.TERMINATED and node.ready_at is None
    assert provider.next_event_at() is None


def test_same_seed_gives_same_results():
    def run():
        provider = FakeProvider(SimClock(START), seed=7)
        results = []
        for _ in range(100):
            try:
                node = provider.launch_node("gpu-s")
                provider.clock.advance(minutes(20))
                provider.terminate_node(node.id)
                results.append((node.state, node.ready_at))
            except CapacityUnavailable:
                provider.clock.advance(minutes(1))
                results.append("no capacity")
        return results

    results = run()
    assert results == run()
    assert "no capacity" in results
