"""What nodes cost. Per-team reporting is added on top of this later."""

from datetime import datetime

from broker.models import Node

MINIMUM_BILLED_SECONDS = 10 * 60


def billed_seconds(node: Node, now: datetime) -> float:
    """Seconds billed so far, from launch until the node ended (or now)."""
    end = node.ended_at or now
    return max((end - node.launched_at).total_seconds(), MINIMUM_BILLED_SECONDS)


def node_cost(node: Node, now: datetime) -> float:
    return billed_seconds(node, now) * node.type.price_per_hour / 3600
