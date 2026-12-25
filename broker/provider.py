"""A fake cloud provider with realistic problems. Nothing real is rented.

Assumptions, where the brief leaves room:
- A capacity outage affects every node type and lasts 5 to 30 minutes.
- A node that never becomes ready is billed until the provider reports the
  failure, 15 minutes after launch. It then stops billing and frees its slot.
"""

from datetime import datetime, timedelta
from random import Random

from broker.clock import SimClock
from broker.models import NODE_TYPES, Node, NodeState

MAX_ALIVE_NODES = 10
READY_SECONDS = (4 * 60, 8 * 60)
FAILURE_REPORTED_AFTER = timedelta(minutes=15)
OUTAGE_MINUTES = (5, 30)


class LaunchError(Exception):
    """The provider refused to launch a node. Nothing was started or billed."""


class CapacityUnavailable(LaunchError):
    """The provider has no machines to give right now."""


class NodeLimitReached(LaunchError):
    """The maximum number of nodes is already alive."""


class FakeProvider:
    def __init__(
        self,
        clock: SimClock,
        seed: int = 1,
        never_ready_rate: float = 0.03,
        outage_rate: float = 0.05,
    ):
        self.clock = clock
        self.seed = seed
        self.never_ready_rate = never_ready_rate
        self.outage_rate = outage_rate  # chance that a launch attempt starts an outage
        self.nodes: dict[str, Node] = {}
        self.attempts = 0
        self.outage_until: datetime | None = None
        # When each starting node will be ready or fail. Saved with the rest of the
        # state, but the scheduler must not look: a real cloud would not tell it.
        self.boot_plan: dict[str, tuple[datetime, NodeState]] = {}

    def launch_node(self, type_name: str) -> Node:
        node_type = NODE_TYPES[type_name]
        self.refresh()
        now = self.clock.now
        if len(self.alive_nodes()) >= MAX_ALIVE_NODES:
            raise NodeLimitReached(f"{MAX_ALIVE_NODES} nodes are already alive")
        if self.outage_until and now < self.outage_until:
            raise CapacityUnavailable(type_name)

        # One generator per attempt: the same seed always gives the same results,
        # and after a restart only the attempt number has to be restored.
        self.attempts += 1
        rng = Random(f"{self.seed}:{self.attempts}")
        if rng.random() < self.outage_rate:
            self.outage_until = now + timedelta(minutes=rng.randint(*OUTAGE_MINUTES))
            raise CapacityUnavailable(type_name)

        node = Node(id=f"node-{len(self.nodes) + 1}", type=node_type, launched_at=now)
        if rng.random() < self.never_ready_rate:
            plan = (now + FAILURE_REPORTED_AFTER, NodeState.FAILED)
        else:
            plan = (now + timedelta(seconds=rng.randint(*READY_SECONDS)), NodeState.READY)
        self.nodes[node.id] = node
        self.boot_plan[node.id] = plan
        return node

    def terminate_node(self, node_id: str) -> None:
        """End a node and its billing. Repeating the call is harmless."""
        self.refresh()
        node = self.nodes[node_id]
        if node.ended_at is None:
            node.state = NodeState.TERMINATED
            node.ended_at = self.clock.now
            self.boot_plan.pop(node_id, None)

    def refresh(self) -> None:
        """Apply every startup result that is due by now, at the time it happened."""
        for node_id, (due, result) in list(self.boot_plan.items()):
            if due > self.clock.now:
                continue
            node = self.nodes[node_id]
            node.state = result
            if result is NodeState.READY:
                node.ready_at = due
            else:
                node.ended_at = due
            del self.boot_plan[node_id]

    def alive_nodes(self) -> list[Node]:
        return [n for n in self.nodes.values() if n.ended_at is None]

    def next_event_at(self) -> datetime | None:
        """For the simulator only: when to move the clock to next."""
        return min((due for due, _ in self.boot_plan.values()), default=None)
