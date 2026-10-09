"""Deterministic event-driven network for consensus-message experiments."""
from collections import deque
from heapq import heappop, heappush
import random
from typing import Dict, List, Optional, Set, Tuple

from .config import PropagationModel, SimulatorConfig, TopologyType
from .message import Message


class NetworkLayer:
    """Routes messages over a topology and schedules deterministic deliveries.

    The random stream is local to a simulation.  Time is simulated in
    milliseconds; no wall-clock sleeping or worker thread is required.
    """

    def __init__(self, config: SimulatorConfig):
        self.config = config
        self.config.validate()
        self.rng = random.Random(config.random_seed)
        self.current_time_ms = 0
        self._sequence = 0
        self._events: List[Tuple[int, int, int, Message]] = []
        self.adjacency_list: List[List[int]] = []

        self.total_messages_sent = 0       # successful link transmissions
        self.total_messages_delivered = 0  # packets delivered to node queues
        self.total_messages_dropped = 0
        self.total_duplicate_messages = 0
        self.total_messages_blocked = 0
        self.build_topology()

    def build_topology(self):
        count = self.config.num_nodes
        self.adjacency_list = [[] for _ in range(count)]
        topology = self.config.topology
        if topology == TopologyType.FULLY_CONNECTED:
            for src in range(count):
                self.adjacency_list[src] = [dst for dst in range(count) if dst != src]
        elif topology == TopologyType.STAR:
            for node_id in range(1, count):
                self.adjacency_list[0].append(node_id)
                self.adjacency_list[node_id].append(0)
        elif topology == TopologyType.P2P:
            for node_id in range(count):
                for neighbor in ((node_id + 1) % count, (node_id - 1) % count):
                    if neighbor != node_id and neighbor not in self.adjacency_list[node_id]:
                        self.adjacency_list[node_id].append(neighbor)
        elif topology == TopologyType.CUSTOM:
            matrix = self.config.custom_topology
            if len(matrix) != count or any(len(row) != count for row in matrix):
                raise ValueError("custom_topology must be a num_nodes x num_nodes matrix")
            for src, row in enumerate(matrix):
                self.adjacency_list[src] = [dst for dst, connected in enumerate(row) if connected and dst != src]

    def apply_topology(self, adjacency_list: List[List[int]]):
        if len(adjacency_list) != self.config.num_nodes:
            raise ValueError("topology Mod returned the wrong number of nodes")
        valid = set(range(self.config.num_nodes))
        cleaned = []
        for source, neighbors in enumerate(adjacency_list):
            row = sorted(set(neighbors))
            if any(target not in valid or target == source for target in row):
                raise ValueError("topology Mod returned an invalid adjacency list")
            cleaned.append(row)
        self.adjacency_list = cleaned

    def can_communicate(self, from_node: int, to_node: int) -> bool:
        if not (0 <= from_node < self.config.num_nodes and 0 <= to_node < self.config.num_nodes):
            return False
        if self.config.network_condition.enable_partition:
            isolated = self.config.network_condition.partition_nodes
            if (from_node in isolated) != (to_node in isolated):
                return False
        return to_node in self.adjacency_list[from_node]

    def _shortest_path(self, source: int, target: int) -> Optional[List[int]]:
        if source == target:
            return [source]
        queue = deque([(source, [source])])
        seen = {source}
        while queue:
            current, path = queue.popleft()
            for neighbor in sorted(self.adjacency_list[current]):
                if neighbor in seen or not self.can_communicate(current, neighbor):
                    continue
                if neighbor == target:
                    return path + [neighbor]
                seen.add(neighbor)
                queue.append((neighbor, path + [neighbor]))
        return None

    def send_message(self, msg: Message):
        if not 0 <= msg.sender_id < self.config.num_nodes:
            raise ValueError(f"invalid sender_id: {msg.sender_id}")
        if msg.receiver_id == -1:
            self._broadcast_message(msg)
        else:
            self._unicast_message(msg)

    def _broadcast_message(self, msg: Message):
        self.broadcast_with_model(msg, self.config.propagation_model)

    def broadcast_with_model(self, msg: Message, model: PropagationModel):
        if model == PropagationModel.DIRECT:
            # Direct means one logical unicast to every reachable node.  The
            # underlying topology still routes the packet across multiple hops.
            for target in range(self.config.num_nodes):
                if target != msg.sender_id:
                    path = self._shortest_path(msg.sender_id, target)
                    if path:
                        self._schedule_path(msg, path, target)
        elif model == PropagationModel.GOSSIP:
            self._propagate_tree(msg, random_fanout=True)
        elif model == PropagationModel.FLOODING:
            self._propagate_tree(msg, random_fanout=False)
        elif model == PropagationModel.TREE:
            self._propagate_tree(msg, random_fanout=False, deterministic_tree=True)

    def _propagate_tree(
        self,
        msg: Message,
        *,
        random_fanout: bool,
        deterministic_tree: bool = False,
    ):
        """Build a propagation tree and deliver to every node it reaches."""
        source = msg.sender_id
        seen: Set[int] = {source}
        frontier: List[Tuple[int, List[int], int, int]] = [
            (source, [source], min(msg.ttl, self.config.gossip_ttl), 0)
        ]
        while frontier:
            current, path, ttl, elapsed = frontier.pop(0)
            if ttl <= 0:
                continue
            candidates = [
                node for node in self.adjacency_list[current]
                if node not in seen and self.can_communicate(current, node)
            ]
            if random_fanout:
                self.rng.shuffle(candidates)
                candidates = candidates[: self.config.gossip_fanout]
            else:
                candidates.sort()
            for neighbor in candidates:
                next_path = path + [neighbor]
                next_elapsed = self._schedule_tree_edge(msg, neighbor, ttl - 1, next_path, elapsed)
                if (
                    next_elapsed is None
                    and random_fanout
                    and self.rng.random() < self.config.gossip_retry_rate
                ):
                    next_elapsed = self._schedule_tree_edge(msg, neighbor, ttl - 1, next_path, elapsed)
                if next_elapsed is not None:
                    seen.add(neighbor)
                    frontier.append((neighbor, next_path, ttl - 1, next_elapsed))

    def _unicast_message(self, msg: Message):
        if not 0 <= msg.receiver_id < self.config.num_nodes:
            raise ValueError(f"invalid receiver_id: {msg.receiver_id}")
        path = self._shortest_path(msg.sender_id, msg.receiver_id)
        if path:
            self._schedule_path(msg, path, msg.receiver_id)
        else:
            self.total_messages_blocked += 1

    def _link_latency(self) -> int:
        condition = self.config.network_condition
        return self.rng.randint(condition.min_latency, condition.max_latency)

    def _link_succeeds(self) -> bool:
        if self.rng.random() < self.config.network_condition.packet_loss_rate:
            self.total_messages_dropped += 1
            return False
        self.total_messages_sent += 1
        return True

    def _schedule_path(self, msg: Message, path: List[int], target: int):
        elapsed = 0
        for _src, _dst in zip(path, path[1:]):
            if not self._link_succeeds():
                return
            elapsed += self._link_latency()
        target_msg = msg.clone()
        target_msg.receiver_id = target
        target_msg.seen_nodes.update(path)
        target_msg.ttl = max(0, msg.ttl - max(0, len(path) - 1))
        self._schedule_delivery(target, target_msg, self.current_time_ms + elapsed)

    def _schedule_tree_edge(
        self,
        msg: Message,
        target: int,
        ttl: int,
        path: List[int],
        elapsed: int,
    ) -> Optional[int]:
        if not self._link_succeeds():
            return None
        next_elapsed = elapsed + self._link_latency()
        target_msg = msg.clone()
        target_msg.receiver_id = target
        target_msg.ttl = ttl
        target_msg.seen_nodes.update(path)
        self._schedule_delivery(target, target_msg, self.current_time_ms + next_elapsed)
        return next_elapsed

    def _schedule_delivery(self, target: int, msg: Message, delivery_time: int):
        self._sequence += 1
        heappush(self._events, (delivery_time, self._sequence, target, msg))
        if self.rng.random() < self.config.network_condition.duplicate_rate:
            self._sequence += 1
            self.total_duplicate_messages += 1
            duplicate = msg.clone()
            heappush(self._events, (delivery_time + 1, self._sequence, target, duplicate))

    def has_pending_messages(self) -> bool:
        return bool(self._events)

    def next_delivery_time(self) -> Optional[int]:
        return self._events[0][0] if self._events else None

    def pop_next_message(self) -> Optional[Tuple[int, Message]]:
        if not self._events:
            return None
        delivery_time, _sequence, target, msg = heappop(self._events)
        self.current_time_ms = delivery_time
        self.total_messages_delivered += 1
        return target, msg

    def receive_messages(self, node_id: int) -> List[Message]:
        """Compatibility helper: return events for one node due at current time."""
        ready: List[Message] = []
        retained: List[Tuple[int, int, int, Message]] = []
        while self._events and self._events[0][0] <= self.current_time_ms:
            event = heappop(self._events)
            if event[2] == node_id:
                ready.append(event[3])
                self.total_messages_delivered += 1
            else:
                retained.append(event)
        for event in retained:
            heappush(self._events, event)
        return ready

    def record_defense_block(self):
        self.total_messages_blocked += 1

    def get_statistics(self) -> Dict[str, int]:
        return {
            "total_messages_sent": self.total_messages_sent,
            "total_messages_delivered": self.total_messages_delivered,
            "total_messages_dropped": self.total_messages_dropped,
            "total_duplicate_messages": self.total_duplicate_messages,
            "total_messages_blocked": self.total_messages_blocked,
        }
