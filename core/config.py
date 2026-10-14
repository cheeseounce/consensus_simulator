"""Configuration and result models for the consensus-message simulator."""
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict, List, Set


class TopologyType(Enum):
    FULLY_CONNECTED = "fully_connected"
    STAR = "star"
    P2P = "p2p"
    CUSTOM = "custom"


class PropagationModel(Enum):
    DIRECT = "direct"
    GOSSIP = "gossip"
    FLOODING = "flooding"
    TREE = "tree"


@dataclass
class NetworkCondition:
    min_latency: int = 10
    max_latency: int = 100
    packet_loss_rate: float = 0.0
    duplicate_rate: float = 0.0
    enable_partition: bool = False
    partition_nodes: Set[int] = field(default_factory=set)

    def validate(self) -> None:
        if self.min_latency < 0 or self.max_latency < self.min_latency:
            raise ValueError("network latency must satisfy 0 <= min_latency <= max_latency")
        for name, value in (
            ("packet_loss_rate", self.packet_loss_rate),
            ("duplicate_rate", self.duplicate_rate),
        ):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1")


@dataclass
class SimulatorConfig:
    # Simulation
    num_nodes: int = 5
    num_malicious_nodes: int = 0
    max_simulation_time: int = 10_000
    max_events: int = 100_000
    tick_interval_ms: int = 100
    random_seed: int = 42
    enable_detailed_logging: bool = True
    consensus_latency_sla_ms: int = 2_000
    consensus_contract: str = "auto"
    decision_observation_ms: int = 0

    # Network
    topology: TopologyType = TopologyType.FULLY_CONNECTED
    propagation_model: PropagationModel = PropagationModel.DIRECT
    network_condition: NetworkCondition = field(default_factory=NetworkCondition)
    gossip_fanout: int = 3
    gossip_ttl: int = 10
    gossip_retry_rate: float = 0.5
    custom_topology: List[List[bool]] = field(default_factory=list)

    # Active policies are normally set through ModLoader; these fields make
    # configurations serialisable and are honoured by higher-level runners.
    active_consensus_mod: str = ""
    active_propagation_mod: str = ""
    active_malicious_mod: str = ""
    mod_configs: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    # Defensive agent
    enable_defense: bool = False
    defense_profile: str = "adaptive"
    defense_strategy_file: str = "configs/defense_strategies.json"
    attack_goal: str = "disrupt consensus availability"

    def validate(self) -> None:
        if self.num_nodes < 1:
            raise ValueError("num_nodes must be positive")
        if not 0 <= self.num_malicious_nodes < self.num_nodes:
            raise ValueError("num_malicious_nodes must be in [0, num_nodes)")
        if self.max_simulation_time <= 0 or self.max_events <= 0:
            raise ValueError("simulation limits must be positive")
        if self.tick_interval_ms <= 0:
            raise ValueError("tick_interval_ms must be positive")
        if self.consensus_contract not in {"auto", "paxos", "raft", "pbft"}:
            raise ValueError("unsupported consensus correctness contract")
        if self.decision_observation_ms < 0:
            raise ValueError("decision_observation_ms must be nonnegative")
        if self.gossip_fanout < 1 or self.gossip_ttl < 1:
            raise ValueError("gossip_fanout and gossip_ttl must be positive")
        self.network_condition.validate()

    def get_mod_config(self, mod_id: str) -> Dict[str, Any]:
        return dict(self.mod_configs.get(mod_id, {}))

    def set_mod_config(self, mod_id: str, config: Dict[str, Any]):
        self.mod_configs[mod_id] = dict(config)


@dataclass
class SimulationResult:
    # Consensus correctness and performance
    consensus_latency_ms: int = -1
    consensus_reached: bool = False
    final_consensus_value: Any = None
    agreement_rate: float = 0.0
    safety_violation: bool = False
    correctness_passed: bool = False
    correctness_violations: List[Dict[str, Any]] = field(default_factory=list)
    termination_reason: str = "unknown"

    # Network and processing cost
    total_messages_sent: int = 0
    total_messages_delivered: int = 0
    total_messages_dropped: int = 0
    total_messages_blocked: int = 0
    total_duplicate_messages: int = 0
    processed_messages: int = 0
    simulated_time_ms: int = 0
    wall_time_ms: int = 0

    # Security outcome
    attack_success: bool = False
    attack_stage_count: int = 0
    defense_detected: bool = False
    defense_response_time_ms: int = -1
    defense_actions: int = 0
    quarantined_nodes: List[int] = field(default_factory=list)
    reward: float = 0.0

    # Scenario metadata
    num_nodes: int = 0
    num_malicious_nodes: int = 0
    random_seed: int = 0
    extra_metrics: Dict[str, Any] = field(default_factory=dict)
    timeline: List[Dict[str, Any]] = field(default_factory=list)

    def set_metric(self, key: str, value: Any):
        self.extra_metrics[key] = value

    def get_metric(self, key: str, default=None):
        return self.extra_metrics.get(key, default)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
