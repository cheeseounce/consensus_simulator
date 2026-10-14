# 核心 API

## 运行一次模拟

```python
from core.config import SimulatorConfig
from core.simulator import Simulator
from mod_system.mod_loader import mod_loader

mod_loader.add_mod_directory("mods/consensus")
mod_loader.load_all_mods()
mod_loader.set_active_policy("consensus", "paxos_basic")

config = SimulatorConfig(random_seed=42, enable_detailed_logging=False)
simulator = Simulator(config)
simulator.setup_nodes(["A", "A", "A", "B", "B"])
result = simulator.run()
print(result.to_dict())
```

## `SimulatorConfig`

主要字段：`num_nodes`、`num_malicious_nodes`、`max_simulation_time`、`max_events`、`random_seed`、`topology`、`propagation_model`、`network_condition`、`enable_defense`、`defense_profile`、`attack_goal`、`mod_configs`。

调用 `validate()` 会检查节点数、恶意节点数量、概率、延迟、TTL 和运行上限。

`consensus_contract` 可设为 `auto`（默认）、`paxos`、`raft` 或 `pbft`。
`decision_observation_ms` 指所有诚实节点首次决定后继续观察的模拟时间，默认 0；动态评估设为 300。
观察窗口内诚实节点继续接收消息和 tick，以检查后续决定变化；首次决定值与首次完成时间保持不变。

## `SimulationResult`

`to_dict()` 返回可 JSON 序列化的数据，包括共识正确性、网络成本、安全结果、蓝队响应、奖励、扩展指标和事件时间线。

`correctness_passed` 表示本次轨迹通过安全性/证据检查；它与活性指标 `consensus_reached` 分开统计。
`correctness_violations` 记录违规类型、节点 ID 和模拟时间，类型包括 `invalid_value`、`agreement_violation`、
`decision_reversal`、`missing_quorum_evidence`、`unsupported_contract`。
`extra_metrics.correctness` 还包含契约版本、协议和 quorum 阈值。
动态 worker 的顶层 `correctness_passed` 进一步包含基线与恢复场景的活性准入；失败时返回
`status="correctness_failed"` 和零目标得分，`execution_success_rate` 仍如实表示代码是否完成执行。

## 决定后的节点生命周期

共识 Mod 可以覆盖 `should_continue_after_decision(node_id) -> bool`，默认返回 `False`。
返回 `True` 时，节点已记录最终值和首次完成时间，但继续接收消息和周期 tick，直到仿真结束或显式停止。
Mod 需要自行避免决定后再次发起提案。Paxos 使用这一接口向落后节点回复保存的 `PAXOS_DECIDE`。

## 攻击链

```python
from security.attack_chain import AttackIntentParser, RedAgent

chain = AttackIntentParser().parse("破坏共识可用性")
agent = RedAgent(chain.goal)
```

每个阶段包含 ID、动作、参数、依赖和成功条件。可把实现 `plan(goal) -> AttackChain` 的 LLM planner 注入 `AttackIntentParser`。

## 蓝队

```python
from security.blue_agent import BlueDefenseAgent

blue = BlueDefenseAgent("adaptive", malicious_node_ids={0})
```

`inspect_message(receiver_id, message, time_ms)` 返回是否允许投递；`metrics()` 返回检测、响应、动作、误报和隔离结果。

## 多轮博弈

```python
from game.evolution import RedBlueEvolution

runner = RedBlueEvolution("knowledge/strategy_repository.json", seed=42)
summary = runner.run(rounds=6)
```

## 事件钩子

使用 `mod_loader.get_hooks().register(name, callback, priority)`。支持模拟器、节点、消息、提案、共识和网络分区生命周期。回调明确返回 `False` 时中断同一钩子链。
