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

## Paxos 消息和值

Paxos 支持有限 JSON 值，包括 `None`、`"TIMEOUT"`、列表和字符串键对象；限制为 64 层嵌套、1 MiB 的规范 JSON 编码。
消息及决定保留独立副本。NaN、无穷值、非字符串对象键和任意 Python 对象会被显式拒绝。
消息字段、成员 ID、ballot 归属及证书成员均在进入协议前校验；重复 ID 和重复投票不能扩大 quorum。

除 Prepare、Promise、Accept、Accepted 和 Decide 外，还包括：

- `PAXOS_NACK`：`proposal_num` 为被拒绝编号，`promised_num` 为更高的承诺编号。
- `PAXOS_LEARN`：用 `proposal_num`、`content` 和 `learn_id` 查询某接受者的实际接受记录。
- 查询回复使用 `PAXOS_ACCEPTED` 并回传 `learn_id`，只有匹配查询的多数直接确认才会形成学习决定。

`retry_interval_ms` 默认 300，`max_retries` 默认 5（模拟器默认配置为 10），均为正整数。
`max_backoff_ms` 默认是重试间隔的四倍，不能小于重试间隔。预算耗尽会切换 ballot，执行上限由模拟器控制。
拒绝数量和原因计数可从 Paxos 节点状态的 `rejected_messages`、`rejection_reasons` 查看。

## Paxos 持久状态与崩溃恢复

在运行中的控制器或事件钩子内调用 `simulator.crash_node(node_id)`、`simulator.restart_node(node_id)`。
重启会重建 Mod 并从同一存储恢复；`supports_crash_recovery()` 默认返回 `False`，Paxos 返回 `True`。
其他尚未实现恢复的协议会拒绝这两个接口，避免将状态清空伪装成安全重启。

```python
from core.storage import FileStateStore

# 每个单值共识实例使用独立目录；.state/ 已被 Git 忽略。
simulator = Simulator(config, state_store=FileStateStore(".state/paxos-run"))
simulator.setup_nodes(["A", "A", "B", "C", "D"])
```

自定义存储实现 `load(node_id)` 和 `save(node_id, snapshot)`，并在 `initialize_node` 前通过
`set_state_store(store)` 注入。`save` 必须在返回前完成持久化，且不能向调用者暴露共享可变状态。
默认内存存储仅在当前模拟进程内保留状态；文件存储用于保存节点状态，不包含完整仿真事件和观察器快照。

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
