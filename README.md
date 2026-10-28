# 共识消息智能攻防靶场

这是一个限定在**共识消息层**的轻量化 AI 红蓝对抗原型。它不模拟交易、区块、账本、分叉、挖矿、权益、智能合约或其他链上状态。

## 已实现能力

- 确定性离散事件仿真，支持随机种子复现。
- Paxos、PBFT、Raft 单值共识消息流程。
- 全连接、星型、环形 P2P、自定义拓扑。
- Direct、Gossip、Flooding、Tree 传播，包含多跳、延迟、丢包、重复和分区。
- 高层攻击目标解析、多阶段攻击链和可执行攻击 Mod。
- 消息速率、重放和异常提案号检测；告警、阻断、限流与节点隔离。
- 四档可配置防御策略及可选 LLM 策略顾问。
- 通过 LLaMA-Factory 在本机共享加载一份 Qwen 7B，参与攻击规划、防御决策和复盘传承。
- 多轮红蓝博弈、epsilon-greedy 策略优化、经验回放、创新性评分和规则蒸馏。
- 实时事件采集、多维评分、奖励反馈和基线对照。
- LLM Mod 生成、唯一 ID 归一化、静态安全校验、同提示 DPO 偏好数据。
- 本地 Web 控制台和 JSON API。

## 快速开始

项目核心只依赖 Python 3.9+ 标准库。

```bash
python main.py
python -m unittest discover -s tests -v
python pipeline.py local --rounds 6
python platform_server.py --port 8080
```

浏览器访问 `http://127.0.0.1:8080`。

## 主要流程

```text
攻击目标
  → AttackIntentParser / 可选 LLM planner
  → 多阶段 AttackChain
  → 恶意节点 Mod 执行消息操作
  → 确定性网络传递
  → 蓝队实时检测并调整策略
  → 共识节点处理消息
  → 动态评估与奖励
  → bandit 更新 + 规则蒸馏 + 策略仓库
  → 下一轮
```

本地闭环产物：

- `training/data/instruction_seed.jsonl`：领域指令种子。
- `evaluation_results/evolution_summary.json`：多轮评估结果。
- `knowledge/strategy_repository.json`：策略、回放经验和蒸馏规则。

## 命令

```bash
# 内置场景和 Mod
python main.py
python main.py list-mods
python main.py interactive

# 本地红蓝持续博弈
python run_experiment.py --rounds 10 --seed 42

# 跨平台分阶段流水线
python pipeline.py local --rounds 6
python pipeline.py generate --base_url http://127.0.0.1:8000/v1 --model your-model
python pipeline.py evaluate
python pipeline.py preferences
python pipeline.py train --dry-run

# 生成报告
python scripts/generate_report.py
```

## 本地 LLM 红蓝闭环

已配置本机 `llama_factory` Conda 环境和 `Qwen2___5-Coder-7B-Instruct` 模型目录。
在项目目录运行：

```powershell
conda activate llama_factory
python -B pipeline.py local --llm --rounds 2
```

使用 `configs/local_llm.json` 中的本地权重，经 LLaMA-Factory 的 `ChatModel` API 做
NF4 4-bit 推理。红方、蓝方和复盘共用一份模型，顺序调用，适配 8GB 显存。
无需启动 API 服务；模型权重和分词器仅从本地读取。

每轮执行：

1. 红方读取目标、最近三轮成绩和历史经验，由 LLM 输出经过动作/参数校验的攻击链。
2. 蓝方读取公开网络条件和历史表现，由同一 LLM 的独立防御提示制定初始参数。
3. 执行基线与攻击仿真；首次出现可疑消息时，蓝方再调用 LLM 调整防御。
4. 将真实仿真成绩、奖励、攻击阶段执行结果和防御动作交给 LLM 复盘。
5. 保存复盘规则和经验，注入下一轮提示以及蓝方初始参数；重新启动也会恢复知识。

默认每轮最多四个决策点（规划、初始防御、一次运行中调整、复盘），降低本地推理开销。
`--llm-defense-calls` 可修改运行中调用预算，`--llm-config` 可更换配置。
JSON 格式错误最多重试一次；动作、类型或参数校验失败时也允许模型自行修正一次。
这些修正会增加实际调用数并逐次留痕；仍失败会停止并留下失败记录，不会自动换用固定脚本。

LLM 模式产物单独保存，不覆盖原规则模式记录：

- `evaluation_results/llm_evolution_summary.json`：每轮真实模型输出、策略变化、评分、模型版本及调用统计。
- `evaluation_results/llm_evolution_summary_calls.jsonl`：逐次追加完整提示、原始回答、token 数和真实推理耗时。
- `evaluation_results/llm_evolution_summary_calls_validation.jsonl`：按运行编号和调用编号关联的结构校验结果，包括被拒绝回答及原因。
- `evaluation_results/llm_evolution_summary_instructions.jsonl`：仅导出通过结构校验的待审核指令样本；这不代表回答事实正确或策略有效。
- `knowledge/llm_strategy_repository.json`：可跨运行继承的策略、奖励、复盘和规则。

重复执行命令会继续已有仓库的轮次和知识。独立对照实验可通过 `--repository` 与 `--output` 指定新路径。
仿真时间与模型真实推理耗时分别统计：蓝方策略决策期间模拟时钟暂停，因此模拟响应时间不代表真实部署响应时间。
这条流程实现的是“推理—评估—反馈—经验更新”闭环；不会自动微调模型权重。配置中的
`adapter_name_or_path` 可加载之后训练得到的 LoRA，现有 DPO 流程保留为单独阶段。

完成真实模型运行后，可核验跨轮反馈并生成独立报告：

```powershell
python -B scripts/verify_llm_loop.py
python -B scripts/generate_report.py --evolution-summary evaluation_results/llm_evolution_summary.json --output-dir reports/llm
```

## LLM 代码生成与训练（可选）

```bash
pip install -r requirements-llm.txt
python llm_generator/mod_generator.py \
  --base_url http://127.0.0.1:8000/v1 \
  --model your-model \
  --candidates_per_prompt 2
```

每个提示至少生成两个候选，评估后才能产生有效 DPO 偏好对。训练需要另行安装与本机 CUDA 匹配的 PyTorch 和 LLaMA-Factory。

生成代码只允许受限导入和 Mod API，不应把该静态校验当作操作系统级沙箱；评估未知来源代码时仍应使用容器或受限账户。

## 动态闭环：共识代码 + 攻击代码共同演化

`pipeline.py dynamic` 现在默认运行**共识代码与攻击代码联合演化**；传
`--attack-only` 可以退回原来的攻击代码单侧演化。

```powershell
conda activate llama_factory
python -B pipeline.py dynamic --cycles 2 --candidates 3 --revisions 2
```

启用 `--train` 后，会先自动构造“实测更好的代码 vs 实测更差的代码”偏好对，
然后用本地 Qwen 1.5B 的 4-bit 权重和 LoRA 做 DPO 训练，默认完整遍历全部偏好对三轮，再在留出种子上门控：

```powershell
python -B pipeline.py dynamic --cycles 2 --candidates 3 --revisions 2 --train
```

默认直接训练会在加载 GPU 权重前检查所有样本的完整提示与两个回答，长度上限为 8192 token；
超过上限会明确报错，不会截断回答。单独运行 `training/train_dynamic.py` 时可用 `--max-length`
调整上限、`--epochs` 调整遍历轮数，或用 `--max-steps` 显式限制优化步数。
可选 LLaMA-Factory CLI 后端使用相同长度配置，其实际截断行为仍由该后端管理。

每一轮执行：

1. **生成候选代码**：LLM 不写整份模板，而是写核心 `step()` 机制；项目补齐导入、类、元数据和必需方法，再做静态校验。
2. **在线重规划**：把当前最优候选的源码和实测结果交回 LLM，生成同一提示下的多个修订候选并再次验证。
3. **固定尺子验证**：攻击候选始终对固定 Paxos 评估，共识候选始终对固定 dos_attack 评估，避免“对手变弱导致分数虚高”。
4. **偏好数据与 DPO**：优先使用同提示偏好对；不足时回退到“最佳实测代码 vs 最差可执行代码”，并保留来源、分数和哈希。
5. **门控晋升**：DPO 适配器只有在留出种子上超过阈值才写入 `configs/active_dynamic_adapter.json`，下次运行自动加载。

关键产物：

- `dynamic_artifacts/coevolution/coevolution.json`：全部候选、验证结果、偏好清单和门控结果。
- `dynamic_artifacts/coevolution/candidates/consensus/` 与 `.../malicious/`：生成并通过执行的共识/攻击源码。
- `dynamic_artifacts/coevolution/showcase.json`：基线、只替换攻击、只替换共识、同时替换四种组合的对比。
- `training/data/dynamic_coevolution_dpo.jsonl` 及 `.manifest.json`：自动生成的 DPO 偏好数据。
- `dynamic_artifacts/dpo_adapter/`：真实训练得到的 LoRA 适配器。

默认 `configs/dynamic_llm.json` 使用 Qwen2.5-Coder-1.5B，便于在 8GB 显存上完整跑通；
`configs/dynamic_llm_7b.json` 保留 7B 推理配置。生成代码的静态校验不是操作系统级沙箱；
正式评估未知代码时仍应在受限账户或容器中运行。

跨运行汇总实测最优代码：

```powershell
python -B dynamic_loop/final_showcase.py `
  --runs dynamic_artifacts/coevolution_run/coevolution.json `
         dynamic_artifacts/coevolution_run3/coevolution.json `
  --output reports/final_showcase.json
```

该命令会在留出种子上重新评估所有候选，再挑选真实表现最好的攻击代码和共识代码。
本项目一次真实运行的汇总结果示例：

- 基线攻击得分：`9.287`
- 最优演化攻击得分：`13.722`
- 基线共识得分：`81.921`
- 最优演化共识得分：`82.133`

对应代码和完整指标保存在 `reports/final_showcase.json`。

## Web API

- `GET /api/health`
- `GET /api/strategies`
- `GET /api/results`
- `POST /api/simulate`

示例请求：

```json
{
  "consensus_mod": "paxos_basic",
  "malicious_mod": "dos_attack",
  "malicious_nodes": 1,
  "enable_defense": true,
  "defense_profile": "adaptive",
  "attack_goal": "破坏共识可用性",
  "topology": "star",
  "propagation": "gossip",
  "seed": 42
}
```

## 指标

结果同时包含：共识成功率、协议一致率、安全冲突、真实模拟延迟、消息发送/投递/丢弃/阻断/重复数量、处理开销、攻击成功、检测率、防御响应时间、误报、策略创新性和奖励信号。

攻击成功采用同随机种子、同网络条件下的无攻击基线进行判断，避免把网络本身较慢误判成攻击成功。

## 配置和扩展

- `configs/default_config.yaml`：场景配置示例。
- `configs/mod_config.yaml`：Mod 参数示例。
- `configs/defense_strategies.json`：实际加载的防御策略库。
- `docs/MOD_DEVELOPMENT_GUIDE.md`：Mod 开发说明。
- `docs/ARCHITECTURE.md`：架构与信任边界。
- `docs/API_REFERENCE.md`：核心 API。
- `docs/DEPLOYMENT.md`：可选模型服务部署。

## 当前边界

这是研究原型，不是生产区块链实现。PBFT 和 Raft 仅覆盖单请求/单日志项消息流程；密码学签名、持久化日志、成员变更和拜占庭网络栈不在当前共识消息场景内。
