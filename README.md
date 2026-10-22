# 共识消息智能攻防靶场

这是一个限定在**共识消息层**的轻量化 AI 红蓝对抗原型。它不模拟交易、区块、账本、分叉、挖矿、权益、智能合约或其他链上状态。

## 已实现能力

- 确定性离散事件仿真，支持随机种子复现。
- 独立观察共识消息证据，检查决定值有效性、决定不可撤销及协议 quorum；动态候选还需通过随机输入与分区恢复准入。
- Paxos、PBFT、Raft 单值共识消息流程。
- 全连接、星型、环形 P2P、自定义拓扑。
- Direct、Gossip、Flooding、Tree 传播，包含多跳、延迟、丢包、重复和分区。
- 高层攻击目标解析、多阶段攻击链和可执行攻击 Mod。
- 消息速率、重放和异常提案号检测；告警、阻断、限流与节点隔离。
- 四档可配置防御策略及可选 LLM 策略顾问。
- 可选通过 LLaMA-Factory 共享加载一份本地 Qwen，参与攻击规划、防御决策和复盘传承；需要单独配置模型和 CUDA 环境。
- 多轮红蓝博弈、epsilon-greedy 策略优化、经验回放、创新性评分和规则蒸馏。
- 实时事件采集、多维评分、奖励反馈和基线对照。
- LLM Mod 生成、唯一 ID 归一化、静态安全校验、同提示 DPO 偏好数据。
- 本地 Web 控制台和 JSON API。

## 快速开始

项目核心只依赖 Python 3.9+ 标准库。

```bash
uv sync
uv run python main.py
uv run python -m unittest discover -s tests -v
uv run python pipeline.py local --rounds 6
uv run python platform_server.py --port 8080
```

`uv sync` 会创建或复用项目的 `.venv` 并按 `uv.lock` 安装基础依赖；无需手动激活环境。
本地大模型推理和训练仍使用下文单独配置的 LLaMA-Factory/CUDA 环境。

浏览器访问 `http://127.0.0.1:8080`。

修改后可在项目根目录执行完整检查：

```bash
bash quick_test.sh
```

该脚本通过 uv 同步依赖、完整运行主程序的七个内置场景、运行全部单元测试，并检查 DPO 命令生成；DPO 使用 `--dry-run`。

## 项目目录和产物

| 路径 | 内容 |
| --- | --- |
| `core/`、`mod_system/`、`mods/` | 仿真引擎、Mod 接口和共识/攻击/传播实现 |
| `security/`、`game/`、`evaluation/` | 红蓝策略、多轮反馈和评估 |
| `llm_generator/`、`dynamic_loop/`、`training/` | 可选 LLM 代码生成、联合演化和训练 |
| `configs/`、`docs/`、`tests/` | 可移植配置示例、文档和回归测试 |
| `models/`、`training/output/` | 本地模型权重和训练输出，Git 忽略 |
| `dynamic_artifacts/`、`evaluation_results/`、`generated_mods/`、`reports/` | 实验生成的代码、轨迹、结果和报告 |

`pyproject.toml`、`uv.lock`、`.python-version` 和 `cache/ds_*_config.json` 纳入版本管理。
`.gitignore` 忽略新生成的实验产物、策略仓库、训练数据、缓存及 `configs/*.local.json` 本机配置。
仓库中已经跟踪的历史实验记录和训练样本继续保留；忽略规则不会取消它们的跟踪。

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
uv run python main.py
uv run python main.py list-mods
uv run python main.py interactive

# 本地红蓝持续博弈
uv run python run_experiment.py --rounds 10 --seed 42

# 无需 LLM 或 GPU：搜索防御参数并在独立种子上验证
uv run python pipeline.py optimize --seed 42

# 使用验证后的固定策略运行；单独保存记忆，便于与原策略比较
uv run python pipeline.py local --rounds 12 --seed 42 \
  --strategy-file evaluation_results/policy_optimization.json --defense-profile optimized \
  --repository knowledge/optimized_strategy_repository.json \
  --output evaluation_results/optimized_evolution_summary.json

# 跨平台分阶段流水线
uv run python pipeline.py local --rounds 6
uv run python pipeline.py evaluate
uv run python pipeline.py preferences
uv run python pipeline.py train --dry-run

# 生成报告
uv run python scripts/generate_report.py
```

`optimize` 只运行规则策略和 CPU 仿真。它在 adaptive、balanced、strict 及 adaptive
阈值邻域中搜索；所有候选使用相同的随机输入、种子、三组拓扑/传播配置，以及正常流量和四类攻击。
无攻击基线按种子和网络配置缓存复用。默认搜索种子为 `seed`、`seed+1`，验证种子为
`seed+10000`、`seed+10001`；先选出一个候选，再做独立验证，不根据验证结果反复挑选。

晋升要求正确性通过、逐场景共识不退步、无新增攻击成功、正常场景无新增共识失败或误报、总误报不增加，
且平均奖励提高。没有候选通过时保留 adaptive，并在报告中记录拒绝原因。
`evaluation_results/policy_optimization.json` 包含参数、每个场景的指标、验证门控和可直接加载的
`optimized` 配置。显式传入 `--strategy-file` 后，规则模式保持文件中的参数，避免历史蒸馏规则覆盖验证结果。
这些结果只覆盖当前单值 Paxos 和内置攻击，不能视为其他协议或真实网络上的效果保证。
无攻击基线未能完成正确共识的场景单独标记，不计入搜索报告中的攻击成功率分母。

## 本地 LLM 红蓝闭环

当前实现使用 LLaMA-Factory 和 CUDA。基础 `uv sync` 仅安装共识模拟所需依赖，
模型权重、PyTorch、LLaMA-Factory 和 bitsandbytes 需在推理环境中单独配置。
`configs/local_llm.json` 的 `models/Qwen2.5-Coder-7B-Instruct` 是相对项目根目录的示例路径；
目录中必须有真实模型的 `config.json`、分词器和权重文件。

可以复制为被 Git 忽略的 `configs/local_llm.local.json`，修改 `model_name_or_path` 后通过
`--llm-config` 指定。在已配置好上述依赖和 CUDA 的推理环境中，于项目根目录运行：

```bash
python -B pipeline.py local --llm --rounds 2 --llm-config configs/local_llm.local.json
```

通过 LLaMA-Factory 的 `ChatModel` API 做 NF4 4-bit 推理。
红方、蓝方和复盘共用一份模型，顺序调用；所需显存取决于模型和上下文长度。
无需启动 API 服务；模型权重和分词器仅从本地读取。

CPU/Ollama 后端尚未接入。仅有 CPU 或 Intel 核显时，当前 `--llm` 流程无法执行；
需要先实现相应客户端及验证适配。仓库中的历史 LLM 实验结果不代表当前设备已经具备推理环境。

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
然后用本地 Qwen 1.5B 的 4-bit 权重和 LoRA 直接做一步 DPO 训练，并在留出种子上门控：

```powershell
python -B pipeline.py dynamic --cycles 2 --candidates 3 --revisions 2 --train
```

每一轮执行：

1. **生成候选代码**：LLM 不写整份模板，而是写核心 `step()` 机制；项目补齐导入、类、元数据和必需方法，再做静态校验。
2. **在线重规划**：把当前最优候选的源码和实测结果交回 LLM，生成同一提示下的多个修订候选并再次验证。
3. **固定尺子验证**：攻击候选始终对固定 Paxos 评估，共识候选始终对固定 dos_attack 评估，避免“对手变弱导致分数虚高”。
4. **偏好数据与 DPO**：保存实际 system/user 提示、原始回答和对应可执行代码哈希。仅将相同提示、回答协议、评估种子与对手下的已验证回答配对；方法体提示对应方法体回答，不用拼装后的完整模块替代。样本不足时不再跨提示凑对。
5. **门控晋升**：先确认基模型在至少三个独立留出种子上的生成和评估均有效，再启动训练。训练前后使用相同提示和对手，红蓝任一侧得分退步都会拒绝晋升；总分达到阈值后才写入 `configs/active_dynamic_adapter.json`。

代码提取、语法或静态校验失败时允许模型修复一次，修复提示包含原回答和具体错误；
每次接受或拒绝单独留痕。推理调用失败直接报错，不用规则代码替代。
动态 DPO 数据清单使用 `format_version: 2`。历史样本若缺少真实提示/回答记录，需要重新生成，
不能仅给旧清单补版本号；训练前会核对数据哈希、样本数量和回答来源哈希。

默认直接 DPO 训练使用模型聊天模板保留 system/user/assistant 边界，只计算回答部分的损失，
并在加载 GPU 权重前检查两个完整回答的长度。默认上限为 4096 token，超长时明确报错，
不截断偏好差异。可通过动态流程的 `--train-max-length` 或训练脚本的 `--max-length` 调整。
直接训练禁用 dropout，减少策略与冻结参考模型比较时的随机扰动。
可选 LLaMA-Factory CLI 后端仍由其预处理流程管理分词和长度，需要另行核验实际截断行为。

无需模型权重也能检查生成修复、样本配对、聊天边界、晋升拒绝和训练命令衔接：

```bash
uv run python -m unittest discover -s tests -p 'test_llm_training_flow.py' -v
# 已有新版真实数据时，只做结构和清单检查，不加载 tokenizer 或模型
uv run python training/train_dynamic.py --model models/Qwen2.5-Coder-1.5B-Instruct \
  --dataset dynamic_coevolution_dpo --dataset-file training/data/dynamic_coevolution_dpo.jsonl \
  --output training/output/preflight --dry-run
```

离线测试使用明确的模拟回答与测试分数，并执行真实共识仿真沙箱。
它们验证程序流程，不代表模型生成质量、训练收敛或攻防效果已经提升。

关键产物：

- `dynamic_artifacts/coevolution/coevolution.json`：全部候选、验证结果、偏好清单和门控结果。
- `dynamic_artifacts/coevolution/candidates/consensus/` 与 `.../malicious/`：生成并通过执行的共识/攻击源码。
- `dynamic_artifacts/coevolution/showcase.json`：基线、只替换攻击、只替换共识、同时替换四种组合的对比。
- `training/data/dynamic_coevolution_dpo.jsonl` 及 `.manifest.json`：自动生成的 DPO 偏好数据。
- `dynamic_artifacts/dpo_adapter/`：真实训练得到的 LoRA 适配器。

动态流程同样需要预先配置好 LLaMA-Factory/CUDA 推理环境。
默认 `configs/dynamic_llm.json` 指向本地 `models/Qwen2.5-Coder-1.5B-Instruct` 示例目录；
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

共识候选的正确性失败会得到零目标得分，并被排除在最佳候选、偏好数据和适配器晋升之外。
历史共识评估缺少 `single-value-v2` 契约证据时需要重新运行。契约和当前 PBFT 分区恢复限制见 `docs/ARCHITECTURE.md`。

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

Paxos 为可恢复的单值实例：支持 NACK、更高 ballot 退避、阶段重试、单节点推进，以及对决定公告的多数直接核实。
已决定节点继续提供 acceptor 和学习服务；模拟器支持节点崩溃/重启，并可选用原子文件状态存储。
`None`、`"TIMEOUT"`、列表和对象可作为 JSON 提案值。恢复接口、存储边界及消息字段见 `docs/API_REFERENCE.md`。
这仍是经典 Paxos 的非拜占庭实现；密码学签名、任意拜占庭投票容错、成员变更和 Multi-Paxos 尚未实现。
