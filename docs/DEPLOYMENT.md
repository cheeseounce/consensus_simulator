# 部署和使用指南

> 当前入口：先执行 `uv sync --locked`，再用 `uv run python main.py` 完整运行内置场景，或执行 `bash quick_test.sh` 进行完整检查。规则闭环使用 `uv run python pipeline.py local --rounds 6`，控制台使用 `uv run python platform_server.py`。LLM 流程需要另行配置模型及对应推理环境，当前本地后端要求 CUDA；详见 README。下文的裸 `python` 命令需在已激活的环境中运行，或改为 `uv run python`；旧目录示意以实际文件为准。

本指南帮助您快速部署和使用共识算法模拟器。

## 📦 项目部署

### 1. 下载项目

```bash
# 克隆或下载项目
# 将项目目录复制到目标机器后进入该目录
cd consensus_simulator
```

### 2. 环境要求

- Python 3.9 或更高版本（基础模拟）；LLM 环境另行满足所选推理依赖的版本要求
- 操作系统: Windows / Linux / macOS

### 3. 安装依赖

```bash
# 按锁文件创建或同步 .venv
uv sync --locked

# 验证完整程序和单元测试
uv run python main.py
uv run python -m unittest discover -s tests -v
```

### 4. 验证安装

```bash
# 运行测试
python main.py

# 应该看到类似输出:
# ============================================================
# Initializing Mod System
# ============================================================
# ...
```

## 🚀 快速开始

### 运行内置测试

```bash
# 运行所有测试场景
python main.py

# 交互模式 - 手动选择Mod和配置
python main.py interactive

# 查看已加载的Mod
python main.py list-mods
```

### 运行示例代码

```bash
# 运行完整示例
python example_usage.py
```

## 📁 目录结构说明

```
consensus_simulator/
├── core/                      # 核心模块 (无需修改)
│   ├── __init__.py
│   ├── config.py             # 配置类
│   ├── message.py            # 消息系统
│   ├── network.py            # 网络模拟
│   ├── node.py               # 节点类
│   └── simulator.py          # 模拟器主逻辑
│
├── mod_system/                # Mod系统 (无需修改)
│   ├── __init__.py
│   ├── mod_loader.py         # Mod加载器
│   ├── mod_api.py            # Mod接口定义
│   └── event_hooks.py        # 事件钩子
│
├── mods/                      # ⭐ Mod插件目录 (添加新Mod这里)
│   ├── consensus/            # 共识算法Mod
│   │   ├── __init__.py
│   │   └── paxos_mod.py      # Paxos实现
│   │
│   ├── malicious/            # 恶意节点Mod
│   │   ├── __init__.py
│   │   └── dos_attack_mod.py # DoS攻击
│   │
│   └── network/              # 网络协议Mod (预留)
│       └── __init__.py
│
├── tests/                     # 测试目录
│   └── __init__.py
│
├── docs/                      # 文档
│   ├── ARCHITECTURE.md       # 架构文档
│   ├── API_REFERENCE.md      # API参考
│   └── MOD_DEVELOPMENT_GUIDE.md  # Mod开发指南
│
├── main.py                    # ⭐ 主程序入口
├── example_usage.py           # 使用示例
├── requirements.txt           # 依赖列表
└── README.md                  # 项目说明
```

## 🔧 使用方法

### 方法1: 使用内置的main.py

```bash
# 查看帮助
python main.py --help

# 运行所有测试
python main.py

# 交互模式
python main.py interactive
```

### 方法2: 编写自己的Python脚本

创建 `my_simulation.py`:

```python
import sys
from pathlib import Path

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent))

from core.config import SimulatorConfig
from core.simulator import Simulator
from mod_system.mod_loader import mod_loader

# 1. 初始化Mod系统
mod_loader.add_mod_directory("mods/consensus")
mod_loader.add_mod_directory("mods/malicious")
mod_loader.load_all_mods()

# 2. 激活Mod
mod_loader.set_active_policy("consensus", "paxos_basic")

# 3. 配置模拟
config = SimulatorConfig()
config.num_nodes = 5
config.enable_detailed_logging = True

# 4. 运行
simulator = Simulator(config)
proposals = ["A", "A", "A", "B", "B"]
simulator.setup_nodes(proposals)
result = simulator.run()

# 5. 查看结果
print(f"Consensus: {result.consensus_reached}")
print(f"Value: {result.final_consensus_value}")
```

然后运行:

```bash
python my_simulation.py
```

### 方法3: 在Jupyter Notebook中使用

```python
# 第一个单元格 - 导入
import sys
sys.path.insert(0, '/path/to/consensus_simulator')

from core.config import SimulatorConfig
from core.simulator import Simulator
from mod_system.mod_loader import mod_loader

# 第二个单元格 - 初始化
mod_loader.add_mod_directory("mods/consensus")
mod_loader.load_all_mods()
mod_loader.set_active_policy("consensus", "paxos_basic")

# 第三个单元格 - 运行
config = SimulatorConfig()
config.num_nodes = 5

simulator = Simulator(config)
simulator.setup_nodes(["A"]*3 + ["B"]*2)
result = simulator.run()

# 第四个单元格 - 分析
import matplotlib.pyplot as plt

# 绘制结果图表...
```

## 🎯 常见使用场景

### 场景1: 测试新的共识算法

1. 在 `mods/consensus/` 创建新文件 `my_algorithm.py`
2. 实现 `ConsensusModAPI` 接口
3. 运行测试:

```python
mod_loader.set_active_policy("consensus", "my_algorithm")
# ... 运行模拟
```

### 场景2: 模拟网络攻击

1. 在 `mods/malicious/` 创建攻击Mod
2. 配置恶意节点:

```python
config.num_malicious_nodes = 2
mod_loader.set_active_policy("malicious", "my_attack")
```

### 场景3: 比较不同算法

```python
algorithms = ["paxos_basic", "raft_consensus", "pbft"]
results = []

for algo in algorithms:
    mod_loader.set_active_policy("consensus", algo)
    # 运行并收集结果
    result = run_simulation()
    results.append((algo, result))

# 对比分析
for algo, result in results:
    print(f"{algo}: {result.consensus_latency_ms}ms")
```

### 场景4: 压力测试

```python
# 增加节点数量
for num_nodes in [5, 10, 20, 50, 100]:
    config = SimulatorConfig()
    config.num_nodes = num_nodes
    # 测试性能...
```

## 📊 结果分析

### 访问结果数据

```python
result = simulator.run()

# 基础指标
print(f"共识成功: {result.consensus_reached}")
print(f"共识值: {result.final_consensus_value}")
print(f"延迟: {result.consensus_latency_ms} ms")
print(f"消息数: {result.total_messages_sent}")

# 扩展指标
extra_metric = result.get_metric("custom_metric")
```

### 导出结果

```python
import json

# 转换为字典
result_dict = {
    "consensus_reached": result.consensus_reached,
    "value": result.final_consensus_value,
    "latency_ms": result.consensus_latency_ms,
    "messages": result.total_messages_sent
}

# 保存为JSON
with open("results.json", "w") as f:
    json.dump(result_dict, f, indent=2)
```

### 可视化 (需要matplotlib)

```python
import matplotlib.pyplot as plt

# 运行多次实验
latencies = []
for i in range(10):
    result = run_simulation()
    latencies.append(result.consensus_latency_ms)

# 绘制图表
plt.plot(latencies)
plt.xlabel("Run")
plt.ylabel("Latency (ms)")
plt.title("Consensus Latency Over Multiple Runs")
plt.savefig("latency.png")
```

## 🐛 故障排除

### 问题1: Mod加载失败

**症状**: `[ModLoader] No ModAPI subclass found`

**解决**:

1. 确认Mod文件在正确的目录
2. 检查Mod类是否继承了正确的API类
3. 确认文件不是 `__init__.py`

```python
# 检查Mod目录
mod_loader.add_mod_directory("mods/consensus")
print(mod_loader.discover_mods())
```

### 问题2: 消息未送达

**症状**: 节点收不到消息

**检查**:

1. 网络拓扑是否连通
2. 是否有网络分区
3. 消息类型是否注册

```python
# 检查连通性
from core.network import NetworkLayer
network = NetworkLayer(config)
can_comm = network.can_communicate(0, 1)
print(f"Node 0 can communicate with Node 1: {can_comm}")
```

### 问题3: 共识一直不达成

**可能原因**:

- 提案号冲突
- 消息丢失率过高
- 算法实现错误

**调试**:

```python
# 启用详细日志
config.enable_detailed_logging = True

# 降低丢包率
config.network_condition.packet_loss_rate = 0.0

# 增加超时时间
config.max_simulation_time = 20000  # 20秒
```

### 问题4: 导入错误

**症状**: `ModuleNotFoundError: No module named 'core'`

**解决**:

```python
import sys
from pathlib import Path

# 方法1: 添加项目根目录到sys.path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

# 方法2: 设置PYTHONPATH环境变量
# export PYTHONPATH=/path/to/consensus_simulator:$PYTHONPATH
```

## 🔒 安全注意事项

1. **不要运行不受信任的Mod**: Mod有完整的系统访问权限
2. **验证Mod来源**: 只使用可信来源的Mod
3. **隔离测试**: 在虚拟环境中运行模拟

## 📈 性能优化

### 优化1: 减少日志输出

```python
config.enable_detailed_logging = False
```

### 优化2: 调整网络参数

```python
# 减少延迟
config.network_condition.min_latency = 1
config.network_condition.max_latency = 10
```

### 优化3: 限制消息数量

```python
# 在Mod中设置
config.set_mod_config("my_mod", {
    "max_messages_per_node": 100
})
```

## 🔄 版本更新

### 检查版本

```python
from mod_system.mod_loader import mod_loader

mod = mod_loader.get_mod("paxos_basic")
metadata = mod.get_metadata()
print(f"Version: {metadata.version}")
```

### 更新Mod

1. 下载新版本Mod文件
2. 替换旧文件
3. 重启程序

```bash
# 备份
cp mods/consensus/paxos_mod.py mods/consensus/paxos_mod.py.bak

# 更新
# ... 下载新版本 ...

# 测试
python main.py
```

## 📞 获取帮助

- 查看文档: `docs/` 目录
- 查看示例: `example_usage.py`
- 提交Issue: GitHub Issues
- 邮件支持: your-email@example.com

------

**最后更新**: 2024-01
