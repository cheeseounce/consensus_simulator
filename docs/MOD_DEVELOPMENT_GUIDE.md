# Mod开发指南

> 版本 2 说明：模拟器现为单线程确定性事件循环，并为每个节点创建独立 Mod 实例。下方保留的加锁示例仍兼容，但锁已不是必需条件；新 Mod 应优先实现确定性的 `on_tick(node_id, current_time_ms)`，不要自行创建线程或调用 `sleep()`。

本指南将教你如何为共识算法模拟器开发自定义Mod。

## 📋 目录

1. [Mod基础](https://claude-node1.chatshare.biz/chat/7dbae706-a0c1-4557-8581-19babaac1907#mod基础)
2. [开发共识算法Mod](https://claude-node1.chatshare.biz/chat/7dbae706-a0c1-4557-8581-19babaac1907#开发共识算法mod)
3. [开发恶意节点Mod](https://claude-node1.chatshare.biz/chat/7dbae706-a0c1-4557-8581-19babaac1907#开发恶意节点mod)
4. [消息系统](https://claude-node1.chatshare.biz/chat/7dbae706-a0c1-4557-8581-19babaac1907#消息系统)
5. [事件钩子](https://claude-node1.chatshare.biz/chat/7dbae706-a0c1-4557-8581-19babaac1907#事件钩子)
6. [最佳实践](https://claude-node1.chatshare.biz/chat/7dbae706-a0c1-4557-8581-19babaac1907#最佳实践)
7. [调试技巧](https://claude-node1.chatshare.biz/chat/7dbae706-a0c1-4557-8581-19babaac1907#调试技巧)

------

## Mod基础

### Mod文件结构

```python
# mods/consensus/my_consensus_mod.py

from mod_system.mod_api import ConsensusModAPI, ModMetadata
from core.message import MessageFactory

class MyConsensusMod(ConsensusModAPI):
    """你的共识算法Mod"""
    
    def __init__(self):
        super().__init__()
        # 初始化Mod特定的状态
        self.node_states = {}
    
    def get_metadata(self) -> ModMetadata:
        """返回Mod元数据 - 必须实现"""
        return ModMetadata(
            mod_id="my_consensus",           # 唯一标识符
            name="My Consensus Algorithm",   # 显示名称
            version="1.0.0",                 # 版本号
            author="Your Name",              # 作者
            description="A brief description",
            dependencies=[]                   # 依赖的其他Mod
        )
    
    # 其他必需方法...
```

### Mod类型

模拟器支持四种Mod类型:

| 类型          | 基类                | 用途         |
| ------------- | ------------------- | ------------ |
| `consensus`   | `ConsensusModAPI`   | 共识算法     |
| `malicious`   | `MaliciousModAPI`   | 恶意节点行为 |
| `propagation` | `PropagationModAPI` | 消息传播协议 |
| `topology`    | `TopologyModAPI`    | 网络拓扑     |

### 生命周期

Mod有三个生命周期钩子:

```python
def on_load(self):
    """Mod被加载时调用 - 只调用一次"""
    print(f"[{self.get_metadata().name}] Loading...")
    # 注册消息类型、初始化全局状态等

def on_enable(self):
    """Mod被激活时调用"""
    super().on_enable()
    print(f"[{self.get_metadata().name}] Enabled")
    # 注册事件钩子、准备运行等

def on_disable(self):
    """Mod被禁用时调用"""
    super().on_disable()
    print(f"[{self.get_metadata().name}] Disabled")
    # 清理资源、注销钩子等
```

------

## 开发共识算法Mod

### 必需方法

```python
class ConsensusModAPI(ModAPI):
    """共识算法Mod必须实现的接口"""
    
    @abstractmethod
    def initialize_node(self, node_id: int, total_nodes: int, 
                       config: Dict[str, Any]):
        """
        初始化节点的共识状态
        
        Args:
            node_id: 节点ID (0 到 total_nodes-1)
            total_nodes: 集群中的节点总数
            config: Mod特定的配置字典
        """
        pass
    
    @abstractmethod
    def propose(self, node_id: int, value: Any) -> bool:
        """
        节点发起提案
        
        Args:
            node_id: 发起节点的ID
            value: 要提议的值
        
        Returns:
            bool: 是否成功发起提案
        """
        pass
    
    @abstractmethod
    def process_message(self, node_id: int, msg: Message):
        """
        处理收到的消息
        
        Args:
            node_id: 当前节点ID
            msg: 收到的消息对象
        """
        pass
    
    @abstractmethod
    def is_consensus_reached(self, node_id: int) -> bool:
        """检查节点是否认为已达成共识"""
        pass
    
    @abstractmethod
    def get_final_value(self, node_id: int) -> Any:
        """获取节点的最终共识值"""
        pass
```

### 完整示例: Raft共识算法

```python
from mod_system.mod_api import ConsensusModAPI, ModMetadata
from core.message import MessageFactory, MessageType
import threading
import random

class RaftConsensusMod(ConsensusModAPI):
    """Raft共识算法实现"""
    
    def __init__(self):
        super().__init__()
        self.node_states = {}
        self.locks = {}
    
    def get_metadata(self) -> ModMetadata:
        return ModMetadata(
            mod_id="raft_consensus",
            name="Raft Consensus",
            version="1.0.0",
            author="Consensus Team",
            description="Raft consensus algorithm for leader election"
        )
    
    def get_required_message_types(self):
        """声明需要的消息类型"""
        return [
            "RAFT_REQUEST_VOTE",
            "RAFT_VOTE_RESPONSE",
            "RAFT_APPEND_ENTRIES",
            "RAFT_APPEND_RESPONSE"
        ]
    
    def initialize_node(self, node_id, total_nodes, config):
        """初始化Raft节点状态"""
        self.node_states[node_id] = {
            "role": "follower",  # follower, candidate, leader
            "current_term": 0,
            "voted_for": None,
            "log": [],
            "commit_index": 0,
            "last_applied": 0,
            "votes_received": set(),
            "consensus_value": None,
            "consensus_reached": False,
            
            # Leader特有
            "next_index": {},
            "match_index": {},
            
            # 配置
            "election_timeout": random.uniform(150, 300),  # ms
            "heartbeat_interval": 50,  # ms
        }
        self.locks[node_id] = threading.Lock()
    
    def propose(self, node_id, value):
        """Follower首先尝试成为Leader"""
        state = self.node_states[node_id]
        
        with self.locks[node_id]:
            # 开始选举
            self._start_election(node_id, value)
        
        return True
    
    def _start_election(self, node_id, value):
        """开始选举流程"""
        state = self.node_states[node_id]
        
        state["role"] = "candidate"
        state["current_term"] += 1
        state["voted_for"] = node_id
        state["votes_received"] = {node_id}
        
        print(f"[Raft Node {node_id}] Starting election for term {state['current_term']}")
        
        # 发送RequestVote
        msg = MessageFactory.create(
            msg_type="RAFT_REQUEST_VOTE",
            sender_id=node_id,
            receiver_id=-1,
            term=state["current_term"],
            candidate_id=node_id,
            last_log_index=len(state["log"]) - 1 if state["log"] else -1,
            last_log_term=state["log"][-1]["term"] if state["log"] else 0
        )
        
        self.send_message(msg)
    
    def process_message(self, node_id, msg):
        """处理Raft消息"""
        state = self.node_states[node_id]
        
        with self.locks[node_id]:
            msg_term = msg.get_extra("term", 0)
            
            # 如果收到更高term的消息,转为follower
            if msg_term > state["current_term"]:
                state["current_term"] = msg_term
                state["role"] = "follower"
                state["voted_for"] = None
            
            msg_type = msg.msg_type
            
            if msg_type == "RAFT_REQUEST_VOTE":
                self._handle_request_vote(node_id, state, msg)
            
            elif msg_type == "RAFT_VOTE_RESPONSE":
                self._handle_vote_response(node_id, state, msg)
            
            elif msg_type == "RAFT_APPEND_ENTRIES":
                self._handle_append_entries(node_id, state, msg)
            
            elif msg_type == "RAFT_APPEND_RESPONSE":
                self._handle_append_response(node_id, state, msg)
    
    def _handle_request_vote(self, node_id, state, msg):
        """处理投票请求"""
        candidate_id = msg.get_extra("candidate_id")
        term = msg.get_extra("term")
        
        vote_granted = False
        
        if term >= state["current_term"] and state["voted_for"] in [None, candidate_id]:
            vote_granted = True
            state["voted_for"] = candidate_id
        
        # 发送投票响应
        response = MessageFactory.create(
            msg_type="RAFT_VOTE_RESPONSE",
            sender_id=node_id,
            receiver_id=candidate_id,
            term=state["current_term"],
            vote_granted=vote_granted
        )
        
        self.send_message(response)
    
    def _handle_vote_response(self, node_id, state, msg):
        """处理投票响应"""
        if state["role"] != "candidate":
            return
        
        vote_granted = msg.get_extra("vote_granted", False)
        
        if vote_granted:
            state["votes_received"].add(msg.sender_id)
            
            # 检查是否获得多数票
            if len(state["votes_received"]) > len(self.node_states) / 2:
                self._become_leader(node_id, state)
    
    def _become_leader(self, node_id, state):
        """成为Leader"""
        state["role"] = "leader"
        print(f"[Raft Node {node_id}] Became leader for term {state['current_term']}")
        
        # 立即发送心跳
        self._send_heartbeat(node_id, state)
        
        # 提交提案值
        state["consensus_value"] = state.get("proposed_value")
        state["consensus_reached"] = True
    
    def _send_heartbeat(self, node_id, state):
        """发送心跳"""
        msg = MessageFactory.create(
            msg_type="RAFT_APPEND_ENTRIES",
            sender_id=node_id,
            receiver_id=-1,
            term=state["current_term"],
            leader_id=node_id,
            entries=[],
            leader_commit=state["commit_index"]
        )
        
        self.send_message(msg)
    
    def _handle_append_entries(self, node_id, state, msg):
        """处理AppendEntries (心跳或日志复制)"""
        leader_id = msg.get_extra("leader_id")
        
        # 接受Leader
        if state["role"] != "follower":
            state["role"] = "follower"
        
        # 如果有共识值,接受它
        consensus_value = msg.get_extra("consensus_value")
        if consensus_value:
            state["consensus_value"] = consensus_value
            state["consensus_reached"] = True
        
        # 发送响应
        response = MessageFactory.create(
            msg_type="RAFT_APPEND_RESPONSE",
            sender_id=node_id,
            receiver_id=leader_id,
            term=state["current_term"],
            success=True
        )
        
        self.send_message(response)
    
    def _handle_append_response(self, node_id, state, msg):
        """处理AppendEntries响应"""
        # Leader收集响应
        pass
    
    def is_consensus_reached(self, node_id):
        state = self.node_states.get(node_id)
        return state["consensus_reached"] if state else False
    
    def get_final_value(self, node_id):
        state = self.node_states.get(node_id)
        return state.get("consensus_value") if state else None
    
    def on_enable(self):
        super().on_enable()
        print("[RaftMod] Raft consensus enabled")
```

### 关键点

1. **确定性**: 不读取墙钟、不休眠，周期工作放入可选的 `on_tick()`
2. **消息类型注册**: 在`get_required_message_types()`中声明
3. **状态管理**: 为每个节点维护独立的状态字典
4. **消息发送**: 使用`self.send_message(msg)`

------

## 开发恶意节点Mod

### 必需方法

```python
class MaliciousModAPI(ModAPI):
    """恶意节点Mod接口"""
    
    @abstractmethod
    def initialize_node(self, node_id: int, total_nodes: int, 
                       config: Dict[str, Any]):
        """初始化恶意节点状态"""
        pass
    
    @abstractmethod
    def execute_attack(self, node_id: int, value: Any) -> bool:
        """执行攻击行为"""
        pass
    
    @abstractmethod
    def process_message(self, node_id: int, msg: Message):
        """处理消息,可能触发反击"""
        pass
    
    @abstractmethod
    def is_active(self, node_id: int) -> bool:
        """检查攻击是否仍在进行"""
        pass
```

### 示例: Double Spending攻击

```python
from mod_system.mod_api import MaliciousModAPI, ModMetadata

class DoubleSpendMod(MaliciousModAPI):
    """双花攻击 - 同时向不同节点提议不同的值"""
    
    def __init__(self):
        super().__init__()
        self.node_states = {}
    
    def get_metadata(self) -> ModMetadata:
        return ModMetadata(
            mod_id="double_spend",
            name="Double Spending Attack",
            version="1.0.0",
            author="Security Team",
            description="Attempts double spending by proposing different values"
        )
    
    def initialize_node(self, node_id, total_nodes, config):
        self.node_states[node_id] = {
            "is_active": True,
            "proposal_number": 1000 + node_id,
            "attack_count": 0,
            "max_attacks": config.get("max_attacks", 10)
        }
    
    def execute_attack(self, node_id, value):
        """执行双花攻击"""
        state = self.node_states[node_id]
        
        print(f"[DoubleSpend Node {node_id}] Executing double spend attack")
        
        # 向不同节点发送不同的提案
        for target_id in range(self.node_states[node_id].get("total_nodes", 5)):
            if target_id == node_id:
                continue
            
            # 生成不同的值
            fake_value = f"FAKE_{target_id}"
            
            msg = MessageFactory.create(
                msg_type="PAXOS_ACCEPT",
                sender_id=node_id,
                receiver_id=target_id,  # 单播
                proposal_num=state["proposal_number"],
                content=fake_value
            )
            
            self.send_message(msg)
        
        state["attack_count"] += 1
        
        if state["attack_count"] >= state["max_attacks"]:
            state["is_active"] = False
        
        return True
    
    def process_message(self, node_id, msg):
        """响应消息"""
        pass
    
    def is_active(self, node_id):
        state = self.node_states.get(node_id)
        return state["is_active"] if state else False
    
    def get_attack_description(self):
        return "Sends different values to different nodes to cause inconsistency"
```

------

## 消息系统

### 创建消息

```python
from core.message import MessageFactory

# 创建消息
msg = MessageFactory.create(
    msg_type="MY_MESSAGE_TYPE",
    sender_id=0,
    receiver_id=-1,  # -1表示广播
    # 自定义字段作为kwargs
    proposal_num=100,
    value="some value",
    custom_data={"key": "value"}
)

# 发送消息
self.send_message(msg)
```

### 访问消息数据

```python
def process_message(self, node_id, msg):
    # 基础字段
    msg_type = msg.msg_type
    sender = msg.sender_id
    receiver = msg.receiver_id
    
    # 扩展数据
    proposal_num = msg.get_extra("proposal_num")
    value = msg.get_extra("value", default="default_value")
```

### 注册新消息类型

```python
from core.message import MessageType

# 在on_load()中注册
def on_load(self):
    for msg_type in self.get_required_message_types():
        MessageType.register(msg_type)
```

------

## 事件钩子

### 可用钩子点

| 钩子点                   | 触发时机     | 参数                  |
| ------------------------ | ------------ | --------------------- |
| `on_simulator_init`      | 模拟器初始化 | `simulator`           |
| `on_simulator_start`     | 模拟开始     | `simulator`           |
| `on_simulator_end`       | 模拟结束     | `simulator`, `result` |
| `on_node_created`        | 节点创建     | `node`                |
| `on_node_started`        | 节点启动     | `node`                |
| `on_node_stopped`        | 节点停止     | `node`                |
| `before_send_message`    | 发送消息前   | `message`             |
| `after_send_message`     | 发送消息后   | `message`             |
| `before_process_message` | 处理消息前   | `node_id`, `message`  |
| `after_process_message`  | 处理消息后   | `node_id`, `message`  |

### 注册钩子

```python
from mod_system.mod_loader import mod_loader

class MyMod(ConsensusModAPI):
    def on_enable(self):
        super().on_enable()
        
        # 注册钩子
        mod_loader.get_hooks().register(
            "before_send_message",
            self._log_message,
            priority=10  # 优先级,数值越大越先执行
        )
    
    def _log_message(self, message):
        """钩子回调函数"""
        print(f"Sending message: {message.msg_type}")
        return True  # 返回False会中断后续钩子
    
    def on_disable(self):
        super().on_disable()
        
        # 注销钩子
        mod_loader.get_hooks().unregister(
            "before_send_message",
            self._log_message
        )
```

------

## 最佳实践

### 1. 状态管理

```python
# ✅ 好 - 每个节点独立状态
self.node_states = {
    node_id: {...}
    for node_id in range(total_nodes)
}

# ❌ 差 - 共享状态容易出错
self.shared_state = {...}
```

### 2. 确定性事件安全

```python
# ✅ 好 - 只根据消息和模拟时间更新本节点状态
def process_message(self, node_id, msg):
    self.node_states[node_id]["value"] = msg.get_extra("content")

def on_tick(self, node_id, current_time_ms):
    if current_time_ms >= self.node_states[node_id]["next_retry_ms"]:
        self._retry(node_id)
```

### 3. 防重复处理

```python
def process_message(self, node_id, msg):
    state = self.node_states[node_id]
    
    # 检查是否已处理
    if msg.msg_id in state["processed_messages"]:
        return
    
    state["processed_messages"].add(msg.msg_id)
    # 继续处理...
```

### 4. 配置管理

```python
def get_config_schema(self):
    """定义配置schema"""
    return {
        "max_retries": {
            "type": int,
            "default": 3,
            "description": "Maximum number of retries"
        },
        "timeout_ms": {
            "type": int,
            "default": 1000,
            "description": "Timeout in milliseconds"
        }
    }

def initialize_node(self, node_id, total_nodes, config):
    # 使用配置
    max_retries = config.get("max_retries", 3)
```

### 5. 错误处理

```python
def process_message(self, node_id, msg):
    try:
        # 处理逻辑
        ...
    except KeyError as e:
        print(f"[MyMod] Missing key: {e}")
    except Exception as e:
        print(f"[MyMod] Error: {e}")
        import traceback
        traceback.print_exc()
```

------

## 调试技巧

### 1. 启用详细日志

```python
# 在配置中启用
config.enable_detailed_logging = True

# 在Mod中打印
print(f"[MyMod Node {node_id}] State: {state}")
```

### 2. 使用钩子监控

```python
def debug_hook(message):
    print(f"[DEBUG] Message: {message.msg_type} "
          f"from {message.sender_id} to {message.receiver_id}")
    return True

mod_loader.get_hooks().register("before_send_message", debug_hook)
```

### 3. 单元测试

```python
# tests/test_my_mod.py
import unittest
from mods.consensus.my_mod import MyConsensusMod

class TestMyMod(unittest.TestCase):
    def setUp(self):
        self.mod = MyConsensusMod()
        self.mod.initialize_node(0, 5, {})
    
    def test_propose(self):
        result = self.mod.propose(0, "test_value")
        self.assertTrue(result)
    
    def test_consensus(self):
        # 模拟消息交换
        ...
        self.assertTrue(self.mod.is_consensus_reached(0))
```

------

## 发布检查清单

发布Mod前请确认:

- [ ] 实现了所有必需的抽象方法
- [ ] 添加了完整的docstring
- [ ] 注册了所有需要的消息类型
- [ ] 不使用真实时间、线程或休眠，固定种子下行为可复现
- [ ] 处理了边界情况和错误
- [ ] 编写了单元测试
- [ ] 更新了README
- [ ] 添加了使用示例

------

## 更多资源

- [API参考文档](https://claude-node1.chatshare.biz/chat/API_REFERENCE.md)
- [架构设计文档](https://claude-node1.chatshare.biz/chat/ARCHITECTURE.md)
- [示例Mod集合](https://claude-node1.chatshare.biz/mods/)

**祝你开发愉快!** 🎉
