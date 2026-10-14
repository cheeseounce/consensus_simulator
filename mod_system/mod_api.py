"""
Mod API接口定义 - 所有Mod必须继承这些基类
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List, Optional
from core.message import Message


@dataclass
class ModMetadata:
    """Mod元数据"""
    mod_id: str  # 唯一标识符
    name: str  # 显示名称
    version: str  # 版本号
    author: str  # 作者
    description: str  # 描述
    dependencies: List[str] = None  # 依赖的其他Mod
    
    def __post_init__(self):
        if self.dependencies is None:
            self.dependencies = []


class ModAPI(ABC):
    """Mod基类 - 所有Mod的抽象基类"""
    
    def __init__(self):
        self._enabled = False
        self._metadata: Optional[ModMetadata] = None
    
    @abstractmethod
    def get_metadata(self) -> ModMetadata:
        """返回Mod元数据"""
        pass
    
    @abstractmethod
    def get_mod_type(self) -> str:
        """
        返回Mod类型
        可选值: 'consensus', 'malicious', 'propagation', 'topology'
        """
        pass
    
    def on_load(self):
        """Mod加载时调用"""
        pass
    
    def on_enable(self):
        """Mod启用时调用"""
        self._enabled = True
    
    def on_disable(self):
        """Mod禁用时调用"""
        self._enabled = False
    
    def is_enabled(self) -> bool:
        """检查Mod是否启用"""
        return self._enabled
    
    def get_config_schema(self) -> Dict[str, Any]:
        """
        返回配置schema，用于验证配置
        格式: {'config_key': {'type': type, 'default': value, 'description': str}}
        """
        return {}


class ConsensusModAPI(ModAPI):
    """共识算法Mod API"""
    
    def __init__(self):
        super().__init__()
        self._send_callback = None
        from core.storage import MemoryStateStore
        self._state_store = MemoryStateStore()
    
    def set_send_callback(self, callback):
        """设置消息发送回调"""
        self._send_callback = callback
    
    def send_message(self, msg):
        """发送消息的便捷方法"""
        if self._send_callback:
            self._send_callback(msg)
    
    def get_mod_type(self) -> str:
        return "consensus"
    
    @abstractmethod
    def initialize_node(self, node_id: int, total_nodes: int, config: Dict[str, Any]):
        """
        初始化节点的共识状态
        
        Args:
            node_id: 节点ID
            total_nodes: 总节点数
            config: Mod配置
        """
        pass
    
    @abstractmethod
    def propose(self, node_id: int, value: Any) -> bool:
        """
        发起提案
        
        Args:
            node_id: 发起节点ID
            value: 提案值
        
        Returns:
            是否成功发起提案
        """
        pass
    
    @abstractmethod
    def process_message(self, node_id: int, msg: Message):
        """
        处理收到的消息
        
        Args:
            node_id: 当前节点ID
            msg: 收到的消息
        """
        pass
    
    @abstractmethod
    def is_consensus_reached(self, node_id: int) -> bool:
        """
        检查节点是否达成共识
        
        Args:
            node_id: 节点ID
        
        Returns:
            是否达成共识
        """
        pass
    
    @abstractmethod
    def get_final_value(self, node_id: int) -> Any:
        """
        获取最终共识值
        
        Args:
            node_id: 节点ID
        
        Returns:
            共识值
        """
        pass

    def set_state_store(self, store):
        """Attach trusted storage before initialize_node, including after a crash."""
        self._state_store = store

    def load_persistent_state(self, node_id: int):
        return self._state_store.load(node_id)

    def save_persistent_state(self, node_id: int, state):
        self._state_store.save(node_id, state)

    def supports_crash_recovery(self) -> bool:
        return False

    def should_continue_after_decision(self, node_id: int) -> bool:
        """Whether a decided node must keep serving protocol messages."""
        return False
    
    def get_required_message_types(self) -> List[str]:
        """
        返回此共识算法需要的消息类型
        例如: ['PAXOS_PREPARE', 'PAXOS_PROMISE', 'PAXOS_ACCEPT']
        """
        return []


class MaliciousModAPI(ModAPI):
    """恶意节点Mod API"""
    
    def __init__(self):
        super().__init__()
        self._send_callback = None
    
    def set_send_callback(self, callback):
        """设置消息发送回调"""
        self._send_callback = callback
    
    def send_message(self, msg):
        """发送消息的便捷方法"""
        if self._send_callback:
            self._send_callback(msg)
    
    def get_mod_type(self) -> str:
        return "malicious"
    
    @abstractmethod
    def initialize_node(self, node_id: int, total_nodes: int, config: Dict[str, Any]):
        """初始化恶意节点"""
        pass
    
    @abstractmethod
    def execute_attack(self, node_id: int, value: Any) -> bool:
        """
        执行攻击行为
        
        Args:
            node_id: 恶意节点ID
            value: 初始值
        
        Returns:
            是否成功执行攻击
        """
        pass
    
    @abstractmethod
    def process_message(self, node_id: int, msg: Message):
        """处理收到的消息"""
        pass
    
    @abstractmethod
    def is_active(self, node_id: int) -> bool:
        """检查攻击是否仍在进行"""
        pass
    
    def get_attack_description(self) -> str:
        """返回攻击类型的描述"""
        return "Generic malicious behavior"


class PropagationModAPI(ModAPI):
    """消息传播协议Mod API"""
    
    def get_mod_type(self) -> str:
        return "propagation"
    
    @abstractmethod
    def broadcast_message(self, msg: Message, network_layer):
        """
        自定义广播逻辑
        
        Args:
            msg: 要广播的消息
            network_layer: 网络层对象
        """
        pass


class TopologyModAPI(ModAPI):
    """网络拓扑Mod API"""
    
    def get_mod_type(self) -> str:
        return "topology"
    
    @abstractmethod
    def build_topology(self, num_nodes: int) -> List[List[int]]:
        """
        构建网络拓扑
        
        Args:
            num_nodes: 节点数量
        
        Returns:
            邻接表
        """
        pass