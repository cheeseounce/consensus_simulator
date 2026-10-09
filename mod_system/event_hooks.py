"""
事件钩子系统 - 允许Mod在特定时机注入逻辑
"""
from typing import Callable, List, Dict, Any
from dataclasses import dataclass, field
import threading


@dataclass
class Hook:
    """钩子定义"""
    callback: Callable
    priority: int = 0  # 优先级，数值越大越先执行
    
    def __lt__(self, other):
        return self.priority > other.priority  # 降序排列


class EventHooks:
    """事件钩子管理器"""
    
    # 定义可用的钩子点
    HOOK_POINTS = {
        # 模拟器生命周期
        "on_simulator_init": "模拟器初始化",
        "on_simulator_start": "模拟器开始",
        "on_simulator_end": "模拟器结束",
        
        # 节点生命周期
        "on_node_created": "节点创建",
        "on_node_started": "节点开始运行",
        "on_node_stopped": "节点停止",
        
        # 消息处理
        "before_send_message": "发送消息前",
        "after_send_message": "发送消息后",
        "before_process_message": "处理消息前",
        "after_process_message": "处理消息后",
        
        # 共识过程
        "on_proposal_started": "提案开始",
        "on_consensus_reached": "达成共识",
        "on_consensus_failed": "共识失败",
        
        # 网络事件
        "on_network_partition": "网络分区发生",
        "on_network_heal": "网络恢复",
    }
    
    def __init__(self):
        self.hooks: Dict[str, List[Hook]] = {
            hook_point: [] for hook_point in self.HOOK_POINTS.keys()
        }
        self.lock = threading.Lock()
    
    def register(self, hook_point: str, callback: Callable, priority: int = 0):
        """
        注册钩子
        
        Args:
            hook_point: 钩子点名称
            callback: 回调函数，签名为 func(*args, **kwargs) -> bool
                     返回False将中断后续钩子执行
            priority: 优先级，数值越大越先执行
        """
        if hook_point not in self.HOOK_POINTS:
            raise ValueError(f"Unknown hook point: {hook_point}")
        
        with self.lock:
            hook = Hook(callback=callback, priority=priority)
            self.hooks[hook_point].append(hook)
            self.hooks[hook_point].sort()  # 按优先级排序
    
    def unregister(self, hook_point: str, callback: Callable):
        """取消注册钩子"""
        with self.lock:
            self.hooks[hook_point] = [
                hook for hook in self.hooks[hook_point]
                if hook.callback != callback
            ]
    
    def trigger(self, hook_point: str, *args, **kwargs) -> bool:
        """
        触发钩子
        
        Args:
            hook_point: 钩子点名称
            *args, **kwargs: 传递给钩子回调的参数
        
        Returns:
            是否所有钩子都成功执行（没有返回False）
        """
        if hook_point not in self.hooks:
            return True
        
        hooks_copy = list(self.hooks[hook_point])
        
        for hook in hooks_copy:
            try:
                result = hook.callback(*args, **kwargs)
                if result is False:  # 明确返回False才中断
                    return False
            except Exception as e:
                print(f"[EventHooks] Error in hook {hook_point}: {e}")
                # 钩子错误不中断执行
        
        return True
    
    def clear_all(self):
        """清空所有钩子"""
        with self.lock:
            for hook_point in self.hooks:
                self.hooks[hook_point].clear()
    
    def get_hook_info(self) -> Dict[str, Any]:
        """获取钩子注册信息"""
        info = {}
        for hook_point, hooks in self.hooks.items():
            info[hook_point] = {
                "count": len(hooks),
                "description": self.HOOK_POINTS[hook_point]
            }
        return info