"""
Mod加载器 - 动态发现和加载Mod
"""
import os
import sys
import importlib.util
import inspect
import hashlib
from typing import Dict, List, Optional, Type
from pathlib import Path

from .mod_api import (
    ModAPI, ConsensusModAPI, MaliciousModAPI,
    PropagationModAPI, TopologyModAPI
)
from .event_hooks import EventHooks
from core.message import MessageType


class ModLoader:
    """Mod加载器 - 单例模式"""
    
    _instance = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self):
        if hasattr(self, '_initialized'):
            return
        
        self._initialized = True
        
        # Mod存储
        self.loaded_mods: Dict[str, ModAPI] = {}  # mod_id -> mod实例
        self.mods_by_type: Dict[str, Dict[str, ModAPI]] = {
            "consensus": {},
            "malicious": {},
            "propagation": {},
            "topology": {}
        }
        
        # 激活的策略
        self.active_policies: Dict[str, Optional[str]] = {
            "consensus": None,
            "malicious": None,
            "propagation": None,
            "topology": None
        }
        
        # 事件钩子系统
        self.hooks = EventHooks()
        
        # Mod目录
        self.mod_directories: List[Path] = []
    
    def add_mod_directory(self, directory: str):
        """添加Mod搜索目录"""
        path = Path(directory)
        if path.exists() and path.is_dir():
            path = path.resolve()
            if path not in self.mod_directories:
                self.mod_directories.append(path)
            # 将目录添加到sys.path以支持导入
            if str(path.parent) not in sys.path:
                sys.path.insert(0, str(path.parent))
    
    def discover_mods(self) -> List[str]:
        """
        发现所有Mod文件
        
        Returns:
            Mod文件路径列表
        """
        mod_files = []
        
        for mod_dir in self.mod_directories:
            if not mod_dir.exists():
                continue
            
            # 递归搜索所有.py文件（除了__init__.py）
            for file_path in mod_dir.rglob("*.py"):
                if file_path.name != "__init__.py" and file_path.stat().st_size > 0:
                    mod_files.append(str(file_path))
        
        return mod_files
    
    def load_mod_from_file(self, file_path: str) -> bool:
        """
        从文件加载Mod
        
        Args:
            file_path: Mod文件路径
        
        Returns:
            是否成功加载
        """
        try:
            path = Path(file_path).resolve()
            if "generated_mods" in path.parts:
                from llm_generator.validator import validate_mod_code
                code = path.read_text(encoding="utf-8")
                inferred_type = "consensus" if "consensus" in path.parts else "malicious"
                validate_mod_code(code, inferred_type)
            # 动态导入模块
            spec = importlib.util.spec_from_file_location(
                f"mod_{Path(file_path).stem}_{hashlib.sha1(str(path).encode()).hexdigest()[:8]}", file_path
            )
            if spec is None or spec.loader is None:
                print(f"[ModLoader] Failed to load spec from {file_path}")
                return False
            
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            
            # 查找ModAPI子类
            mod_class = None
            for name, obj in inspect.getmembers(module, inspect.isclass):
                if (issubclass(obj, ModAPI) and 
                    obj is not ModAPI and
                    obj not in [ConsensusModAPI, MaliciousModAPI, 
                               PropagationModAPI, TopologyModAPI]):
                    mod_class = obj
                    break
            
            if mod_class is None:
                print(f"[ModLoader] No ModAPI subclass found in {file_path}")
                return False
            
            # 实例化Mod
            mod_instance = mod_class()
            metadata = mod_instance.get_metadata()
            mod_type = mod_instance.get_mod_type()
            if mod_type not in self.mods_by_type:
                raise ValueError(f"Unsupported Mod type: {mod_type}")
            missing_dependencies = [item for item in metadata.dependencies if item not in self.loaded_mods]
            if missing_dependencies:
                raise ValueError(f"Missing Mod dependencies: {missing_dependencies}")
            
            # 检查是否已加载
            if metadata.mod_id in self.loaded_mods:
                print(f"[ModLoader] Mod {metadata.mod_id} already loaded")
                return False
            
            # 注册消息类型（如果是共识算法Mod）
            if isinstance(mod_instance, ConsensusModAPI):
                for msg_type in mod_instance.get_required_message_types():
                    MessageType.register(msg_type)
            
            # 存储Mod
            self.loaded_mods[metadata.mod_id] = mod_instance
            self.mods_by_type[mod_type][metadata.mod_id] = mod_instance
            
            # 调用on_load钩子
            mod_instance.on_load()
            
            print(f"[ModLoader] Loaded {mod_type} mod: {metadata.name} v{metadata.version}")
            return True
        
        except Exception as e:
            print(f"[ModLoader] Error loading {file_path}: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def load_all_mods(self):
        """加载所有发现的Mod"""
        mod_files = self.discover_mods()
        
        print(f"[ModLoader] Found {len(mod_files)} mod files")
        
        loaded_count = 0
        for mod_file in mod_files:
            if self.load_mod_from_file(mod_file):
                loaded_count += 1
        
        print(f"[ModLoader] Successfully loaded {loaded_count}/{len(mod_files)} mods")
    
    def enable_mod(self, mod_id: str) -> bool:
        """启用Mod"""
        if mod_id not in self.loaded_mods:
            print(f"[ModLoader] Mod {mod_id} not found")
            return False
        
        mod = self.loaded_mods[mod_id]
        mod.on_enable()
        
        print(f"[ModLoader] Enabled mod: {mod_id}")
        return True
    
    def disable_mod(self, mod_id: str) -> bool:
        """禁用Mod"""
        if mod_id not in self.loaded_mods:
            return False
        
        mod = self.loaded_mods[mod_id]
        mod.on_disable()
        
        # 如果是激活的策略，清除激活状态
        mod_type = mod.get_mod_type()
        if self.active_policies.get(mod_type) == mod_id:
            self.active_policies[mod_type] = None
        
        print(f"[ModLoader] Disabled mod: {mod_id}")
        return True
    
    def set_active_policy(self, policy_type: str, mod_id: str) -> bool:
        """
        设置激活的策略Mod
        
        Args:
            policy_type: 策略类型 (consensus, malicious, propagation, topology)
            mod_id: Mod ID
        
        Returns:
            是否成功设置
        """
        if policy_type not in self.active_policies:
            print(f"[ModLoader] Unknown policy type: {policy_type}")
            return False
        
        if mod_id not in self.mods_by_type.get(policy_type, {}):
            print(f"[ModLoader] Mod {mod_id} not found for type {policy_type}")
            return False
        
        # 禁用旧策略
        old_policy = self.active_policies[policy_type]
        if old_policy:
            self.disable_mod(old_policy)
        
        # 启用新策略
        self.active_policies[policy_type] = mod_id
        self.enable_mod(mod_id)
        
        print(f"[ModLoader] Activated {policy_type} policy: {mod_id}")
        return True
    
    def get_active_policy(self, policy_type: str) -> Optional[ModAPI]:
        """获取激活的策略Mod实例"""
        mod_id = self.active_policies.get(policy_type)
        if mod_id:
            return self.loaded_mods.get(mod_id)
        return None

    def clear_active_policy(self, policy_type: str) -> bool:
        """Disable and clear the active policy for a type."""
        mod_id = self.active_policies.get(policy_type)
        if not mod_id:
            return True
        return self.disable_mod(mod_id)
    
    def get_mod(self, mod_id: str) -> Optional[ModAPI]:
        """获取Mod实例"""
        return self.loaded_mods.get(mod_id)
    
    def list_mods(self, mod_type: Optional[str] = None) -> List[str]:
        """列出所有Mod"""
        if mod_type:
            return list(self.mods_by_type.get(mod_type, {}).keys())
        return list(self.loaded_mods.keys())
    
    def get_hooks(self) -> EventHooks:
        """获取事件钩子系统"""
        return self.hooks
    
    def get_mod_info(self, mod_id: str) -> Optional[Dict]:
        """获取Mod信息"""
        mod = self.loaded_mods.get(mod_id)
        if not mod:
            return None
        
        metadata = mod.get_metadata()
        return {
            "mod_id": metadata.mod_id,
            "name": metadata.name,
            "version": metadata.version,
            "author": metadata.author,
            "description": metadata.description,
            "type": mod.get_mod_type(),
            "enabled": mod.is_enabled(),
            "is_active_policy": self.active_policies.get(mod.get_mod_type()) == mod_id
        }


# 全局单例
mod_loader = ModLoader()
