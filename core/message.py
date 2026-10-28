"""Extensible message model used by consensus and attack Mods."""
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, Set
import uuid


class MessageType:
    _registry: Dict[str, type] = {}
    UNKNOWN = "UNKNOWN"
    HEARTBEAT = "HEARTBEAT"

    @classmethod
    def register(cls, name: str, message_class: type = None):
        cls._registry[name] = message_class or name
        setattr(cls, name.upper(), name)
        return name

    @classmethod
    def get(cls, name: str):
        return cls._registry.get(name, cls.UNKNOWN)


@dataclass
class Message:
    msg_type: str
    sender_id: int
    receiver_id: int = -1
    timestamp: datetime = field(default_factory=datetime.now)
    msg_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    ttl: int = 10
    seen_nodes: Set[int] = field(default_factory=set)
    extra_data: Dict[str, Any] = field(default_factory=dict)

    def clone(self, *, preserve_id: bool = True):
        return Message(
            msg_type=self.msg_type,
            sender_id=self.sender_id,
            receiver_id=self.receiver_id,
            timestamp=self.timestamp,
            msg_id=self.msg_id if preserve_id else str(uuid.uuid4()),
            ttl=self.ttl,
            seen_nodes=self.seen_nodes.copy(),
            extra_data=self.extra_data.copy(),
        )

    def set_extra(self, key: str, value: Any):
        self.extra_data[key] = value
        return self

    def get_extra(self, key: str, default=None):
        return self.extra_data.get(key, default)

    def __lt__(self, other):
        return (self.timestamp, self.msg_id) < (other.timestamp, other.msg_id)


class MessageFactory:
    @staticmethod
    def create(msg_type: str, sender_id: int, receiver_id: int = -1, **kwargs) -> Message:
        ttl = int(kwargs.pop("ttl", 10))
        msg = Message(msg_type=msg_type, sender_id=sender_id, receiver_id=receiver_id, ttl=ttl)
        for key, value in kwargs.items():
            msg.set_extra(key, value)
        return msg
