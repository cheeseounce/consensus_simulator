"""Crash-surviving simulator state, with optional atomic on-disk snapshots."""
from copy import deepcopy
import json
import os
from pathlib import Path
import tempfile


def node_state_store(store, node_id):
    """Give a Mod storage operations bound to its own authenticated node ID."""
    class NodeStateStore:
        def load(self, requested_id):
            if type(requested_id) is not int or requested_id != node_id:
                raise ValueError("a node can only load its own persistent state")
            return store.load(node_id)

        def save(self, requested_id, state):
            if type(requested_id) is not int or requested_id != node_id:
                raise ValueError("a node can only save its own persistent state")
            store.save(node_id, state)

    return NodeStateStore()


class MemoryStateStore:
    """Survives replacement of a node's Mod within one simulation."""
    def __init__(self):
        self.states = {}

    def load(self, node_id):
        return deepcopy(self.states.get(node_id))

    def save(self, node_id, state):
        self.states[node_id] = deepcopy(state)


class FileStateStore:
    """One atomic, fsynced JSON snapshot per node in an explicit directory."""
    def __init__(self, directory):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def _path(self, node_id):
        if type(node_id) is not int or node_id < 0:
            raise ValueError("invalid persistent node ID")
        return self.directory / f"paxos-node-{node_id}.json"

    def load(self, node_id):
        path = self._path(node_id)
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    def save(self, node_id, state):
        path = self._path(node_id)
        payload = json.dumps(state, ensure_ascii=False, allow_nan=False)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.directory,
                                             prefix=".paxos-", delete=False) as stream:
                temporary = Path(stream.name)
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
            temporary = None
            if os.name == "posix":
                descriptor = os.open(self.directory, os.O_RDONLY)
                try:
                    os.fsync(descriptor)
                finally:
                    os.close(descriptor)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
