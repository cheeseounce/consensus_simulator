"""Static safety and interface validation for LLM-generated Mod code."""
import ast
import re
from typing import List


class ModValidationError(ValueError):
    pass


BANNED_IMPORTS = {
    "ctypes", "multiprocessing", "os", "pathlib", "shutil", "socket", "subprocess",
    "tempfile", "urllib", "http", "requests",
}
BANNED_CALLS = {"eval", "exec", "compile", "open", "__import__", "input"}
ALLOWED_IMPORTS = {
    "typing", "collections", "dataclasses", "math", "random",
    "core.message", "core.values", "mod_system.mod_api",
}
BANNED_ATTRIBUTES = {
    "system", "popen", "unlink", "rmtree", "remove", "rename", "replace",
    "write_text", "write_bytes", "read_text", "read_bytes", "connect", "bind",
    "listen", "accept", "send", "recv", "fork", "kill", "terminate",
}
# Dunder attributes that could be used to escape the restricted import surface
# or reach interpreter internals.  Ordinary language-level dunders such as
# ``__init__`` are required by every valid ``super().__init__()`` call and must
# therefore stay allowed.
BANNED_DUNDER_ATTRIBUTES = {
    "__globals__", "__builtins__", "__subclasses__", "__mro__", "__bases__",
    "__dict__", "__class__", "__code__", "__closure__", "__func__", "__self__",
    "__getattribute__", "__setattr__", "__delattr__", "__reduce__",
    "__reduce_ex__", "__import__",
}
REQUIRED_METHODS = {
    "consensus": {
        "get_metadata", "initialize_node", "propose", "process_message",
        "is_consensus_reached", "get_final_value",
    },
    "malicious": {
        "get_metadata", "initialize_node", "execute_attack", "process_message", "is_active",
    },
}


def normalize_mod_id(code: str, expected_mod_id: str) -> str:
    pattern = r'(mod_id\s*(?::\s*[A-Za-z_][A-Za-z0-9_\.\[\]]*)?\s*=\s*)["\'][^"\']+["\']'
    normalized, count = re.subn(pattern, rf'\1"{expected_mod_id}"', code, count=1)
    if count != 1:
        raise ModValidationError("generated code does not declare ModMetadata.mod_id")
    return normalized


def validate_mod_code(code: str, mod_type: str, expected_mod_id: str = "") -> List[str]:
    if mod_type not in REQUIRED_METHODS:
        raise ModValidationError(f"unsupported Mod type: {mod_type}")
    if not isinstance(code, str) or not code.strip() or len(code) > 40_000:
        raise ModValidationError("generated code must contain 1..40000 characters")
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        raise ModValidationError(f"syntax error: {exc}") from exc

    errors: List[str] = []
    candidate_classes = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
            errors.extend(f"import is not allowlisted: {name}" for name in names if name not in ALLOWED_IMPORTS)
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module not in ALLOWED_IMPORTS:
                errors.append(f"import is not allowlisted: {node.module}")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in BANNED_CALLS:
                errors.append(f"banned call: {node.func.id}")
            if isinstance(node.func, ast.Attribute) and node.func.attr in BANNED_ATTRIBUTES:
                errors.append(f"banned call: {node.func.attr}")
        elif isinstance(node, (ast.Global, ast.Nonlocal, ast.AsyncFunctionDef, ast.Await, ast.YieldFrom)):
            errors.append(f"unsupported construct: {type(node).__name__}")
        elif isinstance(node, ast.Attribute) and node.attr in BANNED_DUNDER_ATTRIBUTES:
            errors.append(f"dunder attribute access is not allowed: {node.attr}")
        elif isinstance(node, ast.ClassDef):
            bases = {
                base.id for base in node.bases if isinstance(base, ast.Name)
            }
            expected_base = "ConsensusModAPI" if mod_type == "consensus" else "MaliciousModAPI"
            if expected_base in bases:
                candidate_classes.append(node)

    if len(candidate_classes) != 1:
        errors.append(f"expected exactly one {mod_type} Mod class")
    elif not REQUIRED_METHODS[mod_type].issubset({
        node.name for node in candidate_classes[0].body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }):
        missing = REQUIRED_METHODS[mod_type] - {
            node.name for node in candidate_classes[0].body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        errors.append("missing methods: " + ", ".join(sorted(missing)))

    if expected_mod_id and not any(
        isinstance(node, ast.Constant) and node.value == expected_mod_id for node in ast.walk(tree)
    ):
        errors.append(f"expected Mod ID not found: {expected_mod_id}")
    if errors:
        raise ModValidationError("; ".join(dict.fromkeys(errors)))
    return []
