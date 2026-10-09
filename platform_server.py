"""Dependency-free local dashboard and JSON API for the prototype."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
from copy import deepcopy
from typing import Any, Dict
from urllib.parse import urlparse

from core.config import NetworkCondition, PropagationModel, SimulatorConfig, TopologyType
from core.simulator import Simulator
from mod_system.mod_loader import mod_loader


ROOT = Path(__file__).resolve().parent
RUN_LOCK = threading.Lock()
LAST_RESULT: Dict[str, Any] = {}


def ensure_mods():
    if "paxos_basic" in mod_loader.loaded_mods:
        return
    for directory in (ROOT / "mods" / "consensus", ROOT / "mods" / "malicious", ROOT / "mods" / "network"):
        mod_loader.add_mod_directory(str(directory))
    mod_loader.load_all_mods()


def run_scenario(payload: Dict[str, Any]) -> Dict[str, Any]:
    ensure_mods()
    consensus = payload.get("consensus_mod", "paxos_basic")
    malicious = payload.get("malicious_mod", "dos_attack")
    malicious_nodes = int(payload.get("malicious_nodes", 1))
    if not mod_loader.set_active_policy("consensus", consensus):
        raise ValueError(f"unknown consensus Mod: {consensus}")
    if malicious_nodes and not mod_loader.set_active_policy("malicious", malicious):
        raise ValueError(f"unknown malicious Mod: {malicious}")
    topology = TopologyType(payload.get("topology", "fully_connected"))
    propagation = PropagationModel(payload.get("propagation", "direct"))
    node_count = int(payload.get("num_nodes", 5))
    config = SimulatorConfig(
        num_nodes=node_count,
        num_malicious_nodes=malicious_nodes,
        random_seed=int(payload.get("seed", 42)),
        max_simulation_time=int(payload.get("max_time_ms", 5_000)),
        enable_detailed_logging=False,
        topology=topology,
        propagation_model=propagation,
        enable_defense=bool(payload.get("enable_defense", True)),
        defense_profile=payload.get("defense_profile", "adaptive"),
        attack_goal=payload.get("attack_goal", "disrupt consensus availability"),
        network_condition=NetworkCondition(
            min_latency=int(payload.get("min_latency", 10)),
            max_latency=int(payload.get("max_latency", 100)),
            packet_loss_rate=float(payload.get("packet_loss_rate", 0.0)),
            duplicate_rate=float(payload.get("duplicate_rate", 0.0)),
        ),
    )
    proposals = payload.get("proposals") or ["Value A"] * ((node_count + 1) // 2) + ["Value B"] * (node_count // 2)
    baseline = None
    if malicious_nodes:
        baseline_config = deepcopy(config)
        baseline_config.num_malicious_nodes = 0
        baseline_config.enable_defense = False
        baseline_simulator = Simulator(baseline_config)
        baseline_simulator.setup_nodes(proposals)
        baseline = baseline_simulator.run()
    simulator = Simulator(config)
    simulator.setup_nodes(proposals)
    result = simulator.run()
    if baseline:
        latency_degraded = bool(
            baseline.consensus_latency_ms >= 0
            and result.consensus_latency_ms >= 0
            and result.consensus_latency_ms - baseline.consensus_latency_ms >= 250
            and result.consensus_latency_ms >= baseline.consensus_latency_ms * 1.5
        )
        result.attack_success = bool(
            not result.consensus_reached or result.safety_violation or latency_degraded
        )
        result.reward = Simulator._calculate_reward(result)
    output = result.to_dict()
    if baseline:
        output["baseline_latency_ms"] = baseline.consensus_latency_ms
        output["baseline_messages"] = baseline.total_messages_sent
    return output


HTML = """<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'>
<meta name='viewport' content='width=device-width,initial-scale=1'><title>共识消息攻防靶场</title>
<style>body{font:15px system-ui;max-width:980px;margin:32px auto;padding:0 16px;background:#f4f6fa;color:#182033}
.card{background:white;padding:20px;border-radius:12px;box-shadow:0 4px 18px #0001;margin:14px 0}
label{display:inline-block;margin:7px}input,select,button{padding:8px}button{background:#315efb;color:white;border:0;border-radius:6px}
pre{white-space:pre-wrap;max-height:520px;overflow:auto}</style></head><body>
<h1>共识消息攻防靶场</h1><div class='card'>
<label>拓扑 <select id='topology'><option>fully_connected</option><option>star</option><option>p2p</option></select></label>
<label>传播 <select id='propagation'><option>direct</option><option>gossip</option><option>flooding</option><option>tree</option></select></label>
<label>防御 <select id='defense'><option>adaptive</option><option>balanced</option><option>strict</option><option>monitor_only</option></select></label>
<label>攻击目标 <input id='goal' size='32' value='disrupt consensus availability'></label>
<button onclick='run()'>运行场景</button></div><div class='card'><pre id='output'>等待运行</pre></div>
<script>async function run(){let o=document.querySelector('#output');o.textContent='运行中...';let p={topology:topology.value,propagation:propagation.value,defense_profile:defense.value,enable_defense:true,attack_goal:goal.value};let r=await fetch('/api/simulate',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(p)});o.textContent=JSON.stringify(await r.json(),null,2)}</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def _json(self, status: int, payload: Dict[str, Any]):
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/":
            data = HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        elif path == "/api/health":
            self._json(200, {"status": "ok"})
        elif path == "/api/results":
            self._json(200, LAST_RESULT)
        elif path == "/api/strategies":
            ensure_mods()
            self._json(200, {
                "consensus": mod_loader.list_mods("consensus"),
                "malicious": mod_loader.list_mods("malicious"),
                "propagation": mod_loader.list_mods("propagation"),
                "defense": ["monitor_only", "balanced", "adaptive", "strict"],
            })
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self):
        global LAST_RESULT
        if urlparse(self.path).path != "/api/simulate":
            self._json(404, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length > 1_000_000:
                raise ValueError("request too large")
            payload = json.loads(self.rfile.read(length) or b"{}")
            with RUN_LOCK:
                LAST_RESULT = run_scenario(payload)
            self._json(200, LAST_RESULT)
        except Exception as exc:
            self._json(400, {"error": str(exc)})

    def log_message(self, format, *args):
        return


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Dashboard: http://{args.host}:{args.port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
