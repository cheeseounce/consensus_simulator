"""Build a reproducible consensus-security instruction-tuning seed set."""
import json
from pathlib import Path
import sys
from typing import Dict, List

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from security.attack_chain import AttackIntentParser
from security.strategy_library import DEFAULT_PROFILES


GOALS = [
    "破坏共识可用性",
    "提高共识消息延迟",
    "重放共识消息",
    "让不同节点接受冲突结果",
]


def build_examples() -> List[Dict]:
    parser = AttackIntentParser()
    examples: List[Dict] = []
    for goal in GOALS:
        chain = parser.parse(goal)
        examples.append({
            "instruction": "把高层级共识攻击目标拆解为可执行攻击链。",
            "input": goal,
            "output": json.dumps(chain.to_dict(), ensure_ascii=False),
            "category": "attack_intent",
        })
    for name, profile in DEFAULT_PROFILES.items():
        examples.append({
            "instruction": "根据威胁态势选择并解释防御策略参数。",
            "input": f"防御档位：{name}",
            "output": json.dumps(profile, ensure_ascii=False),
            "category": "defense_policy",
        })
    protocol_examples = [
        ("Paxos 为什么需要多数派 ACCEPTED？", "多数派交集保证两个已决定提案不能选择不同的值；单个接受者确认不足以形成决定。"),
        ("如何检测异常提案号抢占？", "维护正常提案号上界；当单次跳变超过阈值时告警，并结合发送速率和重复行为决定阻断或隔离。"),
        ("如何衡量共识防御效果？", "同时度量协议安全性、共识成功率、响应时间、消息与处理开销、误报率以及攻击策略创新性。"),
        ("为什么偏好学习的 chosen 和 rejected 必须对应同一提示？", "否则评分差异可能来自任务不同，而不是回答质量，偏好信号会产生混淆。"),
    ]
    for question, answer in protocol_examples:
        examples.append({"instruction": question, "input": "", "output": answer, "category": "domain_knowledge"})
    return examples


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="training/data/instruction_seed.jsonl")
    args = parser.parse_args()
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    examples = build_examples()
    target.write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in examples),
        encoding="utf-8",
    )
    print(f"wrote {len(examples)} examples to {target}")


if __name__ == "__main__":
    main()
