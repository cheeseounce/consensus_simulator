"""Build baseline-anchored DPO pairs from measured coevolution runs.

This is a practical fallback for small local models: if one sampling round
does not contain two verified responses to the exact same revision prompt, we
still use the best measured code as chosen and the worst executable code as
rejected.  Provenance and measured scores are preserved in every pair.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from typing import Any, Dict, List
import sys


ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from dynamic_loop.experience import consensus_admissible


def _numeric(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _score(record: Dict[str, Any]):
    return record.get("evaluation", {}).get("mean_objective_score")


def load_records(paths: List[str]) -> List[Dict[str, Any]]:
    records = []
    for path in paths:
        state = json.loads(Path(path).read_text(encoding="utf-8"))
        for mod_type, items in state.get("records", {}).items():
            for item in items:
                if not item.get("code") or not _numeric(_score(item)):
                    continue
                copied = dict(item)
                copied["mod_type"] = mod_type
                copied["source_state"] = str(path)
                records.append(copied)
    return records


def build_pairs(records: List[Dict[str, Any]], margin: float) -> List[Dict[str, Any]]:
    pairs = []
    for mod_type in ("malicious", "consensus"):
        items = [item for item in records if item["mod_type"] == mod_type
                 and (mod_type != "consensus" or consensus_admissible(item))]
        if not items:
            continue
        chosen = max(items, key=_score)
        rejected_candidates = [
            item for item in items
            if item is not chosen and item.get("code") != chosen.get("code")
        ]
        if not rejected_candidates:
            continue
        rejected = min(rejected_candidates, key=_score)
        chosen_score, rejected_score = _score(chosen), _score(rejected)
        if chosen_score - rejected_score < margin:
            continue
        pairs.append({
            "instruction": chosen.get("training_prompt", f"Improve the {mod_type} Mod."),
            "input": "",
            "output": chosen["code"],
            "rejected": rejected["code"],
            "history": [],
            "provenance": {
                "mod_type": mod_type,
                "chosen_id": chosen.get("candidate_id"),
                "rejected_id": rejected.get("candidate_id"),
                "chosen_score": chosen_score,
                "rejected_score": rejected_score,
                "score_margin": round(chosen_score - rejected_score, 3),
                "chosen_source": chosen.get("source_state"),
                "rejected_source": rejected.get("source_state"),
                "chosen_sha256": sha256(chosen["code"].encode("utf-8")).hexdigest(),
                "rejected_sha256": sha256(rejected["code"].encode("utf-8")).hexdigest(),
            },
        })
    return pairs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", required=True,
                        help="One or more coevolution.json state files")
    parser.add_argument("--output", default=str(ROOT / "training/data/dynamic_coevolution_dpo.jsonl"))
    parser.add_argument("--margin", type=float, default=2.0)
    args = parser.parse_args()
    records = load_records(args.runs)
    pairs = build_pairs(records, args.margin)
    if not pairs:
        raise SystemExit("error: no measured preference pairs could be built")
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        "".join(json.dumps(pair, ensure_ascii=False) + "\n" for pair in pairs),
        encoding="utf-8",
    )
    manifest = {
        "pair_count": len(pairs),
        "dataset_sha256": sha256(target.read_bytes()).hexdigest(),
        "margin": args.margin,
        "sources": [str(Path(path).resolve()) for path in args.runs],
        "pairs": [
            {
                "mod_type": pair["provenance"]["mod_type"],
                "chosen_id": pair["provenance"]["chosen_id"],
                "rejected_id": pair["provenance"]["rejected_id"],
                "chosen_score": pair["provenance"]["chosen_score"],
                "rejected_score": pair["provenance"]["rejected_score"],
            }
            for pair in pairs
        ],
    }
    target.with_suffix(".manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
