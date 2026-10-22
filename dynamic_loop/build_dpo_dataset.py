"""Rebuild DPO from audited same-prompt model responses and matched evaluations."""
import argparse
import json
from pathlib import Path
from typing import Any, Dict, List
import sys


ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from dynamic_loop.experience import build_preferences, finite_number, save_preferences


def _numeric(value) -> bool:
    return finite_number(value)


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
    pairs = build_preferences(records, margin)
    sources = {item["candidate_id"]: item.get("source_state") for item in records}
    for pair in pairs:
        provenance = pair["provenance"]
        provenance["chosen_source"] = sources.get(provenance["chosen_id"])
        provenance["rejected_source"] = sources.get(provenance["rejected_id"])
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
        raise SystemExit("error: no audited same-prompt preference pairs; regenerate candidates with response traces")
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    manifest = {**save_preferences(pairs, str(target)),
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
