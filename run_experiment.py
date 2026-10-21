"""Portable entry point for multi-round red/blue consensus experiments."""
import argparse
import json

from game.evolution import RedBlueEvolution


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epsilon", type=float, default=0.2)
    parser.add_argument("--strategy-file", help="Defense profiles JSON; keeps rule policies fixed")
    parser.add_argument("--defense-profile", help="Use one fixed defense profile")
    parser.add_argument("--repository", default="knowledge/strategy_repository.json")
    parser.add_argument("--output", default="evaluation_results/evolution_summary.json")
    args = parser.parse_args()
    evolution = RedBlueEvolution(args.repository, args.seed, args.epsilon,
                                 strategy_file=args.strategy_file, defense_profile=args.defense_profile)
    summary = evolution.run(args.rounds)
    evolution.save_summary(args.output)
    compact = {key: value for key, value in summary.items() if key != "results"}
    print(json.dumps(compact, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
