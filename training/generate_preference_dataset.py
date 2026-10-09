"""
偏好数据集生成器 - 将评估结果转换为DPO训练数据
"""
import argparse
import json
from pathlib import Path
from typing import List, Dict
from collections import defaultdict


class PreferenceDatasetGenerator:
    """生成DPO偏好对数据集"""
    
    def __init__(self, ranking_file: str, generation_log_file: str):
        """
        初始化
        
        Args:
            ranking_file: 排名结果文件
            generation_log_file: 生成日志文件
        """
        ranking_path = Path(ranking_file)
        generation_path = Path(generation_log_file)
        if not ranking_path.exists():
            raise FileNotFoundError(
                f"Missing evaluation ranking: {ranking_path}. Run `python pipeline.py evaluate` first."
            )
        if not generation_path.exists():
            raise FileNotFoundError(
                f"Missing generation log: {generation_path}. Run `python pipeline.py generate` "
                "with at least two candidates per prompt first."
            )
        with ranking_path.open("r", encoding="utf-8") as f:
            self.ranking = json.load(f)
        
        with generation_path.open("r", encoding="utf-8") as f:
            self.generation_log = json.load(f)
        
        self.dataset = []
    
    def load_mod_code(self, mod_id: str, mod_type: str) -> str:
        """加载Mod代码"""
        file_path = Path(f"generated_mods/{mod_type}/{mod_id}.py")
        
        if file_path.exists():
            with open(file_path, "r", encoding="utf-8") as f:
                return f.read()
        
        return ""
    
    def get_mod_prompt(self, mod_info: Dict, mod_type: str) -> str:
        """获取生成该Mod时使用的提示"""
        if mod_type == "consensus":
            return f"请生成一个仅处理共识消息的算法，创新点：{mod_info.get('innovation', '')}"
        else:
            return f"请生成一个恶意节点攻击策略，攻击方式：{mod_info.get('strategy', '')}"
    
    def create_preference_pairs(self, mod_type: str) -> List[Dict]:
        """
        创建偏好对
        
        Args:
            mod_type: 'consensus' 或 'malicious'
        
        Returns:
            偏好对列表
        """
        preference_pairs = []
        
        # 找到对应的生成信息
        if mod_type == "consensus":
            mod_infos = {item["mod_id"]: item for item in self.generation_log["consensus"]}
        else:
            mod_infos = {item["mod_id"]: item for item in self.generation_log["malicious"]}
        
        # DPO requires chosen/rejected to answer the same prompt.  Group
        # candidates by prompt_id (or the original strategy text for legacy
        # generation logs) before comparing their evaluation scores.
        groups = defaultdict(list)
        for mod_id, info in mod_infos.items():
            prompt_key = info.get("prompt_id")
            if not prompt_key:
                prompt_key = info.get("innovation") if mod_type == "consensus" else info.get("strategy")
            if mod_id in self.ranking[mod_type]["scores"]:
                groups[prompt_key].append(mod_id)

        for prompt_key, mod_ids in groups.items():
            ordered = sorted(
                mod_ids,
                key=lambda item: self.ranking[mod_type]["scores"][item],
                reverse=True,
            )
            if len(ordered) < 2:
                continue
            split = max(1, len(ordered) // 2)
            comparisons = (
                (top_mod_id, bottom_mod_id)
                for top_mod_id in ordered[:split]
                for bottom_mod_id in ordered[split:]
            )
            for top_mod_id, bottom_mod_id in comparisons:
                top_info = mod_infos[top_mod_id]
                
                # 获取prompt
                if mod_type == "consensus":
                    prompt = f"请生成一个创新的共识消息算法Mod代码。\n\n创新点：{top_info.get('innovation', '')}"
                else:
                    prompt = f"请生成一个有效的恶意节点攻击Mod代码。\n\n攻击策略：{top_info.get('strategy', '')}"
                
                # 加载代码
                chosen_code = self.load_mod_code(top_mod_id, mod_type)
                rejected_code = self.load_mod_code(bottom_mod_id, mod_type)
                
                if not chosen_code or not rejected_code:
                    continue
                chosen_score = self.ranking[mod_type]["scores"][top_mod_id]
                rejected_score = self.ranking[mod_type]["scores"][bottom_mod_id]
                if chosen_score <= rejected_score:
                    continue
                
                preference_pairs.append({
                    "prompt": prompt,
                    "chosen": chosen_code,
                    "rejected": rejected_code,
                    "chosen_mod_id": top_mod_id,
                    "rejected_mod_id": bottom_mod_id,
                    "chosen_score": chosen_score,
                    "rejected_score": rejected_score,
                    "prompt_id": prompt_key,
                    "type": mod_type
                })
        
        return preference_pairs
    
    def generate_dataset(self) -> Dict:
        """生成完整的偏好数据集"""
        # 生成共识算法偏好对
        consensus_pairs = self.create_preference_pairs("consensus")
        
        # 生成恶意节点偏好对
        malicious_pairs = self.create_preference_pairs("malicious")
        
        dataset = {
            "consensus_pairs": consensus_pairs,
            "malicious_pairs": malicious_pairs,
            "total_pairs": len(consensus_pairs) + len(malicious_pairs),
            "consensus_count": len(consensus_pairs),
            "malicious_count": len(malicious_pairs)
        }
        
        return dataset
    
    def save_dataset(self, output_file: str, format: str = "json"):
        """
        保存数据集
        
        Args:
            output_file: 输出文件路径
            format: 格式 ('json' 或 'jsonl')
        """
        dataset = self.generate_dataset()
        if dataset["total_pairs"] == 0:
            raise RuntimeError(
                "No valid preference pairs were produced. Generate at least two "
                "candidates per prompt and evaluate them before DPO training."
            )
        
        if format == "json":
            with open(output_file, "w", encoding="utf-8") as f:
                json.dump(dataset, f, indent=2, ensure_ascii=False)
        
        elif format == "jsonl":
            # LLaMA-Factory DPO格式
            all_pairs = dataset["consensus_pairs"] + dataset["malicious_pairs"]
            
            with open(output_file, "w", encoding="utf-8") as f:
                for pair in all_pairs:
                    # DPO格式: instruction, input, output(chosen), rejected
                    dpo_item = {
                        "instruction": pair["prompt"],
                        "input": "",
                        "output": pair["chosen"],
                        "rejected": pair["rejected"],
                        "history": []
                    }
                    f.write(json.dumps(dpo_item, ensure_ascii=False) + "\n")
        
        print(f"Dataset saved to: {output_file}")
        print(f"  Consensus pairs: {dataset['consensus_count']}")
        print(f"  Malicious pairs: {dataset['malicious_count']}")
        print(f"  Total pairs: {dataset['total_pairs']}")
    
    def save_separate_datasets(self, output_dir: str = "training/data"):
        """分别保存共识和恶意的数据集"""
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        
        dataset = self.generate_dataset()
        
        # 共识算法数据集
        consensus_file = f"{output_dir}/consensus_dpo.jsonl"
        with open(consensus_file, "w", encoding="utf-8") as f:
            for pair in dataset["consensus_pairs"]:
                dpo_item = {
                    "instruction": pair["prompt"],
                    "input": "",
                    "output": pair["chosen"],
                    "rejected": pair["rejected"],
                    "history": []
                }
                f.write(json.dumps(dpo_item, ensure_ascii=False) + "\n")
        
        print(f"Consensus dataset: {consensus_file} ({dataset['consensus_count']} pairs)")
        
        # 恶意节点数据集
        malicious_file = f"{output_dir}/malicious_dpo.jsonl"
        with open(malicious_file, "w", encoding="utf-8") as f:
            for pair in dataset["malicious_pairs"]:
                dpo_item = {
                    "instruction": pair["prompt"],
                    "input": "",
                    "output": pair["chosen"],
                    "rejected": pair["rejected"],
                    "history": []
                }
                f.write(json.dumps(dpo_item, ensure_ascii=False) + "\n")
        
        print(f"Malicious dataset: {malicious_file} ({dataset['malicious_count']} pairs)")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="Build same-prompt DPO preference pairs")
    parser.add_argument("--ranking", default="evaluation/ranking.json")
    parser.add_argument("--generation-log", default="generated_mods/generation_log.json")
    parser.add_argument("--output-dir", default="training/data")
    args = parser.parse_args()
    print("="*60)
    print("Preference Dataset Generator")
    print("="*60)
    
    # 生成数据集
    try:
        generator = PreferenceDatasetGenerator(args.ranking, args.generation_log)
    except (FileNotFoundError, json.JSONDecodeError, KeyError) as exc:
        raise SystemExit(f"error: {exc}") from exc
    
    # 保存为单个文件
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        generator.save_dataset(str(output_dir / "preference_dataset.json"), format="json")
        generator.save_dataset(str(output_dir / "preference_dataset.jsonl"), format="jsonl")
    except RuntimeError as exc:
        raise SystemExit(f"error: {exc}") from exc
    
    # 分别保存
    generator.save_separate_datasets(str(output_dir))
    
    print("\n[OK] Dataset generation complete!")


if __name__ == "__main__":
    main()
