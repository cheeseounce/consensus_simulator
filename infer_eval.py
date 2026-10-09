"""
推理评估脚本 - 使用知识增强后的LLM生成并评估Mod
"""
import os
import sys
import json
import time
import requests
from pathlib import Path
from typing import List, Dict, Tuple

# 添加项目路径
sys.path.insert(0, str(Path(__file__).parent))

from llm_generator.mod_generator import ModGenerator, CONSENSUS_INNOVATIONS, MALICIOUS_STRATEGIES
from evaluation.evaluator import ModEvaluator
from training.generate_preference_dataset import PreferenceDatasetGenerator
from llm_generator.validator import normalize_mod_id, validate_mod_code


class FineTunedModGenerator(ModGenerator):
    """使用微调后的模型生成Mod"""
    
    def __init__(self, consensus_api_url: str, malicious_api_url: str):
        """
        初始化
        
        Args:
            consensus_api_url: 共识模型API URL
            malicious_api_url: 恶意模型API URL
        """
        # 不调用父类初始化，因为我们使用本地API
        self.consensus_api_url = consensus_api_url
        self.malicious_api_url = malicious_api_url
        self.sleep_seconds = 0.0
        self.load_templates()
    
    def _call_api(self, api_url: str, prompt: str) -> str:
        """
        调用API生成文本
        
        Args:
            api_url: API地址
            prompt: 提示词
        
        Returns:
            生成的文本
        """
        try:
            response = requests.post(
                f"{api_url}/v1/chat/completions",
                json={
                    "model": "default",
                    "messages": [
                        {"role": "user", "content": prompt}
                    ],
                    "max_tokens": 4000,
                    "temperature": 0.7
                },
                timeout=120
            )
            
            response.raise_for_status()
            result = response.json()
            
            return result["choices"][0]["message"]["content"]
        
        except Exception as e:
            print(f"API call error: {e}")
            raise
    
    def generate_consensus_mod(self, innovation: str, generation_id: int) -> Tuple[str, str]:
        """使用微调的共识模型生成"""
        example_code = self.get_example_code("consensus")
        
        mod_id = f"finetuned_consensus_{generation_id}"
        prompt = self.consensus_template.format(
            mod_id=mod_id,
            innovation=innovation,
            example_code=example_code
        )
        
        # 调用微调后的API
        response_text = self._call_api(self.consensus_api_url, prompt)
        
        code = self._extract_code(response_text)
        code = normalize_mod_id(code, mod_id)
        validate_mod_code(code, "consensus", mod_id)
        
        return mod_id, code
    
    def generate_malicious_mod(self, attack_strategy: str, generation_id: int) -> Tuple[str, str]:
        """使用微调的恶意模型生成"""
        example_code = self.get_example_code("malicious")
        
        mod_id = f"finetuned_malicious_{generation_id}"
        prompt = self.malicious_template.format(
            mod_id=mod_id,
            attack_strategy=attack_strategy,
            example_code=example_code
        )
        
        response_text = self._call_api(self.malicious_api_url, prompt)
        
        code = self._extract_code(response_text)
        code = normalize_mod_id(code, mod_id)
        validate_mod_code(code, "malicious", mod_id)
        
        return mod_id, code


class EvaluationPipeline:
    """完整的评估流程"""
    
    def __init__(self, deployment_info_file: str = "deployment/deployment_info.json"):
        """
        初始化评估流程
        
        Args:
            deployment_info_file: 部署信息文件
        """
        # 读取部署信息
        with open(deployment_info_file, "r") as f:
            deployment_info = json.load(f)
        
        self.consensus_api_url = deployment_info["consensus_api"]["url"]
        self.malicious_api_url = deployment_info["malicious_api"]["url"]
        
        # 创建生成器
        self.generator = FineTunedModGenerator(
            self.consensus_api_url,
            self.malicious_api_url
        )
        
        # 创建评估器
        self.evaluator = ModEvaluator()
        
        # 结果存储
        self.iteration_results = []
    
    def run_iteration(self, iteration: int):
        """
        运行一次迭代
        
        Args:
            iteration: 迭代次数
        """
        print("\n" + "="*60)
        print(f"Evaluation Iteration {iteration}")
        print("="*60)
        
        # 1. 生成Mod
        print("\n[Step 1/4] Generating Mods with fine-tuned models...")
        
        consensus_results = self.generator.batch_generate_consensus(
            CONSENSUS_INNOVATIONS,
            start_id=iteration * 100
        )
        
        malicious_results = self.generator.batch_generate_malicious(
            MALICIOUS_STRATEGIES,
            start_id=iteration * 100
        )
        
        # 保存生成日志
        generation_log = {
            "consensus": consensus_results,
            "malicious": malicious_results,
            "iteration": iteration,
            "timestamp": time.time()
        }
        
        log_file = f"evaluation_results/iter_{iteration}/generation_log.json"
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        
        with open(log_file, "w") as f:
            json.dump(generation_log, f, indent=2)
        
        # 2. 加载生成的Mod
        print("\n[Step 2/4] Loading generated mods...")
        
        from mod_system.mod_loader import mod_loader
        mod_loader.add_mod_directory(f"generated_mods/consensus")
        mod_loader.add_mod_directory(f"generated_mods/malicious")
        mod_loader.load_all_mods()
        
        consensus_mods = [r["mod_id"] for r in consensus_results if r["success"]]
        malicious_mods = [r["mod_id"] for r in malicious_results if r["success"]]
        
        # 3. 评估所有组合
        print("\n[Step 3/4] Evaluating all combinations...")
        
        eval_results = self.evaluator.evaluate_all_combinations(
            consensus_mods,
            malicious_mods
        )
        
        # 保存评估结果
        eval_file = f"evaluation_results/iter_{iteration}/results.json"
        self.evaluator.save_results(eval_results, eval_file)
        
        # 4. 生成排名
        print("\n[Step 4/4] Generating rankings...")
        
        ranking = self.evaluator.generate_ranking(eval_results)
        
        ranking_file = f"evaluation_results/iter_{iteration}/ranking.json"
        with open(ranking_file, "w") as f:
            json.dump(ranking, f, indent=2)
        
        # 打印结果
        self._print_iteration_results(iteration, ranking, consensus_results, malicious_results)
        
        # 保存迭代结果
        self.iteration_results.append({
            "iteration": iteration,
            "consensus_generated": len(consensus_results),
            "consensus_successful": len(consensus_mods),
            "malicious_generated": len(malicious_results),
            "malicious_successful": len(malicious_mods),
            "top_consensus_score": max(ranking["consensus"]["scores"].values()) if ranking["consensus"]["scores"] else 0,
            "top_malicious_score": max(ranking["malicious"]["scores"].values()) if ranking["malicious"]["scores"] else 0
        })
    
    def _print_iteration_results(self, iteration: int, ranking: Dict, 
                                 consensus_results: List, malicious_results: List):
        """打印迭代结果"""
        print("\n" + "="*60)
        print(f"Iteration {iteration} Results")
        print("="*60)
        
        print(f"\nGeneration:")
        print(f"  Consensus: {sum(1 for r in consensus_results if r['success'])}/{len(consensus_results)} successful")
        print(f"  Malicious: {sum(1 for r in malicious_results if r['success'])}/{len(malicious_results)} successful")
        
        print(f"\nTop Consensus Mods:")
        for i, mod_id in enumerate(ranking["consensus"]["top_50"][:5], 1):
            score = ranking["consensus"]["scores"][mod_id]
            print(f"  {i}. {mod_id}: {score:.2f}")
        
        print(f"\nTop Malicious Mods:")
        for i, mod_id in enumerate(ranking["malicious"]["top_50"][:5], 1):
            score = ranking["malicious"]["scores"][mod_id]
            print(f"  {i}. {mod_id}: {score:.2f}")
    
    def run_full_evaluation(self, num_iterations: int = 1):
        """
        运行完整评估
        
        Args:
            num_iterations: 迭代次数
        """
        print("="*60)
        print("Fine-Tuned Model Evaluation Pipeline")
        print("="*60)
        
        for iteration in range(num_iterations):
            self.run_iteration(iteration)
        
        # 保存所有迭代结果
        summary_file = "evaluation_results/evaluation_summary.json"
        with open(summary_file, "w") as f:
            json.dump({
                "iterations": self.iteration_results,
                "num_iterations": num_iterations
            }, f, indent=2)
        
        print("\n" + "="*60)
        print("Evaluation Complete!")
        print("="*60)
        print(f"Results saved to: evaluation_results/")
        print(f"Summary: {summary_file}")


def main():
    """主函数"""
    # 检查部署信息
    deployment_info_file = "deployment/deployment_info.json"
    
    if not Path(deployment_info_file).exists():
        print("Error: Deployment info not found!")
        print("Please run eval.sh first to deploy the models.")
        sys.exit(1)
    
    # 运行评估
    pipeline = EvaluationPipeline(deployment_info_file)
    pipeline.run_full_evaluation(num_iterations=1)


if __name__ == "__main__":
    main()
