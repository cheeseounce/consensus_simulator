"""
实验报告生成器 - 对比初始模型和微调模型的性能
"""
import json
from pathlib import Path
from typing import Dict, List
from datetime import datetime


class ReportGenerator:
    """生成实验报告"""
    
    def __init__(self, evolution_summary="evaluation_results/evolution_summary.json"):
        self.evolution_summary = evolution_summary
        self.report = {
            "experiment_date": datetime.now().isoformat(),
            "initial_results": {},
            "finetuned_results": {},
            "comparison": {},
            "evolution_results": {},
            "insights": []
        }
    
    def load_initial_results(self):
        """加载初始评估结果"""
        ranking_file = "evaluation/ranking.json"
        
        if Path(ranking_file).exists():
            with open(ranking_file, "r") as f:
                ranking = json.load(f)
            
            consensus_scores = ranking.get("consensus", {}).get("scores", {})
            malicious_scores = ranking.get("malicious", {}).get("scores", {})
            self.report["initial_results"] = {
                "consensus": {
                    "num_mods": len(consensus_scores),
                    "top_score": max(consensus_scores.values()) if consensus_scores else 0,
                    "avg_score": sum(consensus_scores.values()) / len(consensus_scores) if consensus_scores else 0,
                    "top_mods": ranking["consensus"]["top_50"][:5]
                },
                "malicious": {
                    "num_mods": len(malicious_scores),
                    "top_score": max(malicious_scores.values()) if malicious_scores else 0,
                    "avg_score": sum(malicious_scores.values()) / len(malicious_scores) if malicious_scores else 0,
                    "top_mods": ranking["malicious"]["top_50"][:5]
                }
            }
    
    def load_finetuned_results(self):
        """加载微调后的评估结果"""
        summary_file = "evaluation_results/evaluation_summary.json"
        
        if Path(summary_file).exists():
            with open(summary_file, "r") as f:
                summary = json.load(f)
            
            # 获取最后一次迭代的结果
            last_iter = summary["iterations"][-1] if summary["iterations"] else {}
            
            # 读取详细排名
            last_iter_num = last_iter.get("iteration", 0)
            ranking_file = f"evaluation_results/iter_{last_iter_num}/ranking.json"
            
            if Path(ranking_file).exists():
                with open(ranking_file, "r") as f:
                    ranking = json.load(f)
                
                self.report["finetuned_results"] = {
                    "consensus": {
                        "num_mods": len(ranking["consensus"]["scores"]),
                        "top_score": max(ranking["consensus"]["scores"].values()) if ranking["consensus"]["scores"] else 0,
                        "avg_score": sum(ranking["consensus"]["scores"].values()) / len(ranking["consensus"]["scores"]) if ranking["consensus"]["scores"] else 0,
                        "top_mods": ranking["consensus"]["top_50"][:5] if ranking["consensus"]["top_50"] else []
                    },
                    "malicious": {
                        "num_mods": len(ranking["malicious"]["scores"]),
                        "top_score": max(ranking["malicious"]["scores"].values()) if ranking["malicious"]["scores"] else 0,
                        "avg_score": sum(ranking["malicious"]["scores"].values()) / len(ranking["malicious"]["scores"]) if ranking["malicious"]["scores"] else 0,
                        "top_mods": ranking["malicious"]["top_50"][:5] if ranking["malicious"]["top_50"] else []
                    }
                }

    def load_evolution_results(self):
        """Load the local red/blue closed-loop summary."""
        path = Path(self.evolution_summary)
        if path.exists():
            summary = json.loads(path.read_text(encoding="utf-8"))
            self.report["evolution_results"] = {
                key: summary.get(key)
                for key in (
                    "rounds", "consensus_success_rate", "attack_success_rate",
                    "detection_rate", "mean_reward", "bandit_values", "distilled_rules", "llm",
                )
            }
    
    def generate_comparison(self):
        """生成对比分析"""
        initial = self.report["initial_results"]
        finetuned = self.report["finetuned_results"]
        
        if not initial or not finetuned:
            return
        
        self.report["comparison"] = {
            "consensus": {
                "top_score_improvement": finetuned["consensus"]["top_score"] - initial["consensus"]["top_score"],
                "avg_score_improvement": finetuned["consensus"]["avg_score"] - initial["consensus"]["avg_score"],
                "improvement_rate": (finetuned["consensus"]["avg_score"] - initial["consensus"]["avg_score"]) / initial["consensus"]["avg_score"] * 100 if initial["consensus"]["avg_score"] > 0 else 0
            },
            "malicious": {
                "top_score_improvement": finetuned["malicious"]["top_score"] - initial["malicious"]["top_score"],
                "avg_score_improvement": finetuned["malicious"]["avg_score"] - initial["malicious"]["avg_score"],
                "improvement_rate": (finetuned["malicious"]["avg_score"] - initial["malicious"]["avg_score"]) / initial["malicious"]["avg_score"] * 100 if initial["malicious"]["avg_score"] > 0 else 0
            }
        }
    
    def generate_insights(self):
        """生成洞察"""
        comparison = self.report.get("comparison", {})
        
        if not comparison:
            return
        
        insights = []
        
        # 共识算法改进
        consensus_improvement = comparison["consensus"]["improvement_rate"]
        if consensus_improvement > 10:
            insights.append(f"共识算法质量显著提升 {consensus_improvement:.1f}%，DPO训练效果明显")
        elif consensus_improvement > 0:
            insights.append(f"共识算法有一定改进 {consensus_improvement:.1f}%")
        else:
            insights.append("共识算法未见明显改进，可能需要调整训练策略")
        
        # 恶意节点改进
        malicious_improvement = comparison["malicious"]["improvement_rate"]
        if malicious_improvement > 10:
            insights.append(f"恶意节点攻击能力提升 {malicious_improvement:.1f}%，安全研究有进展")
        elif malicious_improvement > 0:
            insights.append(f"恶意节点策略有改进 {malicious_improvement:.1f}%")
        else:
            insights.append("恶意节点策略改进有限")
        
        # 综合评价
        if consensus_improvement > 5 and malicious_improvement > 5:
            insights.append("DPO训练在两个领域都取得了良好效果")
        
        self.report["insights"] = insights
    
    def generate_markdown_report(self, output_file: str):
        """生成Markdown格式报告"""
        llm_enabled = (self.report.get("evolution_results") or {}).get("llm", {}).get("enabled", False)
        lines = [
            "# 共识消息智能攻防原型实验报告",
            "",
            f"**实验时间**: {self.report['experiment_date']}",
            "",
            "## 实验概述",
            "",
            "本次结果来自确定性共识消息仿真、本地红蓝对抗和动态评估闭环。",
            ("本次使用真实本地 LLM 进行攻击规划、防御决策及复盘；不包含模型权重训练。" if llm_enabled
             else "LLM生成、DPO训练与微调模型复评属于可选阶段，只有存在对应产物时才计入报告。"),
            "",
            "## 实验流程",
            "",
            "1. 加载并校验本地共识、攻击与传播Mod",
            "2. 在同随机种子和网络条件下运行无攻击基线与攻击场景",
            "3. 实时采集安全性、活性、响应时间、消息开销和误报等指标",
            "4. 将评分作为奖励更新策略价值，并保存下一轮待验证的参数调整",
            ("5. 保存 LLM 复盘、调用审计和经验，供后续轮次继承" if llm_enabled
             else "5. 保存策略仓库、演化摘要与算法排名；可选执行LLM生成和DPO训练"),
            "",
            "## 结果对比" if self.report.get("finetuned_results") else "## 当前评估结果",
            ""
        ]
        
        # 初始结果
        if self.report.get("initial_results"):
            lines.extend([
                "### 当前本地 Mod 评估",
                "",
                "#### 共识算法",
                f"- 参与评估的 Mod 数量: {self.report['initial_results']['consensus']['num_mods']}",
                f"- 最高分: {self.report['initial_results']['consensus']['top_score']:.2f}",
                f"- 平均分: {self.report['initial_results']['consensus']['avg_score']:.2f}",
                "",
                "#### 恶意节点",
                f"- 参与评估的 Mod 数量: {self.report['initial_results']['malicious']['num_mods']}",
                f"- 最高分: {self.report['initial_results']['malicious']['top_score']:.2f}",
                f"- 平均分: {self.report['initial_results']['malicious']['avg_score']:.2f}",
                ""
            ])
        
        # 微调后结果
        if self.report.get("finetuned_results"):
            lines.extend([
                "### 微调后模型性能",
                "",
                "#### 共识算法",
                f"- 生成数量: {self.report['finetuned_results']['consensus']['num_mods']}",
                f"- 最高分: {self.report['finetuned_results']['consensus']['top_score']:.2f}",
                f"- 平均分: {self.report['finetuned_results']['consensus']['avg_score']:.2f}",
                "",
                "#### 恶意节点",
                f"- 生成数量: {self.report['finetuned_results']['malicious']['num_mods']}",
                f"- 最高分: {self.report['finetuned_results']['malicious']['top_score']:.2f}",
                f"- 平均分: {self.report['finetuned_results']['malicious']['avg_score']:.2f}",
                ""
            ])
        
        # 改进分析
        if self.report.get("comparison"):
            lines.extend([
                "### 性能改进",
                "",
                "#### 共识算法",
                f"- 最高分提升: {self.report['comparison']['consensus']['top_score_improvement']:+.2f}",
                f"- 平均分提升: {self.report['comparison']['consensus']['avg_score_improvement']:+.2f}",
                f"- 改进率: {self.report['comparison']['consensus']['improvement_rate']:+.1f}%",
                "",
                "#### 恶意节点",
                f"- 最高分提升: {self.report['comparison']['malicious']['top_score_improvement']:+.2f}",
                f"- 平均分提升: {self.report['comparison']['malicious']['avg_score_improvement']:+.2f}",
                f"- 改进率: {self.report['comparison']['malicious']['improvement_rate']:+.1f}%",
                ""
            ])

        evolution = self.report.get("evolution_results")
        if evolution:
            lines.extend([
                "## 红蓝多轮闭环",
                "",
                f"- 对抗轮数: {evolution.get('rounds', 0)}",
                f"- 共识成功率: {evolution.get('consensus_success_rate', 0):.1%}",
                f"- 攻击成功率: {evolution.get('attack_success_rate', 0):.1%}",
                f"- 威胁检测率: {evolution.get('detection_rate', 0):.1%}",
                f"- 蒸馏规则数: {len(evolution.get('distilled_rules') or [])}",
                "",
            ])
            llm = evolution.get("llm") or {}
            if llm.get("enabled"):
                model = llm.get("model", {})
                usage = llm.get("client", {})
                lines.extend([
                    "## 本地 LLM 参与证据",
                    "",
                    f"- 后端: {model.get('backend', 'unknown')}",
                    f"- 模型: {model.get('model_name_or_path', 'unknown')}",
                    f"- 设备与量化: {model.get('device', 'unknown')} / {model.get('quantization_bit')} bit",
                    f"- 实际调用: {usage.get('calls', 0)} 次；有效 JSON 回答: {usage.get('successful_calls', 0)} 次",
                    f"- 结构校验通过: {usage.get('schema_validated_calls', 0)} 次；拒绝: {usage.get('schema_rejected_calls', 0)} 次",
                    f"- 推理耗时: {usage.get('inference_wall_time_ms', 0) / 1000:.2f} 秒（不含加载）",
                    f"- 完成 token 数: {usage.get('completion_tokens', 0)}",
                    f"- 持久化模型复盘: {len(llm.get('reflections') or [])} 轮",
                    f"- 原始调用记录: {usage.get('trace_path', '')}",
                    f"- 结构校验记录: {usage.get('validation_trace_path', '')}",
                    "",
                    "本轮次序为 LLM 攻击规划、初始防御、按需运行中防御、评分和 LLM 复盘。",
                    "模拟时钟在模型决策期间暂停，模型真实推理耗时单独统计。",
                    "经验和规则进入后续提示与策略；本实验未更新模型权重，不能作为微调收益证据。",
                    "",
                ])
        
        # 洞察
        if self.report.get("insights"):
            lines.extend([
                "## 关键洞察",
                ""
            ])
            for i, insight in enumerate(self.report["insights"], 1):
                lines.append(f"{i}. {insight}")
            lines.append("")
        
        # 结论
        conclusion = (
            "已完成本地红蓝对抗、动态评估、奖励反馈和规则蒸馏闭环。"
            if self.report.get("evolution_results")
            else "尚无红蓝闭环实验结果。"
        )
        if self.report.get("finetuned_results"):
            conclusion += " 微调模型已有独立评估结果，可结合上表判断是否优于初始模型。"
        else:
            conclusion += " 尚未发现微调模型评估产物，不能宣称 DPO 已带来提升。"
        lines.extend([
            "## 结论",
            "",
            conclusion,
            "",
            "## 附录",
            "",
            "完整数据和代码详见项目目录:",
            "- 初始评估: `evaluation/`",
            "- 训练数据: `training/data/`",
            "- 训练模型: `training/output/`",
            "- 微调评估: `evaluation_results/`"
        ])
        
        # 写入文件
        Path(output_file).parent.mkdir(parents=True, exist_ok=True)
        with open(output_file, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        
        print(f"Markdown report saved to: {output_file}")
    
    def save_json_report(self, output_file: str):
        """保存JSON格式报告"""
        Path(output_file).parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(self.report, f, indent=2, ensure_ascii=False)
        
        print(f"JSON report saved to: {output_file}")
    
    def generate_all_reports(self, output_dir="reports"):
        """生成所有格式的报告"""
        print("Generating experiment report...")
        
        self.load_evolution_results()
        # A separate LLM-loop report must not mix historical Mod rankings
        # from a different experiment into this model's current results.
        if not (self.report["evolution_results"].get("llm") or {}).get("enabled"):
            self.load_initial_results()
            self.load_finetuned_results()
        self.generate_comparison()
        self.generate_insights()
        
        self.save_json_report(str(Path(output_dir) / "experiment_report.json"))
        self.generate_markdown_report(str(Path(output_dir) / "experiment_report.md"))
        
        print("\n[OK] Report generation complete!")


def main():
    """主函数"""
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--evolution-summary", default="evaluation_results/evolution_summary.json")
    parser.add_argument("--output-dir", default="reports")
    args = parser.parse_args()
    generator = ReportGenerator(args.evolution_summary)
    generator.generate_all_reports(args.output_dir)


if __name__ == "__main__":
    main()
