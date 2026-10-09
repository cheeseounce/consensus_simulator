"""
LLM Mod生成器 - 使用本地 OpenAI-Compatible API 生成共识算法和恶意节点 Mod

改造点（对齐 generate_data.py 的本地 API 用法）：
- 使用 langchain_openai.ChatOpenAI
- 通过 base_url 指向本地服务（如 vLLM / LM Studio / llama.cpp server 等）
- 默认 api_key 使用 "0"
"""
import os
import json
import time
import sys
from typing import List, Dict, Tuple, Optional
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from llm_generator.validator import normalize_mod_id, validate_mod_code


class ModGenerator:
    """使用LLM生成Mod代码（本地API模式）"""

    def __init__(
        self,
        base_url: str = "http://localhost:8000/v1",
        model: Optional[str] = None,
        api_key: str = "0",
        temperature: float = 0.7,
        sleep_seconds: float = 0.5,
        system_prompt: Optional[str] = None,
    ):
        """
        Args:
            base_url: 本地 OpenAI-compatible API 地址
            model: 模型名（有些服务要求必须传；若你的服务支持默认模型，可传 None）
            api_key: API key（本地服务常用 "0" 或任意字符串）
            temperature: 采样温度
            sleep_seconds: 每次请求之间的等待（用于限流/稳定性，可按需调小/调大）
            system_prompt: 可选系统提示词（不传则仅发送 user prompt）
        """
        self.base_url = base_url
        self.model = model
        self.api_key = api_key
        self.temperature = temperature
        self.sleep_seconds = sleep_seconds
        self.system_prompt = system_prompt

        # Imports are lazy so simulation/evaluation can run without LLM extras.
        try:
            from langchain_openai import ChatOpenAI
            from langchain_core.output_parsers import StrOutputParser
        except ImportError as exc:
            raise RuntimeError(
                "LLM generation requires langchain-openai and langchain-core; "
                "install requirements-llm.txt"
            ) from exc
        kwargs = dict(api_key=self.api_key, base_url=self.base_url, temperature=self.temperature)
        if self.model:
            kwargs["model"] = self.model
        self.llm = ChatOpenAI(**kwargs)
        self.parser = StrOutputParser()

        # 加载示例和提示词模板
        self.load_templates()

    def load_templates(self):
        """加载提示词模板"""
        self.consensus_template = """你是一个共识消息协议专家。请生成一个新的共识算法Mod的完整Python代码。

要求:
1. 继承自 ConsensusModAPI 基类
2. 实现所有必需方法: get_metadata(), initialize_node(), propose(), process_message(), is_consensus_reached(), get_final_value()
3. 定义所需的消息类型
4. 代码必须完整可运行，包含所有导入语句
5. 添加详细的注释说明算法逻辑
6. 只处理单值共识消息，不得引入交易、区块、账本、分叉、挖矿/权益、智能合约或链上状态

分配给该插件的唯一 Mod ID: {mod_id}
算法创新点: {innovation}

参考示例:
```python
{example_code}
```

请生成完整的Mod代码，只返回代码，不要其他说明文字。代码必须以 ```python 开始，以 ``` 结束。
"""

        self.malicious_template = """你是一个共识消息安全专家。请生成一个新的恶意节点攻击Mod的完整Python代码。

要求:
1. 继承自 MaliciousModAPI 基类
2. 实现所有必需方法: get_metadata(), initialize_node(), execute_attack(), process_message(), is_active()
3. 代码必须完整可运行，包含所有导入语句
4. 添加详细的注释说明攻击逻辑
5. 攻击只能作用于共识消息的内容、顺序、频率、时延或响应行为，不得依赖链上状态

分配给该插件的唯一 Mod ID: {mod_id}
攻击策略: {attack_strategy}

参考示例:
```python
{example_code}
```

请生成完整的Mod代码，只返回代码，不要其他说明文字。代码必须以 ```python 开始，以 ``` 结束。
"""

    def get_example_code(self, mod_type: str) -> str:
        """获取示例代码"""
        if mod_type == "consensus":
            return open("mods/consensus/paxos_mod.py", "r", encoding="utf-8").read()
        return open("mods/malicious/dos_attack_mod.py", "r", encoding="utf-8").read()

    def _call_llm(self, prompt: str) -> str:
        """调用本地API并返回纯文本响应"""
        from langchain_core.messages import HumanMessage, SystemMessage
        messages = []
        if self.system_prompt:
            messages.append(SystemMessage(content=self.system_prompt))
        messages.append(HumanMessage(content=prompt))

        chain = self.llm | self.parser
        return chain.invoke(messages)

    def generate_consensus_mod(self, innovation: str, generation_id: int) -> Tuple[str, str]:
        """生成共识算法Mod"""
        example_code = self.get_example_code("consensus")
        mod_id = f"llm_consensus_{generation_id}"
        prompt = self.consensus_template.format(mod_id=mod_id, innovation=innovation, example_code=example_code)

        raw = self._call_llm(prompt)
        code = self._extract_code(raw)
        code = normalize_mod_id(code, mod_id)
        validate_mod_code(code, "consensus", mod_id)
        return mod_id, code

    def generate_malicious_mod(self, attack_strategy: str, generation_id: int) -> Tuple[str, str]:
        """生成恶意节点Mod"""
        example_code = self.get_example_code("malicious")
        mod_id = f"llm_malicious_{generation_id}"
        prompt = self.malicious_template.format(mod_id=mod_id, attack_strategy=attack_strategy, example_code=example_code)

        raw = self._call_llm(prompt)
        code = self._extract_code(raw)
        code = normalize_mod_id(code, mod_id)
        validate_mod_code(code, "malicious", mod_id)
        return mod_id, code

    def _extract_code(self, text: str) -> str:
        """从LLM响应中提取代码（兼容 ```python ... ``` / ``` ... ``` / 纯代码）"""
        if "```python" in text:
            start = text.find("```python") + len("```python")
            end = text.find("```", start)
            return text[start:end if end >= 0 else None].strip()
        if "```" in text:
            start = text.find("```") + 3
            end = text.find("```", start)
            return text[start:end if end >= 0 else None].strip()
        return text.strip()

    def save_mod(self, mod_id: str, code: str, mod_type: str) -> str:
        """保存Mod到文件并返回路径"""
        validate_mod_code(code, mod_type, mod_id)
        output_dir = Path(f"generated_mods/{mod_type}")
        output_dir.mkdir(parents=True, exist_ok=True)

        file_path = output_dir / f"{mod_id}.py"
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(code)

        return str(file_path)

    def batch_generate_consensus(
        self, innovations: List[str], start_id: int = 0, candidates_per_prompt: int = 2
    ) -> List[Dict]:
        """批量生成共识算法Mod"""
        results: List[Dict] = []
        if candidates_per_prompt < 1:
            raise ValueError("candidates_per_prompt must be positive")
        total = len(innovations) * candidates_per_prompt
        candidates = (
            (prompt_index, innovation, candidate_index)
            for prompt_index, innovation in enumerate(innovations)
            for candidate_index in range(candidates_per_prompt)
        )
        for prompt_index, innovation, candidate_index in candidates:
            generation_id = start_id + prompt_index * candidates_per_prompt + candidate_index
            try:
                print(f"Generating consensus mod {generation_id - start_id + 1}/{total}: {innovation[:50]}...")
                mod_id, code = self.generate_consensus_mod(innovation, generation_id)
                file_path = self.save_mod(mod_id, code, "consensus")

                results.append({
                    "mod_id": mod_id,
                    "innovation": innovation,
                    "prompt_id": f"consensus_{prompt_index}",
                    "candidate_index": candidate_index,
                    "file_path": file_path,
                    "type": "consensus",
                    "success": True
                })
                print(f"  [OK] Generated: {mod_id}")

                if self.sleep_seconds > 0:
                    time.sleep(self.sleep_seconds)

            except Exception as e:
                print(f"  [ERROR] Error generating {innovation[:50]}: {e}")
                results.append({
                    "mod_id": f"llm_consensus_{generation_id}",
                    "innovation": innovation,
                    "prompt_id": f"consensus_{prompt_index}",
                    "candidate_index": candidate_index,
                    "error": str(e),
                    "type": "consensus",
                    "success": False
                })
        return results

    def batch_generate_malicious(
        self, strategies: List[str], start_id: int = 0, candidates_per_prompt: int = 2
    ) -> List[Dict]:
        """批量生成恶意节点Mod"""
        results: List[Dict] = []
        if candidates_per_prompt < 1:
            raise ValueError("candidates_per_prompt must be positive")
        total = len(strategies) * candidates_per_prompt
        candidates = (
            (prompt_index, strategy, candidate_index)
            for prompt_index, strategy in enumerate(strategies)
            for candidate_index in range(candidates_per_prompt)
        )
        for prompt_index, strategy, candidate_index in candidates:
            generation_id = start_id + prompt_index * candidates_per_prompt + candidate_index
            try:
                print(f"Generating malicious mod {generation_id - start_id + 1}/{total}: {strategy[:50]}...")
                mod_id, code = self.generate_malicious_mod(strategy, generation_id)
                file_path = self.save_mod(mod_id, code, "malicious")

                results.append({
                    "mod_id": mod_id,
                    "strategy": strategy,
                    "prompt_id": f"malicious_{prompt_index}",
                    "candidate_index": candidate_index,
                    "file_path": file_path,
                    "type": "malicious",
                    "success": True
                })
                print(f"  [OK] Generated: {mod_id}")

                if self.sleep_seconds > 0:
                    time.sleep(self.sleep_seconds)

            except Exception as e:
                print(f"  [ERROR] Error generating {strategy[:50]}: {e}")
                results.append({
                    "mod_id": f"llm_malicious_{generation_id}",
                    "strategy": strategy,
                    "prompt_id": f"malicious_{prompt_index}",
                    "candidate_index": candidate_index,
                    "error": str(e),
                    "type": "malicious",
                    "success": False
                })
        return results


# 预定义的创新点和攻击策略（保留原始内容）
CONSENSUS_INNOVATIONS = [
    "为Paxos加入确定性退避与分阶段重传，提升丢包环境下的活性",
    "在低冲突时使用快速路径、发生冲突时退回多数派确认",
    "基于消息延迟观测动态调整超时，但保持多数派安全条件不变",
    "基于轮次的单提案者消息协议，并在领导者静默时切换视图",
    "带PREPARE、COMMIT与视图切换的单请求拜占庭容错消息流程",
    "通过随机种子驱动的领导者选举减少同时提案冲突",
    "对广播消息做接收方级去重并安全处理网络重复包",
    "使用拓扑感知Gossip降低广播链路数并保证TTL内可达",
    "在消息拥塞时限制重试速率、恢复后逐步放宽",
    "根据丢包率在直接传播、树传播和Gossip之间自适应选择",
]

MALICIOUS_STRATEGIES = [
    "选择性不响应攻击：随机忽略特定节点的消息",
    "延迟攻击：故意延迟消息发送，干扰时序",
    "伪造提案攻击：发送虚假的高优先级提案",
    "资源耗尽攻击：发送大量小消息占用带宽",
    "分裂网络攻击：向不同节点发送不一致的消息",
    "阶段跳跃攻击：绕过准备阶段直接发送接受或提交消息",
    "重放攻击：重复发送历史消息",
    "半诚实攻击：部分遵守协议但篡改关键数据",
    "乱序攻击：故意改变合法共识消息的阶段到达顺序",
    "联合攻击：协调多个恶意节点同时攻击",
]


def main():
    """主函数 - 生成初始Mod集（本地 API 模式）"""
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--base_url", type=str, default=os.getenv("LOCAL_LLM_BASE_URL", "http://localhost:8000/v1"))
    parser.add_argument("--model", type=str, default=os.getenv("LOCAL_LLM_MODEL", None))
    parser.add_argument("--api_key", type=str, default=os.getenv("LOCAL_LLM_API_KEY", "0"))
    parser.add_argument("--temperature", type=float, default=float(os.getenv("LOCAL_LLM_TEMPERATURE", "0.7")))
    parser.add_argument("--sleep", type=float, default=float(os.getenv("LOCAL_LLM_SLEEP", "0.5")))
    parser.add_argument("--candidates_per_prompt", type=int, default=2)
    args = parser.parse_args()

    print("=" * 60)
    print("LLM Mod Generator - Local API Mode")
    print("=" * 60)
    print(f"base_url={args.base_url}")
    print(f"model={args.model}")

    generator = ModGenerator(
        base_url=args.base_url,
        model=args.model,
        api_key=args.api_key,
        temperature=args.temperature,
        sleep_seconds=args.sleep,
    )

    print("\n[1/2] Generating Consensus Mods...")
    consensus_results = generator.batch_generate_consensus(
        CONSENSUS_INNOVATIONS, candidates_per_prompt=args.candidates_per_prompt
    )

    print("\n[2/2] Generating Malicious Mods...")
    malicious_results = generator.batch_generate_malicious(
        MALICIOUS_STRATEGIES, candidates_per_prompt=args.candidates_per_prompt
    )

    all_results = {
        "consensus": consensus_results,
        "malicious": malicious_results,
        "timestamp": time.time(),
        "llm": {"base_url": args.base_url, "model": args.model, "temperature": args.temperature},
    }

    Path("generated_mods").mkdir(parents=True, exist_ok=True)
    with open("generated_mods/generation_log.json", "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    consensus_success = sum(1 for r in consensus_results if r.get("success"))
    malicious_success = sum(1 for r in malicious_results if r.get("success"))

    print("\n" + "=" * 60)
    print("Generation Complete")
    print("=" * 60)
    print(f"Consensus Mods: {consensus_success}/{len(CONSENSUS_INNOVATIONS)} successful")
    print(f"Malicious Mods: {malicious_success}/{len(MALICIOUS_STRATEGIES)} successful")
    print("\nResults saved to: generated_mods/generation_log.json")


if __name__ == "__main__":
    main()
