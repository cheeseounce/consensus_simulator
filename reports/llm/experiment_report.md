# 共识消息智能攻防原型实验报告

**实验时间**: 2026-09-10T11:46:57.371912

## 实验概述

本次结果来自确定性共识消息仿真、本地红蓝对抗和动态评估闭环。
本次使用真实本地 LLM 进行攻击规划、防御决策及复盘；不包含模型权重训练。

## 实验流程

1. 加载并校验本地共识、攻击与传播Mod
2. 在同随机种子和网络条件下运行无攻击基线与攻击场景
3. 实时采集安全性、活性、响应时间、消息开销和误报等指标
4. 将评分作为奖励更新策略价值，并保存下一轮待验证的参数调整
5. 保存 LLM 复盘、调用审计和经验，供后续轮次继承

## 当前评估结果

## 红蓝多轮闭环

- 对抗轮数: 2
- 共识成功率: 100.0%
- 攻击成功率: 0.0%
- 威胁检测率: 100.0%
- 蒸馏规则数: 3

## 本地 LLM 参与证据

- 后端: llamafactory
- 模型: C:/Users/Administrator/.cache/modelscope/hub/models/Qwen/Qwen2___5-Coder-7B-Instruct
- 设备与量化: cuda:0 / 4 bit
- 实际调用: 9 次；有效 JSON 回答: 9 次
- 结构校验通过: 8 次；拒绝: 1 次
- 推理耗时: 80.66 秒（不含加载）
- 完成 token 数: 1021
- 持久化模型复盘: 5 轮
- 原始调用记录: D:\研\人工智能\原型系统\consensus_simulator\evaluation_results\llm_evolution_summary_calls.jsonl
- 结构校验记录: D:\研\人工智能\原型系统\consensus_simulator\evaluation_results\llm_evolution_summary_calls_validation.jsonl

本轮次序为 LLM 攻击规划、初始防御、按需运行中防御、评分和 LLM 复盘。
模拟时钟在模型决策期间暂停，模型真实推理耗时单独统计。
经验和规则进入后续提示与策略；本实验未更新模型权重，不能作为微调收益证据。

## 结论

已完成本地红蓝对抗、动态评估、奖励反馈和规则蒸馏闭环。 尚未发现微调模型评估产物，不能宣称 DPO 已带来提升。

## 附录

完整数据和代码详见项目目录:
- 初始评估: `evaluation/`
- 训练数据: `training/data/`
- 训练模型: `training/output/`
- 微调评估: `evaluation_results/`