"""
NegotiAgent — 基于 Reflexion 反思机制的价格谈判博弈系统

核心模块：
- environment: 谈判环境与规则引擎（纯逻辑）
- agent:        谈判 Agent（LLM 决策 + Reflexion 反思注入）
- reflector:    反思生成器 + 情节记忆管理（项目核心创新点）
- predictor:    对手报价预测模块（MLP 在线学习）
- evaluator:    对照实验与评估体系
- app:          Gradio 可视化交互界面
"""
