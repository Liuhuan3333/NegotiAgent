"""
test_agent.py — 谈判Agent单元测试

测试 NegotiationAgent 的所有核心功能：
- 报价解析（各种格式）
- Prompt构建
- 保底策略
- 反思记忆管理
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pytest
from agent import NegotiationAgent, MIN_PRICE, MAX_PRICE


class TestNegotiationAgent:
    """谈判Agent单元测试"""

    @pytest.fixture
    def buyer(self):
        """创建买方Agent"""
        return NegotiationAgent(role="buyer", model="qwen2.5:3b")

    @pytest.fixture
    def seller(self):
        """创建卖方Agent"""
        return NegotiationAgent(role="seller", model="qwen2.5:3b")

    @pytest.fixture
    def sample_state(self):
        """创建示例状态"""
        return {
            "round": 2,
            "buyer_history": [70, 75],
            "seller_history": [130, 125],
            "buyer_reasoning_history": ["试探性出价", "小幅让步"],
            "seller_reasoning_history": ["高价试探", "略微降价"],
            "current_buyer_price": 75,
            "current_seller_price": 125,
            "done": False,
            "result": "ongoing",
            "deal_price": None
        }

    # ===== 报价解析测试 =====

    def test_parse_strict_format(self, buyer, sample_state):
        """测试严格格式"报价：80"的解析"""
        price = buyer._parse_price("报价：80\n理由：我认为这个价格合理", sample_state)
        assert price == 80.0

    def test_parse_colon_format(self, buyer, sample_state):
        """测试英文冒号格式"报价:80"的解析"""
        price = buyer._parse_price("报价:85\n理由：测试", sample_state)
        assert price == 85.0

    def test_parse_with_yuan(self, buyer, sample_state):
        """测试带"元"字的格式"""
        price = buyer._parse_price("报价：90元\n理由：可以接受", sample_state)
        assert price == 90.0

    def test_parse_loose_format(self, buyer, sample_state):
        """测试宽松格式（文本中找数字）"""
        price = buyer._parse_price("我觉得95这个价格可以接受", sample_state)
        assert price == 95.0

    def test_parse_with_decimal(self, buyer, sample_state):
        """测试小数的解析"""
        price = buyer._parse_price("报价：88.5\n理由：精细调整", sample_state)
        assert price == 88.5

    def test_parse_no_number_fallback(self, buyer, sample_state):
        """测试无数字时使用保底策略"""
        price = buyer._parse_price("我没有想好价格", sample_state)
        # 保底策略：买方在上一轮基础上+2
        assert price == sample_state["current_buyer_price"] + 2

    def test_parse_clamp_min_price(self, buyer, sample_state):
        """测试价格被截断到最小边界"""
        price = buyer._parse_price("报价：5", sample_state)
        assert price >= MIN_PRICE

    def test_parse_clamp_max_price(self, buyer, sample_state):
        """测试价格被截断到最大边界"""
        price = buyer._parse_price("报价：999", sample_state)
        assert price <= MAX_PRICE

    def test_parse_buyer_no_decrease(self, buyer, sample_state):
        """测试买方不能降价"""
        sample_state["current_buyer_price"] = 80
        price = buyer._parse_price("报价：70", sample_state)
        assert price >= 80

    def test_parse_seller_no_increase(self, seller, sample_state):
        """测试卖方不能涨价"""
        sample_state["current_seller_price"] = 120
        price = seller._parse_price("报价：130", sample_state)
        assert price <= 120

    # ===== 保底策略测试 =====

    def test_fallback_price_buyer_first_round(self, buyer):
        """测试买方第一轮保底策略"""
        state = {"round": 0, "current_buyer_price": None, "current_seller_price": None}
        price = buyer._get_fallback_price(state)
        assert price == 60  # 买方目标价

    def test_fallback_price_seller_first_round(self, seller):
        """测试卖方第一轮保底策略"""
        state = {"round": 0, "current_buyer_price": None, "current_seller_price": None}
        price = seller._get_fallback_price(state)
        assert price == 140  # 卖方目标价

    def test_fallback_price_buyer_later(self, buyer):
        """测试买方后续轮次保底策略"""
        state = {"round": 3, "current_buyer_price": 75, "current_seller_price": 120}
        price = buyer._get_fallback_price(state)
        assert price == 77  # 75 + 2

    def test_fallback_price_seller_later(self, seller):
        """测试卖方后续轮次保底策略"""
        state = {"round": 3, "current_buyer_price": 75, "current_seller_price": 120}
        price = seller._get_fallback_price(state)
        assert price == 118  # 120 - 2

    # ===== Prompt构建测试 =====

    def test_build_prompt_contains_role(self, buyer, sample_state):
        """测试prompt包含角色描述"""
        prompt = buyer._build_prompt("观察文本", sample_state)
        assert "买家" in prompt

    def test_build_prompt_contains_target(self, buyer, sample_state):
        """测试prompt包含目标底线"""
        prompt = buyer._build_prompt("观察文本", sample_state)
        assert str(buyer.target_price) in prompt

    def test_build_prompt_without_reflection(self, buyer, sample_state):
        """测试无反思时prompt不包含反思部分"""
        buyer.use_reflection = False
        prompt = buyer._build_prompt("观察文本", sample_state)
        assert "过往经验" not in prompt

    def test_build_prompt_with_reflection(self, buyer, sample_state):
        """测试有反思时prompt包含反思内容"""
        buyer.use_reflection = True
        buyer.memory_buffer = ["上次让步太快了", "应该更耐心一些"]
        prompt = buyer._build_prompt("观察文本", sample_state)
        assert "过往经验" in prompt
        assert "让步太快" in prompt

    def test_build_prompt_shows_last_3_reflections(self, buyer, sample_state):
        """测试只显示最近3条反思"""
        buyer.use_reflection = True
        buyer.memory_buffer = [f"经验{i}" for i in range(10)]
        prompt = buyer._build_prompt("观察文本", sample_state)
        # 应该包含最后3条
        assert "经验7" in prompt
        assert "经验8" in prompt
        assert "经验9" in prompt
        # 不应该包含第1条
        assert "经验0" not in prompt

    # ===== 反思记忆管理测试 =====

    def test_add_reflection(self, buyer):
        """测试添加反思到记忆"""
        buyer.add_reflection("测试反思")
        assert len(buyer.memory_buffer) == 1
        assert buyer.memory_buffer[0] == "测试反思"

    def test_clear_memory(self, buyer):
        """测试清空记忆"""
        buyer.add_reflection("测试1")
        buyer.add_reflection("测试2")
        buyer.clear_memory()
        assert len(buyer.memory_buffer) == 0

    # ===== 决策方法测试（不调用LLM的情况） =====

    def test_decide_with_none_response_uses_fallback(self, buyer, sample_state, monkeypatch):
        """模拟LLM返回None时使用保底策略"""
        def mock_call_llm(*args, **kwargs):
            return None
        monkeypatch.setattr("agent.call_llm", mock_call_llm)
        result = buyer.decide("观察文本", sample_state)
        assert "price" in result
        assert result["price"] >= sample_state["current_buyer_price"]

    def test_seller_initialization(self):
        """测试卖方初始化参数"""
        seller = NegotiationAgent(role="seller")
        assert seller.role == "seller"
        assert seller.target_price == 140
        assert seller.use_reflection is False

    def test_buyer_initialization(self):
        """测试买方初始化参数"""
        buyer = NegotiationAgent(role="buyer", model="qwen2.5:32b", use_reflection=True)
        assert buyer.role == "buyer"
        assert buyer.target_price == 60
        assert buyer.model == "qwen2.5:32b"
        assert buyer.use_reflection is True


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
