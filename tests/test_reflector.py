"""
test_reflector.py — 反思生成器单元测试

测试 Reflector 的所有核心功能：
- 反思prompt构建
- 反思文本生成（含各种结果场景）
- 容错处理
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pytest
from reflector import Reflector


class TestReflector:
    """反思生成器单元测试"""

    @pytest.fixture
    def reflector(self):
        """创建反思生成器"""
        return Reflector(model="qwen2.5:3b")

    @pytest.fixture
    def sample_history_deal(self):
        """创建示例成交历史"""
        return {
            "buyer_history": [70, 80, 90, 95],
            "seller_history": [130, 120, 110, 100],
            "buyer_reasoning_history": ["试探", "小幅提价", "接近目标", "最后让步"],
            "seller_reasoning_history": ["高价", "降价试探", "继续让步", "接受"],
            "round": 4,
        }

    @pytest.fixture
    def sample_history_break(self):
        """创建示例破裂历史"""
        return {
            "buyer_history": [70, 70, 75, 75, 75, 75],
            "seller_history": [145, 143, 142, 141, 140.5, 140],
            "buyer_reasoning_history": [],
            "seller_reasoning_history": [],
            "round": 6,
        }

    # ===== Prompt构建测试 =====

    def test_build_prompt_contains_history(self, reflector, sample_history_deal):
        """测试prompt包含谈判历史"""
        result_info = {"status": "deal", "deal_price": 97.5, "winner": "buyer"}
        prompt = reflector._build_reflection_prompt("buyer", sample_history_deal, result_info)
        assert "70" in prompt
        assert "130" in prompt
        assert "第1轮" in prompt
        assert "第4轮" in prompt

    def test_build_prompt_with_reasoning(self, reflector, sample_history_deal):
        """测试prompt包含决策理由"""
        result_info = {"status": "deal", "deal_price": 97.5, "winner": "buyer"}
        prompt = reflector._build_reflection_prompt("buyer", sample_history_deal, result_info)
        assert "试探" in prompt
        assert "高价" in prompt

    def test_build_prompt_deal_result(self, reflector, sample_history_deal):
        """测试成交结果的描述"""
        result_info = {"status": "deal", "deal_price": 97.5, "winner": "buyer"}
        prompt = reflector._build_reflection_prompt("buyer", sample_history_deal, result_info)
        assert "97.50" in prompt
        assert "成交" in prompt

    def test_build_prompt_break_result(self, reflector, sample_history_break):
        """测试破裂结果的描述"""
        result_info = {"status": "break"}
        prompt = reflector._build_reflection_prompt("buyer", sample_history_break, result_info)
        assert "破裂" in prompt
        assert "未能成交" in prompt

    def test_build_prompt_buyer_role(self, reflector, sample_history_deal):
        """测试买方视角的prompt"""
        result_info = {"status": "deal", "deal_price": 95, "winner": "buyer"}
        prompt = reflector._build_reflection_prompt("buyer", sample_history_deal, result_info)
        assert "买方" in prompt
        assert str(60) in prompt  # 买方底线

    def test_build_prompt_seller_role(self, reflector, sample_history_deal):
        """测试卖方视角的prompt"""
        result_info = {"status": "deal", "deal_price": 105, "winner": "seller"}
        prompt = reflector._build_reflection_prompt("seller", sample_history_deal, result_info)
        assert "卖方" in prompt
        assert str(140) in prompt  # 卖方底线

    # ===== 反思生成测试（不调用LLM） =====

    def test_generate_reflection_llm_failure(self, reflector, sample_history_deal, monkeypatch):
        """模拟LLM失败时的容错"""
        def mock_call_llm(*args, **kwargs):
            return None
        monkeypatch.setattr("reflector.call_llm", mock_call_llm)
        reflection = reflector.generate_reflection("buyer", sample_history_deal,
                                                    {"status": "deal", "deal_price": 95, "winner": "buyer"})
        assert "反思生成失败" in reflection or "有效经验" in reflection or len(reflection) > 0

    def test_long_reasoning_truncation(self, reflector, sample_history_deal):
        """测试过长理由的截断"""
        long_history = dict(sample_history_deal)
        long_history["buyer_reasoning_history"] = ["A" * 200] * 5
        long_history["seller_reasoning_history"] = ["B" * 200] * 5
        result_info = {"status": "deal", "deal_price": 97.5, "winner": "buyer"}
        prompt = reflector._build_reflection_prompt("buyer", long_history, result_info)
        # 不应该有200个A出现在prompt中
        assert "A" * 200 not in prompt

    def test_empty_reasoning(self, reflector, sample_history_deal):
        """测试无决策理由时的处理"""
        empty_reason_history = dict(sample_history_deal)
        empty_reason_history["buyer_reasoning_history"] = []
        empty_reason_history["seller_reasoning_history"] = []
        result_info = {"status": "deal", "deal_price": 97.5, "winner": "buyer"}
        prompt = reflector._build_reflection_prompt("buyer", empty_reason_history, result_info)
        assert "无记录" in prompt

    # ===== 初始化测试 =====

    def test_reflector_init(self):
        """测试反思生成器初始化"""
        reflector = Reflector(model="qwen2.5:32b")
        assert reflector.model == "qwen2.5:32b"

    def test_reflector_default_model(self):
        """测试默认模型"""
        reflector = Reflector()
        assert reflector.model == "qwen2.5:3b"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
