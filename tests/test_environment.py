"""
test_environment.py — 谈判环境单元测试

测试 NegotiationEnvironment 的所有核心功能：
- 初始化与重置
- 报价约束（买方只能涨价、卖方只能降价）
- 成交判断
- 破裂判断
- 观察文本生成
- 结果获取
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pytest
from environment import NegotiationEnvironment


class TestNegotiationEnvironment:
    """谈判环境单元测试"""

    def test_init(self):
        """测试初始化参数"""
        env = NegotiationEnvironment(true_value_range=(90, 110), max_rounds=8)
        assert env.max_rounds == 8
        assert env.true_value_range == (90, 110)
        state = env.reset()
        assert state["round"] == 0
        assert state["done"] is False
        assert state["result"] == "ongoing"
        assert state["deal_price"] is None
        assert 90 <= state["true_value"] <= 110

    def test_reset_clears_history(self):
        """测试重置后历史清空"""
        env = NegotiationEnvironment(max_rounds=5)
        env.step(70, 130)
        env.step(80, 120)
        state = env.reset()
        assert state["buyer_history"] == []
        assert state["seller_history"] == []
        assert state["round"] == 0

    def test_deal_when_buyer_exceeds_seller(self):
        """测试：买方报价高于卖方报价时应成交"""
        env = NegotiationEnvironment(max_rounds=5)
        env.reset()

        # 第1轮
        state, done, result = env.step(70, 130)
        assert done is False
        assert state["round"] == 1

        # 第2轮：买方报价高于卖方
        state, done, result = env.step(105, 100)
        assert done is True
        assert result == "deal"
        assert state["deal_price"] == 102.5  # (105+100)/2

    def test_deal_when_prices_equal(self):
        """测试：双方报价相等时应成交"""
        env = NegotiationEnvironment(max_rounds=5)
        env.reset()
        state, done, result = env.step(100, 100)
        assert done is True
        assert result == "deal"
        assert state["deal_price"] == 100.0

    def test_break_when_max_rounds_reached(self):
        """测试：超过最大轮次应破裂"""
        env = NegotiationEnvironment(max_rounds=3)
        env.reset()
        env.step(60, 150)
        env.step(70, 140)
        state, done, result = env.step(80, 130)
        assert done is True
        assert result == "break"

    def test_buyer_must_increase_price(self):
        """测试：买方降价会被自动修正"""
        env = NegotiationEnvironment(max_rounds=5)
        env.reset()
        env.step(80, 120)
        # 买方试图降价到 70，应被修正为 80
        state, done, result = env.step(70, 110)
        assert state["buyer_history"][-1] >= 80  # 不能低于上一轮

    def test_seller_must_decrease_price(self):
        """测试：卖方涨价会被自动修正"""
        env = NegotiationEnvironment(max_rounds=5)
        env.reset()
        env.step(70, 130)
        # 卖方试图涨价到 140，应被修正为 130
        state, done, result = env.step(75, 140)
        assert state["seller_history"][-1] <= 130  # 不能高于上一轮

    def test_is_done(self):
        """测试 is_done 方法"""
        env = NegotiationEnvironment(max_rounds=5)
        env.reset()
        assert env.is_done() is False
        env.step(100, 100)
        assert env.is_done() is True

    def test_get_result_ongoing(self):
        """测试进行中的结果查询"""
        env = NegotiationEnvironment(max_rounds=5)
        env.reset()
        result = env.get_result()
        assert result["status"] == "ongoing"

    def test_get_result_deal(self):
        """测试成交后的结果查询"""
        env = NegotiationEnvironment(max_rounds=5)
        env.reset()
        env.step(100, 100)
        result = env.get_result()
        assert result["status"] == "deal"
        assert result["rounds"] == 1

    def test_get_result_winner(self):
        """测试胜负判断"""
        env = NegotiationEnvironment(max_rounds=5)
        env.reset()
        true_value = env.state["true_value"]
        # 成交价 < 真实价值 -> 买方胜
        env.step(true_value - 10, true_value - 10)
        result = env.get_result()
        assert result["winner"] == "buyer"

    def test_get_observation(self):
        """测试观察文本生成"""
        env = NegotiationEnvironment(max_rounds=5)
        env.reset()
        obs = env.get_observation("buyer")
        assert "第" in obs and "1" in obs and "轮" in obs  # 包含轮次信息
        env.step(70, 130)
        obs = env.get_observation("buyer")
        assert "第" in obs and "1" in obs and "轮" in obs  # 包含上一轮信息

    def test_step_after_done_raises(self):
        """测试交易结束后再调用 step 应抛出异常"""
        env = NegotiationEnvironment(max_rounds=5)
        env.reset()
        env.step(100, 100)
        with pytest.raises(RuntimeError, match="谈判已结束"):
            env.step(90, 110)

    def test_random_true_value(self):
        """测试真实价值在设定范围内随机生成"""
        env = NegotiationEnvironment(true_value_range=(80, 120))
        values = set()
        for _ in range(100):
            env.reset()
            values.add(env.state["true_value"])
        # 100次重置应该覆盖多个不同值
        assert len(values) >= 3
        assert all(80 <= v <= 120 for v in values)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
