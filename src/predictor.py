"""
predictor.py — 对手报价预测模块

基于历史报价序列，使用轻量级 MLP 模型预测对方下一轮报价。
预测结果注入 Agent 的 decision prompt，辅助 LLM 做出更优决策。

设计理念：
- 纯 NumPy 实现，无需 PyTorch/TensorFlow（减少依赖）
- 在线学习：每局结束后用新数据更新模型
- 输入：最近 N 轮双方报价序列 → 输出：对方下一轮报价
"""

import numpy as np
import warnings
warnings.filterwarnings("ignore")


class OpponentPredictor:
    """
    对手报价预测器。
    使用简单 MLP（线性层 + ReLU + 线性层）在线学习报价模式。

    Attributes:
        lookback: 回溯窗口长度（默认 5 轮）
        model_weights: 模型权重字典
        training_history: 训练数据 [(features, target), ...]
    """

    def __init__(self, role: str, lookback: int = 5, learning_rate: float = 0.01):
        """
        初始化预测器。

        :param role: "buyer" 或 "seller"（预测对方，所以 buyer 预测 seller，反之亦然）
        :param lookback: 回溯轮数，用最近 N 轮数据预测
        :param learning_rate: 学习率
        """
        self.role = role
        self.lookback = lookback
        self.learning_rate = learning_rate

        # 预测目标的角色（预测对方）
        self.target_role = "seller" if role == "buyer" else "buyer"

        # 输入特征：lookback 轮中每轮的 buyer_price + seller_price + gap
        input_dim = lookback * 3
        hidden_dim = 16
        output_dim = 1

        # 用 Xavier 初始化
        rng = np.random.RandomState(42)
        self.W1 = rng.randn(input_dim, hidden_dim) * np.sqrt(2.0 / input_dim)
        self.b1 = np.zeros(hidden_dim)
        self.W2 = rng.randn(hidden_dim, output_dim) * np.sqrt(2.0 / hidden_dim)
        self.b2 = np.zeros(output_dim)

        self.training_count = 0  # 已训练的样本数

    def _build_features(self, buyer_history, seller_history):
        """
        从历史报价中构建特征向量。

        :param buyer_history: 买方历史报价列表
        :param seller_history: 卖方历史报价列表
        :return: (features, target) 或 (None, None) 如果数据不足
        :rtype: tuple[numpy.ndarray, numpy.ndarray] | tuple[None, None]
        """
        n_rounds = len(buyer_history)

        # 需要至少 lookback+1 轮数据（前 N 轮做特征，第 N+1 轮做目标）
        if n_rounds < self.lookback + 1:
            return None, None

        # 取最近 lookback+1 轮
        recent_buyer = buyer_history[-(self.lookback + 1):]
        recent_seller = seller_history[-(self.lookback + 1):]

        # 构建特征
        features = []
        for i in range(self.lookback):
            b = recent_buyer[i]
            s = recent_seller[i]
            gap = s - b
            features.extend([b / 200.0, s / 200.0, gap / 200.0])  # 归一化到 ~[0,1]

        # 目标是第 lookback+1 轮对方的报价（即最后一轮）
        if self.target_role == "seller":
            target = recent_seller[-1] / 200.0
        else:
            target = recent_buyer[-1] / 200.0

        return np.array(features), np.array([target])

    def _forward(self, features):
        """
        前向传播。

        :param features: (input_dim,) 特征向量
        :return: 预测价格（原始尺度）
        """
        x = features.reshape(1, -1)
        h = np.maximum(0, x @ self.W1 + self.b1)  # ReLU
        y = h @ self.W2 + self.b2
        return y.item() * 200.0  # 反归一化

    def train(self, buyer_history, seller_history):
        """
        用当前局的历史数据训练预测器（每局结束后调用）。

        :param buyer_history: 买方历史报价
        :param seller_history: 卖方历史报价
        :return: 训练损失（MSE）
        """
        features, target = self._build_features(buyer_history, seller_history)
        if features is None or target is None:
            return None

        # 前向传播
        x = features.reshape(1, -1)
        h = np.maximum(0, x @ self.W1 + self.b1)
        y_pred = h @ self.W2 + self.b2  # (1, 1)

        # MSE 损失
        target_t = target.reshape(1, -1)
        loss = np.mean((y_pred - target_t) ** 2)

        # 反向传播（手动求导）
        # dL/dy_pred
        dy = 2 * (y_pred - target_t) / target_t.size  # (1, 1)

        # dL/dW2, dL/db2
        dW2 = h.T @ dy  # (hidden, 1)
        db2 = np.sum(dy, axis=0, keepdims=True)  # (1, 1)

        # dL/dh
        dh = dy @ self.W2.T  # (1, hidden)

        # ReLU 反向
        dh_relu = dh * (h > 0)  # (1, hidden)

        # dL/dW1, dL/db1
        dW1 = x.T @ dh_relu  # (input, hidden)
        db1 = np.sum(dh_relu, axis=0, keepdims=True)  # (1, hidden)

        # 梯度下降
        self.W2 -= self.learning_rate * dW2
        self.b2 -= self.learning_rate * db2.reshape(-1)
        self.W1 -= self.learning_rate * dW1
        self.b1 -= self.learning_rate * db1.reshape(-1)

        self.training_count += 1
        return float(loss)

    def predict(self, buyer_history, seller_history):
        """
        预测对方下一轮报价。

        :param buyer_history: 当前已有的买方历史报价
        :param seller_history: 当前已有的卖方历史报价
        :return: 预测的对方报价 (float)，如果数据不足返回 None
        """
        n_rounds = len(buyer_history)

        # 需要至少 lookback 轮数据
        if n_rounds < self.lookback:
            return None

        # 取最近 lookback 轮作为特征
        recent_buyer = buyer_history[-self.lookback:]
        recent_seller = seller_history[-self.lookback:]

        features = []
        for i in range(self.lookback):
            b = recent_buyer[i]
            s = recent_seller[i]
            gap = s - b
            features.extend([b / 200.0, s / 200.0, gap / 200.0])

        predicted = self._forward(np.array(features))
        return max(10.0, min(200.0, predicted))  # 截断到合理范围

    def get_prediction_text(self, buyer_history, seller_history):
        """
        获取自然语言格式的预测文本——趋势分析而非点估计。

        预测对方报价的变化趋势（方向 + 速度），避免精确数值误导 LLM。

        :return: 趋势描述字符串
        """
        n = len(buyer_history)
        if n < self.lookback:
            return "暂无足够数据，无法分析对方趋势。"

        # 分析对方最近的变化趋势
        if self.target_role == "seller":
            my_history = buyer_history
            opponent_history = seller_history
            opponent_name = "卖方"
            my_direction = "涨价"
            opponent_direction = "降价"
        else:
            my_history = seller_history
            opponent_history = buyer_history
            opponent_name = "买方"
            my_direction = "降价"
            opponent_direction = "涨价"

        recent = min(self.lookback, n)
        opponent_hist = opponent_history[-recent:]

        # 1. 计算趋势方向
        if len(opponent_hist) >= 2:
            first = opponent_hist[0]
            last = opponent_hist[-1]
        else:
            first = last = opponent_hist[0]

        # 2. 计算单步变化量（平均每次变化的幅度）
        if len(opponent_hist) >= 2:
            steps = [opponent_hist[i+1] - opponent_hist[i] for i in range(len(opponent_hist)-1)]
            avg_step = sum(steps) / len(steps)
        else:
            avg_step = 0

        # 3. 判断趋势
        total_change = last - first
        abs_change = abs(total_change)

        if abs_change < 3 and len(opponent_hist) >= 3:
            trend_desc = f"⚠️ {opponent_name}报价趋于停滞（最近{recent}轮变化<3元），可能已接近其心理底线"
        elif total_change < -5:
            trend_desc = f"📉 {opponent_name}在快速让步（最近{recent}轮累计降价{abs_change:.0f}元），可能急于成交"
        elif total_change < -2:
            trend_desc = f"↓ {opponent_name}在小幅让步（最近{recent}轮累计降价{abs_change:.0f}元），节奏平稳"
        elif total_change > 5:
            trend_desc = f"📈 {opponent_name}在快速调整（最近{recent}轮累计涨价{abs_change:.0f}元），请谨慎应对"
        elif total_change > 2:
            trend_desc = f"↑ {opponent_name}在小幅上调（最近{recent}轮累计涨价{abs_change:.0f}元）"
        else:
            trend_desc = f"→ {opponent_name}报价基本稳定（最近{recent}轮波动很小）"

        # 4. 速度分析
        if abs(avg_step) >= 5:
            speed = "大步"
        elif abs(avg_step) >= 2:
            speed = "中步"
        else:
            speed = "小步"
        speed_desc = f"平均每轮{opponent_direction}{abs(avg_step):.1f}元（{speed}调整）"

        # 5. 策略建议
        if total_change < -3:
            advice = "你可以适当放缓让步节奏，对方比你更急"
        elif total_change > 3:
            advice = "对方态度强硬，你需要考虑是否加大让步或坚守底线"
        elif abs_change < 2 and len(opponent_hist) >= 3:
            advice = "对方可能快到极限了，你可以尝试小步试探"
        else:
            advice = "保持当前节奏，观察对方下一步动向"

        return (
            f"📊 对手趋势分析（基于最近{recent}轮数据）：\n"
            f"{trend_desc}\n"
            f"{speed_desc}\n"
            f"💡 策略建议：{advice}"
        )


# ========== 单元测试 ==========
def test_predictor_basic():
    """测试预测器的基本功能"""
    pred = OpponentPredictor(role="buyer", lookback=3)

    # 模拟谈判历史（6轮数据）
    buyer_hist = [60, 65, 70, 75, 80, 82]
    seller_hist = [140, 135, 130, 125, 120, 118]

    # 训练
    loss = pred.train(buyer_hist, seller_hist)
    print(f"训练损失: {loss:.6f}")
    assert loss is not None, "训练应返回损失值"
    assert loss > 0, "损失应为正数"

    # 预测
    pred_price = pred.predict(buyer_hist, seller_hist)
    print(f"预测卖方下轮报价: {pred_price:.1f} 元")
    assert pred_price is not None, "预测不应为空"
    assert 10 <= pred_price <= 200, f"预测价 {pred_price} 超出合理范围"

    # 预测文本
    text = pred.get_prediction_text(buyer_hist, seller_hist)
    print(f"预测文本: {text}")
    assert "趋势" in text or "卖方" in text, "趋势文本应有趋势描述"

    # 连续训练
    for _ in range(5):
        buyer_hist.append(buyer_hist[-1] + 2)
        seller_hist.append(seller_hist[-1] - 2)
        pred.train(buyer_hist, seller_hist)
    print(f"训练次数: {pred.training_count}")
    assert pred.training_count >= 2, "应完成多次训练"

    print("\n✅ 所有基础测试通过！")
    return True


def test_predictor_edge_cases():
    """测试边界情况"""
    pred = OpponentPredictor(role="seller", lookback=5)

    # 数据不足
    assert pred.predict([60, 65], [140, 135]) is None, "数据不足应返回 None"
    assert "数据不足" in pred.get_prediction_text([60], [140]), "数据不足应有提示"

    # 单轮数据训练
    loss = pred.train([60, 65, 70, 75, 80, 82], [140, 135, 130, 125, 120, 118])
    assert loss is not None, "有足够数据应能训练"

    print("✅ 边界测试通过！")
    return True


if __name__ == "__main__":
    print("===== OpponentPredictor 基础测试 =====")
    test_predictor_basic()
    test_predictor_edge_cases()
    print("\n===== 全部测试通过 =====")
