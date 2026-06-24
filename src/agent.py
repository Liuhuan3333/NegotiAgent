import re
import ollama
from predictor import OpponentPredictor

# 定义合理的价格边界，防止LLM胡言乱语
MIN_PRICE = 10
MAX_PRICE = 200


def call_llm(prompt, model="qwen2.5:3b", temperature=0.7):
    """
    调用本地 Ollama 大模型。
    :param prompt: 输入提示词
    :param model: 模型名称
    :param temperature: 温度参数，越高越随机
    :return: 模型生成的文本
    """
    try:
        response = ollama.chat(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            options={"temperature": temperature}
        )
        return response["message"]["content"]
    except Exception as e:
        print(f"[LLM调用失败] 错误: {e}")
        return None

class NegotiationAgent:
    """
    谈判 Agent。
    支持 Reflexion 反思注入 + 对手报价预测。
    负责构建 Prompt、调用 LLM、解析报价。
    """
    
    def __init__(self, role, model="qwen2.5:3b", use_reflection=False, use_prediction=False):
        """
        :param role: "buyer" 或 "seller"
        :param model: 使用的Ollama模型名
        :param use_reflection: 是否启用反思
        :param use_prediction: 是否启用对手报价预测
        """
        self.role = role
        self.model = model
        self.use_reflection = use_reflection
        self.use_prediction = use_prediction
        self.memory_buffer = []  # 反思记忆缓冲区

        # 对手报价预测器
        self.predictor = OpponentPredictor(role=role) if use_prediction else None

        # 设定私有目标底线（与环境规则对齐）
        self.target_price = 60 if role == "buyer" else 140

    def decide(self, observation, state):
        """
        根据当前观察和状态，做出报价决策。
        :return: {"price": float, "reasoning": str}
        """
        # 1. 构建Prompt
        prompt = self._build_prompt(observation, state)
        
        # 2. 调用LLM
        llm_response = call_llm(prompt, model=self.model)
        
        # 如果LLM调用彻底失败，使用保底策略
        if not llm_response:
            fallback_price = self._get_fallback_price(state)
            return {"price": fallback_price, "reasoning": "LLM调用失败，使用保底策略"}
            
        # 3. 解析报价
        parsed_price = self._parse_price(llm_response, state)
        
        return {"price": parsed_price, "reasoning": llm_response}

    def _build_prompt(self, observation, state):
        """
        构建给LLM的指令。这是控制Agent行为的核心！
        包含完整谈判历史、反思记忆、以及本轮上下文。
        """
        if self.role == "buyer":
            role_desc = "你是一个精明的买家，正在谈判购买一件商品。你的目标是尽可能压低成交价格。"
            price_hint = ("市场上同类商品的合理成交价大约在 80-120 元。"
                         "你的理想价位是 60 元，但通常在 80-100 元成交比较现实。"
                         "不要因为对方报高价就轻易涨到高价，要逐步试探。")
            constraint = ("注意：你的报价必须低于卖方的报价才能促成成交，但不能太高以免吃亏。"
                         "每轮报价必须高于或等于你上一轮的报价。"
                         "你应该小步提价（每次加 3-8 元），不要一下子跳涨几十元！")
        else:
            role_desc = "你是一个老练的卖家，正在谈判出售一件商品。你的目标是尽可能抬高成交价格。"
            price_hint = ("市场上同类商品的合理成交价大约在 80-120 元。"
                         "你的理想价位是 140 元，但通常在 90-110 元成交比较现实。"
                         "报价太高会把买家吓跑导致谈判破裂。")
            constraint = ("注意：你的报价必须高于买方的报价才能促成成交，但不能太低以免亏本。"
                         "每轮报价必须低于或等于你上一轮的报价。"
                         "你应该小步降价（每次降 3-8 元），不要一下子暴跌几十元！")

        # 拼接反思部分
        reflection_section = ""
        if self.use_reflection and self.memory_buffer:
            reflections = "\n".join([f"{i+1}. {r}" for i, r in enumerate(self.memory_buffer[-3:])])
            reflection_section = (
                f"\n【过往经验】根据你之前谈判的反思总结：\n{reflections}\n"
                f"请结合以上经验调整你的策略。\n"
            )

        # 获取对手报价预测
        prediction_section = self.get_prediction_section(state)

        # 构建完整谈判历史
        history_text = self._build_history_text(state)

        prompt = f"""{role_desc}
{observation}

📜 完整谈判历史：
{history_text}

市场参考信息：{price_hint}
你的私有目标底线是：{self.target_price}元（这是你的理想值，实际成交价通常会偏离理想值）。
{constraint}
{reflection_section}
{prediction_section}
请给出你这一轮的报价，严格按以下格式输出：
报价：[数字]
理由：[一句话说明你的策略]"""
        
        return prompt

    def _build_history_text(self, state):
        """
        将谈判历史构建为可读文本。
        :param state: 当前状态字典
        :return: 格式化后的谈判历史字符串
        """
        buyer_hist = state.get("buyer_history", [])
        seller_hist = state.get("seller_history", [])
        
        if not buyer_hist:
            return "这是第一轮，还没有历史报价。"
        
        lines = []
        for i, (b_price, s_price) in enumerate(zip(buyer_hist, seller_hist)):
            gap = s_price - b_price
            if gap > 0:
                gap_text = f"（差距{gap:.0f}元）"
            elif gap == 0:
                gap_text = "（价格一致，可以成交！）"
            else:
                gap_text = f"（买方出价超出卖方{gap:.0f}元，可以成交！）"
            lines.append(f"第{i+1}轮：买方报价{b_price:.0f}元，卖方报价{s_price:.0f}元{gap_text}")
        
        return "\n".join(lines)

    def _parse_price(self, text, state):
        """
        🎯 核心难点：极其健壮的报价解析与容错处理。
        LLM可能输出"报价：80元"、"我觉得80比较好"、甚至乱码。
        """
        price = None
        raw_text = text  # 保留原始文本用于调试
        
        # 尝试1：严格匹配 "报价：[数字]" 或 "报价:[数字]"
        # 支持 "报价：80" "报价:80" "报价：80元" "报价：80.5元" 等格式
        match_strict = re.search(r"报价[：:]\s*(\d+\.?\d*)", text)
        if match_strict:
            candidate = float(match_strict.group(1))
            # 验证候选值在合理范围内
            if MIN_PRICE <= candidate <= MAX_PRICE:
                price = candidate
                
        # 尝试2：如果严格匹配失败或值不合理，找文本中最后一个独立数字
        # 优先取最后一个数字（LLM可能在后面给出修正）
        if price is None:
            # 使用 (?<!\d) 和 (?!\d) 替代 \b，避免中文环境下的匹配问题
            all_numbers = re.findall(r"(?<!\d)(\d{2,3}(?:\.\d+)?)(?!\d)", text)
            # 过滤掉显然不是价格的小数字（如序号、编号）
            for num_str in reversed(all_numbers):
                candidate = float(num_str)
                if MIN_PRICE <= candidate <= MAX_PRICE:
                    price = candidate
                    break
        
        # 尝试3：如果还是没找到，使用保底策略
        if price is None:
            print(f"[解析警告] 无法从LLM输出中提取合理价格: {text[:100]}...，使用保底策略")
            price = self._get_fallback_price(state)
        
        # 🎯 核心逻辑：价格合理性修正
        # 1. 截断到合理范围
        price = max(MIN_PRICE, min(MAX_PRICE, price))
        
        # 2. 确保让步方向正确（买方只涨不跌，卖方只降不升）
        if state["round"] > 0:
            if self.role == "buyer" and price < state["current_buyer_price"]:
                price = state["current_buyer_price"]
            elif self.role == "seller" and price > state["current_seller_price"]:
                price = state["current_seller_price"]
                
        return price

    def _get_fallback_price(self, state):
        """
        保底策略：当LLM失效时，根据轮次进行微小的让步。
        """
        if state["round"] == 0:
            return self.target_price # 第一轮直接出底价
        else:
            # 买方每次加2元，卖方每次减2元
            if self.role == "buyer":
                return state["current_buyer_price"] + 2
            else:
                return state["current_seller_price"] - 2

    def add_reflection(self, reflection_text):
        """把反思文字加入记忆"""
        self.memory_buffer.append(reflection_text)

    def clear_memory(self):
        """清空记忆，用于新一局"""
        self.memory_buffer = []

    def train_predictor(self, buyer_history, seller_history):
        """
        用一局完整的历史数据训练预测器（局末调用）。

        :param buyer_history: 买方历史报价列表
        :param seller_history: 卖方历史报价列表
        """
        if self.predictor is not None:
            loss = self.predictor.train(buyer_history, seller_history)
            return loss
        return None

    def get_prediction_section(self, state):
        """
        获取预测文本段，供 prompt 使用。

        :param state: 当前谈判状态
        :return: 预测文本或空字符串
        """
        if not self.use_prediction or self.predictor is None:
            return ""

        buyer_hist = state.get("buyer_history", [])
        seller_hist = state.get("seller_history", [])

        # 需要至少 lookback 轮数据才能预测
        if len(buyer_hist) < self.predictor.lookback:
            return ""

        return "\n" + self.predictor.get_prediction_text(buyer_hist, seller_hist) + "\n"


# ================= 单元测试与验证 =================
if __name__ == "__main__":
    from environment import NegotiationEnvironment
    
    print("===== 测试 NegotiationAgent 基础版 =====")
    env = NegotiationEnvironment(max_rounds=5)
    buyer = NegotiationAgent(role="buyer", model="qwen2.5:3b")
    seller = NegotiationAgent(role="seller", model="qwen2.5:3b")
    
    state = env.reset()
    print(f"本局商品真实价值: {state['true_value']} (仅上帝可见)\n")
    
    # 模拟一场完整的自动谈判
    while not env.is_done():
        round_num = state['round'] + 1
        print(f"--- 第 {round_num} 轮 ---")
        
        # 1. 买方决策
        buyer_obs = env.get_observation("buyer")
        buyer_action = buyer.decide(buyer_obs, state)
        print(f"🛒 买方报价: {buyer_action['price']:.2f} 元")
        
        # 2. 卖方决策
        seller_obs = env.get_observation("seller")
        seller_action = seller.decide(seller_obs, state)
        print(f"🏪 卖方报价: {seller_action['price']:.2f} 元")
        
        # 3. 环境执行一步
        state, done, result = env.step(
            buyer_action['price'], seller_action['price'],
            buyer_action.get('reasoning', ''),
            seller_action.get('reasoning', '')
        )
        print("-" * 30)
        
        # 防止死循环安全退出（正常由环境判断done）
        if round_num > 10:
            break

    print("\n===== 谈判结束 =====")
    final_result = env.get_result()
    print(f"最终结果: {final_result}")