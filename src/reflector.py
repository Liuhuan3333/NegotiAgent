
import ollama


def call_llm(prompt, model="qwen2.5:3b", temperature=0.7):
    """调用本地 Ollama 大模型"""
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

class Reflector:
    """
    反思生成器。
    负责在每局谈判结束后，根据历史和结果生成自然语言反思。
    这是 Reflexion 机制的核心。
    """
    
    def __init__(self, model="qwen2.5:3b"):
        self.model = model

    def generate_reflection(self, role, negotiation_history, result_info):
        """
        生成反思文字。
        :param role: "buyer" 或 "seller"
        :param negotiation_history: 谈判历史列表，格式见 environment.py 中的 state
        :param result_info: 最终结果字典，来自 env.get_result()
        :return: 反思字符串
        """
        prompt = self._build_reflection_prompt(role, negotiation_history, result_info)
        
        # 调用 LLM 生成反思（温度稍微调高一点，鼓励多样性思考）
        reflection_text = call_llm(prompt, model=self.model, temperature=0.8)
        
        if not reflection_text:
            return "反思生成失败，未获得有效经验。"
            
        return reflection_text

    def _build_reflection_prompt(self, role, history_state, result_info):
        """
        构建让 LLM 生成反思的 Prompt（极其关键！）
        融入每轮的报价 + 决策理由，让反思更具体。
        """
        role_name = "买方" if role == "buyer" else "卖方"
        target = 60 if role == "buyer" else 140
        
        # 1. 还原谈判过程文本（含决策理由）
        history_text = ""
        buyer_hist = history_state.get("buyer_history", [])
        seller_hist = history_state.get("seller_history", [])
        buyer_reasoning = history_state.get("buyer_reasoning_history", [])
        seller_reasoning = history_state.get("seller_reasoning_history", [])
        
        for i in range(len(buyer_hist)):
            b_reason = buyer_reasoning[i].strip() if i < len(buyer_reasoning) else "无记录"
            s_reason = seller_reasoning[i].strip() if i < len(seller_reasoning) else "无记录"
            
            # 截断过长的理由
            if len(b_reason) > 80:
                b_reason = b_reason[:80] + "..."
            if len(s_reason) > 80:
                s_reason = s_reason[:80] + "..."
                
            history_text += (
                f"第{i+1}轮：买方报价 {buyer_hist[i]} 元（理由：{b_reason}），"
                f"卖方报价 {seller_hist[i]} 元（理由：{s_reason}）。\n"
            )

        # 2. 结果评估
        result_text = ""
        if result_info.get("status") == "deal":
            result_text = f"最终成交价为 {result_info['deal_price']:.2f} 元。"
            if result_info.get("winner") == role:
                result_text += "这局你赢了（成交价对你更有利）。"
            elif result_info.get("winner") == "draw":
                result_text += "这局双方平手（成交价等于商品真实价值）。"
            else:
                result_text += "这局你亏了（成交价对对方更有利）。"
        else:
            result_text = "最终谈判破裂，未能成交。"

        # 3. 核心反思指令
        prompt = f"""你刚刚完成了一场价格谈判，你的角色是{role_name}。
谈判过程如下：
{history_text}
最终结果：{result_text}

请从以下角度深度反思这场谈判：
1. 你的让步节奏是否合理？是不是让步太慢导致谈判破裂，或者让步太快导致吃亏？
2. 你是否过早暴露了你的底线（{target}元）？
3. 面对对方的报价压力，你的应对策略是否有效？

请用 2-3 句话总结你的反思，要求具体、可操作，能指导你下一场谈判："""

        return prompt


# ================= 单元测试与验证 =================
if __name__ == "__main__":
    print("===== 测试 Reflector 反思生成器 =====")
    
    reflector = Reflector(model="qwen2.5:3b")
    
    # 模拟一局破裂的谈判历史 (类似你刚才跑出的结果)
    mock_history_state = {
        "buyer_history": [70, 70, 75, 75, 75],
        "seller_history": [145, 143, 142, 141, 140.5]
    }
    
    mock_result_info = {
        "status": "break",
        "rounds": 5,
        "deal_price": None,
        "true_value": 107,
        "winner": None
    }
    
    print("\n--- 买方反思中... ---")
    buyer_reflection = reflector.generate_reflection("buyer", mock_history_state, mock_result_info)
    print(f"🛒 买方反思经验: {buyer_reflection}")
    
    print("\n--- 卖方反思中... ---")
    seller_reflection = reflector.generate_reflection("seller", mock_history_state, mock_result_info)
    print(f"🏪 卖方反思经验: {seller_reflection}")