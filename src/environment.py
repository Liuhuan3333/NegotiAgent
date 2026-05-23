
import random

class NegotiationEnvironment:
    """
    价格谈判环境类。
    负责管理谈判状态、验证报价合法性、判断成交或破裂。
    不涉及任何LLM调用，纯Python逻辑。
    """
    
    def __init__(self, true_value_range=(80, 120), max_rounds=10):
        """
        初始化谈判环境。
        :param true_value_range: 商品真实价值区间
        :param max_rounds: 最大谈判轮次，超过则破裂
        """
        self.true_value_range = true_value_range
        self.max_rounds = max_rounds
        # 新增：记录每轮双方的理由，供反思和日志使用
        self.reasoning_history = {"buyer": [], "seller": []}
        self.state = {}
        self.reset()

    def reset(self):
        """
        重置环境，开始新一局谈判。
        :return: 初始状态字典
        """
        self.state = {
            "true_value": random.randint(*self.true_value_range), # 本局商品真实价值（对Agent隐藏）
            "round": 0,
            "buyer_history": [],
            "seller_history": [],
            "buyer_reasoning_history": [],   # 新增：买方每轮理由
            "seller_reasoning_history": [],  # 新增：卖方每轮理由
            "current_buyer_price": None,
            "current_seller_price": None,
            "done": False,
            "result": "ongoing", # ongoing / deal / break
            "deal_price": None
        }
        return self.state

    def step(self, buyer_price, seller_price, buyer_reasoning="", seller_reasoning=""):
        """
        执行一步谈判（双方出价）。
        :param buyer_price: 买方本轮报价
        :param seller_price: 卖方本轮报价
        :param buyer_reasoning: 买方本轮决策理由（用于日志和反思）
        :param seller_reasoning: 卖方本轮决策理由（用于日志和反思）
        :return: (state_dict, done, result)
        """
        if self.state["done"]:
            raise RuntimeError("谈判已结束，请调用 reset() 开始新局！")

        # 🎯 核心规则约束：保证让步方向正确
        if self.state["round"] > 0:
            last_buyer = self.state["buyer_history"][-1]
            last_seller = self.state["seller_history"][-1]
            
            # 买方只能往上加价，不能降
            if buyer_price < last_buyer:
                print(f"[环境警告] 买方报价不能低于上一轮({last_buyer})，已自动修正为 {last_buyer}")
                buyer_price = last_buyer
                
            # 卖方只能往下降价，不能涨
            if seller_price > last_seller:
                print(f"[环境警告] 卖方报价不能高于上一轮({last_seller})，已自动修正为 {last_seller}")
                seller_price = last_seller

        # 更新状态
        self.state["round"] += 1
        self.state["buyer_history"].append(buyer_price)
        self.state["seller_history"].append(seller_price)
        self.state["buyer_reasoning_history"].append(buyer_reasoning)
        self.state["seller_reasoning_history"].append(seller_reasoning)
        self.state["current_buyer_price"] = buyer_price
        self.state["current_seller_price"] = seller_price

        # 判断成交条件：买方报价 >= 卖方报价
        if buyer_price >= seller_price:
            deal_price = (buyer_price + seller_price) / 2
            self.state["deal_price"] = deal_price
            self.state["done"] = True
            self.state["result"] = "deal"
            print(f"🎉 成交！成交价: {deal_price:.2f} 元")
        
        # 判断破裂条件：达到最大轮次仍未成交
        elif self.state["round"] >= self.max_rounds:
            self.state["done"] = True
            self.state["result"] = "break"
            print("💥 谈判破裂！已达最大轮次。")

        return self.state, self.state["done"], self.state["result"]

    def get_observation(self, role):
        """
        获取当前状态的自然语言描述，供Agent（LLM）阅读。
        :param role: "buyer" 或 "seller"
        :return: 观察文本
        """
        round_num = self.state['round']
        
        if round_num == 0:
            return "这是第1轮谈判，你可以根据自己的目标底线自由出价。"
        
        obs = f"当前是第 {round_num} 轮谈判。\n"
        obs += f"上一轮：你报价 {self.state['current_buyer_price'] if role == 'buyer' else self.state['current_seller_price']} 元，"
        obs += f"对方报价 {self.state['current_seller_price'] if role == 'buyer' else self.state['current_buyer_price']} 元。\n"
        
        # 计算双方差价
        gap = self.state['current_seller_price'] - self.state['current_buyer_price']
        if role == "buyer":
            if gap > 0:
                obs += f"双方还有 {gap:.0f} 元的差价需要弥合。你需要适当提价来接近对方。\n"
            elif gap <= 0:
                obs += "你的报价已经不低于对方报价，可以成交！\n"
        else:
            if gap > 0:
                obs += f"双方还有 {gap:.0f} 元的差价需要弥合。你需要适当降价来接近对方。\n"
            elif gap <= 0:
                obs += "对方的报价已经不高于你的报价，可以成交！\n"
        
        obs += f"剩余谈判轮次：{self.max_rounds - round_num} / {self.max_rounds}。\n"
        
        if self.max_rounds - round_num <= 2:
            obs += "⚠️ 注意：谈判即将结束，如果再不达成一致，谈判将破裂！\n"
            
        return obs

    def is_done(self):
        return self.state["done"]

    def get_result(self):
        """
        获取最终结果详情，包含胜负判断。
        :return: 结果字典
        """
        if not self.state["done"]:
            return {"status": "ongoing"}
        
        result_info = {
            "status": self.state["result"],
            "rounds": self.state["round"],
            "deal_price": self.state["deal_price"],
            "true_value": self.state["true_value"]
        }
        
        # 胜负判定：以商品真实价值为基准，买方低于真实价值算胜，卖方高于算胜
        if self.state["result"] == "deal":
            if self.state["deal_price"] < self.state["true_value"]:
                result_info["winner"] = "buyer"
            elif self.state["deal_price"] > self.state["true_value"]:
                result_info["winner"] = "seller"
            else:
                result_info["winner"] = "draw"
        
        return result_info


# ================= 单元测试与验证 =================
if __name__ == "__main__":
    print("===== 测试 NegotiationEnvironment =====")
    env = NegotiationEnvironment(max_rounds=5)
    
    # 模拟一场手动输入的谈判
    print("\n--- 局 1：测试正常成交 ---")
    env.reset()
    # 第1轮
    env.step(buyer_price=60, seller_price=140)
    # 第2轮
    env.step(buyer_price=80, seller_price=120)
    # 第3轮
    state, done, result = env.step(buyer_price=100, seller_price=100)
    
    if done:
        print("最终结果:", env.get_result())

    print("\n--- 局 2：测试违规报价修正与谈判破裂 ---")
    env.reset()
    env.step(buyer_price=70, seller_price=130)
    # 故意让买方降价（违规），环境应自动修正
    env.step(buyer_price=60, seller_price=120)
    # 继续耗到最大轮次
    env.step(buyer_price=80, seller_price=110)
    env.step(buyer_price=90, seller_price=105)
    state, done, result = env.step(buyer_price=95, seller_price=100)
    
    if done:
        print("最终结果:", env.get_result())
        
    print("\n--- 局 3：测试观察文本生成 ---")
    env.reset()
    env.step(50, 150)
    print("买方视角观察:\n", env.get_observation("buyer"))