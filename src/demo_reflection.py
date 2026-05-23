
from environment import NegotiationEnvironment
from agent import NegotiationAgent
from reflector import Reflector

def run_single_game(buyer, seller, env, game_num):
    """
    运行一局完整的谈判。
    """
    print(f"\n{'='*20} 第 {game_num} 局谈判开始 {'='*20}")
    state = env.reset()
    print(f"本局商品真实价值: {state['true_value']} (仅上帝可见)\n")
    
    while not env.is_done():
        round_num = state['round'] + 1
        print(f"--- 第 {round_num} 轮 ---")
        
        # 买方决策
        buyer_obs = env.get_observation("buyer")
        buyer_action = buyer.decide(buyer_obs, state)
        print(f"🛒 买方报价: {buyer_action['price']:.2f} 元")
        
        # 卖方决策
        seller_obs = env.get_observation("seller")
        seller_action = seller.decide(seller_obs, state)
        print(f"🏪 卖方报价: {seller_action['price']:.2f} 元")
        
        # 环境推进
        state, done, result = env.step(
            buyer_action['price'], seller_action['price'],
            buyer_action.get('reasoning', ''),
            seller_action.get('reasoning', '')
        )
        print("-" * 30)
        
        if round_num > 10: # 安全退出
            break

    # 局终结算
    final_result = env.get_result()
    print(f"💡 第 {game_num} 局结果: {final_result}")
    return state, final_result

# ================= 主测试流程 =================
if __name__ == "__main__":
    print("===== 测试 Reflexion 闭环：连续3局谈判 =====")
    
    env = NegotiationEnvironment(max_rounds=6)
    
    # 🎯 核心修改：开启反思机制！
    buyer = NegotiationAgent(role="buyer", model="qwen2.5:3b", use_reflection=True)
    seller = NegotiationAgent(role="seller", model="qwen2.5:3b", use_reflection=True)
    reflector = Reflector(model="qwen2.5:3b")
    
    num_games = 3
    
    for i in range(1, num_games + 1):
        # 运行一局
        history_state, result_info = run_single_game(buyer, seller, env, game_num=i)
        
        # 🎯 核心逻辑：局终反思与记忆注入
        if result_info["status"] in ["deal", "break"]:
            print("\n🤔 正在生成反思并注入记忆...")
            
            # 1. 生成买方反思并注入
            buyer_reflection = reflector.generate_reflection("buyer", history_state, result_info)
            buyer.add_reflection(buyer_reflection)
            print(f"   🛒 买方吸取经验: {buyer_reflection[:50]}...")
            
            # 2. 生成卖方反思并注入
            seller_reflection = reflector.generate_reflection("seller", history_state, result_info)
            seller.add_reflection(seller_reflection)
            print(f"   🏪 卖方吸取经验: {seller_reflection[:50]}...")
        
        print("="*50)
        
    # 验证环节：打印 Agent 最终的记忆库
    print("\n===== 3局结束，查看 Agent 的记忆库 =====")
    print(f"🛒 买方记忆库 (共{len(buyer.memory_buffer)}条):")
    for idx, mem in enumerate(buyer.memory_buffer):
        print(f"  经验{idx+1}: {mem[:80]}...")
        
    print(f"\n🏪 卖方记忆库 (共{len(seller.memory_buffer)}条):")
    for idx, mem in enumerate(seller.memory_buffer):
        print(f"  经验{idx+1}: {mem[:80]}...")