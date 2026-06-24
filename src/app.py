
"""
app.py — Gradio 可视化交互界面

支持多局连续谈判，反思记忆跨局积累，展示 Reflexion 闭环效果。
"""

import gradio as gr
from environment import NegotiationEnvironment
from agent import NegotiationAgent
from reflector import Reflector


def run_negotiation_demo(model_name, use_reflection_buyer, use_reflection_seller,
                         max_rounds, buyer_state, seller_state):
    """
    运行一局谈判并实时生成输出，供 Gradio 界面展示。

    关键改进：通过 gr.State 持久化 Agent 对象，让反思记忆跨局积累。
    点击「开始谈判」时，如果已有 Agent 状态则复用（带着上一局的反思记忆），
    否则创建新的。

    :return: (chat_log, buyer_mem, seller_mem, final_result, buyer_state, seller_state)
    """
    env = NegotiationEnvironment(max_rounds=int(max_rounds))

    # 如果已有持久化的 Agent，复用它们（记忆不会丢失）
    # 否则创建新的
    if buyer_state is None:
        buyer = NegotiationAgent(role="buyer", model=model_name,
                                 use_reflection=use_reflection_buyer)
    else:
        buyer = buyer_state
        buyer.use_reflection = use_reflection_buyer
        buyer.model = model_name

    if seller_state is None:
        seller = NegotiationAgent(role="seller", model=model_name,
                                  use_reflection=use_reflection_seller)
    else:
        seller = seller_state
        seller.use_reflection = use_reflection_seller
        seller.model = model_name

    reflector = Reflector(model=model_name)

    state = env.reset()

    chat_log = f"⚔️ 谈判开始！商品真实价值: {state['true_value']}元 (仅上帝可见)\n"
    if buyer.memory_buffer:
        chat_log += f"🧠 买方已积累 {len(buyer.memory_buffer)} 条反思经验\n"
    if seller.memory_buffer:
        chat_log += f"🧠 卖方已积累 {len(seller.memory_buffer)} 条反思经验\n"
    chat_log += "\n"

    buyer_mem = "\n\n".join(buyer.memory_buffer[-3:]) if buyer.memory_buffer else "暂无记忆"
    seller_mem = "\n\n".join(seller.memory_buffer[-3:]) if seller.memory_buffer else "暂无记忆"
    final_result = "谈判进行中..."

    yield chat_log, buyer_mem, seller_mem, final_result, buyer, seller

    round_num = 0
    while not env.is_done():
        round_num = state['round'] + 1
        chat_log += f"--- 第 {round_num} 轮 ---\n"

        buyer_obs = env.get_observation("buyer")
        buyer_action = buyer.decide(buyer_obs, state)
        chat_log += f"🛒 买方报价: {buyer_action['price']:.2f} 元\n"

        seller_obs = env.get_observation("seller")
        seller_action = seller.decide(seller_obs, state)
        chat_log += f"🏪 卖方报价: {seller_action['price']:.2f} 元\n\n"

        state, done, result = env.step(
            buyer_action['price'], seller_action['price'],
            buyer_action.get('reasoning', ''),
            seller_action.get('reasoning', '')
        )

        yield chat_log, buyer_mem, seller_mem, final_result, buyer, seller

        if round_num > int(max_rounds):
            break

    # 局终结算
    result_info = env.get_result()
    if result_info["status"] == "deal":
        final_result = (f"🎉 成交！成交价: {result_info['deal_price']:.2f} 元\n"
                        f"胜负: {result_info.get('winner', 'unknown')}")
    else:
        final_result = "💥 谈判破裂！"

    chat_log += f"\n💡 最终结果: {final_result}\n"

    # 局终反思与注入
    chat_log += "\n🤔 正在生成反思并注入记忆...\n"
    yield chat_log, buyer_mem, seller_mem, final_result, buyer, seller

    if use_reflection_buyer and result_info["status"] in ["deal", "break"]:
        ref_b = reflector.generate_reflection("buyer", state, result_info)
        buyer.add_reflection(ref_b)
        chat_log += f"🛒 买方反思完成（共{len(buyer.memory_buffer)}条经验）\n"

    if use_reflection_seller and result_info["status"] in ["deal", "break"]:
        ref_s = reflector.generate_reflection("seller", state, result_info)
        seller.add_reflection(ref_s)
        chat_log += f"🏪 卖方反思完成（共{len(seller.memory_buffer)}条经验）\n"

    # 更新反思展示
    buyer_mem = "\n\n".join(buyer.memory_buffer[-3:]) if buyer.memory_buffer else "暂无记忆"
    seller_mem = "\n\n".join(seller.memory_buffer[-3:]) if seller.memory_buffer else "暂无记忆"

    chat_log += "\n⚠️ 再点「开始谈判」，Agent 将带着以上经验继续！"

    yield chat_log, buyer_mem, seller_mem, final_result, buyer, seller


# ================= Gradio 界面布局 =================
with gr.Blocks(title="NegotiAgent · 价格谈判博弈系统") as demo:
    gr.Markdown("# NegotiAgent · 基于 Reflexion 的价格谈判博弈系统")
    gr.Markdown("### 观察大模型如何在谈判中【观察→行动→反思→调整】")

    # 持久化状态：跨局保存 Agent 对象
    buyer_state = gr.State(None)
    seller_state = gr.State(None)

    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("## ⚙️ 控制面板")
            model_input = gr.Dropdown(
                choices=["qwen2.5:3b", "qwen2.5:32b"],
                value="qwen2.5:3b", label="选择模型"
            )
            ref_buyer = gr.Checkbox(value=True, label="启用买方反思")
            ref_seller = gr.Checkbox(value=True, label="启用卖方反思")
            rounds_slider = gr.Slider(minimum=3, maximum=15, value=10,
                                      step=1, label="最大谈判轮次")
            start_btn = gr.Button("🚀 开始谈判", variant="primary")
            reset_btn = gr.Button("🔄 重置记忆", variant="secondary")

        with gr.Column(scale=2):
            gr.Markdown("## 📜 谈判进程")
            chat_output = gr.Textbox(lines=15, label="实时对话", interactive=False)
            result_output = gr.Textbox(label="最终结果", interactive=False)

    with gr.Row():
        with gr.Column():
            gr.Markdown("## 🧠 买方反思记忆（最近3条）")
            buyer_mem_output = gr.Textbox(lines=5, label="买方反思", interactive=False)
        with gr.Column():
            gr.Markdown("## 🧠 卖方反思记忆（最近3条）")
            seller_mem_output = gr.Textbox(lines=5, label="卖方反思", interactive=False)

    # 绑定事件
    start_btn.click(
        fn=run_negotiation_demo,
        inputs=[model_input, ref_buyer, ref_seller, rounds_slider,
                buyer_state, seller_state],
        outputs=[chat_output, buyer_mem_output, seller_mem_output,
                 result_output, buyer_state, seller_state]
    )

    # 重置记忆：将 Agent 状态置为 None
    def reset_memory():
        return None, None, "🔄 记忆已重置，点「开始谈判」将创建全新 Agent", "", ""

    reset_btn.click(
        fn=reset_memory,
        inputs=[],
        outputs=[buyer_state, seller_state, chat_output,
                 buyer_mem_output, seller_mem_output]
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False,
                theme=gr.themes.Soft())