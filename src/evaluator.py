
"""
evaluator.py — 对照实验与评估体系

运行对照实验，量化反思机制的效果提升。
三组对照：无反思基线、双方反思、仅买方反思（验证反思的竞争优势）。
每组各跑 N 场谈判，生成对比图表和详细日志。
"""

import os
import json
import time
import datetime
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib

from environment import NegotiationEnvironment
from agent import NegotiationAgent
from reflector import Reflector

# ========== 中文字体配置 ==========
plt.rcParams['font.sans-serif'] = ['Noto Sans CJK JP', 'Droid Sans Fallback', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 清除 matplotlib 字体缓存
cache_dir = matplotlib.get_cachedir()
for item in os.listdir(cache_dir):
    if item.startswith('fontlist') and item.endswith('.json'):
        try:
            os.remove(os.path.join(cache_dir, item))
        except Exception:
            pass

# ========== 路径配置 ==========
# 根据模型名称自动创建子目录，3b 和 32b 结果分开保存
def get_results_dir(model_name):
    """根据模型名返回对应的结果目录，3b 和 32b 结果分开。
    :param model_name: 如 'qwen2.5:3b' 或 'qwen2.5:32b'
    :return: 结果目录绝对路径
    """
    # 提取模型简称：qwen2.5:3b -> qwen25_3b, qwen2.5:32b -> qwen25_32b
    model_tag = model_name.replace(".", "").replace(":", "_")
    results_dir = os.path.join(os.path.dirname(__file__), "..", "experiments", "results", model_tag)
    os.makedirs(results_dir, exist_ok=True)
    return results_dir


def run_experiment(n_games=30, use_reflection_buyer=True, use_reflection_seller=True,
                   model="qwen2.5:3b", group_name="experiment", max_rounds=10,
                   use_prediction_buyer=False, use_prediction_seller=False):
    """
    运行一组对照实验。

    :param n_games: 谈判局数
    :param use_reflection_buyer: 买方是否启用反思
    :param use_reflection_seller: 卖方是否启用反思
    :param model: LLM模型名
    :param group_name: 实验组名称（用于日志文件命名）
    :param max_rounds: 每局最大谈判轮次
    :param use_prediction_buyer: 买方是否启用对手预测
    :param use_prediction_seller: 卖方是否启用对手预测
    :return: (game_logs列表, detailed_logs列表)
    """
    results_dir = get_results_dir(model)
    env = NegotiationEnvironment(max_rounds=max_rounds)
    buyer = NegotiationAgent(role="buyer", model=model,
                             use_reflection=use_reflection_buyer,
                             use_prediction=use_prediction_buyer)
    seller = NegotiationAgent(role="seller", model=model,
                              use_reflection=use_reflection_seller,
                              use_prediction=use_prediction_seller)
    reflector = Reflector(model=model)

    game_logs = []       # 每局的核心指标
    detailed_logs = []   # 每局的完整LLM输出和反思

    label = f"买方反思={'✓' if use_reflection_buyer else '✗'}, 卖方反思={'✓' if use_reflection_seller else '✗'}"
    if use_prediction_buyer or use_prediction_seller:
        label += f", 预测={'✓'}"
    print(f"\n{'='*60}")
    print(f"开始实验组: {group_name} ({label})")
    print(f"模型: {model}, 局数: {n_games}, 最大轮次: {max_rounds}")
    print(f"{'='*60}")

    for game_idx in range(1, n_games + 1):
        state = env.reset()
        game_detail = {
            "game_num": game_idx,
            "true_value": state["true_value"],
            "rounds": [],
            "final_result": None,
            "buyer_reflection": None,
            "seller_reflection": None,
        }
        round_num = 0

        while not env.is_done():
            round_num = state['round'] + 1

            buyer_obs = env.get_observation("buyer")
            buyer_action = buyer.decide(buyer_obs, state)

            seller_obs = env.get_observation("seller")
            seller_action = seller.decide(seller_obs, state)

            state, done, result = env.step(
                buyer_action['price'], seller_action['price'],
                buyer_action.get('reasoning', ''),
                seller_action.get('reasoning', '')
            )

            game_detail["rounds"].append({
                "round": round_num,
                "buyer_price": buyer_action['price'],
                "buyer_reasoning": buyer_action.get('reasoning', ''),
                "seller_price": seller_action['price'],
                "seller_reasoning": seller_action.get('reasoning', ''),
            })

            if round_num > max_rounds + 2:
                break

        result_info = env.get_result()
        game_detail["final_result"] = result_info

        if use_reflection_buyer and result_info["status"] in ["deal", "break"]:
            ref_b = reflector.generate_reflection("buyer", state, result_info)
            buyer.add_reflection(ref_b)
            game_detail["buyer_reflection"] = ref_b

        if use_reflection_seller and result_info["status"] in ["deal", "break"]:
            ref_s = reflector.generate_reflection("seller", state, result_info)
            seller.add_reflection(ref_s)
            game_detail["seller_reflection"] = ref_s

        # 局末训练预测器（用本局完整历史数据在线学习）
        if use_prediction_buyer:
            buyer.train_predictor(state["buyer_history"], state["seller_history"])
        if use_prediction_seller:
            seller.train_predictor(state["buyer_history"], state["seller_history"])

        game_logs.append({
            "game_num": game_idx,
            "status": result_info["status"],
            "deal_price": result_info.get("deal_price"),
            "true_value": state["true_value"],
            "rounds": result_info["rounds"],
            "winner": result_info.get("winner", "none"),
            "buyer_memory_size": len(buyer.memory_buffer),
            "seller_memory_size": len(seller.memory_buffer),
        })
        detailed_logs.append(game_detail)

        if game_idx % 5 == 0 or game_idx == n_games:
            deal_count = sum(1 for g in game_logs if g["status"] == "deal")
            print(f"  进度: {game_idx}/{n_games} | 成交: {deal_count} | "
                  f"破裂: {game_idx - deal_count} | "
                  f"买方记忆: {len(buyer.memory_buffer)}条 | "
                  f"卖方记忆: {len(seller.memory_buffer)}条")

    log_filename = f"detailed_log_{group_name}_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    log_path = os.path.join(results_dir, log_filename)
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(detailed_logs, f, ensure_ascii=False, indent=2)
    print(f"  详细日志已保存: {log_filename}")

    return game_logs, detailed_logs


def compare_experiments(n_games=30, model="qwen2.5:3b", max_rounds=10):
    """
    运行三组对照实验并汇总数据。

    :param n_games: 每组实验的谈判局数
    :param model: LLM模型名
    :param max_rounds: 每局最大谈判轮次
    :return: (汇总DataFrame, 双方反思详细DataFrame, 所有详细日志)
    """
    print("\n" + "=" * 60)
    print("NegotiAgent 对照实验启动")
    print(f"   每组局数: {n_games} | 模型: {model} | 最大轮次: {max_rounds}")
    print("=" * 60)

    all_detailed = {}

    logs_no_ref, detail_no = run_experiment(
        n_games, False, False, model, "baseline_no_reflection", max_rounds
    )
    all_detailed["baseline"] = detail_no
    time.sleep(1)

    logs_both_ref, detail_both = run_experiment(
        n_games, True, True, model, "both_reflection", max_rounds
    )
    all_detailed["both_reflection"] = detail_both
    time.sleep(1)

    logs_buyer_ref, detail_buyer = run_experiment(
        n_games, True, False, model, "buyer_only_reflection", max_rounds
    )
    all_detailed["buyer_only_reflection"] = detail_buyer
    time.sleep(1)

    # 第4组：买方反思+预测，卖方无反思（验证预测的增量价值）
    logs_buyer_pred, detail_pred = run_experiment(
        n_games, True, False, model, "buyer_reflection_prediction", max_rounds,
        use_prediction_buyer=True, use_prediction_seller=False
    )
    all_detailed["buyer_prediction"] = detail_pred

    def analyze_logs(logs, group_name):
        """对一组的游戏日志进行统计分析。"""
        df = pd.DataFrame(logs)
        deal_df = df[df['status'] == 'deal']
        total = len(df)
        deal_count = len(deal_df)

        stats = {
            "组别": group_name,
            "总局数": total,
            "成交局数": deal_count,
            "成交率 (%)": round(deal_count / total * 100, 1) if total > 0 else 0,
            "平均成交价": round(deal_df['deal_price'].mean(), 1) if deal_count > 0 else None,
            "成交价中位数": round(deal_df['deal_price'].median(), 1) if deal_count > 0 else None,
            "平均谈判轮次": round(df['rounds'].mean(), 1),
            "破裂率 (%)": round((total - deal_count) / total * 100, 1),
            "买方胜率 (%)": round(len(df[df['winner'] == 'buyer']) / total * 100, 1),
            "卖方胜率 (%)": round(len(df[df['winner'] == 'seller']) / total * 100, 1),
        }
        return stats, df

    stats1, df1 = analyze_logs(logs_no_ref, "无反思基线")
    stats2, df2 = analyze_logs(logs_both_ref, "双方反思")
    stats3, df3 = analyze_logs(logs_buyer_ref, "仅买方反思")
    stats4, df4 = analyze_logs(logs_buyer_pred, "买方反思+预测")

    results_df = pd.DataFrame([stats1, stats2, stats3, stats4])

    results_dir = get_results_dir(model)
    results_df.to_csv(os.path.join(results_dir, "experiment_summary.csv"), index=False, encoding='utf-8-sig')
    df2.to_csv(os.path.join(results_dir, "both_reflection_details.csv"), index=False, encoding='utf-8-sig')
    df1.to_csv(os.path.join(results_dir, "baseline_no_reflection_details.csv"), index=False, encoding='utf-8-sig')
    df3.to_csv(os.path.join(results_dir, "buyer_only_reflection_details.csv"), index=False, encoding='utf-8-sig')
    df4.to_csv(os.path.join(results_dir, "buyer_prediction_details.csv"), index=False, encoding='utf-8-sig')

    return results_df, df2, results_dir, all_detailed


def plot_results(results_df, results_dir, both_ref_detail_df=None, base_detail_df=None, buyer_only_df=None):
    """
    生成四张对比图表并保存。

    :param results_df: 三组实验汇总数据
    :param results_dir: 结果保存目录
    :param both_ref_detail_df: 双方反思组的逐局数据
    :param base_detail_df: 无反思基线组的逐局数据
    :param buyer_only_df: 仅买方反思组的逐局数据
    """
    print("\n正在生成实验图表...")

    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
    fig.suptitle('NegotiAgent  Reflexion 反思机制对照实验结果', fontsize=16, fontweight='bold')

    groups = results_df['组别'].tolist()
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#F9A826']
    edge_colors = ['#CC4444', '#2E9E95', '#2E8EA6', '#C87800']

    # ===== 图1：买方胜率 & 成交率对比 =====
    ax1 = axes[0, 0]
    x = np.arange(len(groups))
    width = 0.35
    bars1 = ax1.bar(x - width/2, results_df['买方胜率 (%)'], width,
                    label='买方胜率 (%)', color=colors, edgecolor=edge_colors, linewidth=0.8)
    bars2 = ax1.bar(x + width/2, results_df['成交率 (%)'], width,
                    label='成交率 (%)', color=['#FFB3B3', '#B3ECEC', '#B3DDE8'],
                    edgecolor=edge_colors, linewidth=0.8, alpha=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(groups, fontsize=10)
    ax1.set_ylabel('百分比 (%)', fontsize=11)
    ax1.set_title('胜率与成交率对比', fontsize=13)
    ax1.set_ylim(0, 105)
    ax1.legend(fontsize=9)
    ax1.grid(axis='y', alpha=0.3)
    for bar in bars1:
        height = bar.get_height()
        if height > 0:
            ax1.text(bar.get_x() + bar.get_width()/2., height + 1, f'{height:.1f}',
                     ha='center', va='bottom', fontsize=8)
    for bar in bars2:
        height = bar.get_height()
        if height > 0:
            ax1.text(bar.get_x() + bar.get_width()/2., height + 1, f'{height:.1f}',
                     ha='center', va='bottom', fontsize=8)

    # ===== 图2：成交价分布箱线图 =====
    ax2 = axes[0, 1]
    deal_data_groups = []
    labels_for_box = []

    if base_detail_df is not None:
        base_deals = base_detail_df[base_detail_df['status'] == 'deal']['deal_price'].dropna()
        if len(base_deals) > 0:
            deal_data_groups.append(base_deals.values)
            labels_for_box.append('无反思\n基线')
    if both_ref_detail_df is not None:
        both_deals = both_ref_detail_df[both_ref_detail_df['status'] == 'deal']['deal_price'].dropna()
        if len(both_deals) > 0:
            deal_data_groups.append(both_deals.values)
            labels_for_box.append('双方\n反思')
    if buyer_only_df is not None:
        buyer_deals = buyer_only_df[buyer_only_df['status'] == 'deal']['deal_price'].dropna()
        if len(buyer_deals) > 0:
            deal_data_groups.append(buyer_deals.values)
            labels_for_box.append('仅买方\n反思')

    if deal_data_groups:
        bp = ax2.boxplot(deal_data_groups, labels=labels_for_box, patch_artist=True,
                         showmeans=True, meanprops=dict(marker='D', markerfacecolor='red', markersize=6))
        for patch, color in zip(bp['boxes'], colors[:len(deal_data_groups)]):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        ax2.set_title('成交价分布箱线图', fontsize=13)
        ax2.set_ylabel('成交价 (元)', fontsize=11)
        ax2.grid(axis='y', alpha=0.3)
    else:
        ax2.text(0.5, 0.5, '无成交数据 无法绘制分布图', transform=ax2.transAxes,
                 ha='center', va='center', fontsize=14, color='gray')
        ax2.set_title('成交价分布箱线图 (数据不足)', fontsize=13)

    # ===== 图3：成交价随局数的学习曲线 =====
    ax3 = axes[1, 0]

    if both_ref_detail_df is not None and len(both_ref_detail_df) > 0:
        both_ref_detail_df = both_ref_detail_df.copy()
        both_ref_detail_df['deal_price_filled'] = both_ref_detail_df['deal_price'].fillna(
            both_ref_detail_df['true_value']
        )
        ax3.plot(both_ref_detail_df['game_num'], both_ref_detail_df['deal_price_filled'],
                 'o-', color=colors[1], alpha=0.35, markersize=4, linewidth=1,
                 label='双方反思(含破裂)')

        deal_curve = both_ref_detail_df[both_ref_detail_df['status'] == 'deal']
        if len(deal_curve) >= 3:
            window = min(5, len(deal_curve))
            deal_curve = deal_curve.copy()
            deal_curve['smooth'] = deal_curve['deal_price'].rolling(window=window, min_periods=1).mean()
            ax3.plot(deal_curve['game_num'], deal_curve['smooth'],
                     '-', color=colors[1], linewidth=2.5,
                     label=f'双方反思(滑动平均, 窗口={window})')

    if base_detail_df is not None and len(base_detail_df) > 0:
        base_deal = base_detail_df[base_detail_df['status'] == 'deal']
        if len(base_deal) >= 3:
            base_deal = base_deal.copy()
            window = min(5, len(base_deal))
            base_deal['smooth'] = base_deal['deal_price'].rolling(window=window, min_periods=1).mean()
            ax3.plot(base_deal['game_num'], base_deal['smooth'],
                     '--', color=colors[0], linewidth=2, alpha=0.7,
                     label=f'无反思基线(滑动平均, 窗口={window})')

    ax3.set_title('成交价随局数学习曲线', fontsize=13)
    ax3.set_xlabel('谈判局数', fontsize=11)
    ax3.set_ylabel('成交价 (元)', fontsize=11)
    ax3.legend(fontsize=8, loc='upper right')
    ax3.grid(True, alpha=0.3)

    # ===== 图4：谈判破裂率对比 =====
    ax4 = axes[1, 1]
    bars4 = ax4.bar(groups, results_df['破裂率 (%)'], color=colors,
                    edgecolor=edge_colors, linewidth=1.2)
    ax4.set_title('谈判破裂率对比', fontsize=13)
    ax4.set_ylabel('破裂率 (%)', fontsize=11)
    ax4.set_ylim(0, 105)
    ax4.grid(axis='y', alpha=0.3)
    for bar in bars4:
        height = bar.get_height()
        if height > 0:
            ax4.text(bar.get_x() + bar.get_width()/2., height + 1, f'{height:.1f}%',
                     ha='center', va='bottom', fontsize=10, fontweight='bold')

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    save_path = os.path.join(results_dir, "experiment_results.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"图表已保存至: {save_path}")


def print_summary(results_df):
    """以可读格式打印实验结果摘要。"""
    print("\n" + "=" * 70)
    print("NegotiAgent 对照实验 — 结果摘要")
    print("=" * 70)

    for _, row in results_df.iterrows():
        print(f"\n🔹 {row['组别']}")
        print(f"   总局数: {int(row['总局数'])} | 成交: {int(row['成交局数'])}局 | "
              f"成交率: {row['成交率 (%)']}% | 破裂率: {row['破裂率 (%)']}%")
        if pd.notna(row['平均成交价']):
            print(f"   平均成交价: {row['平均成交价']}元 | 中位数: {row['成交价中位数']}元")
        print(f"   平均轮次: {row['平均谈判轮次']} | "
              f"买方胜率: {row['买方胜率 (%)']}% | 卖方胜率: {row['卖方胜率 (%)']}%")

    baseline = results_df[results_df['组别'] == '无反思基线']
    both_ref = results_df[results_df['组别'] == '双方反思']
    buyer_ref = results_df[results_df['组别'] == '仅买方反思']

    if not baseline.empty and not both_ref.empty:
        deal_diff = both_ref['成交率 (%)'].values[0] - baseline['成交率 (%)'].values[0]
        buy_win_diff = both_ref['买方胜率 (%)'].values[0] - baseline['买方胜率 (%)'].values[0]
        print(f"\n反思机制效果 (双方反思 vs 基线):")
        print(f"   成交率变化: {deal_diff:+.1f}%")
        print(f"   买方胜率变化: {buy_win_diff:+.1f}%")

    if not baseline.empty and not buyer_ref.empty:
        buy_advantage = buyer_ref['买方胜率 (%)'].values[0] - baseline['买方胜率 (%)'].values[0]
        print(f"\n反思竞争优势 (仅买方反思 vs 基线):")
        print(f"   买方胜率提升: {buy_advantage:+.1f}%")

    print("\n" + "=" * 70)


# ================= 主入口 =================
if __name__ == "__main__":
    N_GAMES = 30       # 每组局数（快速测试用 5，正式实验用 30）
    MODEL = "qwen2.5:32b"   # LLM 模型
    MAX_ROUNDS = 10     # 每局最大谈判轮次

    print(f"配置: {N_GAMES}局/组 x 4组 = {N_GAMES * 4}局 | 模型: {MODEL} | 最大轮次: {MAX_ROUNDS}")
    print(f"预计耗时: ~{N_GAMES * 4 * 20 // 60} 分钟\n")

    results_df, both_ref_df, results_dir, all_detailed = compare_experiments(
        n_games=N_GAMES, model=MODEL, max_rounds=MAX_ROUNDS
    )

    print_summary(results_df)

    base_df = None
    try:
        base_df = pd.read_csv(os.path.join(results_dir, "baseline_no_reflection_details.csv"))
    except FileNotFoundError:
        pass

    buyer_only_df = None
    try:
        buyer_only_df = pd.read_csv(os.path.join(results_dir, "buyer_only_reflection_details.csv"))
    except FileNotFoundError:
        pass

    plot_results(results_df, results_dir, both_ref_df, base_df, buyer_only_df)
    print(f"\n评估流程全部结束！结果保存在: {results_dir}")