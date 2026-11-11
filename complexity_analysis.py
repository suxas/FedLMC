"""
complexity_analysis.py

针对 Proposed (MD-LRMC-FL) 与各基线算法 (FedAvg, FedAT, SALF, ModDrop-FedAvg, FedGC)
在边缘基站端 (SBS) 计算扩展性、客户端端侧计算负载以及集群上行通信开销三个核心维度进行比较。
分别独立输出三个子图 (PNG 300 DPI + 矢量 PDF)，严格符合 IEEE 顶级期刊排版规范。
"""

import os
from datetime import datetime
import numpy as np
import matplotlib.pyplot as plt

def setup_academic_style(font_family='Times New Roman', font_size=13):
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': [font_family, 'DejaVu Serif', 'Times New Roman'],
        'font.size': font_size,
        'axes.labelsize': font_size + 3,
        'axes.titlesize': font_size + 3,
        'legend.fontsize': font_size,
        'xtick.labelsize': font_size,
        'ytick.labelsize': font_size,
        'lines.linewidth': 2.2,
        'lines.markersize': 6.5,
        'axes.unicode_minus': False,
        'figure.autolayout': True,
        'grid.alpha': 0.35,
        'grid.linestyle': '--'
    })

def compute_model_dimensions():
    """
    基于项目 DualStreamNet 模型参数规模 (UAV-AER / CUB200)
    d_v: 视觉主干参数量 (~1.26e6)
    d_t: 文本主干参数量 (~0.25e6)
    d_c: 分类头参数量 (~0.07e6)
    d: 总参数量 (~1.58e6)
    """
    d_v = 1_260_000
    d_t = 250_000
    d_c = 70_000
    d = d_v + d_t + d_c
    return d_v, d_t, d_c, d

def get_complexity_metrics(K_values=None, I_max=30):
    if K_values is None:
        K_values = np.array([5, 10, 15, 20, 25, 30])
    
    d_v, d_t, d_c, d = compute_model_dimensions()
    
    # 本地训练 FLOPs (每样本每参数约 3 次前向+反向 FLOPs, E_ep=4, D=50)
    E_ep = 4
    D_samples = 50
    client_train_flops = 3 * E_ep * D_samples * d
    
    algos = ["FedAvg", "FedAT", "SALF", "ModDrop", "FedGC", "Proposed (Ours)"]
    sbs_flops = {algo: [] for algo in algos}
    sbs_flops["Direct SVD (Unaccelerated)"] = []
    
    for K in K_values:
        gram_evd = I_max * (K**2 * d_v + K**3) + K * d
        direct_svd = I_max * (K * (d_v ** 2)) + K * d
        fedgc_ops = K * d * 3
        salf_ops = K * d * 2
        moddrop_ops = K * d * 1.5
        fedavg_ops = K * d
        fedat_ops = K * d * 1.2
        
        sbs_flops["Proposed (Ours)"].append(gram_evd)
        sbs_flops["Direct SVD (Unaccelerated)"].append(direct_svd)
        sbs_flops["FedGC"].append(fedgc_ops)
        sbs_flops["SALF"].append(salf_ops)
        sbs_flops["ModDrop"].append(moddrop_ops)
        sbs_flops["FedAvg"].append(fedavg_ops)
        sbs_flops["FedAT"].append(fedat_ops)
        
    for k in sbs_flops:
        sbs_flops[k] = np.array(sbs_flops[k])
        
    return K_values, sbs_flops, d_v, d_t, d_c, d, client_train_flops

def plot_sbs_computational_scaling(save_dir, K_values, sbs_flops, colors, markers):
    """
    图 1: SBS 边缘端重构与聚合计算开销随客户端规模 K 的扩展性 (对数坐标)
    """
    fig, ax = plt.subplots(figsize=(7, 5))
    
    order = ["Direct SVD (Unaccelerated)", "Proposed (Ours)", "FedGC", "SALF", "FedAT", "FedAvg"]
    for algo in order:
        y_val = sbs_flops[algo] / 1e9  # GFLOPs
        ax.plot(K_values, y_val, label=algo, color=colors[algo], 
                marker=markers[algo], linewidth=2.2, markersize=7)
        
    ax.set_yscale('log')
    ax.set_ylim(1e-3, 5e7)  # 扩展纵轴上限，彻底避免图例遮挡高位曲线与标注
    ax.set_xlabel("Clients per SBS ($K$)")
    ax.set_ylabel("SBS Computation Cost (GFLOPs)")
    ax.set_title("SBS Computation Cost vs. Cluster Scale")
    ax.grid(True)
    # 放置在右下角空白区，远离左上方 Direct SVD 曲线以及中间 Proposed 曲线
    ax.legend(frameon=True, facecolor='white', framealpha=0.92, loc='lower right', edgecolor='#cccccc')
    
    # 标注 Proposed 相对于直接 SVD 的加速比
    speedup = sbs_flops["Direct SVD (Unaccelerated)"][1] / sbs_flops["Proposed (Ours)"][1]
    ax.annotate(f"Dual-Gram Acceleration\nSpeedup $\\approx {speedup:.1e}\\times$", 
                xy=(10, sbs_flops["Proposed (Ours)"][1] / 1e9), 
                xytext=(6.5, 3e2),
                arrowprops=dict(facecolor='black', shrink=0.08, width=1.2, headwidth=6),
                fontweight='bold', color=colors["Proposed (Ours)"])
    
    plt.tight_layout()
    out_png = os.path.join(save_dir, "fig_complexity_sbs_scaling.png").replace('\\', '/')
    out_pdf = os.path.join(save_dir, "fig_complexity_sbs_scaling.pdf").replace('\\', '/')
    with open(out_png, 'wb') as f_png:
        fig.savefig(f_png, format='png', dpi=300)
    with open(out_pdf, 'wb') as f_pdf:
        fig.savefig(f_pdf, format='pdf')
    plt.close(fig)
    print(f" -> 导出了 [SBS 计算开销扩展性图]: {out_png} 和 {out_pdf}")

def plot_client_onboard_load(save_dir, d_t, d_c, client_train_flops, colors):
    """
    图 2: UAV 客户端在不同状态/方案下的端侧机载计算开销对比
    """
    fig, ax = plt.subplots(figsize=(7, 5))
    
    normal_client_gflops = client_train_flops / 1e9
    moddrop_straggler_gflops = (3 * 4 * 50 * (d_t + d_c)) / 1e9  # 仅文本与分类头
    
    labels = [
        "Active Client\n(All Methods)",
        "ModDrop\n(Straggler)",
        "SALF / FedGC\n(Straggler)",
        "Proposed\n(Straggler Recon)"
    ]
    gflops_compare = [normal_client_gflops, moddrop_straggler_gflops, normal_client_gflops, 0.0]
    bar_colors = ["#7f7f7f", colors["ModDrop"], colors["SALF"], colors["Proposed (Ours)"]]
    
    bars = ax.bar(labels, gflops_compare, color=bar_colors, edgecolor='black', linewidth=1.2, width=0.52)
    ax.set_ylabel("Computation Cost (GFLOPs)")
    ax.set_title("Computation Cost per UAV")
    ax.grid(axis='y')
    ax.set_ylim(0, max(gflops_compare) * 1.18)
    
    for bar in bars:
        height = bar.get_height()
        label_text = f"{height:.2f} GFLOPs" if height > 0 else "0 (No Extra Cost)"
        ax.annotate(label_text,
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 4),
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=10.5, fontweight='bold')
        
    plt.tight_layout()
    out_png = os.path.join(save_dir, "fig_complexity_client_load.png").replace('\\', '/')
    out_pdf = os.path.join(save_dir, "fig_complexity_client_load.pdf").replace('\\', '/')
    with open(out_png, 'wb') as f_png:
        fig.savefig(f_png, format='png', dpi=300)
    with open(out_pdf, 'wb') as f_pdf:
        fig.savefig(f_pdf, format='pdf')
    plt.close(fig)
    print(f" -> 导出了 [客户端端侧计算开销对比图]: {out_png} 和 {out_pdf}")

def plot_uplink_communication_cost(save_dir, d, d_t, d_c, colors):
    """
    图 3: 50% 掉队率下的集群上行通信带宽载荷开销对比
    """
    fig, ax = plt.subplots(figsize=(7, 5))
    
    bytes_per_param = 4  # FP32
    mb_factor = 1024 * 1024
    
    comm_mb = {
        "FedAvg": (5 * d * bytes_per_param) / mb_factor,
        "FedAT": (5 * d * bytes_per_param + 5 * 0.5 * d * bytes_per_param) / mb_factor,
        "SALF": (5 * d * bytes_per_param + 5 * 0.35 * d * bytes_per_param) / mb_factor,
        "ModDrop": (5 * d * bytes_per_param + 5 * (d_t + d_c) * bytes_per_param) / mb_factor,
        "FedGC": (5 * d * bytes_per_param) / mb_factor,
        "Proposed": (5 * d * bytes_per_param) / mb_factor,
    }
    
    algos = list(comm_mb.keys())
    values = [comm_mb[a] for a in algos]
    bar_colors = [colors[a if a != "Proposed" else "Proposed (Ours)"] for a in algos]
    
    bars = ax.bar(algos, values, color=bar_colors, edgecolor='black', linewidth=1.2, width=0.55, alpha=0.88)
    ax.set_ylabel("Uplink Communication Cost per SBS (MB)")
    ax.set_title("Total Uplink Communication Cost (50% Stragglers)")
    ax.grid(axis='y')
    ax.set_ylim(0, max(values) * 1.18)
    
    for bar in bars:
        height = bar.get_height()
        ax.annotate(f"{height:.1f} MB",
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 4),
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=10.5, fontweight='bold')
        
    plt.tight_layout()
    out_png = os.path.join(save_dir, "fig_complexity_uplink_comm.png").replace('\\', '/')
    out_pdf = os.path.join(save_dir, "fig_complexity_uplink_comm.pdf").replace('\\', '/')
    with open(out_png, 'wb') as f_png:
        fig.savefig(f_png, format='png', dpi=300)
    with open(out_pdf, 'wb') as f_pdf:
        fig.savefig(f_pdf, format='pdf')
    plt.close(fig)
    print(f" -> 导出了 [上行通信开销对比图]: {out_png} 和 {out_pdf}")

def generate_all_complexity_figures(save_dir="result/complexity"):
    save_dir = os.path.abspath(save_dir)
    os.makedirs(save_dir, exist_ok=True)
    setup_academic_style()
    
    K_values, sbs_flops, d_v, d_t, d_c, d, client_train_flops = get_complexity_metrics()
    
    colors = {
        "Proposed (Ours)": "#2ca02c",            # 绿色 (对齐 run_all / plotter Proposed)
        "FedGC": "#d62728",                      # 红色 (对齐 run_all / plotter FedGC)
        "ModDrop": "#bcbd22",                    # 黄色 / 橄榄黄 (对齐 run_all / plotter ModDrop-FedAvg)
        "SALF": "#ff7f0e",                       # 橙色 (对齐 run_all / plotter SALF)
        "FedAT": "#9467bd",                      # 紫色 (对齐 run_all / plotter FedAT)
        "FedAvg": "#7f7f7f",                     # 灰色
        "Direct SVD (Unaccelerated)": "#8c564b"  # 棕褐色对比
    }
    markers = {
        "FedAvg": "x",
        "FedAT": "^",
        "SALF": "s",
        "ModDrop": "D",
        "FedGC": "v",
        "Proposed (Ours)": "o",
        "Direct SVD (Unaccelerated)": "*"
    }
    
    print("\n[开始生成三个独立的复杂度对比学术图表...]")
    plot_sbs_computational_scaling(save_dir, K_values, sbs_flops, colors, markers)
    plot_client_onboard_load(save_dir, d_t, d_c, client_train_flops, colors)
    plot_uplink_communication_cost(save_dir, d, d_t, d_c, colors)
    print(f"[完成] 所有图表已独立导出至目录: {os.path.abspath(save_dir)}\n")

if __name__ == "__main__":
    generate_all_complexity_figures()
