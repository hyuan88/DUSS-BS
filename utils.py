import os
import random
import numpy as np
import scipy.io as sio
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import matplotlib
from sklearn.cluster import SpectralClustering

def select_bands_via_spectral_clustering(C_star: torch.Tensor, num_select_bands: int, seed: int = 42):
    C_np = C_star.detach().cpu().numpy()
    W = (np.abs(C_np) + np.abs(C_np.T)) / 2.0

    clustering = SpectralClustering(
        n_clusters=num_select_bands,
        affinity="precomputed",
        assign_labels="kmeans",
        random_state=seed,  # 控制谱聚类的随机性
    )
    cluster_labels = clustering.fit_predict(W)

    selected_band_indices = []
    for cluster_id in range(num_select_bands):
        members = np.where(cluster_labels == cluster_id)[0]
        if len(members) == 0:
            continue
        sub_W = W[np.ix_(members, members)]
        degrees = sub_W.sum(axis=1)
        best_idx = members[degrees.argmax()]
        selected_band_indices.append(int(best_idx))

    selected_band_indices.sort()
    return selected_band_indices


# =====================================================================
# 5. 核心诊断绘图逻辑（生成 3 张验证图）
# =====================================================================
def analyze_and_plot_unfolding(A_history, L_history, S_history, save_dir, seed_tag=""):
    os.makedirs(save_dir, exist_ok=True)
    num_stages = len(A_history)

    A_np = [a.detach().cpu().numpy() for a in A_history]
    L_np = [l.detach().cpu().numpy() for l in L_history]
    S_np = [s.detach().cpu().numpy() for s in S_history]

    # 图 1: |A(k)|, |L(k)|, |S(k)| 的 6x3 矩阵热力图演化对比
    fig, axes = plt.subplots(num_stages, 3, figsize=(12, 4 * num_stages))

    for k in range(num_stages):
        im0 = axes[k, 0].imshow(np.abs(A_np[k]), cmap="viridis")
        axes[k, 0].set_title(f"Stage {k + 1}: $|A^{{({k + 1})}}|$")
        fig.colorbar(im0, ax=axes[k, 0], fraction=0.046, pad=0.04)

        im1 = axes[k, 1].imshow(np.abs(L_np[k]), cmap="viridis")
        axes[k, 1].set_title(f"Stage {k + 1}: $|L^{{({k + 1})}}|$ (Low-Rank/Structure)")
        fig.colorbar(im1, ax=axes[k, 1], fraction=0.046, pad=0.04)

        im2 = axes[k, 2].imshow(np.abs(S_np[k]), cmap="inferno")
        axes[k, 2].set_title(f"Stage {k + 1}: $|S^{{({k + 1})}}|$ (Sparse Noise)")
        fig.colorbar(im2, ax=axes[k, 2], fraction=0.046, pad=0.04)

        for col in range(3):
            axes[k, col].set_xticks([])
            axes[k, col].set_yticks([])

    plt.tight_layout()
    fig_path_1 = os.path.join(save_dir, f"ume_{seed_tag}.png")
    plt.savefig(fig_path_1, dpi=300)
    plt.close()

    # 图 2: S(k) 的稀疏性演化曲线
    sparsity_ratios = []
    l1_norms = []
    threshold = 1e-3

    for k in range(num_stages):
        s_mat = S_np[k]
        zero_count = np.sum(np.abs(s_mat) < threshold)
        total_elements = s_mat.size
        ratio = (zero_count / total_elements) * 100.0
        l1 = np.sum(np.abs(s_mat))

        sparsity_ratios.append(ratio)
        l1_norms.append(l1)

    stages_x = list(range(1, num_stages + 1))

    fig, ax1 = plt.subplots(figsize=(7, 5))

    color = 'tab:red'
    ax1.set_xlabel('Stage $k$', fontsize=12)
    ax1.set_ylabel('Sparsity Ratio (%) [|S_ij| < 1e-3]', color=color, fontsize=11)
    ax1.plot(stages_x, sparsity_ratios, color=color, marker='o', linewidth=2, label='Sparsity Ratio (%)')
    ax1.tick_params(axis='y', labelcolor=color)
    ax1.grid(True, linestyle='--', alpha=0.5)

    ax2 = ax1.twinx()
    color = 'tab:blue'
    ax2.set_ylabel('L1 Norm $\|S^{(k)}\|_1$', color=color, fontsize=11)
    ax2.plot(stages_x, l1_norms, color=color, marker='s', linestyle='--', linewidth=2, label='L1 Norm')
    ax2.tick_params(axis='y', labelcolor=color)

    plt.title(f'Sparsity Evolution of $S^{{(k)}}$ ({seed_tag})', fontsize=13)
    plt.tight_layout()
    fig_path_2 = os.path.join(save_dir, f"sv_{seed_tag}.png")
    plt.savefig(fig_path_2, dpi=300)
    plt.close()

    # 图 3: 相邻 Stage 间的相对收敛曲线
    diff_A, diff_L, diff_S = [], [], []

    for k in range(1, num_stages):
        rel_A = np.linalg.norm(A_np[k] - A_np[k - 1]) / (np.linalg.norm(A_np[k - 1]) + 1e-8)
        rel_L = np.linalg.norm(L_np[k] - L_np[k - 1]) / (np.linalg.norm(L_np[k - 1]) + 1e-8)
        rel_S = np.linalg.norm(S_np[k] - S_np[k - 1]) / (np.linalg.norm(S_np[k - 1]) + 1e-8)

        diff_A.append(rel_A)
        diff_L.append(rel_L)
        diff_S.append(rel_S)

    conv_x = list(range(2, num_stages + 1))

    plt.figure(figsize=(7, 5))
    plt.plot(conv_x, diff_A, marker='o', label='$\|A^{(k)} - A^{(k-1)}\|_F / \|A^{(k-1)}\|_F$', linewidth=2)
    plt.plot(conv_x, diff_L, marker='s', label='$\|L^{(k)} - L^{(k-1)}\|_F / \|L^{(k-1)}\|_F$', linewidth=2)
    plt.plot(conv_x, diff_S, marker='^', label='$\|S^{(k)} - S^{(k-1)}\|_F / \|S^{(k-1)}\|_F$', linewidth=2)

    plt.xlabel('Stage $k$', fontsize=12)
    plt.ylabel('Relative Residual Change', fontsize=12)
    plt.yscale('log')
    plt.title(f'Convergence Analysis ({seed_tag})', fontsize=13)
    plt.grid(True, which="both", linestyle='--', alpha=0.5)
    plt.legend(fontsize=10)
    plt.tight_layout()

    fig_path_3 = os.path.join(save_dir, f"cv_{seed_tag}.png")
    plt.savefig(fig_path_3, dpi=300)
    plt.close()

