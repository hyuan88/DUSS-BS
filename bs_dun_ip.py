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
from utils import select_bands_via_spectral_clustering, analyze_and_plot_unfolding

matplotlib.use('Agg')
'''
简易网络修正参数
'''

# =====================================================================
# 0. 确定性种子控制 (确保 100% 可复现)
# =====================================================================
def set_seed(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# =====================================================================
# 1. 软阈值收缩算子 (SoftShrinkage)
# =====================================================================
def soft_shrinkage(x: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.relu(torch.abs(x) - tau)


# =====================================================================
# 2. 结构精化子网络 (L-SubNet)
# =====================================================================
class SpectralRowColFusionLNet(nn.Module):
    def __init__(self, num_bands: int, hidden_dim: int = 32):
        super().__init__()
        self.B = num_bands
        self.d = hidden_dim

        self.row_encoder = nn.Sequential(
            nn.Conv1d(in_channels=2, out_channels=hidden_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Conv1d(in_channels=hidden_dim, out_channels=hidden_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
        )

        self.col_encoder = nn.Sequential(
            nn.Conv1d(in_channels=2, out_channels=hidden_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Conv1d(in_channels=hidden_dim, out_channels=hidden_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
        )

        self.fuse_head = nn.Sequential(
            nn.Conv2d(in_channels=2 * hidden_dim, out_channels=hidden_dim, kernel_size=1),
            nn.BatchNorm2d(hidden_dim),
            nn.GELU(),
            nn.Conv2d(in_channels=hidden_dim, out_channels=1, kernel_size=1),
        )

        self.gap_fc = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(2 * hidden_dim, 16),  # <-- 修改此处：从 hidden_dim 改为 2 * hidden_dim
            nn.GELU(),
            nn.Linear(16, 2),
        )

    def forward(self, R_A: torch.Tensor, R_L: torch.Tensor):
        R = torch.stack([R_A, R_L], dim=0).unsqueeze(0)  # [1, 2, B, B]

        R_row_input = R.squeeze(0).permute(1, 0, 2)
        F_row_seq = self.row_encoder(R_row_input)
        F_row = F_row_seq.mean(dim=-1).transpose(0, 1).unsqueeze(0).unsqueeze(-1)

        R_col_input = R.squeeze(0).permute(2, 0, 1)
        F_col_seq = self.col_encoder(R_col_input)
        F_col = F_col_seq.mean(dim=-1).transpose(0, 1).unsqueeze(0).unsqueeze(2)

        F_row_expanded = F_row.expand(-1, -1, self.B, self.B)
        F_col_expanded = F_col.expand(-1, -1, self.B, self.B)
        F_fuse = torch.cat([F_row_expanded, F_col_expanded], dim=1)

        delta_L = self.fuse_head(F_fuse).squeeze()

        raw_params = self.gap_fc(F_fuse).squeeze()  # <-- 修改此处：包含 Row + Col 完整信息

        alpha_L = torch.sigmoid(raw_params[0])
        tau_S = F.softplus(raw_params[1])

        return delta_L, alpha_L, tau_S


# =====================================================================
# 3. 深度展开网络架构 (Deep Unfolding Network)
# =====================================================================
class ModelDrivenUnfoldingHSISel(nn.Module):
    def __init__(self, num_bands: int, num_stages: int = 6, mu: float = 1.0, sigma: float = 1.0):
        super().__init__()
        self.num_bands = num_bands
        self.num_stages = num_stages
        self.mu = mu
        self.sigma = sigma

        self.stages = nn.ModuleList([
            SpectralRowColFusionLNet(num_bands=num_bands) for _ in range(num_stages)
        ])

    def _off_diag_zero(self, M: torch.Tensor) -> torch.Tensor:
        return M - torch.diag(torch.diag(M))

    def init_states(self, X: torch.Tensor):
        XT = X.t()
        dist_matrix = torch.cdist(XT, XT, p=2) ** 2
        A_tilde_0 = torch.exp(-dist_matrix / (self.sigma ** 2))
        A_0 = self._off_diag_zero(A_tilde_0)

        L_0 = A_0.clone()
        S_0 = torch.zeros_like(A_0)
        Y_hat_0 = torch.zeros_like(A_0)

        return A_0, L_0, S_0, Y_hat_0

    def forward(self, X: torch.Tensor):
        N, B = X.shape

        XTX = torch.matmul(X.t(), X)
        I = torch.eye(B, device=X.device)
        M_inv = torch.linalg.inv(XTX + self.mu * I)

        A_k, L_k, S_k, Y_hat_k = self.init_states(X)
        A_history, L_history, S_history = [], [], []

        for k in range(self.num_stages):
            stage_module = self.stages[k]

            target_term = XTX + self.mu * (L_k + S_k - Y_hat_k)
            A_tilde_k = torch.matmul(M_inv, target_term)
            A_k = self._off_diag_zero(A_tilde_k)

            R_A_k = A_k - S_k + Y_hat_k
            R_L_k = L_k
            delta_L_k, alpha_L_k, tau_S_k = stage_module(R_A_k, R_L_k)
            L_k = L_k + alpha_L_k * delta_L_k

            R_S_k = A_k - L_k + Y_hat_k
            S_k = soft_shrinkage(R_S_k, tau_S_k)

            Y_hat_k = Y_hat_k + (A_k - L_k - S_k)

            A_history.append(A_k)
            L_history.append(L_k)
            S_history.append(S_k)

        C_star = L_history[-1]
        return A_history, L_history, S_history, C_star


# =====================================================================
# 4. 无监督损失函数 (加入 S 的 L1 稀疏正则项)
# =====================================================================
class UnsupervisedUnfoldingLoss(nn.Module):
    def __init__(self, num_stages: int = 6, eta: float = 0.8, alpha: float = 0.1, beta: float = 1e-3):
        super().__init__()
        self.num_stages = num_stages
        self.alpha = alpha
        self.beta = beta
        weights = [eta ** (num_stages - (k + 1)) for k in range(num_stages)]
        self.register_buffer("weights", torch.tensor(weights))

    def forward(self, X: torch.Tensor, A_history: list, L_history: list, S_history: list):
        loss_data = 0.0
        loss_cons = 0.0
        loss_sparse = 0.0

        for k in range(self.num_stages):
            A_k, L_k, S_k = A_history[k], L_history[k], S_history[k]
            w_k = self.weights[k]

            X_recon = torch.matmul(X, A_k)
            l_data_k = 0.5 * torch.mean((X - X_recon) ** 2)
            l_cons_k = torch.mean((A_k - L_k - S_k) ** 2)
            l_sparse_k = torch.mean(torch.abs(S_k))

            loss_data += w_k * l_data_k
            loss_cons += w_k * l_cons_k
            loss_sparse += w_k * l_sparse_k

        total_loss = loss_data + self.alpha * loss_cons + self.beta * loss_sparse
        return total_loss, loss_data, loss_cons, loss_sparse


# =====================================================================
# 6. 主程序运行逻辑 (支持多随机种子多次运行)
# =====================================================================
if __name__ == "__main__":
    # 指定的 5 个随机种子
    seeds = [2022, 2023, 2024, 2025, 2026]

    base_output_dir = "./results_ip"
    os.makedirs(base_output_dir, exist_ok=True)

    mat_path = "data/Indian_pines_corrected.mat"
    if not os.path.exists(mat_path):
        raise FileNotFoundError(f"文件未找到: {mat_path}，请检查路径！")

    print(f"正在加载 Indian Pines 数据集: {mat_path}")
    raw_data = sio.loadmat(mat_path)["indian_pines_corrected"].astype(np.float32)

    H, W, B = raw_data.shape
    N = H * W
    X_flat = raw_data.reshape(N, B)

    global_min, global_max = X_flat.min(), X_flat.max()
    X_norm = (X_flat - global_min) / (global_max - global_min + 1e-8)

    device = torch.device("cuda:4" if torch.cuda.is_available() else "cpu")

    # ------------------ 通用超参数 ------------------
    model_name = 'test1'
    num_stages = 6
    num_epochs = 3000
    lr = 1e-3
    mu_param = 1.0
    sigma_param = 1.0
    alpha_cons = 0.1
    beta_sparse = 1e-3
    target_k_list = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50]

    # 汇总各种子挑选结果的文件路径
    all_seeds_summary_txt = os.path.join(base_output_dir, f"summary_selected_bands_{model_name}.txt")

    with open(all_seeds_summary_txt, "w", encoding="utf-8") as summary_file:
        summary_file.write("=====================================================\n")
        summary_file.write("           5-Seeds Band Selection Summary            \n")
        summary_file.write("=====================================================\n\n")

    # 外层循环：遍历 5 个指定的随机种子
    for run_idx, seed in enumerate(seeds, start=1):
        print(f"\n=================================================================")
        print(f" >>> [Run {run_idx}/5] 开始使用随机种子 Seed = {seed} 运行模型 <<<")
        print(f"=================================================================")

        # 1. 严格设置当前 Run 的全局种子
        set_seed(seed)
        # 2. 为当前种子建立独立的存放结果子目录
        seed_output_dir = os.path.join(base_output_dir, f"seed_{seed}")
        os.makedirs(seed_output_dir, exist_ok=True)

        X = torch.from_numpy(X_norm).to(device)

        # 3. 初始化模型、损失函数与优化器
        model = ModelDrivenUnfoldingHSISel(
            num_bands=B, num_stages=num_stages, mu=mu_param, sigma=sigma_param
        ).to(device)

        criterion = UnsupervisedUnfoldingLoss(
            num_stages=num_stages, alpha=alpha_cons, beta=beta_sparse
        ).to(device)

        optimizer = torch.optim.Adam(model.parameters(), lr=lr)

        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=num_epochs, eta_min=1e-5
        )

        best_loss = float("inf")
        best_model_path = os.path.join(seed_output_dir, f"best_model_{model_name}.pth")

        # --- [新增 1] 初始化损失函数记录列表 ---
        loss_history = {
            "total": [],
            "data": [],
            "cons": [],
            "sparse": []
        }

        # 4. 训练过程
        model.train()
        for epoch in range(1, num_epochs + 1):
            optimizer.zero_grad()

            A_hist, L_hist, S_hist, C_star = model(X)
            loss, l_data, l_cons, l_sparse = criterion(X, A_hist, L_hist, S_hist)

            loss.backward()
            optimizer.step()
            scheduler.step()

            current_loss = loss.item()

            # --- [新增 2] 收集各项 Loss 数值 ---
            loss_history["total"].append(current_loss)
            loss_history["data"].append(l_data.item())
            loss_history["cons"].append(l_cons.item())
            loss_history["sparse"].append(l_sparse.item())

            if current_loss < best_loss:
                best_loss = current_loss
                torch.save(model.state_dict(), best_model_path)

            if epoch % 100 == 0 or epoch == 1:  # 调整日志打印频率
                current_lr = optimizer.param_groups[0]['lr']
                print(
                    f"Seed {seed} | Epoch [{epoch:04d}/{num_epochs:04d}] | LR: {current_lr:.6f} | "
                    f"Total Loss: {current_loss:.4f} (Best: {best_loss:.4f}) | "
                    f"Data: {l_data.item():.4f} | Cons: {l_cons.item():.4f} | Sparse: {l_sparse.item():.4f}"
                )

        print(f"\n[Seed {seed}] 训练完成！最小 Loss: {best_loss:.6f}。开始保存结果并导出波段...")

        # --- [新增 3] 绘制并保存 Loss 曲线图 ---
        plt.figure(figsize=(10, 6))
        epochs_range = range(1, num_epochs + 1)
        plt.plot(epochs_range, loss_history["total"], label="Total Loss", linewidth=2, color="blue")
        plt.plot(epochs_range, loss_history["data"], label="Data Loss", linestyle="--", color="orange")
        plt.plot(epochs_range, loss_history["cons"], label="Consistency Loss", linestyle="--", color="green")
        plt.plot(epochs_range, loss_history["sparse"], label="Sparsity Loss", linestyle="--", color="red")

        plt.title(f"Loss Curve (Seed {seed} - {model_name})", fontsize=14)
        plt.xlabel("Epochs", fontsize=12)
        plt.ylabel("Loss Value", fontsize=12)
        plt.yscale("log")  # 使用对数坐标轴，便于清晰观察收敛细节（如果数值跨度较大）
        plt.grid(True, which="both", linestyle=":", alpha=0.6)
        plt.legend(fontsize=11)
        plt.tight_layout()

        loss_fig_path = os.path.join(seed_output_dir, f"loss_curve_{model_name}.png")
        plt.savefig(loss_fig_path, dpi=300)
        plt.close()

        # 可选：保存 loss 数据为 .npy 文件，便于后续自定义绘图
        np.save(os.path.join(seed_output_dir, f"loss_history_{model_name}.npy"), loss_history)

        # 5. 模型推断与特性诊断分析
        model.eval()
        with torch.no_grad():
            A_hist, L_hist, S_hist, C_star = model(X)

        analyze_and_plot_unfolding(A_hist, L_hist, S_hist, save_dir=seed_output_dir, seed_tag=f"model_{model_name}")

        # 保存 C_star 矩阵
        C_matrix_np = C_star.detach().cpu().numpy()
        mat_save_path = os.path.join(seed_output_dir, f"C_star_{model_name}.mat")
        sio.savemat(mat_save_path, {"C_star": C_matrix_np})

        # 绘制特征热力图
        plt.figure(figsize=(7, 6))
        plt.imshow(np.abs(C_matrix_np), cmap="viridis")
        plt.colorbar(label="Affinity Weight")
        plt.title(f"Learned Band Structure Matrix $C^*$ (Seed {model_name})")
        plt.xlabel("Band Index")
        plt.ylabel("Band Index")
        plt.tight_layout()
        save_fig_path = os.path.join(seed_output_dir, f"band_affinity_{model_name}.png")
        plt.savefig(save_fig_path, dpi=300)
        plt.close()

        # 6. 导出并记录当前种子选出的波段
        single_seed_txt_path = os.path.join(seed_output_dir, f"selected_bands_{model_name}.txt")

        with open(single_seed_txt_path, "w", encoding="utf-8") as f_single, \
                open(all_seeds_summary_txt, "a", encoding="utf-8") as f_summary:

            f_summary.write(f"#################### SEED {seed} ####################\n")

            for target_k in target_k_list:
                selected_bands = select_bands_via_spectral_clustering(
                    C_star, num_select_bands=target_k, seed=seed
                )
                bands_str = ", ".join(map(str, selected_bands))

                # 写入单次 seed 的文本文件
                f_single.write(f"=== Select {target_k} Bands ===\n")
                f_single.write(f"{bands_str}\n\n")

                # 追加写入总汇总 txt 文件
                f_summary.write(f"[Target K = {target_k:02d}]: {bands_str}\n")

            f_summary.write("\n\n")

        print(f"[Seed {seed}] 单次运行完成，结果保存在目录: {seed_output_dir}")

    print("\n=================================================================")
    print(f"🎉 5 次种子测试全部运行完毕！汇总结果已写入: {all_seeds_summary_txt}")
    print("=================================================================")