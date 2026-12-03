import re
import numpy as np
import scipy.io as sio
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, recall_score, cohen_kappa_score
'''数据集地址，保存地址，数据集比例'''

def load_multi_seed_bands_from_txt(txt_path):
    """
    解析包含多个 SEED 的波段选择 txt 文件
    返回结构: { seed_1: { k1: [bands...], k2: [bands...] }, ... }
    """
    seed_band_dict = {}
    current_seed = None

    with open(txt_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            # 匹配 SEED 行，例如：#################### SEED 2022 ####################
            seed_match = re.search(r'SEED\s+(\d+)', line)
            if seed_match:
                current_seed = int(seed_match.group(1))
                if current_seed not in seed_band_dict:
                    seed_band_dict[current_seed] = {}
                continue

            # 匹配波段选择行，例如：[Target K = 05]: 53, 116, 126, 133, 165
            band_match = re.search(r'\[Target K =\s*(\d+)\]:\s*(.*)', line)
            if band_match and current_seed is not None:
                k_num = int(band_match.group(1))
                bands_str = band_match.group(2)
                bands = [int(x.strip()) for x in bands_str.split(',') if x.strip()]
                seed_band_dict[current_seed][k_num] = bands

    return seed_band_dict


# 1. 加载数据
# data = sio.loadmat('data/Indian_pines_corrected.mat')['indian_pines_corrected']
# label = sio.loadmat('data/Indian_pines_gt.mat')['indian_pines_gt']
# data = sio.loadmat('data/PaviaU.mat')['paviaU']
# label = sio.loadmat('data/PaviaU_gt.mat')['paviaU_gt']
data = sio.loadmat('data/yr_s.mat')['data']
label = sio.loadmat('data/yr_s_label.mat')['label']

# 2. 数据形状变换与背景剔除
height, width, bands = data.shape
X = data.reshape(-1, bands)
y = label.reshape(-1)

# 过滤掉背景类别（label 为 0 的像素）
valid_idx = np.where(y > 0)[0]
X_valid = X[valid_idx]
y_valid = y[valid_idx]

# 固定数据集划分的随机种子
data_split_seed = 47

# 3. 划分训练集与测试集（固定划分为 10% 训练，90% 测试）
X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X_valid, y_valid, test_size=0.99, random_state=data_split_seed, stratify=y_valid
)

# 4. 读取波段选择文本文件
bands_txt_path = '/home/ubuntu/214DataA/why/bs_ours_214/results_yr/summary_selected_bands_test1.txt'  # 请替换为您存储波段 txt 的实际路径
seed_band_dict = load_multi_seed_bands_from_txt(bands_txt_path)

output_file = './cls_result/svm_yt_new.txt'

# 获取所有包含的 K 值（从小到大排序）
all_k_values = set()
for seed, k_dict in seed_band_dict.items():
    all_k_values.update(k_dict.keys())
sorted_k_values = sorted(list(all_k_values))

# 存储不同 K 下的多 Seed 评估指标结果
# 结构: { k: {'oa': [...], 'aa': [...], 'kappa': [...]} }
metrics_summary = {k: {'oa': [], 'aa': [], 'kappa': []} for k in sorted_k_values}

# 打开输出文件并依次评估
with open(output_file, 'w', encoding='utf-8') as f:
    header = "==================== 多 Seed 波段选择 SVM 分类评估结果 ====================\n"
    print(header, end='')
    f.write(header)

    # 1. 逐个 Seed 进行实验并记录单次指标
    for seed, k_dict in seed_band_dict.items():
        seed_header = f"\n--- Evaluating SEED {seed} ---\n"
        print(seed_header, end='')
        f.write(seed_header)

        for num_bands in sorted(k_dict.keys()):
            selected_bands = k_dict[num_bands]

            # 针对当前子集提取特征
            X_train_sub = X_train_raw[:, selected_bands]
            X_test_sub = X_test_raw[:, selected_bands]

            # 独立进行标准化拟合（防止数据泄漏）
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train_sub)
            X_test_scaled = scaler.transform(X_test_sub)

            # 构建并训练 SVM 分类器
            classifier = SVC(C=100, gamma='scale', kernel='rbf', random_state=data_split_seed)
            classifier.fit(X_train_scaled, y_train)

            # 预测与评估
            y_pred = classifier.predict(X_test_scaled)

            oa = accuracy_score(y_test, y_pred) * 100
            aa = np.mean(recall_score(y_test, y_pred, average=None)) * 100
            kappa = cohen_kappa_score(y_test, y_pred)

            # 保存指标用于后续计算均值和标准差
            metrics_summary[num_bands]['oa'].append(oa)
            metrics_summary[num_bands]['aa'].append(aa)
            metrics_summary[num_bands]['kappa'].append(kappa)

            run_info = (f"Bands: {num_bands:2d} | "
                        f"OA: {oa:.2f}% | "
                        f"AA: {aa:.2f}% | "
                        f"Kappa: {kappa:.4f}\n")

            print(run_info, end='')
            f.write(run_info)

    # 2. 计算并输出统计结果（均值 ± 标准差）
    summary_header = "\n==================== 总体统计结果 (Mean ± Std) ====================\n"
    print(summary_header, end='')
    f.write(summary_header)

    for num_bands in sorted_k_values:
        oa_list = metrics_summary[num_bands]['oa']
        aa_list = metrics_summary[num_bands]['aa']
        kappa_list = metrics_summary[num_bands]['kappa']

        if len(oa_list) == 0:
            continue

        oa_mean, oa_std = np.mean(oa_list), np.std(oa_list)
        aa_mean, aa_std = np.mean(aa_list), np.std(aa_list)
        kappa_mean, kappa_std = np.mean(kappa_list), np.std(kappa_list)

        summary_info = (f"Bands: {num_bands:2d} | "
                        f"OA: {oa_mean:.2f} ± {oa_std:.2f}% | "
                        f"AA: {aa_mean:.2f} ± {aa_std:.2f}% | "
                        f"Kappa: {kappa_mean:.4f} ± {kappa_std:.4f}\n")

        print(summary_info, end='')
        f.write(summary_info)

    footer = "=================================================================================\n"
    print(footer, end='')
    f.write(footer)

print(f"\n所有测试结果及均值标准差统计已成功保存至：{output_file}")