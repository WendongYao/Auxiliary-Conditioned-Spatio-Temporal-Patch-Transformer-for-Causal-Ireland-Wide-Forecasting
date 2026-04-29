# -*- coding: utf-8 -*-
"""
train_mm_stgcn.py

为高分辨率土地沉降预测任务，训练一个多模态时空图卷积网络 (Multi-Modal STGCN)。
该脚本旨在作为 MM-STT 模型的一个强有力的基线对比模型。

核心适配点:
1.  输入层适配: 能够处理 [B, T_in, C_in, H, W] 格式的多模态数据
    (位移、速度、加速度、季节性、时间编码)。
2.  模型内部: STGCN的图卷积和时间卷积被扩展以处理多维特征。
3.  输出层适配: 输出格式为 [B, T_out, 1, H, W]，与 MM-STT 保持一致，
    便于使用相同的损失函数和评估指标。
4.  训练流程: 采用与 MM-STT 完全相同的训练、验证和评估框架。
"""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader, random_split
from tqdm import tqdm
import os
from scipy.interpolate import griddata
import matplotlib.pyplot as plt
import gc

# --- 准备工作 ---
if torch.cuda.is_available():
    torch.cuda.empty_cache()
    gc.collect()

# ===================================================================
# 0. 配置 (与你的 MM-STT 脚本保持一致)
# ===================================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {device}")

# 数据参数
REGION_NAME = "E32N34"
CSV_FILENAME = 'EGMS_L3_E32N34_100km_U_2018_2022_1.csv'
PROCESSED_DATA_PREFIX = f'processed_{REGION_NAME}'
TARGET_SIZE = (64, 64)
INPUT_LEN = 10
OUTPUT_LEN = 10
INPUT_CHANNELS = 1 + 3 + 2  # 1(disp) + 3(static_phys) + 2(time_cyc)

# STGCN 模型超参数
STGCN_BLOCK1_CHANNELS = 64
STGCN_BLOCK2_CHANNELS = 16

# 训练参数
BATCH_SIZE = 16
NUM_EPOCHS = 5000
LEARNING_RATE = 1e-3  # STGCN 通常对较高的学习率更鲁棒，可以从1e-3开始尝试
EARLY_STOP_PATIENCE = 30
WEIGHT_DECAY = 1e-5

# ===================================================================
# 1. 数据预处理 (与你的 MM-STT 脚本完全相同)
# ===================================================================
print("开始多通道数据预处理...")
disp_path = f"{PROCESSED_DATA_PREFIX}_disp.npy"
static_path = f"{PROCESSED_DATA_PREFIX}_static.npy"
time_path = f"{PROCESSED_DATA_PREFIX}_time.npy"

if os.path.exists(disp_path) and os.path.exists(static_path) and os.path.exists(time_path):
    print("发现已处理的多通道数据，直接加载。")
    maps_disp_resized = np.load(disp_path)
    maps_static_resized = np.load(static_path)
    features_time = np.load(time_path)
else:
    print("未发现缓存，开始从CSV生成多通道数据...")
    data = pd.read_csv(CSV_FILENAME)
    easting = data['easting'].values;
    northing = data['northing'].values
    points = np.column_stack((easting, northing))
    static_features = data[['mean_velocity', 'acceleration', 'seasonality']].values
    grid_x, grid_y = np.mgrid[easting.min():easting.max():complex(0, TARGET_SIZE[0]),
                     northing.min():northing.max():complex(0, TARGET_SIZE[1])]
    maps_static = [np.nan_to_num(griddata(points, static_features[:, i], (grid_x, grid_y), method='linear')) for i in
                   range(static_features.shape[1])]
    maps_static_resized = np.stack(maps_static, axis=0).astype(np.float32)
    disp_cols = data.columns[11:]
    all_disp_data = data[disp_cols].values
    maps_disp = [np.nan_to_num(griddata(points, all_disp_data[:, i], (grid_x, grid_y), method='linear')) for i in
                 tqdm(range(all_disp_data.shape[1]), desc="插值位移")]
    maps_disp_resized = np.stack(maps_disp, axis=0).astype(np.float32)
    dates = pd.to_datetime(disp_cols, format='%Y%m%d')
    day_of_year = dates.dayofyear.values
    day_sin = np.sin(2 * np.pi * day_of_year / 365.25);
    day_cos = np.cos(2 * np.pi * day_of_year / 365.25)
    features_time = np.stack([day_sin, day_cos], axis=1).astype(np.float32)
    np.save(disp_path, maps_disp_resized);
    np.save(static_path, maps_static_resized);
    np.save(time_path, features_time)

# --- 标准化 (与 MM-STT 一致) ---
disp_mu = maps_disp_resized.mean();
disp_sigma = maps_disp_resized.std()
static_mu = maps_static_resized.mean(axis=(1, 2), keepdims=True);
static_sigma = maps_static_resized.std(axis=(1, 2), keepdims=True)
normalized_disp_maps = (maps_disp_resized - disp_mu) / disp_sigma
normalized_static_maps = (maps_static_resized - static_mu) / (static_sigma + 1e-6)


# --- 构建序列 (与 MM-STT 一致) ---
def create_multichannel_sequences(disp_data, static_data, time_data, input_len, output_len):
    xs, ys = [], []
    num_timesteps = disp_data.shape[0]
    static_data_expanded = np.tile(static_data[:, np.newaxis, :, :], (1, num_timesteps, 1, 1))
    time_data_expanded = np.tile(time_data.T[:, :, np.newaxis, np.newaxis], (1, 1, TARGET_SIZE[0], TARGET_SIZE[1]))
    disp_data_expanded = disp_data[np.newaxis, :, :, :]
    all_features = np.concatenate([disp_data_expanded, static_data_expanded, time_data_expanded], axis=0)
    all_features = all_features.transpose(1, 0, 2, 3)  # -> [T, C, H, W]
    for i in range(len(all_features) - input_len - output_len + 1):
        xs.append(all_features[i:(i + input_len)])
        ys.append(all_features[(i + input_len):(i + input_len + output_len), 0:1, :, :])
    return np.array(xs), np.array(ys)


X, y = create_multichannel_sequences(normalized_disp_maps, normalized_static_maps, features_time, INPUT_LEN, OUTPUT_LEN)
dataset = TensorDataset(torch.from_numpy(X).float(), torch.from_numpy(y).float())
val_size = int(0.2 * len(dataset));
train_size = len(dataset) - val_size
train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
x_sample, y_sample = next(iter(train_loader))
print(f"输入形状 (X): {x_sample.shape}");
print(f"输出形状 (y): {y_sample.shape}")


# ===================================================================
# 2. 定义【修正后的多通道时空图卷积网络 (MM-STGCN)】模型
# ===================================================================

def get_normalized_adj(H, W):
    """为 HxW 网格构建归一化的邻接矩阵 A_hat = D^{-1/2}(A+I)D^{-1/2}"""
    print("构建并归一化邻接矩阵...")
    N = H * W
    A = np.zeros((N, N), dtype=np.float32)
    for r in range(H):
        for c in range(W):
            u = r * W + c
            # 连接8个邻居
            for dr in [-1, 0, 1]:
                for dc in [-1, 0, 1]:
                    if dr == 0 and dc == 0:
                        continue
                    rr, cc = r + dr, c + dc
                    if 0 <= rr < H and 0 <= cc < W:
                        v = rr * W + cc
                        A[u, v] = 1.0

    A_tilde = A + np.eye(N, dtype=np.float32)
    deg = A_tilde.sum(axis=1)
    D_inv_sqrt = np.power(deg, -0.5)
    D_inv_sqrt[np.isinf(D_inv_sqrt)] = 0.
    D_mat_inv_sqrt = np.diag(D_inv_sqrt)

    A_hat = D_mat_inv_sqrt @ A_tilde @ D_mat_inv_sqrt
    return torch.from_numpy(A_hat).float()


class TemporalConvUnit(nn.Module):
    """时域卷积单元: 1D 卷积 + GLU 激活"""

    def __init__(self, in_channels, out_channels, kernel_size=3):
        super().__init__()
        self.conv_in = nn.Conv2d(in_channels, out_channels, (1, kernel_size), padding=(0, (kernel_size - 1) // 2))
        self.conv_out = nn.Conv2d(in_channels, out_channels, (1, kernel_size), padding=(0, (kernel_size - 1) // 2))

    def forward(self, x):  # x: [B, C, N, T]
        # Gated Linear Unit (GLU)
        return self.conv_in(x).sigmoid() * self.conv_out(x)


class STConvBlock(nn.Module):
    """时空卷积块: 时域卷积 -> 图卷积 -> 时域卷积"""

    def __init__(self, in_channels, hidden_channels, out_channels, num_nodes, num_timesteps, A_hat):
        super().__init__()
        self.temporal1 = TemporalConvUnit(in_channels, hidden_channels)
        self.register_buffer('A_hat', A_hat)
        self.gcn_weight = nn.Parameter(torch.randn(hidden_channels, hidden_channels))
        self.temporal2 = TemporalConvUnit(hidden_channels, out_channels)

        self.residual_conv = nn.Conv2d(in_channels, out_channels,
                                       kernel_size=(1, 1)) if in_channels != out_channels else nn.Identity()
        self.ln = nn.LayerNorm([out_channels, num_nodes, num_timesteps])

    def forward(self, x):
        residual = self.residual_conv(x)

        x = self.temporal1(x)
        x_gcn = torch.einsum('bcnl,nm->bcml', x, self.A_hat)
        x_gcn = torch.einsum('cd,bdml->bcml', self.gcn_weight, x_gcn)
        x = self.temporal2(x_gcn.relu())

        return self.ln(x + residual)


class MultiModalSTGCN(nn.Module):
    """多模态时空图卷积网络"""

    def __init__(self, num_nodes, in_channels, out_channels_block1, out_channels_block2,
                 num_timesteps_input, num_timesteps_output, H, W, A_hat):
        super().__init__()
        self.H, self.W = H, W

        self.block1 = STConvBlock(in_channels, 64, out_channels_block1, num_nodes, num_timesteps_input, A_hat)
        self.block2 = STConvBlock(out_channels_block1, 64, out_channels_block2, num_nodes, num_timesteps_input, A_hat)

        # 【修正】这个全连接层现在将直接作用于展平的特征上
        self.output_fc = nn.Linear(out_channels_block2 * num_timesteps_input, num_timesteps_output)

    def forward(self, x):
        # 输入 x: [B, T_in, C_in, H, W]
        B, T_in, C_in, H, W = x.shape
        N = H * W

        # 1. 变形以匹配STGCN的 [B, C, N, T] 格式
        x = x.permute(0, 2, 3, 4, 1)  # -> [B, C_in, H, W, T_in]
        x = x.reshape(B, C_in, N, T_in)  # -> [B, C_in, N, T_in]

        # 2. 通过时空卷积块
        x = self.block1(x)
        x = self.block2(x)  # -> [B, C_block2, N, T_in]

        # 3. 输出层处理
        # 3.1 将每个节点的特征在时间和通道维度上展平
        x = x.permute(0, 2, 1, 3)  # -> [B, N, C_block2, T_in]
        x = x.reshape(B, N, -1)  # -> [B, N, C_block2 * T_in]

        # 3.2 使用FC层进行预测
        x = self.output_fc(x)  # -> [B, N, T_out]

        # 4. 变形为最终输出格式 [B, T_out, 1, H, W]
        x = x.permute(0, 2, 1)  # -> [B, T_out, N]
        x = x.view(B, OUTPUT_LEN, 1, H, W)

        return x


# ===================================================================
# 3. 实例化模型和训练准备
# ===================================================================

# 获取邻接矩阵
adj_matrix = get_normalized_adj(TARGET_SIZE[0], TARGET_SIZE[1]).to(device)
num_nodes = TARGET_SIZE[0] * TARGET_SIZE[1]

# 实例化模型
model = MultiModalSTGCN(
    num_nodes=num_nodes,
    in_channels=INPUT_CHANNELS,
    out_channels_block1=STGCN_BLOCK1_CHANNELS,
    out_channels_block2=STGCN_BLOCK2_CHANNELS,
    num_timesteps_input=INPUT_LEN,
    num_timesteps_output=OUTPUT_LEN,
    H=TARGET_SIZE[0],
    W=TARGET_SIZE[1],
    A_hat=adj_matrix
).to(device)

print(f"模型拥有 {sum(p.numel() for p in model.parameters() if p.requires_grad):,} 个可训练参数。")

# ===============================
# 4. 训练模型 ... (这部分及之后代码保持不变) ...
# ===============================
# 4. 训练模型 (与你的 MM-STT 脚本风格一致)
# ===============================
criterion = nn.SmoothL1Loss()  # 与 MM-STT 保持一致
optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=10, factor=0.5, verbose=True)

best_val_loss = float('inf')
epochs_no_improve = 0
for epoch in range(NUM_EPOCHS):
    model.train()
    train_loss = 0
    pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{NUM_EPOCHS} (Train)")
    for batch_X, batch_y in pbar:
        batch_X, batch_y = batch_X.to(device), batch_y.to(device)
        optimizer.zero_grad()
        output = model(batch_X)
        loss = criterion(output, batch_y)
        loss.backward()
        optimizer.step()
        train_loss += loss.item()
        pbar.set_postfix(loss=f"{loss.item():.6f}")

    avg_train_loss = train_loss / len(train_loader)

    model.eval()
    val_loss = 0
    with torch.no_grad():
        for batch_X, batch_y in val_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            output = model(batch_X)
            val_loss += criterion(output, batch_y).item()

    avg_val_loss = val_loss / len(val_loader)
    print(f"Epoch {epoch + 1} | Train Loss: {avg_train_loss:.6f} | Val Loss: {avg_val_loss:.6f}")

    scheduler.step(avg_val_loss)

    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        epochs_no_improve = 0
        torch.save(model.state_dict(), f'best_mm_stgcn_model_{REGION_NAME}.pth')
        print(f"Val loss decreased to {avg_val_loss:.6f}. Saving model.")
    else:
        epochs_no_improve += 1

    if epochs_no_improve >= EARLY_STOP_PATIENCE:
        print(f"Val loss did not improve for {EARLY_STOP_PATIENCE} epochs. Early stopping.")
        break

# ===============================
# 5. 评估和可视化 (与你的 MM-STT 脚本完全相同)
# ===============================
print("\n加载性能最佳的模型进行评估...")
model.load_state_dict(torch.load(f'best_mm_stgcn_model_{REGION_NAME}.pth'))
model.eval()

# 从验证集中取一个batch进行可视化
X_val_sample, y_val_sample = next(iter(val_loader))
X_val_sample = X_val_sample.to(device)

with torch.no_grad():
    pred_sequence_normalized = model(X_val_sample)

# 反标准化 (只对位移通道进行)
pred_maps_np = (pred_sequence_normalized[0].cpu().numpy() * disp_sigma + disp_mu).squeeze(1)
target_maps_np = (y_val_sample[0].cpu().numpy() * disp_sigma + disp_mu).squeeze(1)

# 可视化
pred_flat = pred_maps_np.reshape(OUTPUT_LEN, -1)
true_flat = target_maps_np.reshape(OUTPUT_LEN, -1)
nodes_to_plot = [500, 1000, 1500, 2000, 2500, 3000]

plt.figure(figsize=(15, 8))
plt.suptitle('Measurement point prediction vs. real value (Multi-Modal STGCN)', fontsize=16)

for idx, node in enumerate(nodes_to_plot):
    plt.subplot(2, 3, idx + 1)
    plt.plot(range(1, OUTPUT_LEN + 1), true_flat[:, node], 'o-', label='真实值')
    plt.plot(range(1, OUTPUT_LEN + 1), pred_flat[:, node], 'x--', label='预测值')
    plt.title(f"Node {node}")
    plt.xlabel("prediction step length")
    plt.ylabel("displacement (mm)")
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig(f"node_timeseries_forecast_mm_stgcn_{REGION_NAME}.png", dpi=150)
print(f"单节点时序预测图已保存到 'node_timeseries_forecast_mm_stgcn_{REGION_NAME}.png'")
plt.show()
print("流程完成。")