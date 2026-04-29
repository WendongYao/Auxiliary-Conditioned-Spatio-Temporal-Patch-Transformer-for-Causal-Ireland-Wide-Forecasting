import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader, random_split
from tqdm import tqdm
import os
from skimage.transform import resize
from scipy.interpolate import griddata
import matplotlib.pyplot as plt
import gc

# --- 准备工作 ---
if torch.cuda.is_available():
    torch.cuda.empty_cache()
    gc.collect()

# --- 配置 ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {device}")

# 数据参数 (与 Transformer 实验完全相同)
CSV_FILENAME = 'EGMS_L3_E32N34_100km_U_2018_2022_1.csv'
PROCESSED_DATA_PREFIX = 'processed_multi_channel_transformer'  # 继续使用已有的多通道数据缓存
TARGET_SIZE = (64, 64)
INPUT_LEN = 10
OUTPUT_LEN = 10
INPUT_CHANNELS = 1 + 3 + 2

# ConvLSTM 模型与训练参数
HIDDEN_DIM = 128  # 增加容量以处理多通道特征
NUM_LAYERS = 3  # 使用更深的网络
BATCH_SIZE = 16
NUM_EPOCHS = 5000
LEARNING_RATE = 1e-4
EARLY_STOP_PATIENCE = 30
WEIGHT_DECAY = 1e-5

# ===================================================================
# 1. 数据预处理 (与 Transformer 实验完全相同)
# ===================================================================
print("开始多通道数据预处理...")
disp_path = f"{PROCESSED_DATA_PREFIX}_disp.npy"
static_path = f"{PROCESSED_DATA_PREFIX}_static.npy"
time_path = f"{PROCESSED_DATA_PREFIX}_time.npy"

if not (os.path.exists(disp_path) and os.path.exists(static_path) and os.path.exists(time_path)):
    raise FileNotFoundError("未找到已处理的多通道数据缓存，请先运行Transformer版本的代码生成缓存。")

print("发现已处理的多通道数据，直接加载。")
maps_disp_resized = np.load(disp_path)
maps_static_resized = np.load(static_path)
features_time = np.load(time_path)

disp_mu = maps_disp_resized.mean();
disp_sigma = maps_disp_resized.std()
static_mu = maps_static_resized.mean(axis=(1, 2), keepdims=True);
static_sigma = maps_static_resized.std(axis=(1, 2), keepdims=True)
normalized_disp_maps = (maps_disp_resized - disp_mu) / disp_sigma
normalized_static_maps = (maps_static_resized - static_mu) / (static_sigma + 1e-6)


def create_multichannel_sequences(disp_data, static_data, time_data, input_len, output_len):
    xs, ys = [], []
    num_timesteps = disp_data.shape[0]
    static_data_expanded = np.tile(static_data[:, np.newaxis, :, :], (1, num_timesteps, 1, 1))
    time_data_expanded = np.tile(time_data.T[:, :, np.newaxis, np.newaxis], (1, 1, TARGET_SIZE[0], TARGET_SIZE[1]))
    disp_data_expanded = disp_data[np.newaxis, :, :, :]
    all_features = np.concatenate([disp_data_expanded, static_data_expanded, time_data_expanded], axis=0)
    all_features = all_features.transpose(1, 0, 2, 3)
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
# 2. 定义【多通道 ConvLSTM】模型
# ===================================================================

class ConvLSTMCell(nn.Module):
    def __init__(self, input_dim, hidden_dim, kernel_size, bias):
        super(ConvLSTMCell, self).__init__()
        self.hidden_dim = hidden_dim
        self.conv = nn.Conv2d(in_channels=input_dim + hidden_dim, out_channels=4 * hidden_dim, kernel_size=kernel_size,
                              padding=(kernel_size[0] // 2, kernel_size[1] // 2), bias=bias)

    def forward(self, input_tensor, cur_state):
        h_cur, c_cur = cur_state;
        combined = torch.cat([input_tensor, h_cur], dim=1);
        combined_conv = self.conv(combined)
        cc_i, cc_f, cc_o, cc_g = torch.split(combined_conv, self.hidden_dim, dim=1)
        i = torch.sigmoid(cc_i);
        f = torch.sigmoid(cc_f);
        o = torch.sigmoid(cc_o);
        g = torch.tanh(cc_g)
        c_next = f * c_cur + i * g;
        h_next = o * torch.tanh(c_next)
        return h_next, c_next

    def init_hidden(self, batch_size, image_size, device):
        height, width = image_size
        return (torch.zeros(batch_size, self.hidden_dim, height, width, device=device),
                torch.zeros(batch_size, self.hidden_dim, height, width, device=device))


class Seq2SeqConvLSTM(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim, kernel_size, num_layers, output_len):
        super(Seq2SeqConvLSTM, self).__init__()
        self.output_len = output_len
        self.num_layers = num_layers
        self.hidden_dim = hidden_dim

        # 增加一个初始的1x1卷积来调整通道数，如果需要的话
        self.initial_conv = nn.Conv2d(input_dim, hidden_dim, kernel_size=1)

        self.encoder_cells = nn.ModuleList()
        for i in range(num_layers):
            self.encoder_cells.append(
                ConvLSTMCell(input_dim=hidden_dim, hidden_dim=hidden_dim, kernel_size=kernel_size, bias=True))

        self.decoder_cells = nn.ModuleList()
        for i in range(num_layers):
            self.decoder_cells.append(
                ConvLSTMCell(input_dim=hidden_dim, hidden_dim=hidden_dim, kernel_size=kernel_size, bias=True))

        self.final_conv = nn.Conv2d(hidden_dim, output_dim, kernel_size=1)

    def forward(self, x):
        b, _, _, h, w = x.shape
        device = x.device

        # 初始化隐藏状态
        hidden_states = [cell.init_hidden(b, (h, w), device) for cell in self.encoder_cells]

        # --- 编码器 ---
        for t in range(x.size(1)):
            input_tensor = x[:, t, :, :, :]
            input_tensor = self.initial_conv(input_tensor)  # 首先调整通道
            for layer_idx in range(self.num_layers):
                h_cur, c_cur = hidden_states[layer_idx]
                h_next, c_next = self.encoder_cells[layer_idx](input_tensor, (h_cur, c_cur))
                hidden_states[layer_idx] = (h_next, c_next)
                input_tensor = h_next  # 上一层的输出是下一层的输入

        # --- 解码器 ---
        decoder_input = torch.zeros(b, self.hidden_dim, h, w, device=device)
        outputs = []
        for _ in range(self.output_len):
            input_tensor = decoder_input
            for layer_idx in range(self.num_layers):
                h_cur, c_cur = hidden_states[layer_idx]
                h_next, c_next = self.decoder_cells[layer_idx](input_tensor, (h_cur, c_cur))
                hidden_states[layer_idx] = (h_next, c_next)
                input_tensor = h_next

            pred_frame = self.final_conv(input_tensor)
            outputs.append(pred_frame)
            # 在解码阶段不使用teacher forcing，但需要一个占位符输入
            # 为了保持维度一致，我们不直接用pred_frame作为下一个输入，而是继续用0
            # 也可以选择将pred_frame通过一个卷积映射回hidden_dim，但用0更简单

        return torch.stack(outputs, dim=1)


# 实例化模型
model = Seq2SeqConvLSTM(
    input_dim=INPUT_CHANNELS,
    output_dim=1,
    hidden_dim=HIDDEN_DIM,
    kernel_size=(3, 3),
    num_layers=NUM_LAYERS,
    output_len=OUTPUT_LEN
).to(device)
print("--- ConvLSTM (Baseline) Model ---")
print(f"模型拥有 {sum(p.numel() for p in model.parameters() if p.requires_grad):,} 个可训练参数。")

# ===============================
# 3. 训练模型
# ===============================
criterion = nn.SmoothL1Loss()
optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=10, factor=0.5, verbose=True)
best_val_loss = float('inf');
epochs_no_improve = 0
for epoch in range(NUM_EPOCHS):
    model.train();
    train_loss = 0
    pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{NUM_EPOCHS} (Train)")
    for batch_X, batch_y in pbar:
        batch_X, batch_y = batch_X.to(device), batch_y.to(device)
        optimizer.zero_grad();
        output = model(batch_X);
        loss = criterion(output, batch_y)
        loss.backward();
        optimizer.step();
        train_loss += loss.item();
        pbar.set_postfix(loss=f"{loss.item():.6f}")
    avg_train_loss = train_loss / len(train_loader)
    model.eval();
    val_loss = 0
    with torch.no_grad():
        for batch_X, batch_y in val_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device);
            output = model(batch_X)
            val_loss += criterion(output, batch_y).item()
    avg_val_loss = val_loss / len(val_loader)
    print(f"Epoch {epoch + 1} | Train Loss: {avg_train_loss:.6f} | Val Loss: {avg_val_loss:.6f}")
    scheduler.step(avg_val_loss)
    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss;
        epochs_no_improve = 0
        torch.save(model.state_dict(), 'best_convlstm_multichannel_model.pth');
        print(f"Val loss decreased to {avg_val_loss:.6f}. Saving model.")
    else:
        epochs_no_improve += 1
    if epochs_no_improve >= EARLY_STOP_PATIENCE:
        print(f"Val loss did not improve for {EARLY_STOP_PATIENCE} epochs. Early stopping.");
        break

# ===============================
# 4. 评估和可视化
# ===============================
print("\n加载性能最佳的ConvLSTM模型进行评估...")
model.load_state_dict(torch.load('best_convlstm_multichannel_model.pth'))
model.eval()
X_val_sample, y_val_sample = next(iter(val_loader));
X_val_sample = X_val_sample.to(device)
with torch.no_grad(): pred_sequence_normalized = model(X_val_sample)

pred_maps_np = (pred_sequence_normalized[0].cpu().numpy() * disp_sigma + disp_mu).squeeze(1)
target_maps_np = (y_val_sample[0].cpu().numpy() * disp_sigma + disp_mu).squeeze(1)

pred_flat = pred_maps_np.reshape(OUTPUT_LEN, -1);
true_flat = target_maps_np.reshape(OUTPUT_LEN, -1)
nodes_to_plot = [500, 1000, 1500, 2000, 2500, 3000]
plt.figure(figsize=(15, 8));
plt.suptitle('单个节点预测 vs. 真实值 (多通道 ConvLSTM)', fontsize=16)
for idx, node in enumerate(nodes_to_plot):
    plt.subplot(2, 3, idx + 1);
    plt.plot(range(1, OUTPUT_LEN + 1), true_flat[:, node], 'o-', label='真实值')
    plt.plot(range(1, OUTPUT_LEN + 1), pred_flat[:, node], 'x--', label='预测值');
    plt.title(f"节点 {node}")
    plt.xlabel("预测步长");
    plt.ylabel("位移 (mm)");
    plt.grid(True, linestyle='--', alpha=0.6);
    plt.legend()
plt.tight_layout(rect=[0, 0, 1, 0.96]);
plt.savefig("node_timeseries_forecast_convlstm_multichannel.png", dpi=150)
print("单节点时序预测图已保存到 'node_timeseries_forecast_convlstm_multichannel.png'");
plt.show();
print("流程完成。")

print("\n--- ConvLSTM 模型量化评估 ---")
all_mses, all_rmses, all_r2s = [], [], []
for i in range(OUTPUT_LEN):
    pred_map = pred_maps_np[i, :, :]
    target_map = target_maps_np[i, :, :]
    mse = np.mean((pred_map - target_map) ** 2)
    rmse = np.sqrt(mse)
    ss_res = np.sum((target_map - pred_map) ** 2)
    ss_tot = np.sum((target_map - np.mean(target_map)) ** 2)
    r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
    all_mses.append(mse);
    all_rmses.append(rmse);
    all_r2s.append(r2)

print("=" * 25);
print("  所有时间步的平均指标");
print("=" * 25)
print(f"  平均 MSE:  {np.mean(all_mses):.4f}")
print(f"  平均 RMSE: {np.mean(all_rmses):.4f}")
print(f"  平均 R^2:   {np.mean(all_r2s):.4f}");
print("=" * 25)