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

# CNN-LSTM 模型与训练参数
HIDDEN_DIM = 512  # CNN-LSTM 的隐藏维度
CNN_FEATURE_DIM = 256 * 8 * 8  # CNN输出的特征维度
BATCH_SIZE = 16
NUM_EPOCHS = 50000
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
# 2. 定义【多通道 CNN-LSTM】模型
# ===================================================================

class EncoderCNN(nn.Module):
    """编码器：使用CNN从多通道图像序列中提取特征"""

    def __init__(self, input_channels, feature_dim):
        super(EncoderCNN, self).__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(input_channels, 64, kernel_size=3, stride=2, padding=1),  # 64 -> 32
            nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),  # 32 -> 16
            nn.BatchNorm2d(128), nn.ReLU(),
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1),  # 16 -> 8
            nn.BatchNorm2d(256), nn.ReLU(),
        )
        self.lstm = nn.LSTM(input_size=feature_dim, hidden_size=HIDDEN_DIM, num_layers=2, batch_first=True, dropout=0.2)

    def forward(self, x):
        b, t, c, h, w = x.shape
        x_reshaped = x.view(b * t, c, h, w)
        cnn_features = self.cnn(x_reshaped)
        cnn_features_reshaped = cnn_features.view(b, t, -1)
        _, (hidden, cell) = self.lstm(cnn_features_reshaped)
        return hidden, cell


class DecoderDeconv(nn.Module):
    """解码器：使用LSTM和反卷积生成图像序列"""

    def __init__(self, output_channels, hidden_dim):
        super(DecoderDeconv, self).__init__()
        self.lstm = nn.LSTM(input_size=hidden_dim, hidden_size=hidden_dim, num_layers=2, batch_first=True, dropout=0.2)

        # 从隐藏状态向量重塑为初始特征图
        self.fc = nn.Linear(hidden_dim, CNN_FEATURE_DIM)

        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(256, 128, kernel_size=3, stride=2, padding=1, output_padding=1),  # 8 -> 16
            nn.BatchNorm2d(128), nn.ReLU(),
            nn.ConvTranspose2d(128, 64, kernel_size=3, stride=2, padding=1, output_padding=1),  # 16 -> 32
            nn.BatchNorm2d(64), nn.ReLU(),
            nn.ConvTranspose2d(64, output_channels, kernel_size=3, stride=2, padding=1, output_padding=1),  # 32 -> 64
        )

    def forward(self, hidden_state, cell_state, output_len):
        b = hidden_state.size(1)
        # 解码器的输入是0，所有信息来自隐藏状态
        decoder_input = torch.zeros(b, output_len, HIDDEN_DIM).to(hidden_state.device)
        lstm_out, _ = self.lstm(decoder_input, (hidden_state, cell_state))

        outputs = []
        for t in range(output_len):
            lstm_t_out = lstm_out[:, t, :]
            fc_out = self.fc(lstm_t_out)
            deconv_input = fc_out.view(b, 256, 8, 8)
            output_map = self.deconv(deconv_input)
            outputs.append(output_map)

        return torch.stack(outputs, dim=1)


class Seq2SeqCNNLSTM(nn.Module):
    """组合编码器和解码器"""

    def __init__(self, encoder, decoder, output_len):
        super(Seq2SeqCNNLSTM, self).__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.output_len = output_len

    def forward(self, x):
        hidden, cell = self.encoder(x)
        outputs = self.decoder(hidden, cell, self.output_len)
        return outputs


# 实例化模型
encoder = EncoderCNN(input_channels=INPUT_CHANNELS, feature_dim=CNN_FEATURE_DIM).to(device)
decoder = DecoderDeconv(output_channels=1, hidden_dim=HIDDEN_DIM).to(device)
model = Seq2SeqCNNLSTM(encoder, decoder, OUTPUT_LEN).to(device)
print("--- CNN-LSTM (Baseline) Model ---")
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
        torch.save(model.state_dict(), 'best_cnnlstm_multichannel_model.pth');
        print(f"Val loss decreased to {avg_val_loss:.6f}. Saving model.")
    else:
        epochs_no_improve += 1
    if epochs_no_improve >= EARLY_STOP_PATIENCE:
        print(f"Val loss did not improve for {EARLY_STOP_PATIENCE} epochs. Early stopping.");
        break

# ===============================
# 4. 评估和可视化
# ===============================
print("\n加载性能最佳的CNN-LSTM模型进行评估...")
model.load_state_dict(torch.load('best_cnnlstm_multichannel_model.pth'))
model.eval()
X_val_sample, y_val_sample = next(iter(val_loader));
X_val_sample = X_val_sample.to(device)
with torch.no_grad(): pred_sequence_normalized = model(X_val_sample)

# 反标准化
pred_maps_np = (pred_sequence_normalized[0].cpu().numpy() * disp_sigma + disp_mu).squeeze(1)
target_maps_np = (y_val_sample[0].cpu().numpy() * disp_sigma + disp_mu).squeeze(1)

# 可视化
pred_flat = pred_maps_np.reshape(OUTPUT_LEN, -1);
true_flat = target_maps_np.reshape(OUTPUT_LEN, -1)
nodes_to_plot = [500, 1000, 1500, 2000, 2500, 3000]
plt.figure(figsize=(15, 8));
plt.suptitle('单个节点预测 vs. 真实值 (多通道 CNN-LSTM)', fontsize=16)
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
plt.savefig("node_timeseries_forecast_cnnlstm_multichannel.png", dpi=150)
print("单节点时序预测图已保存到 'node_timeseries_forecast_cnnlstm_multichannel.png'");
plt.show();
print("流程完成。")

# --- 增加量化指标评估 ---
print("\n--- CNN-LSTM 模型量化评估 ---")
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