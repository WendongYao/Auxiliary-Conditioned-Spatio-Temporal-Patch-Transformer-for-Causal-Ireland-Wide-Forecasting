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
import copy

# --- 准备工作 ---
if torch.cuda.is_available():
    torch.cuda.empty_cache()
    gc.collect()

# ===================================================================
# 0. 配置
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
# 我们的多模态输入有6个通道 (disp, vel, acc, season, sin, cos)
# 但STAEformer的输入设计是 (feature, tod, dow)。
# 我们将所有6个通道视为'feature'，所以 input_dim=6
# 并且移除STAEformer中的tod/dow嵌入。
INPUT_CHANNELS = 1 + 3 + 2

# STAEformer 模型超参数 (从YAML文件中适配)
# 这些参数是适配到我们任务的关键
STAEFORMER_MODEL_ARGS = {
    'input_embedding_dim': 8,      # 减半
    'spatial_embedding_dim': 4,       # 减半
    'adaptive_embedding_dim': 4,      # 减半
    'feed_forward_dim': 32,          # 减半
    'num_heads': 1,                   # 减半，注意 head_dim = model_dim // num_heads，model_dim也减小了
    'num_layers': 1,                  # 减少层数
    # ... 其他参数保持不变
    'num_nodes': TARGET_SIZE[0] * TARGET_SIZE[1],
    'in_steps': INPUT_LEN,
    'out_steps': OUTPUT_LEN,
    'input_dim': INPUT_CHANNELS,
    'output_dim': 1,
    'tod_embedding_dim': 0,
    'dow_embedding_dim': 0,
    'dropout': 0.1,
    'use_mixed_proj': True,
}

# 训练参数
BATCH_SIZE = 4
NUM_EPOCHS = 5000
LEARNING_RATE = 1e-5
EARLY_STOP_PATIENCE = 30
WEIGHT_DECAY = 1e-4

# ===================================================================
# 1. 数据预处理
# ===================================================================
# (这部分代码与你其他脚本完全相同, 为简洁省略)
print("开始多通道数据预处理...")
disp_path = f"{PROCESSED_DATA_PREFIX}_disp.npy";
static_path = f"{PROCESSED_DATA_PREFIX}_static.npy";
time_path = f"{PROCESSED_DATA_PREFIX}_time.npy"
if os.path.exists(disp_path) and os.path.exists(static_path) and os.path.exists(time_path):
    maps_disp_resized = np.load(disp_path);
    maps_static_resized = np.load(static_path);
    features_time = np.load(time_path)
else:
    data = pd.read_csv(CSV_FILENAME)
    easting = data['easting'].values;
    northing = data['northing'].values;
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

disp_mu = maps_disp_resized.mean();
disp_sigma = maps_disp_resized.std()
static_mu = maps_static_resized.mean(axis=(1, 2), keepdims=True);
static_sigma = maps_static_resized.std(axis=(1, 2), keepdims=True)
normalized_disp_maps = (maps_disp_resized - disp_mu) / disp_sigma
normalized_static_maps = (maps_static_resized - static_mu) / (static_sigma + 1e-6)


# --- 【STAEformer 适配】修改序列生成函数 ---
def create_sequences_for_staeformer(disp_data, static_data, time_data, input_len, output_len):
    """
    为STAEformer生成序列。
    X的格式: [S, T_in, N, C_in]
    Y的格式: [S, T_out, N, 1] (只包含位移)
    """
    xs, ys = [], []
    num_timesteps, H, W = disp_data.shape
    N = H * W

    static_data_expanded = np.tile(static_data[:, np.newaxis, :, :], (1, num_timesteps, 1, 1))
    time_data_expanded = np.tile(time_data.T[:, :, np.newaxis, np.newaxis], (1, 1, H, W))
    disp_data_expanded = disp_data[np.newaxis, :, :, :]

    # [C, T, H, W]
    all_features = np.concatenate([disp_data_expanded, static_data_expanded, time_data_expanded], axis=0)

    # [T, H, W, C] -> [T, N, C]
    all_features_permuted = all_features.transpose(1, 2, 3, 0).reshape(num_timesteps, N, -1)

    for i in range(num_timesteps - input_len - output_len + 1):
        # 输入 X: [T_in, N, C_in]
        xs.append(all_features_permuted[i:(i + input_len)])
        # 输出 Y: [T_out, N, 1] (只取位移通道)
        ys.append(all_features_permuted[(i + input_len):(i + input_len + output_len), :, 0:1])

    return np.array(xs), np.array(ys)


X, y = create_sequences_for_staeformer(normalized_disp_maps, normalized_static_maps, features_time, INPUT_LEN,
                                       OUTPUT_LEN)
dataset = TensorDataset(torch.from_numpy(X).float(), torch.from_numpy(y).float())
val_size = int(0.2 * len(dataset));
train_size = len(dataset) - val_size
train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
x_sample, y_sample = next(iter(train_loader))
print(f"STAEformer适配后 - 输入形状 (X): {x_sample.shape}");
print(f"STAEformer适配后 - 输出形状 (y): {y_sample.shape}")


# ===================================================================
# 2. 模型定义 (内联 STAEformer)
# ===================================================================

class AttentionLayer(nn.Module):
    def __init__(self, model_dim, num_heads=8, mask=False):
        super().__init__();
        self.model_dim = model_dim;
        self.num_heads = num_heads;
        self.mask = mask
        self.head_dim = model_dim // num_heads;
        self.FC_Q = nn.Linear(model_dim, model_dim)
        self.FC_K = nn.Linear(model_dim, model_dim);
        self.FC_V = nn.Linear(model_dim, model_dim)
        self.out_proj = nn.Linear(model_dim, model_dim)

    def forward(self, query, key, value):
        batch_size = query.shape[0];
        tgt_length = query.shape[-2];
        src_length = key.shape[-2]
        query = self.FC_Q(query);
        key = self.FC_K(key);
        value = self.FC_V(value)
        query = torch.cat(torch.split(query, self.head_dim, dim=-1), dim=0)
        key = torch.cat(torch.split(key, self.head_dim, dim=-1), dim=0)
        value = torch.cat(torch.split(value, self.head_dim, dim=-1), dim=0)
        key = key.transpose(-1, -2);
        attn_score = (query @ key) / self.head_dim ** 0.5
        if self.mask:
            mask = torch.ones(tgt_length, src_length, dtype=torch.bool, device=query.device).tril()
            attn_score.masked_fill_(~mask, -torch.inf)
        attn_score = torch.softmax(attn_score, dim=-1);
        out = attn_score @ value
        out = torch.cat(torch.split(out, batch_size, dim=0), dim=-1);
        out = self.out_proj(out);
        return out


class SelfAttentionLayer(nn.Module):
    def __init__(self, model_dim, feed_forward_dim=2048, num_heads=8, dropout=0, mask=False):
        super().__init__()
        self.attn = AttentionLayer(model_dim, num_heads, mask)
        self.feed_forward = nn.Sequential(nn.Linear(model_dim, feed_forward_dim), nn.ReLU(inplace=True),
                                          nn.Linear(feed_forward_dim, model_dim))
        self.ln1 = nn.LayerNorm(model_dim);
        self.ln2 = nn.LayerNorm(model_dim)
        self.dropout1 = nn.Dropout(dropout);
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x, dim=-2):
        x = x.transpose(dim, -2);
        residual = x;
        out = self.attn(x, x, x);
        out = self.dropout1(out)
        out = self.ln1(residual + out);
        residual = out;
        out = self.feed_forward(out)
        out = self.dropout2(out);
        out = self.ln2(residual + out);
        out = out.transpose(dim, -2);
        return out


class AdaptedSTAEformer(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.num_nodes = kwargs['num_nodes'];
        self.in_steps = kwargs['in_steps'];
        self.out_steps = kwargs['out_steps']
        self.input_dim = kwargs['input_dim'];
        self.output_dim = kwargs['output_dim'];
        self.input_embedding_dim = kwargs['input_embedding_dim']
        self.spatial_embedding_dim = kwargs['spatial_embedding_dim'];
        self.adaptive_embedding_dim = kwargs['adaptive_embedding_dim']
        self.model_dim = (self.input_embedding_dim + self.spatial_embedding_dim + self.adaptive_embedding_dim)
        self.num_heads = kwargs['num_heads'];
        self.num_layers = kwargs['num_layers'];
        self.use_mixed_proj = kwargs['use_mixed_proj']

        self.input_proj = nn.Linear(self.input_dim, self.input_embedding_dim)
        if self.spatial_embedding_dim > 0:
            self.node_emb = nn.Parameter(torch.empty(self.num_nodes, self.spatial_embedding_dim))
            nn.init.xavier_uniform_(self.node_emb)
        if self.adaptive_embedding_dim > 0:
            self.adaptive_embedding = nn.init.xavier_uniform_(
                nn.Parameter(torch.empty(self.in_steps, self.num_nodes, self.adaptive_embedding_dim)))

        if self.use_mixed_proj:
            self.output_proj = nn.Linear(self.in_steps * self.model_dim, self.out_steps * self.output_dim)
        else:
            self.temporal_proj = nn.Linear(self.in_steps, self.out_steps)
            self.output_proj = nn.Linear(self.model_dim, self.output_dim)

        self.attn_layers_t = nn.ModuleList(
            [SelfAttentionLayer(self.model_dim, kwargs['feed_forward_dim'], self.num_heads, kwargs['dropout']) for _ in
             range(self.num_layers)])
        self.attn_layers_s = nn.ModuleList(
            [SelfAttentionLayer(self.model_dim, kwargs['feed_forward_dim'], self.num_heads, kwargs['dropout']) for _ in
             range(self.num_layers)])

    def forward(self, x):
        # 输入 x: (B, T_in, N, C_in)
        batch_size = x.shape[0]

        x = self.input_proj(x)  # (B, T_in, N, C_in) -> (B, T_in, N, input_embedding_dim)

        features = [x]
        if self.spatial_embedding_dim > 0:
            spatial_emb = self.node_emb.expand(batch_size, self.in_steps, *self.node_emb.shape)
            features.append(spatial_emb)
        if self.adaptive_embedding_dim > 0:
            adp_emb = self.adaptive_embedding.expand(size=(batch_size, *self.adaptive_embedding.shape))
            features.append(adp_emb)
        x = torch.cat(features, dim=-1)  # (B, T_in, N, model_dim)

        for attn in self.attn_layers_t: x = attn(x, dim=1)
        for attn in self.attn_layers_s: x = attn(x, dim=2)

        if self.use_mixed_proj:
            out = x.transpose(1, 2);
            out = out.reshape(batch_size, self.num_nodes, self.in_steps * self.model_dim)
            out = self.output_proj(out).view(batch_size, self.num_nodes, self.out_steps, self.output_dim)
            out = out.transpose(1, 2)
        else:
            out = x.transpose(1, 3);
            out = self.temporal_proj(out);
            out = self.output_proj(out.transpose(1, 3))

        return out  # (B, T_out, N, 1)


# ===================================================================
# 3. 训练与评估
# ===================================================================
model = AdaptedSTAEformer(**STAEFORMER_MODEL_ARGS).to(device)
print(f"模型拥有 {sum(p.numel() for p in model.parameters() if p.requires_grad):,} 个可训练参数。")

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
        output = model(batch_X)
        # 【STAEformer 适配】目标y已经是[B, T, N, 1]，无需更改
        loss = criterion(output, batch_y);
        loss.backward();
        optimizer.step()
        train_loss += loss.item();
        pbar.set_postfix(loss=f"{loss.item():.6f}")
    avg_train_loss = train_loss / len(train_loader)

    model.eval();
    val_loss = 0
    with torch.no_grad():
        for batch_X, batch_y in val_loader:
            batch_X, batch_y = batch_X.to(device), batch_y.to(device)
            output = model(batch_X);
            val_loss += criterion(output, batch_y).item()
    avg_val_loss = val_loss / len(val_loader)
    print(f"Epoch {epoch + 1} | Train Loss: {avg_train_loss:.6f} | Val Loss: {avg_val_loss:.6f}")
    scheduler.step(avg_val_loss)

    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss;
        epochs_no_improve = 0
        torch.save(model.state_dict(), f'best_staeformer_adapted_model_{REGION_NAME}.pth')
        print(f"Val loss decreased to {avg_val_loss:.6f}. Saving model.")
    else:
        epochs_no_improve += 1
    if epochs_no_improve >= EARLY_STOP_PATIENCE:
        print(f"Val loss did not improve for {EARLY_STOP_PATIENCE} epochs. Early stopping.");
        break

# ===================================================================
# 4. 评估和可视化
# ===================================================================
print("\n加载性能最佳的模型进行评估...")
model.load_state_dict(torch.load(f'best_staeformer_adapted_model_{REGION_NAME}.pth'))
model.eval()

# 从验证集中取一个batch
X_val_sample, y_val_sample = next(iter(val_loader))
X_val_sample, y_val_sample = X_val_sample.to(device), y_val_sample.to(device)

with torch.no_grad():
    pred_sequence_normalized = model(X_val_sample)  # (B, T_out, N, 1)

# --- 【STAEformer 适配】反标准化和变形 ---
# 取batch中的第一个样本进行可视化
H, W = TARGET_SIZE
# 预测值: (T_out, N, 1) -> (T_out, H, W) -> (T_out, H*W)
pred_maps_np = (pred_sequence_normalized[0].cpu().numpy() * disp_sigma + disp_mu).reshape(OUTPUT_LEN, H, W)
pred_flat = pred_maps_np.reshape(OUTPUT_LEN, -1)

# 真实值: (T_out, N, 1) -> (T_out, H, W) -> (T_out, H*W)
target_maps_np = (y_val_sample[0].cpu().numpy() * disp_sigma + disp_mu).reshape(OUTPUT_LEN, H, W)
true_flat = target_maps_np.reshape(OUTPUT_LEN, -1)

# --- 可视化 (与你提供的代码一致) ---
nodes_to_plot = [500, 1000, 1500, 2000, 2500, 3000]
plt.figure(figsize=(15, 8))
plt.suptitle(f'Measurement point prediction vs. real value (Adapted STAEformer - {REGION_NAME})', fontsize=16)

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
plt.savefig(f"node_timeseries_forecast_staeformer_adapted_{REGION_NAME}.png", dpi=150)
print(f"单节点时序预测图已保存到 'node_timeseries_forecast_staeformer_adapted_{REGION_NAME}.png'")
plt.show()
print("流程完成。")