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
from einops import rearrange
from einops.layers.torch import Rearrange
import gc

# --- 准备工作 ---
if torch.cuda.is_available():
    torch.cuda.empty_cache()
    gc.collect()

# --- 配置 ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {device}")

# 数据参数
REGION_NAME = "E32N34" # 为您的区域起一个清晰的、唯一的名称
CSV_FILENAME = 'EGMS_L3_E32N34_100km_U_2018_2022_1.csv'
PROCESSED_DATA_PREFIX = f'processed_{REGION_NAME}'
TARGET_SIZE = (64, 64)
INPUT_LEN = 10
OUTPUT_LEN = 10
INPUT_CHANNELS = 1 + 3 + 2  # 1(disp)  + 3(static_phys) + 2(time_cyc)

# Transformer 模型超参数
PATCH_SIZE = 8
DIM = 512  # 增加维度以处理更丰富的特征
DEPTH = 16  # 增加深度
HEADS = 8
MLP_DIM = 512

# 训练参数
BATCH_SIZE = 16
NUM_EPOCHS = 5000
LEARNING_RATE = 1e-4
EARLY_STOP_PATIENCE = 30
WEIGHT_DECAY = 1e-5

# ===================================================================
# 1. 数据预处理 (多通道)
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

# --- 标准化 (只对位移和静态物理特征进行) ---
disp_mu = maps_disp_resized.mean();
disp_sigma = maps_disp_resized.std()
static_mu = maps_static_resized.mean(axis=(1, 2), keepdims=True);
static_sigma = maps_static_resized.std(axis=(1, 2), keepdims=True)
normalized_disp_maps = (maps_disp_resized - disp_mu) / disp_sigma
normalized_static_maps = (maps_static_resized - static_mu) / (static_sigma + 1e-6)


# --- 构建最终的多通道序列 ---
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
# 2. 定义【多通道时空 Transformer】模型
# ===================================================================
class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim):
        super().__init__();
        self.net = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, dim))

    def forward(self, x): return self.net(x)


class Attention(nn.Module):
    def __init__(self, dim, heads=8, dim_head=64):
        super().__init__();
        inner_dim = dim_head * heads;
        self.heads = heads;
        self.scale = dim_head ** -0.5
        self.norm = nn.LayerNorm(dim);
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False);
        self.to_out = nn.Linear(inner_dim, dim, bias=False)

    def forward(self, x):
        x = self.norm(x);
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=self.heads), qkv)
        dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale;
        attn = dots.softmax(dim=-1)
        out = torch.matmul(attn, v);
        out = rearrange(out, 'b h n d -> b n (h d)');
        return self.to_out(out)


class Transformer(nn.Module):
    def __init__(self, dim, depth, heads, dim_head, mlp_dim):
        super().__init__();
        self.layers = nn.ModuleList(
            [nn.ModuleList([Attention(dim, heads=heads, dim_head=dim_head), FeedForward(dim, mlp_dim)]) for _ in
             range(depth)])

    def forward(self, x):
        for attn, ff in self.layers: x = attn(x) + x; x = ff(x) + x
        return x


# ... (前面的所有代码，直到模型定义部分，保持不变) ...

# ===================================================================
# 2. 定义【修正后的多通道时空 Transformer】模型
# ===================================================================
# FeedForward, Attention, Transformer 类保持不变

class SpatioTemporalTransformer(nn.Module):
    def __init__(self, *, image_size, patch_size, num_channels, output_channels, input_len, output_len, dim, depth,
                 heads, mlp_dim, dim_head=64):
        super().__init__()
        image_height, image_width = image_size
        patch_height, patch_width = patch_size
        assert image_height % patch_height == 0 and image_width % patch_width == 0, 'Image dimensions must be divisible by the patch size.'

        num_patches_per_frame = (image_height // patch_height) * (image_width // patch_width)
        patch_dim = num_channels * patch_height * patch_width

        self.output_len = output_len
        self.patch_height = patch_height
        self.patch_width = patch_width
        self.image_height = image_height
        self.image_width = image_width

        self.to_patch_embedding = nn.Sequential(
            Rearrange('b t c (h p1) (w p2) -> b t (h w) (p1 p2 c)', p1=patch_height, p2=patch_width),
            nn.LayerNorm(patch_dim),
            nn.Linear(patch_dim, dim),
            nn.LayerNorm(dim),
        )

        self.pos_embedding = nn.Parameter(torch.randn(1, input_len * num_patches_per_frame, dim))
        self.transformer = Transformer(dim, depth, heads, dim_head, mlp_dim)

        # 【修正】将解码器头分为两部分
        self.decoder_to_patch = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, patch_dim),
        )
        self.rearrange_from_patch = Rearrange('b (t h w) (p1 p2 c) -> b t c (h p1) (w p2)',
                                              p1=self.patch_height, p2=self.patch_width,
                                              h=self.image_height // self.patch_height,
                                              w=self.image_width // self.patch_width,
                                              t=self.output_len)

        # 【修正】将 1x1 卷积层单独拿出来
        self.final_conv = nn.Conv2d(num_channels, output_channels, 1)

    def forward(self, x):
        # 编码
        x = self.to_patch_embedding(x)
        b, t_in, n, _ = x.shape
        x = rearrange(x, 'b t n d -> b (t n) d')
        x += self.pos_embedding[:, :(t_in * n)]

        # Transformer 处理
        x = self.transformer(x)

        # 解码
        output_tokens = x[:, :self.output_len * n]
        patch_sequence = self.decoder_to_patch(output_tokens)
        img_sequence_multichannel = self.rearrange_from_patch(patch_sequence)  # Shape: (b, t_out, c_in, h, w)

        # 【核心修正】在应用卷积前，合并时空维度
        b, t_out, c_in, h, w = img_sequence_multichannel.shape
        # (b, t, c, h, w) -> (b*t, c, h, w)
        img_sequence_reshaped = rearrange(img_sequence_multichannel, 'b t c h w -> (b t) c h w')

        # 应用 1x1 卷积
        output_reshaped = self.final_conv(img_sequence_reshaped)  # Shape: (b*t, c_out, h, w)

        # 恢复时空维度
        # (b*t, c, h, w) -> (b, t, c, h, w)
        out = rearrange(output_reshaped, '(b t) c h w -> b t c h w', b=b)

        return out


# ... (后面的实例化、训练、评估代码完全保持不变) ...


# 实例化模型
model = SpatioTemporalTransformer(
    image_size=TARGET_SIZE, patch_size=(PATCH_SIZE, PATCH_SIZE), num_channels=INPUT_CHANNELS, output_channels=1,
    input_len=INPUT_LEN, output_len=OUTPUT_LEN, dim=DIM, depth=DEPTH, heads=HEADS, mlp_dim=MLP_DIM).to(device)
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
        torch.save(model.state_dict(), 'best_transformer_multichannel_model_'+REGION_NAME+'.pth');
        print(f"Val loss decreased to {avg_val_loss:.6f}. Saving model.")
    else:
        epochs_no_improve += 1
    if epochs_no_improve >= EARLY_STOP_PATIENCE:
        print(f"Val loss did not improve for {EARLY_STOP_PATIENCE} epochs. Early stopping.");
        break

# ===============================
# 4. 评估和可视化
# ===============================
print("\n加载性能最佳的模型进行评估...")
model.load_state_dict(torch.load('best_transformer_multichannel_model_'+REGION_NAME+'.pth'))
model.eval()
X_val_sample, y_val_sample = next(iter(val_loader));
X_val_sample = X_val_sample.to(device)
with torch.no_grad(): pred_sequence_normalized = model(X_val_sample)

# 反标准化 (只对位移通道进行)
# 注意：反标准化时，我们只使用位移的mu和sigma
pred_maps_np = (pred_sequence_normalized[0].cpu().numpy() * disp_sigma + disp_mu).squeeze(1)
target_maps_np = (y_val_sample[0].cpu().numpy() * disp_sigma + disp_mu).squeeze(1)

# 可视化
pred_flat = pred_maps_np.reshape(OUTPUT_LEN, -1);
true_flat = target_maps_np.reshape(OUTPUT_LEN, -1)
nodes_to_plot = [500, 1000, 1500, 2000, 2500, 3000]
plt.figure(figsize=(15, 8));
plt.suptitle('Measurement point prediction vs. real value (Multi channel Transformer)', fontsize=16)
for idx, node in enumerate(nodes_to_plot):
    plt.subplot(2, 3, idx + 1);
    plt.plot(range(1, OUTPUT_LEN + 1), true_flat[:, node], 'o-', label='真实值')
    plt.plot(range(1, OUTPUT_LEN + 1), pred_flat[:, node], 'x--', label='预测值');
    plt.title(f"Node {node}")
    plt.xlabel("prediction step length");
    plt.ylabel("displacement (mm)");
    plt.grid(True, linestyle='--', alpha=0.6);
    plt.legend()
plt.tight_layout(rect=[0, 0, 1, 0.96]);
plt.savefig("node_timeseries_forecast_transformer_multichannel_"+REGION_NAME+".png", dpi=150)
print("单节点时序预测图已保存到 'node_timeseries_forecast_transformer_multichannel.png'");
plt.show();
print("流程完成。")