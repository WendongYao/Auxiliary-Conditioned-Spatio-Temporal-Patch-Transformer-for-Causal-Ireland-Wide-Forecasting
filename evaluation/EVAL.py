import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader, random_split
from tqdm import tqdm
import os
from scipy.interpolate import griddata
import matplotlib.pyplot as plt
from einops import rearrange
from einops.layers.torch import Rearrange
import gc
from sklearn.metrics import r2_score, mean_absolute_error
from skimage.metrics import structural_similarity as ssim
from scipy.stats import pearsonr

# --- 准备工作 ---
if torch.cuda.is_available():
    torch.cuda.empty_cache()
    gc.collect()

# --- 配置 ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {device}")

# 数据参数
REGION_NAME = "E32N34"
CSV_FILENAME = 'EGMS_L3_E32N34_100km_U_2018_2022_1.csv'
PROCESSED_DATA_PREFIX = f'processed_{REGION_NAME}'
TARGET_SIZE = (64, 64)
INPUT_LEN = 10
OUTPUT_LEN = 10
INPUT_CHANNELS = 1 + 3 + 2

# 模型超参数
PATCH_SIZE = 8; DIM = 512; DEPTH = 16; HEADS = 8; MLP_DIM = 512
STGCN_BLOCK1_CHANNELS = 64; STGCN_BLOCK2_CHANNELS = 16
# 这是您训练时使用的、正确的超参数字典
STAEFORMER_MODEL_ARGS = {
    'input_embedding_dim': 32,      # 减半
    'spatial_embedding_dim': 16,       # 减半
    'adaptive_embedding_dim': 16,      # 减半
    'feed_forward_dim': 128,          # 减半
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

# ===================================================================
# 1. 数据预处理
# ===================================================================
print("开始多通道数据预处理...")
disp_path = f"{PROCESSED_DATA_PREFIX}_disp.npy"; static_path = f"{PROCESSED_DATA_PREFIX}_static.npy"; time_path = f"{PROCESSED_DATA_PREFIX}_time.npy"
if os.path.exists(disp_path) and os.path.exists(static_path) and os.path.exists(time_path):
    maps_disp_resized = np.load(disp_path); maps_static_resized = np.load(static_path); features_time = np.load(time_path)
else:
    data = pd.read_csv(CSV_FILENAME)
    easting = data['easting'].values; northing = data['northing'].values; points = np.column_stack((easting, northing))
    static_features = data[['mean_velocity', 'acceleration', 'seasonality']].values
    grid_x, grid_y = np.mgrid[easting.min():easting.max():complex(0, TARGET_SIZE[0]), northing.min():northing.max():complex(0, TARGET_SIZE[1])]
    maps_static = [np.nan_to_num(griddata(points, static_features[:, i], (grid_x, grid_y), method='linear')) for i in range(static_features.shape[1])]
    maps_static_resized = np.stack(maps_static, axis=0).astype(np.float32)
    disp_cols = data.columns[11:]
    all_disp_data = data[disp_cols].values
    maps_disp = [np.nan_to_num(griddata(points, all_disp_data[:, i], (grid_x, grid_y), method='linear')) for i in tqdm(range(all_disp_data.shape[1]), desc="插值位移")]
    maps_disp_resized = np.stack(maps_disp, axis=0).astype(np.float32)
    dates = pd.to_datetime(disp_cols, format='%Y%m%d')
    day_of_year = dates.dayofyear.values
    day_sin = np.sin(2 * np.pi * day_of_year / 365.25); day_cos = np.cos(2 * np.pi * day_of_year / 365.25)
    features_time = np.stack([day_sin, day_cos], axis=1).astype(np.float32)
    np.save(disp_path, maps_disp_resized); np.save(static_path, maps_static_resized); np.save(time_path, features_time)

disp_mu = maps_disp_resized.mean(); disp_sigma = maps_disp_resized.std()
static_mu = maps_static_resized.mean(axis=(1, 2), keepdims=True); static_sigma = maps_static_resized.std(axis=(1, 2), keepdims=True)
normalized_disp_maps = (maps_disp_resized - disp_mu) / disp_sigma
normalized_static_maps = (maps_static_resized - static_mu) / (static_sigma + 1e-6)

def create_multichannel_sequences(disp_data, static_data, time_data, input_len, output_len):
    xs, ys = [], []; num_timesteps = disp_data.shape[0]
    static_data_expanded = np.tile(static_data[:, np.newaxis, :, :], (1, num_timesteps, 1, 1))
    time_data_expanded = np.tile(time_data.T[:, :, np.newaxis, np.newaxis], (1, 1, TARGET_SIZE[0], TARGET_SIZE[1]))
    disp_data_expanded = disp_data[np.newaxis, :, :, :]; all_features = np.concatenate([disp_data_expanded, static_data_expanded, time_data_expanded], axis=0)
    all_features = all_features.transpose(1, 0, 2, 3)
    for i in range(len(all_features) - input_len - output_len + 1):
        xs.append(all_features[i:(i + input_len)]); ys.append(all_features[(i + input_len):(i + input_len + output_len), 0:1, :, :])
    return np.array(xs), np.array(ys)

X, y = create_multichannel_sequences(normalized_disp_maps, normalized_static_maps, features_time, INPUT_LEN, OUTPUT_LEN)
dataset = TensorDataset(torch.from_numpy(X).float(), torch.from_numpy(y).float())
val_size = int(0.2 * len(dataset)); train_size = len(dataset) - val_size
train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)
print("数据预处理完成。")


# ===================================================================
# 2. 定义所有需要比较的模型
# ===================================================================

# --- 模型 1: CNN-LSTM --- (代码不变，此处省略)
class EncoderCNN(nn.Module):
    def __init__(self, input_channels, feature_dim):
        super().__init__();
        self.cnn = nn.Sequential(nn.Conv2d(input_channels, 64, kernel_size=3, stride=2, padding=1), nn.BatchNorm2d(64),
                                 nn.ReLU(), nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1), nn.BatchNorm2d(128),
                                 nn.ReLU(), nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1),
                                 nn.BatchNorm2d(256), nn.ReLU())
        self.lstm = nn.LSTM(input_size=feature_dim, hidden_size=512, num_layers=2, batch_first=True, dropout=0.2)

    def forward(self, x):
        b, t, c, h, w = x.shape;
        x_reshaped = x.view(b * t, c, h, w);
        cnn_features = self.cnn(x_reshaped)
        cnn_features_reshaped = cnn_features.view(b, t, -1);
        _, (hidden, cell) = self.lstm(cnn_features_reshaped);
        return hidden, cell


class DecoderDeconv(nn.Module):
    def __init__(self, output_channels, hidden_dim):
        super().__init__();
        self.lstm = nn.LSTM(input_size=hidden_dim, hidden_size=hidden_dim, num_layers=2, batch_first=True, dropout=0.2);
        self.fc = nn.Linear(hidden_dim, 256 * 8 * 8)
        self.deconv = nn.Sequential(nn.ConvTranspose2d(256, 128, kernel_size=3, stride=2, padding=1, output_padding=1),
                                    nn.BatchNorm2d(128), nn.ReLU(),
                                    nn.ConvTranspose2d(128, 64, kernel_size=3, stride=2, padding=1, output_padding=1),
                                    nn.BatchNorm2d(64), nn.ReLU(),
                                    nn.ConvTranspose2d(64, output_channels, kernel_size=3, stride=2, padding=1,
                                                       output_padding=1))

    def forward(self, hidden_state, cell_state, output_len):
        b = hidden_state.size(1);
        decoder_input = torch.zeros(b, output_len, 512).to(hidden_state.device);
        lstm_out, _ = self.lstm(decoder_input, (hidden_state, cell_state));
        outputs = []
        for t in range(output_len): lstm_t_out = lstm_out[:, t, :]; fc_out = self.fc(
            lstm_t_out); deconv_input = fc_out.view(b, 256, 8, 8); output_map = self.deconv(
            deconv_input); outputs.append(output_map)
        return torch.stack(outputs, dim=1)


class Seq2SeqCNNLSTM(nn.Module):
    def __init__(self, encoder, decoder,
                 output_len): super().__init__(); self.encoder = encoder; self.decoder = decoder; self.output_len = output_len

    def forward(self, x): hidden, cell = self.encoder(x); outputs = self.decoder(hidden, cell,
                                                                                 self.output_len); return outputs


# --- 模型 2: ConvLSTM --- (代码不变，此处省略)
class ConvLSTMCell(nn.Module):
    def __init__(self, input_dim, hidden_dim, kernel_size, bias):
        super().__init__();
        self.hidden_dim = hidden_dim;
        self.conv = nn.Conv2d(in_channels=input_dim + hidden_dim, out_channels=4 * hidden_dim, kernel_size=kernel_size,
                              padding=(kernel_size[0] // 2, kernel_size[1] // 2), bias=bias)

    def forward(self, i_t, c_s):
        h_c, c_c = c_s;
        comb = torch.cat([i_t, h_c], dim=1);
        conv_comb = self.conv(comb);
        cc_i, cc_f, cc_o, cc_g = torch.split(conv_comb, self.hidden_dim, dim=1)
        i = torch.sigmoid(cc_i);
        f = torch.sigmoid(cc_f);
        o = torch.sigmoid(cc_o);
        g = torch.tanh(cc_g);
        c_next = f * c_c + i * g;
        h_next = o * torch.tanh(c_next);
        return h_next, c_next

    def init_hidden(self, b, i_s, dev): h, w = i_s; return (
    torch.zeros(b, self.hidden_dim, h, w, device=dev), torch.zeros(b, self.hidden_dim, h, w, device=dev))


class Seq2SeqConvLSTM(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim, kernel_size, num_layers, output_len):
        super().__init__();
        self.output_len = output_len;
        self.num_layers = num_layers;
        self.hidden_dim = hidden_dim;
        self.initial_conv = nn.Conv2d(input_dim, hidden_dim, kernel_size=1);
        self.encoder_cells = nn.ModuleList(
            [ConvLSTMCell(hidden_dim, hidden_dim, kernel_size, True) for _ in range(num_layers)]);
        self.decoder_cells = nn.ModuleList(
            [ConvLSTMCell(hidden_dim, hidden_dim, kernel_size, True) for _ in range(num_layers)]);
        self.final_conv = nn.Conv2d(hidden_dim, output_dim, kernel_size=1)

    def forward(self, x):
        b, _, _, h, w = x.shape;
        dev = x.device;
        h_s = [c.init_hidden(b, (h, w), dev) for c in self.encoder_cells]
        for t in range(x.size(1)):
            i_t = self.initial_conv(x[:, t, :, :, :])
            for l_idx in range(self.num_layers): h_n, c_n = self.encoder_cells[l_idx](i_t, h_s[l_idx]); h_s[l_idx] = (
            h_n, c_n); i_t = h_n
        d_i = torch.zeros(b, self.hidden_dim, h, w, device=dev);
        outs = []
        for _ in range(self.output_len):
            i_t = d_i
            for l_idx in range(self.num_layers): h_n, c_n = self.decoder_cells[l_idx](i_t, h_s[l_idx]); h_s[l_idx] = (
            h_n, c_n); i_t = h_n
            p_f = self.final_conv(i_t);
            outs.append(p_f)
        return torch.stack(outs, dim=1)


# --- 模型 3: Transformer --- (代码不变，此处省略)
class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim): super().__init__(); self.net = nn.Sequential(nn.LayerNorm(dim),
                                                                                      nn.Linear(dim, hidden_dim),
                                                                                      nn.GELU(),
                                                                                      nn.Linear(hidden_dim, dim))

    def forward(self, x): return self.net(x)


class Attention(nn.Module):
    def __init__(self, dim, heads=8, dim_head=64):
        super().__init__();
        i_d = dim_head * heads;
        self.heads = heads;
        self.scale = dim_head ** -0.5;
        self.norm = nn.LayerNorm(dim);
        self.to_qkv = nn.Linear(dim, i_d * 3, bias=False);
        self.to_out = nn.Linear(i_d, dim, bias=False)

    def forward(self, x):
        x = self.norm(x);
        qkv = self.to_qkv(x).chunk(3, dim=-1);
        q, k, v = map(lambda t: rearrange(t, 'b n (h d) -> b h n d', h=self.heads), qkv);
        dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        attn = dots.softmax(dim=-1);
        out = torch.matmul(attn, v);
        out = rearrange(out, 'b h n d -> b n (h d)');
        return self.to_out(out)


class Transformer(nn.Module):
    def __init__(self, dim, depth, heads, dim_head, mlp_dim): super().__init__(); self.layers = nn.ModuleList(
        [nn.ModuleList([Attention(dim, heads, dim_head), FeedForward(dim, mlp_dim)]) for _ in range(depth)])

    def forward(self, x):
        for attn, ff in self.layers: x = attn(x) + x; x = ff(x) + x
        return x


class SpatioTemporalTransformer(nn.Module):
    def __init__(self, *, image_size, patch_size, num_channels, output_channels, input_len, output_len, dim, depth,
                 heads, mlp_dim, dim_head=64):
        super().__init__();
        i_h, i_w = image_size;
        p_h, p_w = patch_size;
        n_p = (i_h // p_h) * (i_w // p_w);
        p_d = num_channels * p_h * p_w
        self.output_len = output_len;
        self.patch_height = p_h;
        self.patch_width = p_w;
        self.image_height = i_h;
        self.image_width = i_w
        self.to_patch_embedding = nn.Sequential(Rearrange('b t c (h p1) (w p2) -> b t (h w) (p1 p2 c)', p1=p_h, p2=p_w),
                                                nn.LayerNorm(p_d), nn.Linear(p_d, dim), nn.LayerNorm(dim))
        self.pos_embedding = nn.Parameter(torch.randn(1, input_len * n_p, dim));
        self.transformer = Transformer(dim, depth, heads, dim_head, mlp_dim)
        self.decoder_to_patch = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, p_d));
        self.rearrange_from_patch = Rearrange('b (t h w) (p1 p2 c) -> b t c (h p1) (w p2)', p1=p_h, p2=p_w,
                                              h=i_h // p_h, w=i_w // p_w, t=output_len);
        self.final_conv = nn.Conv2d(num_channels, output_channels, 1)

    def forward(self, x):
        x = self.to_patch_embedding(x);
        b, t_in, n, _ = x.shape;
        x = rearrange(x, 'b t n d -> b (t n) d');
        x += self.pos_embedding[:, :(t_in * n)];
        x = self.transformer(x)
        o_t = x[:, :self.output_len * n];
        p_s = self.decoder_to_patch(o_t);
        i_s_m = self.rearrange_from_patch(p_s)
        b, t_out, c_in, h, w = i_s_m.shape;
        i_s_r = rearrange(i_s_m, 'b t c h w -> (b t) c h w');
        o_r = self.final_conv(i_s_r);
        out = rearrange(o_r, '(b t) c h w -> b t c h w', b=b);
        return out


# --- 【MM-STGCN 添加】模型 4: Multi-Modal STGCN ---
def get_normalized_adj(H, W):
    print("构建并归一化邻接矩阵 (仅一次)...")
    N = H * W; A = np.zeros((N, N), dtype=np.float32)
    for r in range(H):
        for c in range(W):
            u = r * W + c
            for dr in [-1, 0, 1]:
                for dc in [-1, 0, 1]:
                    if dr == 0 and dc == 0: continue
                    rr, cc = r + dr, c + dc
                    if 0 <= rr < H and 0 <= cc < W: v = rr * W + cc; A[u, v] = 1.0
    A_tilde = A + np.eye(N, dtype=np.float32); deg = A_tilde.sum(axis=1)
    D_inv_sqrt = np.power(deg, -0.5); D_inv_sqrt[np.isinf(D_inv_sqrt)] = 0.
    D_mat_inv_sqrt = np.diag(D_inv_sqrt)
    A_hat = D_mat_inv_sqrt @ A_tilde @ D_mat_inv_sqrt
    return torch.from_numpy(A_hat).float()

class TemporalConvUnit(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3):
        super().__init__()
        self.conv_in = nn.Conv2d(in_channels, out_channels, (1, kernel_size), padding=(0, (kernel_size - 1) // 2))
        self.conv_out = nn.Conv2d(in_channels, out_channels, (1, kernel_size), padding=(0, (kernel_size - 1) // 2))
    def forward(self, x): return self.conv_in(x).sigmoid() * self.conv_out(x)

class STConvBlock(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, num_nodes, num_timesteps, A_hat):
        super().__init__()
        self.temporal1 = TemporalConvUnit(in_channels, hidden_channels)
        self.register_buffer('A_hat', A_hat); self.gcn_weight = nn.Parameter(torch.randn(hidden_channels, hidden_channels))
        self.temporal2 = TemporalConvUnit(hidden_channels, out_channels)
        self.residual_conv = nn.Conv2d(in_channels, out_channels, kernel_size=(1, 1)) if in_channels != out_channels else nn.Identity()
        self.ln = nn.LayerNorm([out_channels, num_nodes, num_timesteps])
    def forward(self, x):
        residual = self.residual_conv(x); x = self.temporal1(x)
        x_gcn = torch.einsum('bcnl,nm->bcml', x, self.A_hat)
        x_gcn = torch.einsum('cd,bdml->bcml', self.gcn_weight, x_gcn)
        x = self.temporal2(x_gcn.relu()); return self.ln(x + residual)

class MultiModalSTGCN(nn.Module):
    def __init__(self, num_nodes, in_channels, out_channels_block1, out_channels_block2,
                 num_timesteps_input, num_timesteps_output, H, W, A_hat):
        super().__init__(); self.H, self.W = H, W
        self.block1 = STConvBlock(in_channels, 64, out_channels_block1, num_nodes, num_timesteps_input, A_hat)
        self.block2 = STConvBlock(out_channels_block1, 64, out_channels_block2, num_nodes, num_timesteps_input, A_hat)
        self.output_fc = nn.Linear(out_channels_block2 * num_timesteps_input, num_timesteps_output)
    def forward(self, x):
        B, T_in, C_in, H, W = x.shape; N = H * W
        x = x.permute(0, 2, 3, 4, 1); x = x.reshape(B, C_in, N, T_in)
        x = self.block1(x); x = self.block2(x)
        x = x.permute(0, 2, 1, 3); x = x.reshape(B, N, -1)
        x = self.output_fc(x)
        x = x.permute(0, 2, 1); x = x.view(B, OUTPUT_LEN, 1, H, W)
        return x



class AttentionLayer(nn.Module):
    def __init__(self, model_dim, num_heads=8, mask=False):
        super().__init__(); self.model_dim = model_dim; self.num_heads = num_heads; self.mask = mask; self.head_dim = model_dim // num_heads; self.FC_Q = nn.Linear(model_dim, model_dim); self.FC_K = nn.Linear(model_dim, model_dim); self.FC_V = nn.Linear(model_dim, model_dim); self.out_proj = nn.Linear(model_dim, model_dim)
    def forward(self, query, key, value):
        batch_size = query.shape[0]; tgt_length = query.shape[-2]; src_length = key.shape[-2]; query = self.FC_Q(query); key = self.FC_K(key); value = self.FC_V(value);
        query = torch.cat(torch.split(query, self.head_dim, dim=-1), dim=0); key = torch.cat(torch.split(key, self.head_dim, dim=-1), dim=0); value = torch.cat(torch.split(value, self.head_dim, dim=-1), dim=0);
        key = key.transpose(-1, -2); attn_score = (query @ key) / self.head_dim ** 0.5
        if self.mask: mask = torch.ones(tgt_length, src_length, dtype=torch.bool, device=query.device).tril(); attn_score.masked_fill_(~mask, -torch.inf)
        attn_score = torch.softmax(attn_score, dim=-1); out = attn_score @ value
        out = torch.cat(torch.split(out, batch_size, dim=0), dim=-1); out = self.out_proj(out); return out
class SelfAttentionLayer(nn.Module):
    def __init__(self, model_dim, feed_forward_dim=2048, num_heads=8, dropout=0, mask=False):
        super().__init__(); self.attn = AttentionLayer(model_dim, num_heads, mask); self.feed_forward = nn.Sequential(nn.Linear(model_dim, feed_forward_dim), nn.ReLU(inplace=True), nn.Linear(feed_forward_dim, model_dim)); self.ln1 = nn.LayerNorm(model_dim); self.ln2 = nn.LayerNorm(model_dim); self.dropout1 = nn.Dropout(dropout); self.dropout2 = nn.Dropout(dropout)
    def forward(self, x, dim=-2):
        x = x.transpose(dim, -2); residual = x; out = self.attn(x, x, x); out = self.dropout1(out); out = self.ln1(residual + out);
        residual = out; out = self.feed_forward(out); out = self.dropout2(out); out = self.ln2(residual + out); out = out.transpose(dim, -2); return out
class AdaptedSTAEformer(nn.Module):
    def __init__(self, **kwargs):
        super().__init__(); self.num_nodes = kwargs['num_nodes']; self.in_steps = kwargs['in_steps']; self.out_steps = kwargs['out_steps']; self.input_dim = kwargs['input_dim']; self.output_dim = kwargs['output_dim']; self.input_embedding_dim = kwargs['input_embedding_dim']; self.spatial_embedding_dim = kwargs['spatial_embedding_dim']; self.adaptive_embedding_dim = kwargs['adaptive_embedding_dim']; self.model_dim = (self.input_embedding_dim + self.spatial_embedding_dim + self.adaptive_embedding_dim); self.num_heads = kwargs['num_heads']; self.num_layers = kwargs['num_layers']; self.use_mixed_proj = kwargs['use_mixed_proj']
        self.input_proj = nn.Linear(self.input_dim, self.input_embedding_dim)
        if self.spatial_embedding_dim > 0: self.node_emb = nn.Parameter(torch.empty(self.num_nodes, self.spatial_embedding_dim)); nn.init.xavier_uniform_(self.node_emb)
        if self.adaptive_embedding_dim > 0: self.adaptive_embedding = nn.init.xavier_uniform_(nn.Parameter(torch.empty(self.in_steps, self.num_nodes, self.adaptive_embedding_dim)))
        if self.use_mixed_proj: self.output_proj = nn.Linear(self.in_steps * self.model_dim, self.out_steps * self.output_dim)
        else: self.temporal_proj = nn.Linear(self.in_steps, self.out_steps); self.output_proj = nn.Linear(self.model_dim, self.output_dim)
        self.attn_layers_t = nn.ModuleList([SelfAttentionLayer(self.model_dim, kwargs['feed_forward_dim'], self.num_heads, kwargs['dropout']) for _ in range(self.num_layers)])
        self.attn_layers_s = nn.ModuleList([SelfAttentionLayer(self.model_dim, kwargs['feed_forward_dim'], self.num_heads, kwargs['dropout']) for _ in range(self.num_layers)])
    def forward(self, x):
        batch_size = x.shape[0]; x = self.input_proj(x); features = [x]
        if self.spatial_embedding_dim > 0: spatial_emb = self.node_emb.expand(batch_size, self.in_steps, *self.node_emb.shape); features.append(spatial_emb)
        if self.adaptive_embedding_dim > 0: adp_emb = self.adaptive_embedding.expand(size=(batch_size, *self.adaptive_embedding.shape)); features.append(adp_emb)
        x = torch.cat(features, dim=-1);
        for attn in self.attn_layers_t: x = attn(x, dim=1)
        for attn in self.attn_layers_s: x = attn(x, dim=2)
        if self.use_mixed_proj:
            out = x.transpose(1, 2); out = out.reshape(batch_size, self.num_nodes, self.in_steps * self.model_dim); out = self.output_proj(out).view(batch_size, self.num_nodes, self.out_steps, self.output_dim); out = out.transpose(1, 2)
        else:
            out = x.transpose(1, 3); out = self.temporal_proj(out); out = self.output_proj(out.transpose(1, 3))
        return out

# ===============================
# 3. 加载所有模型并进行评估
# ===============================
print("\n--- 开始加载所有模型进行对比评估 ---")
# --- 实例化所有模型 ---
print("正在实例化模型...")
cnnlstm_model = Seq2SeqCNNLSTM(EncoderCNN(INPUT_CHANNELS, 256 * 8 * 8), DecoderDeconv(1, 512), OUTPUT_LEN).to(device)
convlstm_model = Seq2SeqConvLSTM(INPUT_CHANNELS, 1, 128, (3, 3), 3, OUTPUT_LEN).to(device)
transformer_model = SpatioTemporalTransformer(image_size=TARGET_SIZE, patch_size=(PATCH_SIZE, PATCH_SIZE),num_channels=INPUT_CHANNELS, output_channels=1, input_len=INPUT_LEN,output_len=OUTPUT_LEN, dim=DIM, depth=DEPTH, heads=HEADS,mlp_dim=MLP_DIM).to(device)
adj_matrix = get_normalized_adj(TARGET_SIZE[0], TARGET_SIZE[1]).to(device)
num_nodes = TARGET_SIZE[0] * TARGET_SIZE[1]
mmstgcn_model = MultiModalSTGCN(num_nodes=num_nodes, in_channels=INPUT_CHANNELS,out_channels_block1=STGCN_BLOCK1_CHANNELS, out_channels_block2=STGCN_BLOCK2_CHANNELS,num_timesteps_input=INPUT_LEN, num_timesteps_output=OUTPUT_LEN,H=TARGET_SIZE[0], W=TARGET_SIZE[1], A_hat=adj_matrix).to(device)
staeformer_model = AdaptedSTAEformer(**STAEFORMER_MODEL_ARGS).to(device)

# --- 加载已训练好的权重 ---
try:
    print("正在加载权重...")
    cnnlstm_model.load_state_dict(torch.load('best_cnnlstm_multichannel_model.pth', map_location=device))
    convlstm_model.load_state_dict(torch.load('best_convlstm_multichannel_model.pth', map_location=device))
    transformer_model.load_state_dict(torch.load(f'best_transformer_multichannel_model_{REGION_NAME}.pth', map_location=device))
    mmstgcn_model.load_state_dict(torch.load(f'best_mm_stgcn_model_{REGION_NAME}.pth', map_location=device))
    staeformer_model.load_state_dict(torch.load(f'best_staeformer_adapted_model_{REGION_NAME}_1.pth', map_location=device))
    print("所有模型权重加载成功！")
except FileNotFoundError as e:
    print(f"错误：找不到模型权重文件 - {e}。请确保所有模型都已训练并保存。")
    exit()
'''
# --- 统一评估 ---
cnnlstm_model.eval(); convlstm_model.eval(); transformer_model.eval(); mmstgcn_model.eval(); staeformer_model.eval()
X_val_sample, y_val_sample = next(iter(val_loader))
X_val_sample = X_val_sample.to(device)

print("正在生成预测...")
with torch.no_grad():
    pred_norm_cnnlstm = cnnlstm_model(X_val_sample)
    pred_norm_convlstm = convlstm_model(X_val_sample)
    pred_norm_transformer = transformer_model(X_val_sample)
    pred_norm_mmstgcn = mmstgcn_model(X_val_sample)
    B, T_in, C_in, H, W = X_val_sample.shape; N = H * W
    X_val_for_stae = X_val_sample.permute(0, 1, 3, 4, 2).reshape(B, T_in, N, C_in)
    pred_norm_staeformer = staeformer_model(X_val_for_stae)

# --- 反标准化 ---
target_maps_np = (y_val_sample[0].cpu().numpy() * disp_sigma + disp_mu).squeeze(1)
pred_maps_cnnlstm_np = (pred_norm_cnnlstm[0].cpu().numpy() * disp_sigma + disp_mu).squeeze(1)
pred_maps_convlstm_np = (pred_norm_convlstm[0].cpu().numpy() * disp_sigma + disp_mu).squeeze(1)
pred_maps_transformer_np = (pred_norm_transformer[0].cpu().numpy() * disp_sigma + disp_mu).squeeze(1)
pred_maps_mmstgcn_np = (pred_norm_mmstgcn[0].cpu().numpy() * disp_sigma + disp_mu).squeeze(1)
B_out, T_out, N_out, _ = pred_norm_staeformer.shape; H, W = TARGET_SIZE
pred_norm_staeformer_reshaped = pred_norm_staeformer.reshape(B_out, T_out, H, W, 1).permute(0, 1, 4, 2, 3)
pred_maps_staeformer_np = (pred_norm_staeformer_reshaped[0].cpu().numpy() * disp_sigma + disp_mu).squeeze(1)
'''
# --- 统一评估（整集）---
cnnlstm_model.eval(); convlstm_model.eval(); transformer_model.eval(); mmstgcn_model.eval(); staeformer_model.eval()

print("\n在整个验证集上生成预测...")
all_targets_norm = []
preds_cnnlstm = []
preds_convlstm = []
preds_transformer = []
preds_mmstgcn = []
preds_staeformer = []

with torch.no_grad():
    for batch_X, batch_y in tqdm(val_loader, desc="Evaluating"):
        batch_X = batch_X.to(device)
        batch_y = batch_y.to(device)
        all_targets_norm.append(batch_y)

        # 这几类模型统一输出到 [B, T_out, 1, H, W]
        p = cnnlstm_model(batch_X)
        if p.dim() == 4: p = p.unsqueeze(1)   # [B,1,H,W] -> [B,1,1,H,W]
        preds_cnnlstm.append(p)

        p = convlstm_model(batch_X)
        if p.dim() == 4: p = p.unsqueeze(1)
        preds_convlstm.append(p)

        p = transformer_model(batch_X)
        if p.dim() == 4: p = p.unsqueeze(1)
        preds_transformer.append(p)

        p = mmstgcn_model(batch_X)
        if p.dim() == 4: p = p.unsqueeze(1)
        preds_mmstgcn.append(p)

        # STAEformer 需要改形状：输入 [B,T_in,C,H,W] -> [B,T_in,N,C]，输出还原回 [B,T_out,1,H,W]
        B, T_in, C_in, H, W = batch_X.shape
        N = H * W
        X_stae = batch_X.permute(0, 1, 3, 4, 2).reshape(B, T_in, N, C_in)  # [B,T_in,N,C]
        p = staeformer_model(X_stae)                                       # [B,T_out,N] 或 [B,T_out,N,1]
        if p.dim() == 3:
            p = p.unsqueeze(-1)                                            # -> [B,T_out,N,1]
        T_out = p.shape[1]
        p = p.reshape(B, T_out, H, W, 1).permute(0, 1, 4, 2, 3).contiguous()  # -> [B,T_out,1,H,W]
        preds_staeformer.append(p)

# --- 拼接整集 ---
all_targets_norm = torch.cat(all_targets_norm, dim=0)          # [N, T_out, 1, H, W]
pred_norm_cnnlstm = torch.cat(preds_cnnlstm, dim=0)            # [N, T_out, 1, H, W]
pred_norm_convlstm = torch.cat(preds_convlstm, dim=0)
pred_norm_transformer = torch.cat(preds_transformer, dim=0)
pred_norm_mmstgcn = torch.cat(preds_mmstgcn, dim=0)
pred_norm_staeformer = torch.cat(preds_staeformer, dim=0)

# --- 反标准化（整集）---
target_maps_np           = (all_targets_norm.cpu().numpy()       * disp_sigma + disp_mu)
pred_maps_cnnlstm_np     = (pred_norm_cnnlstm.cpu().numpy()      * disp_sigma + disp_mu)
pred_maps_convlstm_np    = (pred_norm_convlstm.cpu().numpy()     * disp_sigma + disp_mu)
pred_maps_transformer_np = (pred_norm_transformer.cpu().numpy()  * disp_sigma + disp_mu)
pred_maps_mmstgcn_np     = (pred_norm_mmstgcn.cpu().numpy()      * disp_sigma + disp_mu)
pred_maps_staeformer_np  = (pred_norm_staeformer.cpu().numpy()   * disp_sigma + disp_mu)

print("Done. Shapes:",
      "\n  target:", target_maps_np.shape,
      "\n  cnnlstm:", pred_maps_cnnlstm_np.shape,
      "\n  convlstm:", pred_maps_convlstm_np.shape,
      "\n  transformer:", pred_maps_transformer_np.shape,
      "\n  mmstgcn:", pred_maps_mmstgcn_np.shape,
      "\n  staeformer:", pred_maps_staeformer_np.shape)

# The full validation-set outputs are [N_val, T_out, 1, H, W].
# Remove the singleton channel axis so downstream indexing is consistent.
target_maps_np = np.squeeze(target_maps_np, axis=2)
pred_maps_cnnlstm_np = np.squeeze(pred_maps_cnnlstm_np, axis=2)
pred_maps_convlstm_np = np.squeeze(pred_maps_convlstm_np, axis=2)
pred_maps_transformer_np = np.squeeze(pred_maps_transformer_np, axis=2)
pred_maps_mmstgcn_np = np.squeeze(pred_maps_mmstgcn_np, axis=2)
pred_maps_staeformer_np = np.squeeze(pred_maps_staeformer_np, axis=2)

# Statistics use the whole validation set; rendered figures use one sample.
plot_sample_idx = 0
target_maps_plot = target_maps_np[plot_sample_idx]
pred_maps_cnnlstm_plot = pred_maps_cnnlstm_np[plot_sample_idx]
pred_maps_convlstm_plot = pred_maps_convlstm_np[plot_sample_idx]
pred_maps_transformer_plot = pred_maps_transformer_np[plot_sample_idx]
pred_maps_mmstgcn_plot = pred_maps_mmstgcn_np[plot_sample_idx]
pred_maps_staeformer_plot = pred_maps_staeformer_np[plot_sample_idx]

# ==============================================================================
# 4.A: 量化指标评估模块
# ==============================================================================
print(f"\n--- 开始计算所有模型的量化评估指标 ---")
predictions_for_quant = {
    "CNN-LSTM": pred_maps_cnnlstm_np, "ConvLSTM": pred_maps_convlstm_np,
    "AC-STGCN": pred_maps_mmstgcn_np, "AC-STAEformer": pred_maps_staeformer_np,
    "APT (Ours)": pred_maps_transformer_np
}
quant_results = []
for model_name, pred_maps in predictions_for_quant.items():
    for t_step_idx in range(OUTPUT_LEN):
        true_flat = target_maps_np[:, t_step_idx, :, :].reshape(-1); pred_flat = pred_maps[:, t_step_idx, :, :].reshape(-1)
        rmse = np.sqrt(np.mean((true_flat - pred_flat) ** 2))
        mae = mean_absolute_error(true_flat, pred_flat); r2 = r2_score(true_flat, pred_flat)
        quant_results.append({'Model': model_name, 'Time Step': f"t+{t_step_idx+1}", 'RMSE': rmse, 'MAE': mae, 'R2': r2})
results_df = pd.DataFrame(quant_results)
print("\n" + "=" * 55 + "\n" + " 性能对比 (Performance Comparison) ".center(55, "=") + "\n" + "=" * 55)
print(results_df.pivot_table(index='Model', columns='Time Step', values=['RMSE', 'MAE', 'R2']).to_string(float_format="%.4f"))

# ==============================================================================
# 4.B: 节点时序对比图
# ==============================================================================
print("\n--- 正在绘制节点时序对比图 ---")
true_flat = target_maps_plot.reshape(OUTPUT_LEN, -1)
pred_flat_cnnlstm = pred_maps_cnnlstm_plot.reshape(OUTPUT_LEN, -1)
pred_flat_convlstm = pred_maps_convlstm_plot.reshape(OUTPUT_LEN, -1)
pred_flat_mmstgcn = pred_maps_mmstgcn_plot.reshape(OUTPUT_LEN, -1)
pred_flat_staeformer = pred_maps_staeformer_plot.reshape(OUTPUT_LEN, -1)
pred_flat_transformer = pred_maps_transformer_plot.reshape(OUTPUT_LEN, -1)
nodes_to_plot = [500, 1000, 1500, 2000, 2500, 3000]

fig, axes = plt.subplots(2, 3, figsize=(20, 10), sharex=True)
fig.suptitle('Comparative Analysis of Prediction Models for Selected Nodes', fontsize=20, y=0.98)
axes = axes.flatten()

for i, node in enumerate(nodes_to_plot):
    ax = axes[i]
    ax.plot(range(1, OUTPUT_LEN + 1), true_flat[:, node], 'o-', color='black', label='Ground Truth', linewidth=2.5, zorder=10)
    ax.plot(range(1, OUTPUT_LEN + 1), pred_flat_cnnlstm[:, node], 'x--', color='red', label='CNN-LSTM')
    ax.plot(range(1, OUTPUT_LEN + 1), pred_flat_convlstm[:, node], 's-.', color='green', label='ConvLSTM')
    ax.plot(range(1, OUTPUT_LEN + 1), pred_flat_mmstgcn[:, node], 'd:', color='orange', label='AC-STGCN')
    ax.plot(range(1, OUTPUT_LEN + 1), pred_flat_staeformer[:, node], 'p--', color='purple', label='AC-STAEformer')
    ax.plot(range(1, OUTPUT_LEN + 1), pred_flat_transformer[:, node], '^-', color='blue', label='APT (Ours)', linewidth=2)
    ax.set_title(f"Node {node}", fontsize=14); ax.grid(True, linestyle='--', alpha=0.6)
    ax.set_xticks(range(1, OUTPUT_LEN + 1))

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, -0.01), ncol=len(labels), fontsize=12)
fig.text(0.5, 0.04, 'Prediction Step', ha='center', va='center', fontsize=16)
fig.text(0.08, 0.5, 'Displacement (mm)', ha='center', va='center', rotation='vertical', fontsize=16)

plt.tight_layout(rect=[0.1, 0.08, 1, 0.95])
plt.savefig("model_comparison_node_timeseries.png", dpi=300); plt.show()

# ==============================================================================
# 4.C: 带相似度标注的位移地图对比图
# ==============================================================================
print("\n--- 正在绘制带SSIM/Corr标注的位移地图对比图 ---")
def calculate_similarity_metrics(true_map, pred_map):
    true_map = true_map.astype(np.float64); pred_map = pred_map.astype(np.float64); data_range = true_map.max() - true_map.min()
    if data_range == 0: return 1.0, 1.0
    ssim_score = ssim(true_map, pred_map, data_range=data_range); correlation, _ = pearsonr(true_map.flatten(), pred_map.flatten()); return ssim_score, correlation

timesteps_to_plot = {"t+1": 0, "t+5": 4, "t+10": 9}
models_to_plot = {
    "Ground Truth": target_maps_plot, "CNN-LSTM": pred_maps_cnnlstm_plot, "ConvLSTM": pred_maps_convlstm_plot,
    "AC-STGCN": pred_maps_mmstgcn_plot, "AC-STAEformer": pred_maps_staeformer_plot, "APT (Ours)": pred_maps_transformer_plot
}
num_cols = len(models_to_plot)
fig, axes = plt.subplots(3, num_cols, figsize=(5.5 * num_cols, 15), sharex=True, sharey=True)
all_maps_for_plotting = [maps[t_idx] for t_idx in timesteps_to_plot.values() for maps in models_to_plot.values()]
vmin = np.min(all_maps_for_plotting); vmax = np.max(all_maps_for_plotting)
fig.suptitle('Comparative Analysis of Predicted Displacement Maps', fontsize=24, y=0.95)
model_names_list = list(models_to_plot.keys())
for row, (t_label, t_idx) in enumerate(timesteps_to_plot.items()):
    true_map_for_step = models_to_plot["Ground Truth"][t_idx]
    for col, model_name in enumerate(model_names_list):
        ax = axes[row, col]; map_to_show = models_to_plot[model_name][t_idx]
        im = ax.imshow(map_to_show, cmap='viridis', vmin=vmin, vmax=vmax)
        if model_name != "Ground Truth":
            ssim_val, corr_val = calculate_similarity_metrics(true_map_for_step, map_to_show)
            score_text = f"SSIM: {ssim_val:.3f}\nCorr: {corr_val:.3f}"
            ax.text(0.05, 0.95, score_text, transform=ax.transAxes, fontsize=12, verticalalignment='top', color='white', bbox=dict(boxstyle='round,pad=0.3', facecolor='black', alpha=0.5))
        if row == 0: ax.set_title(model_name, fontsize=16, pad=10)
        if col == 0: ax.set_ylabel(f"Step {t_label}", fontsize=16, labelpad=20)
        ax.set_xticks([]); ax.set_yticks([])
plt.tight_layout(rect=[0.03, 0.03, 0.9, 0.93])
cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7]); cbar = fig.colorbar(im, cax=cbar_ax)
cbar.set_label('Displacement (mm)', rotation=270, labelpad=20, fontsize=14)
plt.savefig("model_comparison_displacement_maps_with_scores.png", dpi=300); plt.show()


################################################################################
# 4.D: 5x4 深度对比分析图
################################################################################
print("\n--- 开始生成 5x4 模型性能深度对比分析图 ---")
y_true_all = target_maps_np.flatten()
predictions_flat = {
    "CNN-LSTM": pred_maps_cnnlstm_np.flatten(), "ConvLSTM": pred_maps_convlstm_np.flatten(),
    "AC-STGCN": pred_maps_mmstgcn_np.flatten(), "AC-STAEformer": pred_maps_staeformer_np.flatten(),
    "APT (Ours)": pred_maps_transformer_np.flatten()
}
model_names_for_plot = ["CNN-LSTM", "ConvLSTM", "AC-STGCN", "AC-STAEformer", "APT (Ours)"]
column_titles = ["Scatter: True vs. Predicted", "Residual Plot", "Binned MAE Analysis", "Binned Residuals Boxplot"]

fig, axes = plt.subplots(5, 4, figsize=(20, 26), sharex='col', gridspec_kw={'height_ratios': [1, 1, 1, 1, 1]})
fig.suptitle('In-Depth Performance Comparison of All Models', fontsize=24, y=0.99)

all_residuals_baseline = np.concatenate([v - y_true_all for k, v in predictions_flat.items() if k != "APT (Ours)"])
y_lim_unified = (-np.abs(all_residuals_baseline).max() * 1.1, np.abs(all_residuals_baseline).max() * 1.1)

for i in range(5):
    for j in range(4):
        ax = axes[i, j]; model_name = model_names_for_plot[i]; y_pred = predictions_flat[model_name]; residuals = y_pred - y_true_all
        if i == 0: ax.set_title(column_titles[j], fontsize=16, pad=20)
        if j == 0: ax.set_ylabel(model_name, fontsize=16, labelpad=20)

        if j == 0:
            ax.scatter(y_true_all, y_pred, s=1, alpha=0.1, c='blue')
            diag_line_min = min(y_true_all.min(), y_pred.min()); diag_line_max = max(y_true_all.max(), y_pred.max())
            ax.plot([diag_line_min, diag_line_max], [diag_line_min, diag_line_max], 'r--', linewidth=1)
            ax.set_aspect('equal', 'box'); ax.grid(True, linestyle='--');
            if i == 4: ax.set_xlabel("True (mm)", fontsize=12)
        elif j == 1:
            ax.scatter(y_true_all, residuals, s=1, alpha=0.1, c='blue'); ax.axhline(0, color='r', linestyle='--', linewidth=1)
            ax.set_ylim(y_lim_unified); ax.grid(True, linestyle='--');
            if i == 4: ax.set_xlabel("True (mm)", fontsize=12)
        elif j == 2:
            df_temp_c = pd.DataFrame({'true': y_true_all, 'residuals': residuals}); num_bins = 15
            bins = np.linspace(y_true_all.min(), y_true_all.max(), num_bins + 1)
            df_temp_c['bin_idx'] = pd.cut(df_temp_c['true'], bins=bins, labels=False, include_lowest=True)
            binned_mae = df_temp_c.groupby('bin_idx')['residuals'].apply(lambda x: np.mean(np.abs(x)))
            bin_centers = (bins[:-1] + bins[1:]) / 2; valid_indices = binned_mae.index.dropna().astype(int)
            valid_bin_centers = bin_centers[valid_indices]
            ax.plot(valid_bin_centers, binned_mae.dropna(), marker='o', linestyle='-'); ax.set_ylim(y_lim_unified)
            ax.grid(True, linestyle='--');
            if i == 4: ax.set_xlabel("True Bin (mm)", fontsize=12)
        elif j == 3:
            df_temp_d = pd.DataFrame({'true': y_true_all, 'residuals': residuals}); num_bins = 15
            bins = np.linspace(y_true_all.min(), y_true_all.max(), num_bins + 1)
            df_temp_d['bin_idx'] = pd.cut(df_temp_d['true'], bins=bins, labels=False, include_lowest=True)
            residuals_by_bin = [group['residuals'].tolist() for name, group in df_temp_d.groupby('bin_idx')]
            bin_centers_for_labels = (bins[:-1] + bins[1:]) / 2
            non_empty_data, non_empty_positions = [], []
            for idx, data in enumerate(residuals_by_bin):
                if data: non_empty_data.append(data); non_empty_positions.append(idx + 1)
            if non_empty_data:
                ax.boxplot(non_empty_data, showfliers=False, widths=0.6, positions=non_empty_positions)
                ax.axhline(0, color='r', linestyle='--', linewidth=1)
                tick_positions = np.arange(1, num_bins + 1)
                xtick_labels = [f"{center:.1f}" for center in bin_centers_for_labels]
                ax.set_xticks(tick_positions); ax.set_xticklabels(xtick_labels, rotation=45, ha="right")
            ax.set_ylim(y_lim_unified); ax.grid(axis='y', linestyle='--');
            if i == 4: ax.set_xlabel("True Bin (mm)", fontsize=12)

plt.tight_layout(rect=[0.03, 0.03, 1, 0.96])
plt.savefig("model_performance_deep_analysis_final.png", dpi=300)
print("\n最终的 5x4 模型性能深度对比分析图已保存到 'm  odel_performance_deep_analysis_final.png'")
plt.show()
print("\n全部评估流程完成。")
