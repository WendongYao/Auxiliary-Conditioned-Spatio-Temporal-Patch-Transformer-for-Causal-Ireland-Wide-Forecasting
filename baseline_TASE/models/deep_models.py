from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class CNNEncoder(nn.Module):
    def __init__(self, input_channels: int, image_size: tuple[int, int], hidden_dim: int, lstm_layers: int = 2):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(input_channels, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )
        with torch.no_grad():
            dummy = torch.zeros(1, input_channels, *image_size)
            feature_map = self.cnn(dummy)
        self.feature_shape = feature_map.shape[1:]
        self.feature_dim = int(np.prod(self.feature_shape))
        self.lstm = nn.LSTM(
            input_size=self.feature_dim,
            hidden_size=hidden_dim,
            num_layers=lstm_layers,
            batch_first=True,
            dropout=0.2 if lstm_layers > 1 else 0.0,
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, steps, channels, height, width = x.shape
        x = x.reshape(batch_size * steps, channels, height, width)
        feature_map = self.cnn(x)
        feature_seq = feature_map.reshape(batch_size, steps, -1)
        _, (hidden, cell) = self.lstm(feature_seq)
        return hidden, cell


class CNNDecoder(nn.Module):
    def __init__(self, feature_shape: tuple[int, int, int], hidden_dim: int, output_len: int, lstm_layers: int = 2):
        super().__init__()
        channels, height, width = feature_shape
        self.feature_shape = feature_shape
        self.output_len = output_len
        self.lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=lstm_layers,
            batch_first=True,
            dropout=0.2 if lstm_layers > 1 else 0.0,
        )
        self.fc = nn.Linear(hidden_dim, channels * height * width)
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(channels, 128, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, kernel_size=3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 1, kernel_size=3, stride=2, padding=1, output_padding=1),
        )

    def forward(self, hidden: torch.Tensor, cell: torch.Tensor) -> torch.Tensor:
        batch_size = hidden.shape[1]
        decoder_input = torch.zeros(batch_size, self.output_len, hidden.shape[-1], device=hidden.device)
        sequence, _ = self.lstm(decoder_input, (hidden, cell))
        outputs = []
        channels, height, width = self.feature_shape
        for step in range(self.output_len):
            decoded = self.fc(sequence[:, step]).reshape(batch_size, channels, height, width)
            outputs.append(self.deconv(decoded))
        return torch.stack(outputs, dim=1)


class CNNLSTMForecaster(nn.Module):
    def __init__(self, input_channels: int, image_size: tuple[int, int], output_len: int, hidden_dim: int = 512):
        super().__init__()
        self.encoder = CNNEncoder(input_channels, image_size, hidden_dim)
        self.decoder = CNNDecoder(self.encoder.feature_shape, hidden_dim, output_len)

    def forward(self, x: torch.Tensor, metadata: dict[str, torch.Tensor] | None = None) -> torch.Tensor:
        del metadata
        hidden, cell = self.encoder(x)
        return self.decoder(hidden, cell)


class ConvLSTMCell(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, kernel_size: tuple[int, int] = (3, 3), bias: bool = True):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.conv = nn.Conv2d(
            in_channels=input_dim + hidden_dim,
            out_channels=4 * hidden_dim,
            kernel_size=kernel_size,
            padding=(kernel_size[0] // 2, kernel_size[1] // 2),
            bias=bias,
        )

    def forward(self, input_tensor: torch.Tensor, state: tuple[torch.Tensor, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        h_cur, c_cur = state
        combined = torch.cat([input_tensor, h_cur], dim=1)
        gates = self.conv(combined)
        i_gate, f_gate, o_gate, g_gate = torch.split(gates, self.hidden_dim, dim=1)
        i_gate = torch.sigmoid(i_gate)
        f_gate = torch.sigmoid(f_gate)
        o_gate = torch.sigmoid(o_gate)
        g_gate = torch.tanh(g_gate)
        c_next = f_gate * c_cur + i_gate * g_gate
        h_next = o_gate * torch.tanh(c_next)
        return h_next, c_next

    def init_hidden(self, batch_size: int, image_size: tuple[int, int], device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        height, width = image_size
        return (
            torch.zeros(batch_size, self.hidden_dim, height, width, device=device),
            torch.zeros(batch_size, self.hidden_dim, height, width, device=device),
        )


class ConvLSTMForecaster(nn.Module):
    def __init__(
        self,
        input_channels: int,
        output_len: int,
        hidden_dim: int = 128,
        num_layers: int = 3,
    ):
        super().__init__()
        self.output_len = output_len
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.initial_conv = nn.Conv2d(input_channels, hidden_dim, kernel_size=1)
        self.encoder_cells = nn.ModuleList(
            [ConvLSTMCell(hidden_dim, hidden_dim) for _ in range(num_layers)]
        )
        self.decoder_cells = nn.ModuleList(
            [ConvLSTMCell(hidden_dim, hidden_dim) for _ in range(num_layers)]
        )
        self.final_conv = nn.Conv2d(hidden_dim, 1, kernel_size=1)

    def forward(self, x: torch.Tensor, metadata: dict[str, torch.Tensor] | None = None) -> torch.Tensor:
        del metadata
        batch_size, _, _, height, width = x.shape
        device = x.device
        hidden_states = [cell.init_hidden(batch_size, (height, width), device) for cell in self.encoder_cells]

        for time_step in range(x.shape[1]):
            current = self.initial_conv(x[:, time_step])
            for layer_index, cell in enumerate(self.encoder_cells):
                hidden_states[layer_index] = cell(current, hidden_states[layer_index])
                current = hidden_states[layer_index][0]

        decoder_input = torch.zeros(batch_size, self.hidden_dim, height, width, device=device)
        outputs = []
        for _ in range(self.output_len):
            current = decoder_input
            for layer_index, cell in enumerate(self.decoder_cells):
                hidden_states[layer_index] = cell(current, hidden_states[layer_index])
                current = hidden_states[layer_index][0]
            outputs.append(self.final_conv(current))
        return torch.stack(outputs, dim=1)


def build_normalized_grid_adjacency(height: int, width: int) -> torch.Tensor:
    num_nodes = height * width
    adjacency = np.zeros((num_nodes, num_nodes), dtype=np.float32)
    for row in range(height):
        for col in range(width):
            source = row * width + col
            for delta_row in (-1, 0, 1):
                for delta_col in (-1, 0, 1):
                    if delta_row == 0 and delta_col == 0:
                        continue
                    next_row = row + delta_row
                    next_col = col + delta_col
                    if 0 <= next_row < height and 0 <= next_col < width:
                        target = next_row * width + next_col
                        adjacency[source, target] = 1.0

    adjacency = adjacency + np.eye(num_nodes, dtype=np.float32)
    degree = adjacency.sum(axis=1)
    degree_inv_sqrt = np.power(degree, -0.5, where=degree > 0)
    degree_inv_sqrt[~np.isfinite(degree_inv_sqrt)] = 0.0
    degree_matrix = np.diag(degree_inv_sqrt.astype(np.float32))
    normalized = degree_matrix @ adjacency @ degree_matrix
    return torch.from_numpy(normalized).float()


class TemporalConvUnit(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3):
        super().__init__()
        padding = (kernel_size - 1) // 2
        self.conv_in = nn.Conv2d(in_channels, out_channels, (1, kernel_size), padding=(0, padding))
        self.conv_out = nn.Conv2d(in_channels, out_channels, (1, kernel_size), padding=(0, padding))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv_in(x).sigmoid() * self.conv_out(x)


class STConvBlock(nn.Module):
    def __init__(self, in_channels: int, hidden_channels: int, out_channels: int, num_nodes: int, num_timesteps: int, adjacency: torch.Tensor):
        super().__init__()
        self.temporal1 = TemporalConvUnit(in_channels, hidden_channels)
        self.register_buffer("adjacency", adjacency)
        self.gcn_weight = nn.Parameter(torch.randn(hidden_channels, hidden_channels))
        self.temporal2 = TemporalConvUnit(hidden_channels, out_channels)
        self.residual = nn.Conv2d(in_channels, out_channels, kernel_size=1) if in_channels != out_channels else nn.Identity()
        self.layer_norm = nn.LayerNorm([out_channels, num_nodes, num_timesteps])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.residual(x)
        x = self.temporal1(x)
        x = torch.einsum("bcnl,nm->bcml", x, self.adjacency)
        x = torch.einsum("cd,bdml->bcml", self.gcn_weight, x)
        x = self.temporal2(x.relu())
        return self.layer_norm(x + residual)


class ACSTGCN(nn.Module):
    def __init__(
        self,
        input_channels: int,
        image_size: tuple[int, int],
        input_len: int,
        output_len: int,
        block1_channels: int = 64,
        block2_channels: int = 16,
    ):
        super().__init__()
        height, width = image_size
        adjacency = build_normalized_grid_adjacency(height, width)
        self.height = height
        self.width = width
        self.output_len = output_len
        self.num_nodes = height * width
        self.block1 = STConvBlock(input_channels, 64, block1_channels, self.num_nodes, input_len, adjacency)
        self.block2 = STConvBlock(block1_channels, 64, block2_channels, self.num_nodes, input_len, adjacency)
        self.output_fc = nn.Linear(block2_channels * input_len, output_len)

    def forward(self, x: torch.Tensor, metadata: dict[str, torch.Tensor] | None = None) -> torch.Tensor:
        del metadata
        batch_size, _, channels, height, width = x.shape
        x = x.permute(0, 2, 3, 4, 1).reshape(batch_size, channels, self.num_nodes, -1)
        x = self.block1(x)
        x = self.block2(x)
        x = x.permute(0, 2, 1, 3).reshape(batch_size, self.num_nodes, -1)
        x = self.output_fc(x).permute(0, 2, 1).reshape(batch_size, self.output_len, 1, height, width)
        return x


class AttentionLayer(nn.Module):
    def __init__(self, model_dim: int, num_heads: int = 1, mask: bool = False):
        super().__init__()
        self.model_dim = model_dim
        self.num_heads = num_heads
        self.mask = mask
        self.head_dim = model_dim // num_heads
        self.to_q = nn.Linear(model_dim, model_dim)
        self.to_k = nn.Linear(model_dim, model_dim)
        self.to_v = nn.Linear(model_dim, model_dim)
        self.out_proj = nn.Linear(model_dim, model_dim)

    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
        batch_size = query.shape[0]
        target_length = query.shape[-2]
        source_length = key.shape[-2]

        query = self.to_q(query)
        key = self.to_k(key)
        value = self.to_v(value)
        query = torch.cat(torch.split(query, self.head_dim, dim=-1), dim=0)
        key = torch.cat(torch.split(key, self.head_dim, dim=-1), dim=0)
        value = torch.cat(torch.split(value, self.head_dim, dim=-1), dim=0)

        scores = (query @ key.transpose(-1, -2)) / math.sqrt(self.head_dim)
        if self.mask:
            mask = torch.ones(target_length, source_length, dtype=torch.bool, device=scores.device).tril()
            scores.masked_fill_(~mask, float("-inf"))
        scores = torch.softmax(scores, dim=-1)
        attended = scores @ value
        attended = torch.cat(torch.split(attended, batch_size, dim=0), dim=-1)
        return self.out_proj(attended)


class SelfAttentionBlock(nn.Module):
    def __init__(self, model_dim: int, feed_forward_dim: int, num_heads: int, dropout: float = 0.0, mask: bool = False):
        super().__init__()
        self.attention = AttentionLayer(model_dim, num_heads, mask)
        self.feed_forward = nn.Sequential(
            nn.Linear(model_dim, feed_forward_dim),
            nn.ReLU(inplace=True),
            nn.Linear(feed_forward_dim, model_dim),
        )
        self.norm1 = nn.LayerNorm(model_dim)
        self.norm2 = nn.LayerNorm(model_dim)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, axis: int) -> torch.Tensor:
        x = x.transpose(axis, -2)
        residual = x
        x = self.attention(x, x, x)
        x = self.norm1(residual + self.dropout1(x))
        residual = x
        x = self.feed_forward(x)
        x = self.norm2(residual + self.dropout2(x))
        return x.transpose(axis, -2)


class ACSTAEformer(nn.Module):
    def __init__(
        self,
        input_channels: int,
        image_size: tuple[int, int],
        input_len: int,
        output_len: int,
        input_embedding_dim: int = 8,
        spatial_embedding_dim: int = 4,
        adaptive_embedding_dim: int = 4,
        feed_forward_dim: int = 32,
        num_heads: int = 1,
        num_layers: int = 1,
        dropout: float = 0.1,
        use_mixed_proj: bool = True,
    ):
        super().__init__()
        height, width = image_size
        self.height = height
        self.width = width
        self.num_nodes = height * width
        self.in_steps = input_len
        self.out_steps = output_len
        self.input_dim = input_channels
        self.output_dim = 1
        self.model_dim = input_embedding_dim + spatial_embedding_dim + adaptive_embedding_dim
        self.use_mixed_proj = use_mixed_proj

        self.input_proj = nn.Linear(input_channels, input_embedding_dim)
        self.node_embedding = nn.Parameter(torch.empty(self.num_nodes, spatial_embedding_dim))
        nn.init.xavier_uniform_(self.node_embedding)
        self.adaptive_embedding = nn.Parameter(torch.empty(input_len, self.num_nodes, adaptive_embedding_dim))
        nn.init.xavier_uniform_(self.adaptive_embedding)

        self.temporal_blocks = nn.ModuleList(
            [SelfAttentionBlock(self.model_dim, feed_forward_dim, num_heads, dropout) for _ in range(num_layers)]
        )
        self.spatial_blocks = nn.ModuleList(
            [SelfAttentionBlock(self.model_dim, feed_forward_dim, num_heads, dropout) for _ in range(num_layers)]
        )

        if use_mixed_proj:
            self.output_proj = nn.Linear(input_len * self.model_dim, output_len * self.output_dim)
        else:
            self.temporal_proj = nn.Linear(input_len, output_len)
            self.output_proj = nn.Linear(self.model_dim, self.output_dim)

    def forward(self, x: torch.Tensor, metadata: dict[str, torch.Tensor] | None = None) -> torch.Tensor:
        del metadata
        batch_size, steps, channels, height, width = x.shape
        x = x.permute(0, 1, 3, 4, 2).reshape(batch_size, steps, self.num_nodes, channels)
        x = self.input_proj(x)

        node_emb = self.node_embedding.expand(batch_size, steps, self.num_nodes, -1)
        adaptive_emb = self.adaptive_embedding.expand(batch_size, -1, -1, -1)
        x = torch.cat([x, node_emb, adaptive_emb], dim=-1)

        for block in self.temporal_blocks:
            x = block(x, axis=1)
        for block in self.spatial_blocks:
            x = block(x, axis=2)

        if self.use_mixed_proj:
            x = x.transpose(1, 2).reshape(batch_size, self.num_nodes, self.in_steps * self.model_dim)
            x = self.output_proj(x).view(batch_size, self.num_nodes, self.out_steps, self.output_dim)
            x = x.transpose(1, 2)
        else:
            x = x.transpose(1, 3)
            x = self.temporal_proj(x)
            x = self.output_proj(x.transpose(1, 3))

        return x.reshape(batch_size, self.out_steps, height, width, 1).permute(0, 1, 4, 2, 3)


class APTTransformer(nn.Module):
    def __init__(
        self,
        input_channels: int,
        image_size: tuple[int, int],
        input_len: int,
        output_len: int,
        patch_size: int = 8,
        dim: int = 512,
        depth: int = 6,
        heads: int = 8,
        mlp_dim: int = 512,
    ):
        super().__init__()
        height, width = image_size
        if height % patch_size != 0 or width % patch_size != 0:
            raise ValueError("Image dimensions must be divisible by patch_size")

        self.height = height
        self.width = width
        self.patch_size = patch_size
        self.input_len = input_len
        self.output_len = output_len
        self.num_patch_rows = height // patch_size
        self.num_patch_cols = width // patch_size
        self.num_patches = self.num_patch_rows * self.num_patch_cols
        self.patch_dim = input_channels * patch_size * patch_size

        self.patch_norm = nn.LayerNorm(self.patch_dim)
        self.patch_proj = nn.Linear(self.patch_dim, dim)
        self.patch_out_norm = nn.LayerNorm(dim)
        self.pos_embedding = nn.Parameter(torch.randn(1, input_len * self.num_patches, dim))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=heads,
            dim_feedforward=mlp_dim,
            dropout=0.1,
            batch_first=True,
            activation="gelu",
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.decoder = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, self.patch_dim))
        self.final_conv = nn.Conv2d(input_channels, 1, kernel_size=1)

    def _patchify(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, steps, channels, height, width = x.shape
        x = x.reshape(
            batch_size,
            steps,
            channels,
            self.num_patch_rows,
            self.patch_size,
            self.num_patch_cols,
            self.patch_size,
        )
        x = x.permute(0, 1, 3, 5, 4, 6, 2)
        return x.reshape(batch_size, steps, self.num_patches, self.patch_dim)

    def _unpatchify(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.shape[0]
        x = x.reshape(
            batch_size,
            self.output_len,
            self.num_patch_rows,
            self.num_patch_cols,
            self.patch_size,
            self.patch_size,
            -1,
        )
        x = x.permute(0, 1, 6, 2, 4, 3, 5)
        return x.reshape(batch_size, self.output_len, -1, self.height, self.width)

    def forward(self, x: torch.Tensor, metadata: dict[str, torch.Tensor] | None = None) -> torch.Tensor:
        del metadata
        x = self._patchify(x)
        batch_size, steps, num_patches, _ = x.shape
        x = self.patch_norm(x)
        x = self.patch_proj(x)
        x = self.patch_out_norm(x)
        x = x.reshape(batch_size, steps * num_patches, -1)
        x = x + self.pos_embedding[:, : steps * num_patches]
        x = self.transformer(x)
        output_tokens = x[:, : self.output_len * num_patches]
        output_patches = self.decoder(output_tokens).reshape(batch_size, self.output_len, num_patches, self.patch_dim)
        image_sequence = self._unpatchify(output_patches)
        batch_size, out_steps, channels, height, width = image_sequence.shape
        image_sequence = image_sequence.reshape(batch_size * out_steps, channels, height, width)
        image_sequence = self.final_conv(image_sequence)
        return image_sequence.reshape(batch_size, out_steps, 1, height, width)


class LinearExtrapolationHead(nn.Module):
    def __init__(self, ridge_eps: float = 1e-6):
        super().__init__()
        self.ridge_eps = ridge_eps

    def forward(self, disp_hist: torch.Tensor, hist_times: torch.Tensor, fut_times: torch.Tensor) -> torch.Tensor:
        batch_size, history_steps, height, width = disp_hist.shape
        num_pixels = height * width

        hist_times = hist_times.to(disp_hist.device, dtype=disp_hist.dtype)
        fut_times = fut_times.to(disp_hist.device, dtype=disp_hist.dtype)
        reference_time = hist_times[:, -1:]
        hist_times = hist_times - reference_time
        fut_times = fut_times - reference_time

        design_hist = torch.stack([torch.ones_like(hist_times), hist_times], dim=-1)
        design_fut = torch.stack([torch.ones_like(fut_times), fut_times], dim=-1)

        disp_flat = disp_hist.reshape(batch_size, history_steps, num_pixels)
        xt = design_hist.transpose(1, 2)
        xtx = xt @ design_hist
        eye = torch.eye(2, dtype=disp_hist.dtype, device=disp_hist.device).unsqueeze(0).expand(batch_size, -1, -1)
        coeffs = torch.linalg.solve(xtx + self.ridge_eps * eye, xt @ disp_flat)
        predictions = design_fut @ coeffs
        return predictions.reshape(batch_size, fut_times.shape[1], 1, height, width)


def build_patch_graph_bias(patch_rows: int, patch_cols: int) -> torch.Tensor:
    num_nodes = patch_rows * patch_cols
    graph_bias = np.zeros((num_nodes, num_nodes), dtype=np.float32)
    for source_row in range(patch_rows):
        for source_col in range(patch_cols):
            source = source_row * patch_cols + source_col
            graph_bias[source, source] = 1.0
            for target_row in range(patch_rows):
                for target_col in range(patch_cols):
                    target = target_row * patch_cols + target_col
                    delta_row = abs(source_row - target_row)
                    delta_col = abs(source_col - target_col)
                    if delta_row == 0 and delta_col == 0:
                        continue
                    if max(delta_row, delta_col) <= 1:
                        distance = math.sqrt(delta_row ** 2 + delta_col ** 2)
                        graph_bias[source, target] = 1.0 / (1.0 + distance)
    return torch.from_numpy(graph_bias)


def normalize_adjacency_matrix(adjacency: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    adjacency = adjacency.clamp_min(0.0)
    degree = adjacency.sum(dim=-1, keepdim=True).clamp_min(eps)
    return adjacency / degree


def build_adaptive_patch_adjacency(
    node_embeddings_src: torch.Tensor,
    node_embeddings_dst: torch.Tensor,
    topk: int | None = None,
) -> torch.Tensor:
    adjacency = torch.relu(node_embeddings_src @ node_embeddings_dst.transpose(0, 1))
    if topk is not None and 0 < topk < adjacency.shape[-1]:
        values, indices = torch.topk(adjacency, k=topk, dim=-1)
        masked = torch.zeros_like(adjacency)
        masked.scatter_(1, indices, values)
        adjacency = masked
    adjacency = 0.5 * (adjacency + adjacency.transpose(0, 1))
    eye = torch.eye(adjacency.shape[0], device=adjacency.device, dtype=adjacency.dtype)
    return normalize_adjacency_matrix(adjacency + eye)


def build_patch_degree_and_spd_buckets(
    patch_rows: int,
    patch_cols: int,
    max_spd_bucket: int = 8,
) -> tuple[torch.Tensor, torch.Tensor]:
    num_nodes = patch_rows * patch_cols
    degree = np.zeros(num_nodes, dtype=np.int64)
    spd_bucket = np.zeros((num_nodes, num_nodes), dtype=np.int64)

    for source_row in range(patch_rows):
        for source_col in range(patch_cols):
            source = source_row * patch_cols + source_col
            degree_count = 0
            for delta_row in (-1, 0, 1):
                for delta_col in (-1, 0, 1):
                    if delta_row == 0 and delta_col == 0:
                        continue
                    target_row = source_row + delta_row
                    target_col = source_col + delta_col
                    if 0 <= target_row < patch_rows and 0 <= target_col < patch_cols:
                        degree_count += 1
            degree[source] = degree_count

            for target_row in range(patch_rows):
                for target_col in range(patch_cols):
                    target = target_row * patch_cols + target_col
                    chebyshev_distance = max(abs(source_row - target_row), abs(source_col - target_col))
                    spd_bucket[source, target] = min(chebyshev_distance, max_spd_bucket)

    return torch.from_numpy(degree), torch.from_numpy(spd_bucket)


class LayerScale(nn.Module):
    def __init__(self, dim: int, init_value: float = 1e-5):
        super().__init__()
        self.gamma = nn.Parameter(init_value * torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.gamma


class LocalWindowAttentionBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_dim: int,
        window_t: int,
        window_h: int,
        window_w: int,
        dropout: float = 0.1,
        shifted: bool = False,
        use_layerscale: bool = False,
        layerscale_init: float = 1e-5,
    ):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError("dim must be divisible by num_heads")
        self.window_t = window_t
        self.window_h = window_h
        self.window_w = window_w
        self.shifted = shifted
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.attn_dropout = nn.Dropout(dropout)
        self.proj = nn.Linear(dim, dim)
        self.proj_dropout = nn.Dropout(dropout)
        self.drop_path = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(dim)
        self.ls1 = LayerScale(dim, init_value=layerscale_init) if use_layerscale else nn.Identity()
        self.ls2 = LayerScale(dim, init_value=layerscale_init) if use_layerscale else nn.Identity()
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, dim),
            nn.Dropout(dropout),
        )

    def _shift_sizes(self) -> tuple[int, int, int]:
        if not self.shifted:
            return 0, 0, 0
        return self.window_t // 2, self.window_h // 2, self.window_w // 2

    def _window_partition(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, steps, patch_rows, patch_cols, dim = x.shape
        x = x.view(
            batch_size,
            steps // self.window_t,
            self.window_t,
            patch_rows // self.window_h,
            self.window_h,
            patch_cols // self.window_w,
            self.window_w,
            dim,
        )
        x = x.permute(0, 1, 3, 5, 2, 4, 6, 7).contiguous()
        return x.view(-1, self.window_t * self.window_h * self.window_w, dim)

    def _window_reverse(
        self,
        windows: torch.Tensor,
        batch_size: int,
        steps: int,
        patch_rows: int,
        patch_cols: int,
    ) -> torch.Tensor:
        dim = windows.shape[-1]
        x = windows.view(
            batch_size,
            steps // self.window_t,
            patch_rows // self.window_h,
            patch_cols // self.window_w,
            self.window_t,
            self.window_h,
            self.window_w,
            dim,
        )
        x = x.permute(0, 1, 4, 2, 5, 3, 6, 7).contiguous()
        return x.view(batch_size, steps, patch_rows, patch_cols, dim)

    def _build_attention_mask(self, steps: int, patch_rows: int, patch_cols: int, device: torch.device) -> torch.Tensor | None:
        shift_t, shift_h, shift_w = self._shift_sizes()
        if shift_t == 0 and shift_h == 0 and shift_w == 0:
            return None

        mask = torch.zeros((1, steps, patch_rows, patch_cols, 1), device=device)

        def build_slices(length: int, window: int, shift: int) -> tuple[slice, ...]:
            if shift == 0:
                return (slice(0, length),)
            return (
                slice(0, -window),
                slice(-window, -shift),
                slice(-shift, None),
            )

        t_slices = build_slices(steps, self.window_t, shift_t)
        h_slices = build_slices(patch_rows, self.window_h, shift_h)
        w_slices = build_slices(patch_cols, self.window_w, shift_w)

        region_id = 0
        for t_slice in t_slices:
            for h_slice in h_slices:
                for w_slice in w_slices:
                    mask[:, t_slice, h_slice, w_slice, :] = region_id
                    region_id += 1

        mask_windows = self._window_partition(mask).squeeze(-1)
        attention_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
        attention_mask = attention_mask.masked_fill(attention_mask != 0, float("-inf"))
        attention_mask = attention_mask.masked_fill(attention_mask == 0, 0.0)
        return attention_mask

    def _window_node_ids(
        self,
        batch_size: int,
        steps: int,
        patch_rows: int,
        patch_cols: int,
        shifts: tuple[int, int, int],
        device: torch.device,
    ) -> torch.Tensor:
        node_grid = torch.arange(patch_rows * patch_cols, device=device, dtype=torch.long).view(1, 1, patch_rows, patch_cols, 1)
        node_grid = node_grid.expand(batch_size, steps, patch_rows, patch_cols, 1).contiguous()
        if any(shifts):
            node_grid = torch.roll(node_grid, shifts=tuple(-shift for shift in shifts), dims=(1, 2, 3))
        return self._window_partition(node_grid).squeeze(-1).long()

    def _build_graph_logit_bias(self, node_ids: torch.Tensor) -> torch.Tensor | None:
        del node_ids
        return None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, steps, patch_rows, patch_cols, dim = x.shape
        if steps % self.window_t != 0 or patch_rows % self.window_h != 0 or patch_cols % self.window_w != 0:
            raise ValueError("Local window sizes must divide the patch grid dimensions")

        shortcut = x
        x = self.norm1(x)
        shifts = self._shift_sizes()
        attention_mask = self._build_attention_mask(steps, patch_rows, patch_cols, x.device)
        node_ids = self._window_node_ids(batch_size, steps, patch_rows, patch_cols, shifts, x.device)
        if any(shifts):
            x = torch.roll(x, shifts=tuple(-shift for shift in shifts), dims=(1, 2, 3))

        windows = self._window_partition(x)
        num_windows = windows.shape[0]
        tokens_per_window = windows.shape[1]

        qkv = self.qkv(windows).reshape(num_windows, tokens_per_window, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        query, key, value = qkv[0], qkv[1], qkv[2]

        attention = (query * self.scale) @ key.transpose(-2, -1)
        if attention_mask is not None:
            windows_per_sample = (steps // self.window_t) * (patch_rows // self.window_h) * (patch_cols // self.window_w)
            attention = attention.view(batch_size, windows_per_sample, self.num_heads, tokens_per_window, tokens_per_window)
            attention = attention + attention_mask.unsqueeze(0).unsqueeze(2)
            attention = attention.view(num_windows, self.num_heads, tokens_per_window, tokens_per_window)
        graph_bias = self._build_graph_logit_bias(node_ids)
        if graph_bias is not None:
            attention = attention + graph_bias.unsqueeze(1)
        attention = torch.softmax(attention, dim=-1)
        attention = self.attn_dropout(attention)

        attended = (attention @ value).transpose(1, 2).reshape(num_windows, tokens_per_window, dim)
        attended = self.proj_dropout(self.proj(attended))
        x = self._window_reverse(attended, batch_size, steps, patch_rows, patch_cols)

        if any(shifts):
            x = torch.roll(x, shifts=shifts, dims=(1, 2, 3))

        x = shortcut + self.drop_path(self.ls1(x))
        x = x + self.ls2(self.mlp(self.norm2(x)))
        return x


class GraphAwareLocalWindowAttentionBlock(LocalWindowAttentionBlock):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_dim: int,
        window_t: int,
        window_h: int,
        window_w: int,
        patch_rows: int,
        patch_cols: int,
        dropout: float = 0.1,
        shifted: bool = False,
        use_layerscale: bool = False,
        layerscale_init: float = 1e-5,
        adaptive_graph: bool = False,
        adaptive_graph_dim: int = 32,
        static_graph_strength: float = 0.5,
        adaptive_graph_strength: float = 0.25,
    ):
        super().__init__(
            dim=dim,
            num_heads=num_heads,
            mlp_dim=mlp_dim,
            window_t=window_t,
            window_h=window_h,
            window_w=window_w,
            dropout=dropout,
            shifted=shifted,
            use_layerscale=use_layerscale,
            layerscale_init=layerscale_init,
        )
        num_nodes = patch_rows * patch_cols
        self.register_buffer("static_graph_bias", build_patch_graph_bias(patch_rows, patch_cols))
        self.static_graph_scale = nn.Parameter(torch.tensor(static_graph_strength, dtype=torch.float32))
        self.adaptive_graph = adaptive_graph
        self.num_nodes = num_nodes
        if adaptive_graph:
            self.node_embeddings_src = nn.Parameter(torch.randn(num_nodes, adaptive_graph_dim) * 0.02)
            self.node_embeddings_dst = nn.Parameter(torch.randn(num_nodes, adaptive_graph_dim) * 0.02)
            self.adaptive_graph_scale = nn.Parameter(torch.tensor(adaptive_graph_strength, dtype=torch.float32))

    def _adaptive_graph_matrix(self) -> torch.Tensor:
        adaptive = torch.relu(self.node_embeddings_src @ self.node_embeddings_dst.transpose(0, 1))
        adaptive = torch.softmax(adaptive, dim=-1) * float(self.num_nodes)
        return 0.5 * (adaptive + adaptive.transpose(0, 1))

    def _build_graph_logit_bias(self, node_ids: torch.Tensor) -> torch.Tensor | None:
        static_bias = self.static_graph_bias[node_ids[:, :, None], node_ids[:, None, :]].to(dtype=self.qkv.weight.dtype)
        total_bias = self.static_graph_scale.to(dtype=static_bias.dtype) * static_bias
        if self.adaptive_graph:
            adaptive_bias_matrix = self._adaptive_graph_matrix()
            adaptive_bias = adaptive_bias_matrix[node_ids[:, :, None], node_ids[:, None, :]].to(dtype=static_bias.dtype)
            total_bias = total_bias + self.adaptive_graph_scale.to(dtype=adaptive_bias.dtype) * adaptive_bias
        return total_bias


class StructAwareGraphLocalWindowAttentionBlock(GraphAwareLocalWindowAttentionBlock):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_dim: int,
        window_t: int,
        window_h: int,
        window_w: int,
        patch_rows: int,
        patch_cols: int,
        dropout: float = 0.1,
        shifted: bool = False,
        use_layerscale: bool = False,
        layerscale_init: float = 1e-5,
        adaptive_graph: bool = False,
        adaptive_graph_dim: int = 32,
        static_graph_strength: float = 0.5,
        adaptive_graph_strength: float = 0.25,
        max_spd_bucket: int = 8,
    ):
        super().__init__(
            dim=dim,
            num_heads=num_heads,
            mlp_dim=mlp_dim,
            window_t=window_t,
            window_h=window_h,
            window_w=window_w,
            patch_rows=patch_rows,
            patch_cols=patch_cols,
            dropout=dropout,
            shifted=shifted,
            use_layerscale=use_layerscale,
            layerscale_init=layerscale_init,
            adaptive_graph=adaptive_graph,
            adaptive_graph_dim=adaptive_graph_dim,
            static_graph_strength=static_graph_strength,
            adaptive_graph_strength=adaptive_graph_strength,
        )
        _, spd_bucket = build_patch_degree_and_spd_buckets(patch_rows, patch_cols, max_spd_bucket=max_spd_bucket)
        self.register_buffer("spd_bucket", spd_bucket)
        self.spd_embedding = nn.Embedding(max_spd_bucket + 1, 1)
        nn.init.zeros_(self.spd_embedding.weight)

    def _build_graph_logit_bias(self, node_ids: torch.Tensor) -> torch.Tensor | None:
        total_bias = super()._build_graph_logit_bias(node_ids)
        spd_bucket = self.spd_bucket[node_ids[:, :, None], node_ids[:, None, :]]
        spd_bias = self.spd_embedding(spd_bucket).squeeze(-1).to(dtype=total_bias.dtype)
        return total_bias + spd_bias


class PatchGraphStructEncoding(nn.Module):
    def __init__(self, dim: int, patch_rows: int, patch_cols: int, max_degree_bucket: int = 16):
        super().__init__()
        degree, _ = build_patch_degree_and_spd_buckets(patch_rows, patch_cols)
        self.register_buffer("node_degree", degree.clamp(max=max_degree_bucket - 1))
        self.degree_embedding = nn.Embedding(max_degree_bucket, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, _, patch_rows, patch_cols, dim = x.shape
        degree_embedding = self.degree_embedding(self.node_degree).view(1, 1, patch_rows, patch_cols, dim)
        return x + degree_embedding


class PatchGraphMessagePassing(nn.Module):
    def __init__(
        self,
        dim: int,
        patch_rows: int,
        patch_cols: int,
        dropout: float = 0.1,
        adaptive_graph: bool = True,
        adaptive_graph_dim: int = 32,
        graph_topk: int | None = 16,
        adaptive_graph_strength: float = 0.25,
    ):
        super().__init__()
        self.num_nodes = patch_rows * patch_cols
        self.register_buffer("static_adjacency", normalize_adjacency_matrix(build_patch_graph_bias(patch_rows, patch_cols).float()))
        self.self_proj = nn.Linear(dim, dim)
        self.neigh_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)
        self.adaptive_graph = adaptive_graph
        self.graph_topk = graph_topk
        if adaptive_graph:
            self.node_embeddings_src = nn.Parameter(torch.randn(self.num_nodes, adaptive_graph_dim) * 0.02)
            self.node_embeddings_dst = nn.Parameter(torch.randn(self.num_nodes, adaptive_graph_dim) * 0.02)
            self.adaptive_graph_scale = nn.Parameter(torch.tensor(adaptive_graph_strength, dtype=torch.float32))

    def _combined_adjacency(self, dtype: torch.dtype) -> torch.Tensor:
        adjacency = self.static_adjacency.to(dtype=dtype)
        if self.adaptive_graph:
            adaptive = build_adaptive_patch_adjacency(
                self.node_embeddings_src,
                self.node_embeddings_dst,
                topk=self.graph_topk,
            ).to(dtype=dtype)
            adjacency = normalize_adjacency_matrix(adjacency + self.adaptive_graph_scale.to(dtype=dtype) * adaptive)
        return adjacency

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, steps, patch_rows, patch_cols, dim = x.shape
        x_flat = x.reshape(batch_size, steps, self.num_nodes, dim)
        batch_steps = batch_size * steps
        x_flat = x_flat.reshape(batch_steps, self.num_nodes, dim)
        adjacency = self._combined_adjacency(dtype=x_flat.dtype)
        neighbor_features = self.neigh_proj(x_flat)
        aggregated = torch.einsum("nm,bmd->bnd", adjacency, neighbor_features)
        updated = self.self_proj(x_flat) + aggregated
        updated = self.dropout(self.out_proj(F.gelu(updated)))
        updated = self.norm(x_flat + updated)
        return updated.reshape(batch_size, steps, patch_rows, patch_cols, dim)


class PatchDiffGraphTemporalBranch(nn.Module):
    def __init__(
        self,
        dim: int,
        patch_rows: int,
        patch_cols: int,
        k_diff: int = 2,
        dilation_schedule: tuple[int, ...] = (1, 2, 4),
        dropout: float = 0.1,
        adaptive_graph: bool = True,
        adaptive_graph_dim: int = 32,
        graph_topk: int | None = 16,
        adaptive_graph_strength: float = 0.25,
    ):
        super().__init__()
        self.num_nodes = patch_rows * patch_cols
        self.k_diff = k_diff
        self.register_buffer("static_adjacency", normalize_adjacency_matrix(build_patch_graph_bias(patch_rows, patch_cols).float()))
        self.temporal_blocks = nn.ModuleList(
            [CausalDepthwiseTemporalBlock(dim=dim, dilation=dilation, dropout=dropout) for dilation in dilation_schedule]
        )
        self.adaptive_graph = adaptive_graph
        self.graph_topk = graph_topk
        if adaptive_graph:
            self.node_embeddings_src = nn.Parameter(torch.randn(self.num_nodes, adaptive_graph_dim) * 0.02)
            self.node_embeddings_dst = nn.Parameter(torch.randn(self.num_nodes, adaptive_graph_dim) * 0.02)
            self.adaptive_graph_scale = nn.Parameter(torch.tensor(adaptive_graph_strength, dtype=torch.float32))

    def _combined_adjacency(self, dtype: torch.dtype) -> torch.Tensor:
        adjacency = self.static_adjacency.to(dtype=dtype)
        if self.adaptive_graph:
            adaptive = build_adaptive_patch_adjacency(
                self.node_embeddings_src,
                self.node_embeddings_dst,
                topk=self.graph_topk,
            ).to(dtype=dtype)
            adjacency = normalize_adjacency_matrix(adjacency + self.adaptive_graph_scale.to(dtype=dtype) * adaptive)
        return adjacency

    def _diffusion_propagate(self, x: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        propagated = x
        current = x
        for _ in range(self.k_diff):
            current = torch.einsum("nm,btmd->btnd", adjacency, current)
            propagated = propagated + current
        return propagated / float(self.k_diff + 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, steps, patch_rows, patch_cols, dim = x.shape
        x = x.reshape(batch_size, steps, self.num_nodes, dim)
        adjacency = self._combined_adjacency(dtype=x.dtype)
        x = self._diffusion_propagate(x, adjacency)
        x = x.permute(0, 2, 3, 1).reshape(batch_size * self.num_nodes, dim, steps)
        for block in self.temporal_blocks:
            x = block(x)
        x = x.reshape(batch_size, self.num_nodes, dim, steps).permute(0, 3, 1, 2)
        return x.reshape(batch_size, steps, patch_rows, patch_cols, dim)


class PatchMerging2D(nn.Module):
    def __init__(self, input_dim: int, output_dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(input_dim * 4)
        self.reduction = nn.Linear(input_dim * 4, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, steps, patch_rows, patch_cols, dim = x.shape
        if patch_rows % 2 != 0 or patch_cols % 2 != 0:
            raise ValueError("PatchMerging2D requires even spatial patch dimensions")

        x00 = x[:, :, 0::2, 0::2, :]
        x10 = x[:, :, 1::2, 0::2, :]
        x01 = x[:, :, 0::2, 1::2, :]
        x11 = x[:, :, 1::2, 1::2, :]
        x = torch.cat([x00, x10, x01, x11], dim=-1)
        x = self.norm(x)
        return self.reduction(x)


class APTLocalTransformer(nn.Module):
    def __init__(
        self,
        input_channels: int,
        image_size: tuple[int, int],
        input_len: int,
        output_len: int,
        patch_size: int = 8,
        dim: int = 512,
        depth: int = 6,
        heads: int = 8,
        mlp_dim: int = 512,
        window_t: int = 2,
        window_h: int = 2,
        window_w: int = 2,
        use_shifted_windows: bool = False,
        dropout: float = 0.1,
        use_layerscale: bool = False,
        layerscale_init: float = 1e-5,
    ):
        super().__init__()
        height, width = image_size
        if height % patch_size != 0 or width % patch_size != 0:
            raise ValueError("Image dimensions must be divisible by patch_size")

        self.height = height
        self.width = width
        self.patch_size = patch_size
        self.input_len = input_len
        self.output_len = output_len
        self.num_patch_rows = height // patch_size
        self.num_patch_cols = width // patch_size
        self.num_patches = self.num_patch_rows * self.num_patch_cols
        self.patch_dim = input_channels * patch_size * patch_size

        self.patch_norm = nn.LayerNorm(self.patch_dim)
        self.patch_proj = nn.Linear(self.patch_dim, dim)
        self.patch_out_norm = nn.LayerNorm(dim)
        self.pos_embedding = nn.Parameter(
            torch.randn(1, input_len, self.num_patch_rows, self.num_patch_cols, dim)
        )
        self.blocks = nn.ModuleList(
            [
                LocalWindowAttentionBlock(
                    dim=dim,
                    num_heads=heads,
                    mlp_dim=mlp_dim,
                    window_t=window_t,
                    window_h=window_h,
                    window_w=window_w,
                    dropout=dropout,
                    shifted=use_shifted_windows and (layer_index % 2 == 1),
                    use_layerscale=use_layerscale,
                    layerscale_init=layerscale_init,
                )
                for layer_index in range(depth)
            ]
        )
        self.decoder = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, self.patch_dim))
        self.final_conv = nn.Conv2d(input_channels, 1, kernel_size=1)

    def _patchify(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, steps, channels, _, _ = x.shape
        x = x.reshape(
            batch_size,
            steps,
            channels,
            self.num_patch_rows,
            self.patch_size,
            self.num_patch_cols,
            self.patch_size,
        )
        x = x.permute(0, 1, 3, 5, 4, 6, 2)
        return x.reshape(batch_size, steps, self.num_patch_rows, self.num_patch_cols, self.patch_dim)

    def _unpatchify(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.shape[0]
        x = x.reshape(
            batch_size,
            self.output_len,
            self.num_patch_rows,
            self.num_patch_cols,
            self.patch_size,
            self.patch_size,
            -1,
        )
        x = x.permute(0, 1, 6, 2, 4, 3, 5)
        return x.reshape(batch_size, self.output_len, -1, self.height, self.width)

    def forward(self, x: torch.Tensor, metadata: dict[str, torch.Tensor] | None = None) -> torch.Tensor:
        del metadata
        x = self._patchify(x)
        x = self.patch_norm(x)
        x = self.patch_proj(x)
        x = self.patch_out_norm(x)
        x = x + self.pos_embedding[:, : x.shape[1]]

        for block in self.blocks:
            x = block(x)

        if self.output_len > self.input_len:
            raise ValueError("APTLocalTransformer currently requires output_len <= input_len")

        output_tokens = x[:, : self.output_len].reshape(x.shape[0], self.output_len, self.num_patches, -1)
        output_patches = self.decoder(output_tokens)
        image_sequence = self._unpatchify(output_patches)
        batch_size, out_steps, channels, height, width = image_sequence.shape
        image_sequence = image_sequence.reshape(batch_size * out_steps, channels, height, width)
        image_sequence = self.final_conv(image_sequence)
        return image_sequence.reshape(batch_size, out_steps, 1, height, width)


class APTGraphBiasLocalTransformer(APTLocalTransformer):
    def __init__(
        self,
        input_channels: int,
        image_size: tuple[int, int],
        input_len: int,
        output_len: int,
        patch_size: int = 4,
        dim: int = 512,
        depth: int = 6,
        heads: int = 8,
        mlp_dim: int = 512,
        window_t: int = 2,
        window_h: int = 2,
        window_w: int = 2,
        use_shifted_windows: bool = True,
        dropout: float = 0.1,
        use_layerscale: bool = False,
        layerscale_init: float = 1e-5,
        adaptive_graph: bool = False,
        adaptive_graph_dim: int = 32,
        static_graph_strength: float = 0.5,
        adaptive_graph_strength: float = 0.25,
    ):
        super().__init__(
            input_channels=input_channels,
            image_size=image_size,
            input_len=input_len,
            output_len=output_len,
            patch_size=patch_size,
            dim=dim,
            depth=depth,
            heads=heads,
            mlp_dim=mlp_dim,
            window_t=window_t,
            window_h=window_h,
            window_w=window_w,
            use_shifted_windows=use_shifted_windows,
            dropout=dropout,
            use_layerscale=use_layerscale,
            layerscale_init=layerscale_init,
        )
        self.blocks = nn.ModuleList(
            [
                GraphAwareLocalWindowAttentionBlock(
                    dim=dim,
                    num_heads=heads,
                    mlp_dim=mlp_dim,
                    window_t=window_t,
                    window_h=window_h,
                    window_w=window_w,
                    patch_rows=self.num_patch_rows,
                    patch_cols=self.num_patch_cols,
                    dropout=dropout,
                    shifted=use_shifted_windows and (layer_index % 2 == 1),
                    use_layerscale=use_layerscale,
                    layerscale_init=layerscale_init,
                    adaptive_graph=adaptive_graph,
                    adaptive_graph_dim=adaptive_graph_dim,
                    static_graph_strength=static_graph_strength,
                    adaptive_graph_strength=adaptive_graph_strength,
                )
                for layer_index in range(depth)
            ]
        )


class CausalDepthwiseTemporalBlock(nn.Module):
    def __init__(self, dim: int, dilation: int, dropout: float = 0.1):
        super().__init__()
        self.padding = 2 * dilation
        self.depthwise = nn.Conv1d(
            dim,
            dim,
            kernel_size=3,
            dilation=dilation,
            padding=self.padding,
            groups=dim,
        )
        self.pointwise = nn.Conv1d(dim, dim, kernel_size=1)
        self.norm = nn.BatchNorm1d(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.depthwise(x)
        if self.padding > 0:
            x = x[..., :-self.padding]
        x = F.gelu(x)
        x = self.pointwise(x)
        x = self.norm(x)
        x = self.dropout(x)
        return residual + x


class PatchTemporalConvBranch(nn.Module):
    def __init__(self, dim: int, dilations: tuple[int, ...] = (1, 2, 4), dropout: float = 0.1):
        super().__init__()
        self.blocks = nn.ModuleList(
            [CausalDepthwiseTemporalBlock(dim=dim, dilation=dilation, dropout=dropout) for dilation in dilations]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, steps, patch_rows, patch_cols, dim = x.shape
        x = x.permute(0, 2, 3, 4, 1).reshape(batch_size * patch_rows * patch_cols, dim, steps)
        for block in self.blocks:
            x = block(x)
        x = x.reshape(batch_size, patch_rows, patch_cols, dim, steps).permute(0, 4, 1, 2, 3)
        return x


class SelectiveStateSpaceBlock(nn.Module):
    def __init__(self, d_model: int, d_state: int, dropout: float = 0.1):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.input_proj = nn.Linear(d_model, d_state)
        self.delta_proj = nn.Linear(d_model, d_state)
        self.gate_proj = nn.Linear(d_model, d_state)
        self.output_proj = nn.Linear(d_state, d_model)
        self.state_log = nn.Parameter(torch.zeros(d_state))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.norm(x)
        inputs = torch.tanh(self.input_proj(x))
        deltas = F.softplus(self.delta_proj(x))
        gates = torch.sigmoid(self.gate_proj(x))
        transition = F.softplus(self.state_log).view(1, -1)

        state = torch.zeros(x.shape[0], inputs.shape[-1], device=x.device, dtype=x.dtype)
        outputs = []
        for step_index in range(x.shape[1]):
            decay = torch.exp(-deltas[:, step_index] * transition)
            state = decay * state + (1.0 - decay) * inputs[:, step_index]
            outputs.append(gates[:, step_index] * state)
        outputs = torch.stack(outputs, dim=1)
        outputs = self.output_proj(outputs)
        return residual + self.dropout(outputs)


class PatchTemporalSSMBranch(nn.Module):
    def __init__(
        self,
        dim: int,
        state_dim: int = 32,
        expand: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        expanded_dim = dim * expand
        self.pre_proj = nn.Sequential(
            nn.Linear(dim, expanded_dim),
            nn.GELU(),
        )
        self.ssm = SelectiveStateSpaceBlock(d_model=expanded_dim, d_state=state_dim, dropout=dropout)
        self.post_proj = nn.Sequential(
            nn.Linear(expanded_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, steps, patch_rows, patch_cols, dim = x.shape
        x = self.pre_proj(x)
        expanded_dim = x.shape[-1]
        x = x.permute(0, 2, 3, 1, 4).reshape(batch_size * patch_rows * patch_cols, steps, expanded_dim)
        x = self.ssm(x)
        x = self.post_proj(x)
        x = x.reshape(batch_size, patch_rows, patch_cols, steps, dim).permute(0, 3, 1, 2, 4)
        return x


class APTGraphBiasTCNLocalTransformer(APTGraphBiasLocalTransformer):
    def __init__(
        self,
        input_channels: int,
        image_size: tuple[int, int],
        input_len: int,
        output_len: int,
        patch_size: int = 4,
        dim: int = 512,
        depth: int = 6,
        heads: int = 8,
        mlp_dim: int = 512,
        window_t: int = 2,
        window_h: int = 2,
        window_w: int = 2,
        use_shifted_windows: bool = True,
        dropout: float = 0.1,
        use_layerscale: bool = False,
        layerscale_init: float = 1e-5,
        adaptive_graph: bool = True,
        adaptive_graph_dim: int = 32,
        static_graph_strength: float = 0.5,
        adaptive_graph_strength: float = 0.25,
        temporal_dilations: tuple[int, ...] = (1, 2, 4),
        use_tile_embedding: bool = False,
        num_tiles: int = 0,
    ):
        super().__init__(
            input_channels=input_channels,
            image_size=image_size,
            input_len=input_len,
            output_len=output_len,
            patch_size=patch_size,
            dim=dim,
            depth=depth,
            heads=heads,
            mlp_dim=mlp_dim,
            window_t=window_t,
            window_h=window_h,
            window_w=window_w,
            use_shifted_windows=use_shifted_windows,
            dropout=dropout,
            use_layerscale=use_layerscale,
            layerscale_init=layerscale_init,
            adaptive_graph=adaptive_graph,
            adaptive_graph_dim=adaptive_graph_dim,
            static_graph_strength=static_graph_strength,
            adaptive_graph_strength=adaptive_graph_strength,
        )
        self.use_tile_embedding = use_tile_embedding
        if use_tile_embedding:
            if num_tiles <= 0:
                raise ValueError("num_tiles must be positive when use_tile_embedding=True")
            self.tile_embedding = nn.Embedding(num_tiles, dim)
        self.temporal_branch = PatchTemporalConvBranch(dim=dim, dilations=temporal_dilations, dropout=dropout)
        self.fusion_gate = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor, metadata: dict[str, torch.Tensor] | None = None) -> torch.Tensor:
        x = self._patchify(x)
        x = self.patch_norm(x)
        x = self.patch_proj(x)
        x = self.patch_out_norm(x)
        x = x + self.pos_embedding[:, : x.shape[1]]
        if self.use_tile_embedding:
            if metadata is None or "tile_index" not in metadata:
                raise ValueError("tile_index metadata is required when use_tile_embedding=True")
            tile_index = metadata["tile_index"].long().view(-1)
            x = x + self.tile_embedding(tile_index)[:, None, None, None, :]

        graph_features = x
        for block in self.blocks:
            graph_features = block(graph_features)

        temporal_features = self.temporal_branch(x)
        fusion = torch.cat([graph_features, temporal_features], dim=-1)
        gate = self.fusion_gate(fusion)
        x = gate * graph_features + (1.0 - gate) * temporal_features

        if self.output_len > self.input_len:
            raise ValueError("APTGraphBiasTCNLocalTransformer currently requires output_len <= input_len")

        output_tokens = x[:, : self.output_len].reshape(x.shape[0], self.output_len, self.num_patches, -1)
        output_patches = self.decoder(output_tokens)
        image_sequence = self._unpatchify(output_patches)
        batch_size, out_steps, channels, height, width = image_sequence.shape
        image_sequence = image_sequence.reshape(batch_size * out_steps, channels, height, width)
        image_sequence = self.final_conv(image_sequence)
        return image_sequence.reshape(batch_size, out_steps, 1, height, width)


class APTGraphMPHybridLocalTransformer(APTGraphBiasLocalTransformer):
    def __init__(
        self,
        input_channels: int,
        image_size: tuple[int, int],
        input_len: int,
        output_len: int,
        patch_size: int = 4,
        dim: int = 512,
        depth: int = 6,
        heads: int = 8,
        mlp_dim: int = 512,
        window_t: int = 2,
        window_h: int = 2,
        window_w: int = 2,
        use_shifted_windows: bool = True,
        dropout: float = 0.1,
        adaptive_graph: bool = True,
        adaptive_graph_dim: int = 32,
        static_graph_strength: float = 0.5,
        adaptive_graph_strength: float = 0.25,
        use_message_passing: bool = True,
        message_passing_layers: tuple[int, ...] = (1, 2, 3, 4),
        message_passing_dropout: float = 0.1,
        graph_topk: int | None = 16,
        use_structural_encoding: bool = False,
        max_spd_bucket: int = 8,
        use_diffusion_tcn: bool = False,
        diffusion_steps: int = 2,
        temporal_dilations: tuple[int, ...] = (1, 2, 4),
    ):
        super().__init__(
            input_channels=input_channels,
            image_size=image_size,
            input_len=input_len,
            output_len=output_len,
            patch_size=patch_size,
            dim=dim,
            depth=depth,
            heads=heads,
            mlp_dim=mlp_dim,
            window_t=window_t,
            window_h=window_h,
            window_w=window_w,
            use_shifted_windows=use_shifted_windows,
            dropout=dropout,
            adaptive_graph=adaptive_graph,
            adaptive_graph_dim=adaptive_graph_dim,
            static_graph_strength=static_graph_strength,
            adaptive_graph_strength=adaptive_graph_strength,
        )
        block_cls = StructAwareGraphLocalWindowAttentionBlock if use_structural_encoding else GraphAwareLocalWindowAttentionBlock
        self.blocks = nn.ModuleList(
            [
                block_cls(
                    dim=dim,
                    num_heads=heads,
                    mlp_dim=mlp_dim,
                    window_t=window_t,
                    window_h=window_h,
                    window_w=window_w,
                    patch_rows=self.num_patch_rows,
                    patch_cols=self.num_patch_cols,
                    dropout=dropout,
                    shifted=use_shifted_windows and (layer_index % 2 == 1),
                    adaptive_graph=adaptive_graph,
                    adaptive_graph_dim=adaptive_graph_dim,
                    static_graph_strength=static_graph_strength,
                    adaptive_graph_strength=adaptive_graph_strength,
                    max_spd_bucket=max_spd_bucket,
                ) if use_structural_encoding else block_cls(
                    dim=dim,
                    num_heads=heads,
                    mlp_dim=mlp_dim,
                    window_t=window_t,
                    window_h=window_h,
                    window_w=window_w,
                    patch_rows=self.num_patch_rows,
                    patch_cols=self.num_patch_cols,
                    dropout=dropout,
                    shifted=use_shifted_windows and (layer_index % 2 == 1),
                    adaptive_graph=adaptive_graph,
                    adaptive_graph_dim=adaptive_graph_dim,
                    static_graph_strength=static_graph_strength,
                    adaptive_graph_strength=adaptive_graph_strength,
                )
                for layer_index in range(depth)
            ]
        )
        self.use_message_passing = use_message_passing
        self.message_passing_layers = set(int(layer_index) for layer_index in message_passing_layers)
        self.message_passing_modules = nn.ModuleList(
            [
                PatchGraphMessagePassing(
                    dim=dim,
                    patch_rows=self.num_patch_rows,
                    patch_cols=self.num_patch_cols,
                    dropout=message_passing_dropout,
                    adaptive_graph=adaptive_graph,
                    adaptive_graph_dim=adaptive_graph_dim,
                    graph_topk=graph_topk,
                    adaptive_graph_strength=adaptive_graph_strength,
                )
                for _ in range(depth)
            ]
        )
        self.use_structural_encoding = use_structural_encoding
        if use_structural_encoding:
            self.structural_encoding = PatchGraphStructEncoding(dim=dim, patch_rows=self.num_patch_rows, patch_cols=self.num_patch_cols)

        if use_diffusion_tcn:
            self.temporal_branch = PatchDiffGraphTemporalBranch(
                dim=dim,
                patch_rows=self.num_patch_rows,
                patch_cols=self.num_patch_cols,
                k_diff=diffusion_steps,
                dilation_schedule=temporal_dilations,
                dropout=dropout,
                adaptive_graph=adaptive_graph,
                adaptive_graph_dim=adaptive_graph_dim,
                graph_topk=graph_topk,
                adaptive_graph_strength=adaptive_graph_strength,
            )
        else:
            self.temporal_branch = PatchTemporalConvBranch(dim=dim, dilations=temporal_dilations, dropout=dropout)

        self.fusion_gate = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor, metadata: dict[str, torch.Tensor] | None = None) -> torch.Tensor:
        del metadata
        x = self._patchify(x)
        x = self.patch_norm(x)
        x = self.patch_proj(x)
        x = self.patch_out_norm(x)
        x = x + self.pos_embedding[:, : x.shape[1]]
        if self.use_structural_encoding:
            x = self.structural_encoding(x)

        graph_features = x
        for layer_index, block in enumerate(self.blocks):
            graph_features = block(graph_features)
            if self.use_message_passing and layer_index in self.message_passing_layers:
                graph_features = self.message_passing_modules[layer_index](graph_features)

        temporal_features = self.temporal_branch(x)
        fusion = torch.cat([graph_features, temporal_features], dim=-1)
        gate = self.fusion_gate(fusion)
        x = gate * graph_features + (1.0 - gate) * temporal_features

        if self.output_len > self.input_len:
            raise ValueError("APTGraphMPHybridLocalTransformer currently requires output_len <= input_len")

        output_tokens = x[:, : self.output_len].reshape(x.shape[0], self.output_len, self.num_patches, -1)
        output_patches = self.decoder(output_tokens)
        image_sequence = self._unpatchify(output_patches)
        batch_size, out_steps, channels, height, width = image_sequence.shape
        image_sequence = image_sequence.reshape(batch_size * out_steps, channels, height, width)
        image_sequence = self.final_conv(image_sequence)
        return image_sequence.reshape(batch_size, out_steps, 1, height, width)


class ConvStemP4(nn.Module):
    def __init__(self, in_channels: int, embed_dim: int):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(64, embed_dim, kernel_size=3, stride=2, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.stem(x)


class CrossAttentionDecoderLayer(nn.Module):
    def __init__(self, dim: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.cross_attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.norm_ff = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim),
            nn.Dropout(dropout),
        )

    def forward(self, queries: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        residual = queries
        attended, _ = self.cross_attn(self.norm_q(queries), self.norm_kv(memory), self.norm_kv(memory), need_weights=False)
        queries = residual + self.dropout(attended)
        return queries + self.ffn(self.norm_ff(queries))


class HorizonQueryDecoder(nn.Module):
    def __init__(self, dim: int, num_heads: int, output_len: int, num_patches: int, num_layers: int = 2, dropout: float = 0.1):
        super().__init__()
        self.output_len = output_len
        self.num_patches = num_patches
        self.horizon_queries = nn.Parameter(torch.randn(output_len, dim) * 0.02)
        self.patch_queries = nn.Parameter(torch.randn(num_patches, dim) * 0.02)
        self.layers = nn.ModuleList(
            [CrossAttentionDecoderLayer(dim=dim, num_heads=num_heads, dropout=dropout) for _ in range(num_layers)]
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, memory: torch.Tensor) -> torch.Tensor:
        batch_size = memory.shape[0]
        horizon_latents = self.horizon_queries.unsqueeze(0).expand(batch_size, -1, -1)
        for layer in self.layers:
            horizon_latents = layer(horizon_latents, memory)
        horizon_latents = self.norm(horizon_latents)
        return horizon_latents[:, :, None, :] + self.patch_queries.view(1, 1, self.num_patches, -1)


class MultiScaleDenseDecoder(nn.Module):
    def __init__(self, dim: int, low_dim: int = 64, mid_dim: int = 128, high_dim: int | None = None):
        super().__init__()
        high_dim = int(high_dim or dim)
        self.low_skip_proj = nn.Sequential(
            nn.Conv2d(low_dim, low_dim, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.mid_skip_proj = nn.Sequential(
            nn.Conv2d(mid_dim, mid_dim, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.proj_s3 = nn.Conv2d(dim, high_dim, kernel_size=1)
        self.up1 = nn.Sequential(
            nn.ConvTranspose2d(high_dim, mid_dim, kernel_size=2, stride=2),
            nn.GELU(),
        )
        self.fuse1 = nn.Sequential(
            nn.Conv2d(mid_dim * 2, mid_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(mid_dim, mid_dim, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.up2 = nn.Sequential(
            nn.ConvTranspose2d(mid_dim, low_dim, kernel_size=2, stride=2),
            nn.GELU(),
        )
        self.fuse2 = nn.Sequential(
            nn.Conv2d(low_dim * 2, low_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(low_dim, low_dim, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.out_head = nn.Conv2d(low_dim, 1, kernel_size=1)

    def forward_features(
        self,
        feat_s1: torch.Tensor,
        feat_s2: torch.Tensor,
        feat_s3: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.proj_s3(feat_s3)
        coarse_feat = self.up1(x)
        mid_feat = self.fuse1(torch.cat([coarse_feat, self.mid_skip_proj(feat_s2)], dim=1))
        x = self.up2(mid_feat)
        final_feat = self.fuse2(torch.cat([x, self.low_skip_proj(feat_s1)], dim=1))
        return final_feat, mid_feat, coarse_feat

    def forward(self, feat_s1: torch.Tensor, feat_s2: torch.Tensor, feat_s3: torch.Tensor) -> torch.Tensor:
        final_feat, _, _ = self.forward_features(feat_s1, feat_s2, feat_s3)
        return self.out_head(final_feat)


class MultiScaleDenseDecoderWithAux(MultiScaleDenseDecoder):
    def __init__(
        self,
        dim: int,
        low_dim: int = 64,
        mid_dim: int = 128,
        high_dim: int | None = None,
        aux_mid_weight: float = 0.3,
        aux_coarse_weight: float = 0.1,
    ):
        super().__init__(dim=dim, low_dim=low_dim, mid_dim=mid_dim, high_dim=high_dim)
        self.aux_mid_weight = aux_mid_weight
        self.aux_coarse_weight = aux_coarse_weight
        self.mid_head = nn.Conv2d(mid_dim, 1, kernel_size=1)
        self.coarse_head = nn.Conv2d(mid_dim, 1, kernel_size=1)

    def forward(
        self,
        feat_s1: torch.Tensor,
        feat_s2: torch.Tensor,
        feat_s3: torch.Tensor,
    ) -> tuple[torch.Tensor, list[torch.Tensor], list[float]]:
        final_feat, mid_feat, coarse_feat = self.forward_features(feat_s1, feat_s2, feat_s3)
        y_main = self.out_head(final_feat)
        target_size = y_main.shape[-2:]
        y_mid = F.interpolate(self.mid_head(mid_feat), size=target_size, mode="bilinear", align_corners=False)
        y_coarse = F.interpolate(self.coarse_head(coarse_feat), size=target_size, mode="bilinear", align_corners=False)
        return y_main, [y_mid, y_coarse], [self.aux_mid_weight, self.aux_coarse_weight]


class TileNorm2d(nn.Module):
    def __init__(self, num_tiles: int, num_channels: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.gamma = nn.Embedding(num_tiles, num_channels)
        self.beta = nn.Embedding(num_tiles, num_channels)
        nn.init.ones_(self.gamma.weight)
        nn.init.zeros_(self.beta.weight)

    def forward(self, x: torch.Tensor, tile_ids: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=(2, 3), keepdim=True)
        std = x.std(dim=(2, 3), keepdim=True, unbiased=False).clamp_min(self.eps)
        x_hat = (x - mean) / std
        gamma = self.gamma(tile_ids).unsqueeze(-1).unsqueeze(-1)
        beta = self.beta(tile_ids).unsqueeze(-1).unsqueeze(-1)
        return gamma * x_hat + beta


class TileFiLM2d(nn.Module):
    def __init__(self, num_tiles: int, embed_dim: int, num_channels: int, hidden_dim: int = 128):
        super().__init__()
        self.tile_embedding = nn.Embedding(num_tiles, embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 2 * num_channels),
        )

    def forward(self, x: torch.Tensor, tile_ids: torch.Tensor) -> torch.Tensor:
        tile_vec = self.tile_embedding(tile_ids)
        gamma, beta = self.mlp(tile_vec).chunk(2, dim=-1)
        gamma = gamma.unsqueeze(-1).unsqueeze(-1)
        beta = beta.unsqueeze(-1).unsqueeze(-1)
        return gamma * x + beta


class ConvAdapter2d(nn.Module):
    def __init__(self, channels: int, bottleneck: int = 32):
        super().__init__()
        self.down = nn.Conv2d(channels, bottleneck, kernel_size=1)
        self.act = nn.GELU()
        self.up = nn.Conv2d(bottleneck, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.up(self.act(self.down(x)))


class HeterogeneityDescriptor(nn.Module):
    def __init__(self, tile_emb_dim: int, stats_dim: int = 5, out_dim: int = 128):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(tile_emb_dim + stats_dim, out_dim),
            nn.GELU(),
            nn.Linear(out_dim, out_dim),
            nn.GELU(),
        )

    def forward(self, tile_emb: torch.Tensor, stats: torch.Tensor) -> torch.Tensor:
        return self.proj(torch.cat([tile_emb, stats], dim=-1))


class HeterogeneityDescriptorV2(nn.Module):
    def __init__(self, tile_emb_dim: int, coord_dim: int = 2, stats_dim: int = 11, hidden_dim: int = 128, out_dim: int = 128):
        super().__init__()
        self.coord_mlp = nn.Sequential(
            nn.Linear(coord_dim, 32),
            nn.GELU(),
            nn.Linear(32, 32),
        )
        self.proj = nn.Sequential(
            nn.Linear(tile_emb_dim + 32 + stats_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim),
            nn.GELU(),
        )

    def forward(self, tile_emb: torch.Tensor, tile_coord: torch.Tensor, stats: torch.Tensor) -> torch.Tensor:
        coord_feat = self.coord_mlp(tile_coord)
        return self.proj(torch.cat([tile_emb, coord_feat, stats], dim=-1))


class ExpertRouter(nn.Module):
    def __init__(self, cond_dim: int, num_experts: int = 2, hidden_dim: int = 64, temperature: float = 1.0):
        super().__init__()
        self.num_experts = num_experts
        self.temperature = temperature
        self.net = nn.Sequential(
            nn.Linear(cond_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_experts),
        )

    def forward(self, cond: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.net(cond)
        weights = torch.softmax(logits / max(self.temperature, 1e-6), dim=-1)
        return weights, logits


class ExpertRouterV2(nn.Module):
    def __init__(self, cond_dim: int, num_experts: int = 2, hidden_dim: int = 96, temperature: float = 1.0, dropout: float = 0.1):
        super().__init__()
        self.num_experts = num_experts
        self.temperature = temperature
        self.net = nn.Sequential(
            nn.Linear(cond_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_experts),
        )

    def forward(self, cond: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits = self.net(cond)
        weights = torch.softmax(logits / max(self.temperature, 1e-6), dim=-1)
        return weights, logits


class DecoderExpertTail(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.out_head = nn.Conv2d(channels, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out_head(self.block(x))


class ResidualConvBlock(nn.Module):
    def __init__(self, channels: int, dropout: float = 0.1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class DecoderExpertTailV2(nn.Module):
    def __init__(self, channels: int, hidden_mult: float = 1.0, dropout: float = 0.1):
        super().__init__()
        hidden = max(channels, int(round(channels * hidden_mult)))
        self.in_proj = nn.Conv2d(channels, hidden, kernel_size=1)
        self.block1 = ResidualConvBlock(hidden, dropout=dropout)
        self.block2 = ResidualConvBlock(hidden, dropout=dropout)
        self.out_proj = nn.Conv2d(hidden, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.in_proj(x)
        x = self.block1(x)
        x = self.block2(x)
        return self.out_proj(x)


class SimpleFeaturePyramidDecoder(nn.Module):
    def __init__(self, dim: int, mid_dim: int = 128, low_dim: int = 64):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(dim, mid_dim, kernel_size=1),
            nn.GELU(),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(mid_dim * 3, mid_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(mid_dim, mid_dim, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.up1 = nn.Sequential(
            nn.ConvTranspose2d(mid_dim, low_dim, kernel_size=2, stride=2),
            nn.GELU(),
        )
        self.refine = nn.Sequential(
            nn.ConvTranspose2d(low_dim, low_dim // 2, kernel_size=2, stride=2),
            nn.GELU(),
            nn.Conv2d(low_dim // 2, low_dim // 2, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.out_head = nn.Conv2d(low_dim // 2, 1, kernel_size=1)

    def forward(self, feat_final: torch.Tensor) -> torch.Tensor:
        base = self.proj(feat_final)
        pooled = F.interpolate(
            F.avg_pool2d(base, kernel_size=2, stride=2),
            size=base.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        enlarged = F.interpolate(
            F.interpolate(base, scale_factor=2.0, mode="bilinear", align_corners=False),
            size=base.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        fused = self.fuse(torch.cat([base, pooled, enlarged], dim=1))
        fused = self.up1(fused)
        fused = self.refine(fused)
        return self.out_head(fused)


class TailRefinementHead(nn.Module):
    def __init__(self, tail_steps: int, hidden_dim: int = 32):
        super().__init__()
        self.tail_steps = tail_steps
        self.refiner = nn.Sequential(
            nn.Conv3d(1, hidden_dim, kernel_size=(3, 3, 3), padding=1),
            nn.GELU(),
            nn.Conv3d(hidden_dim, hidden_dim, kernel_size=(3, 3, 3), padding=1),
            nn.GELU(),
            nn.Conv3d(hidden_dim, 1, kernel_size=1),
        )

    def forward(self, y_stage1: torch.Tensor) -> torch.Tensor:
        tail = y_stage1[:, -self.tail_steps :].permute(0, 2, 1, 3, 4)
        delta = self.refiner(tail)
        return delta.permute(0, 2, 1, 3, 4)


class APTRound5ForecastTransformer(APTGraphBiasTCNLocalTransformer):
    def __init__(
        self,
        input_channels: int,
        image_size: tuple[int, int],
        input_len: int,
        output_len: int,
        patch_size: int = 4,
        dim: int = 512,
        depth: int = 6,
        heads: int = 8,
        mlp_dim: int = 512,
        window_t: int = 2,
        window_h: int = 2,
        window_w: int = 2,
        use_shifted_windows: bool = True,
        dropout: float = 0.1,
        use_layerscale: bool = False,
        layerscale_init: float = 1e-5,
        adaptive_graph: bool = True,
        adaptive_graph_dim: int = 32,
        static_graph_strength: float = 0.5,
        adaptive_graph_strength: float = 0.25,
        temporal_dilations: tuple[int, ...] = (1, 2, 4),
        decoder_width_mult: float = 1.0,
        use_tile_embedding: bool = False,
        num_tiles: int = 0,
        use_conv_stem: bool = False,
        decoder_mode: str = "plain",
        use_decoder_tile_norm: bool = False,
        use_decoder_film: bool = False,
        use_decoder_adapter: bool = False,
        use_decoder_experts: bool = False,
        num_decoder_experts: int = 2,
        expert_version: str = "v1",
        expert_condition_dim: int = 128,
        expert_router_hidden_dim: int = 64,
        expert_temperature: float = 1.0,
        expert_router_dropout: float = 0.1,
        expert_hidden_mult: float = 1.0,
        expert_balance_weight: float = 0.05,
        expert_entropy_weight: float = 0.01,
        tile_coord_table: list[list[float]] | None = None,
        adapt_tile_dim: int = 64,
        adapter_bottleneck: int = 32,
        use_self_refinement: bool = False,
        use_tail_refinement: bool = False,
        use_deep_supervision: bool = False,
        use_auxiliary_forecast_head: bool = False,
        auxiliary_loss_weight: float = 0.0,
        refinement_tail_weight: float = 0.5,
        stage1_loss_weight: float = 0.3,
        aux_mid_loss_weight: float = 0.3,
        aux_coarse_loss_weight: float = 0.1,
        tail_refine_hidden_dim: int = 32,
        query_decoder_layers: int = 2,
    ):
        super().__init__(
            input_channels=input_channels,
            image_size=image_size,
            input_len=input_len,
            output_len=output_len,
            patch_size=patch_size,
            dim=dim,
            depth=depth,
            heads=heads,
            mlp_dim=mlp_dim,
            window_t=window_t,
            window_h=window_h,
            window_w=window_w,
            use_shifted_windows=use_shifted_windows,
            dropout=dropout,
            use_layerscale=use_layerscale,
            layerscale_init=layerscale_init,
            adaptive_graph=adaptive_graph,
            adaptive_graph_dim=adaptive_graph_dim,
            static_graph_strength=static_graph_strength,
            adaptive_graph_strength=adaptive_graph_strength,
            temporal_dilations=temporal_dilations,
        )
        if decoder_mode not in {"plain", "horizon_query", "multiscale", "simple_pyramid"}:
            raise ValueError(f"Unsupported decoder_mode: {decoder_mode}")
        if use_self_refinement and use_tail_refinement:
            raise ValueError("use_self_refinement and use_tail_refinement cannot both be enabled")

        self.use_conv_stem = use_conv_stem
        self.decoder_mode = decoder_mode
        self.use_self_refinement = use_self_refinement
        self.use_tail_refinement = use_tail_refinement
        self.use_deep_supervision = use_deep_supervision
        self.use_auxiliary_forecast_head = use_auxiliary_forecast_head
        self.auxiliary_loss_weight = auxiliary_loss_weight
        self.refinement_tail_weight = refinement_tail_weight
        self.stage1_loss_weight = stage1_loss_weight
        self.decoder_width_mult = decoder_width_mult
        self.use_tile_embedding = use_tile_embedding
        self.use_decoder_tile_norm = use_decoder_tile_norm
        self.use_decoder_film = use_decoder_film
        self.use_decoder_adapter = use_decoder_adapter
        self.use_decoder_experts = use_decoder_experts
        self.expert_version = expert_version
        self.expert_balance_weight = expert_balance_weight
        self.expert_entropy_weight = expert_entropy_weight
        low_skip_dim = max(16, int(round(64 * decoder_width_mult)))
        mid_skip_dim = max(32, int(round(128 * decoder_width_mult)))
        high_decoder_dim = max(dim, int(round(dim * decoder_width_mult)))

        if use_tile_embedding or use_decoder_tile_norm or use_decoder_film or use_decoder_experts:
            if num_tiles <= 0:
                raise ValueError("num_tiles must be positive when tile-conditioned modules are enabled")
        if use_decoder_experts and decoder_mode != "multiscale":
            raise ValueError("use_decoder_experts currently requires decoder_mode='multiscale'")
        if use_decoder_experts and use_deep_supervision:
            raise ValueError("use_decoder_experts is not currently compatible with use_deep_supervision")
        if use_auxiliary_forecast_head and decoder_mode != "multiscale":
            raise ValueError("use_auxiliary_forecast_head currently requires decoder_mode='multiscale'")
        if use_auxiliary_forecast_head and (use_self_refinement or use_tail_refinement or use_deep_supervision or use_decoder_experts):
            raise ValueError("use_auxiliary_forecast_head is only supported with the plain multiscale decoder path")
        if use_decoder_experts and expert_version not in {"v1", "v2"}:
            raise ValueError(f"Unsupported expert_version: {expert_version}")
        if use_tile_embedding:
            self.tile_embedding = nn.Embedding(num_tiles, dim)
        if use_decoder_experts:
            if tile_coord_table is None:
                tile_coord_tensor = torch.zeros(num_tiles, 2, dtype=torch.float32)
            else:
                tile_coord_tensor = torch.tensor(tile_coord_table, dtype=torch.float32)
                if tile_coord_tensor.shape != (num_tiles, 2):
                    raise ValueError(f"tile_coord_table must have shape ({num_tiles}, 2)")
            self.register_buffer("tile_coord_table", tile_coord_tensor)

        if use_conv_stem:
            self.conv_stem = ConvStemP4(in_channels=input_channels, embed_dim=dim)

        self.low_skip_extractor = nn.Sequential(
            nn.Conv2d(input_channels, 32, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(32, low_skip_dim, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.mid_skip_extractor = nn.Sequential(
            nn.Conv2d(low_skip_dim, mid_skip_dim, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(mid_skip_dim, mid_skip_dim, kernel_size=3, padding=1),
            nn.GELU(),
        )

        if decoder_mode == "horizon_query" or use_self_refinement:
            self.query_decoder = HorizonQueryDecoder(
                dim=dim,
                num_heads=heads,
                output_len=output_len,
                num_patches=self.num_patches,
                num_layers=query_decoder_layers,
                dropout=dropout,
            )

        if use_self_refinement:
            self.refine_decoder = HorizonQueryDecoder(
                dim=dim,
                num_heads=heads,
                output_len=output_len,
                num_patches=self.num_patches,
                num_layers=query_decoder_layers,
                dropout=dropout,
            )
            self.forecast_patch_dim = patch_size * patch_size
            self.forecast_patch_norm = nn.LayerNorm(self.forecast_patch_dim)
            self.forecast_patch_proj = nn.Linear(self.forecast_patch_dim, dim)
            self.forecast_patch_out_norm = nn.LayerNorm(dim)
            self.refine_decoder_head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, self.patch_dim))

        if decoder_mode == "multiscale":
            if use_deep_supervision:
                self.multiscale_decoder = MultiScaleDenseDecoderWithAux(
                    dim=dim,
                    low_dim=low_skip_dim,
                    mid_dim=mid_skip_dim,
                    high_dim=high_decoder_dim,
                    aux_mid_weight=aux_mid_loss_weight,
                    aux_coarse_weight=aux_coarse_loss_weight,
                )
            else:
                self.multiscale_decoder = MultiScaleDenseDecoder(
                    dim=dim,
                    low_dim=low_skip_dim,
                    mid_dim=mid_skip_dim,
                    high_dim=high_decoder_dim,
                )
            if use_auxiliary_forecast_head:
                self.multiscale_aux_head = nn.Conv2d(low_skip_dim, 1, kernel_size=1)
            if use_decoder_tile_norm:
                self.decoder_tile_norm_s3 = TileNorm2d(num_tiles=num_tiles, num_channels=high_decoder_dim)
                self.decoder_tile_norm_s2 = TileNorm2d(num_tiles=num_tiles, num_channels=mid_skip_dim)
            if use_decoder_film:
                self.decoder_film_s3 = TileFiLM2d(
                    num_tiles=num_tiles,
                    embed_dim=adapt_tile_dim,
                    num_channels=high_decoder_dim,
                )
                self.decoder_film_s2 = TileFiLM2d(
                    num_tiles=num_tiles,
                    embed_dim=adapt_tile_dim,
                    num_channels=mid_skip_dim,
                )
            if use_decoder_adapter:
                self.decoder_adapter_s3 = ConvAdapter2d(channels=high_decoder_dim, bottleneck=adapter_bottleneck)
                self.decoder_adapter_s2 = ConvAdapter2d(channels=mid_skip_dim, bottleneck=adapter_bottleneck)
            if use_decoder_experts:
                if expert_version == "v2":
                    self.expert_descriptor = HeterogeneityDescriptorV2(
                        tile_emb_dim=dim,
                        coord_dim=2,
                        stats_dim=11,
                        hidden_dim=expert_condition_dim,
                        out_dim=expert_condition_dim,
                    )
                    self.expert_router = ExpertRouterV2(
                        cond_dim=expert_condition_dim,
                        num_experts=num_decoder_experts,
                        hidden_dim=expert_router_hidden_dim,
                        temperature=expert_temperature,
                        dropout=expert_router_dropout,
                    )
                    self.decoder_experts = nn.ModuleList(
                        [DecoderExpertTailV2(channels=low_skip_dim, hidden_mult=expert_hidden_mult, dropout=dropout) for _ in range(num_decoder_experts)]
                    )
                else:
                    self.expert_descriptor = HeterogeneityDescriptor(tile_emb_dim=dim, stats_dim=5, out_dim=expert_condition_dim)
                    self.expert_router = ExpertRouter(
                        cond_dim=expert_condition_dim,
                        num_experts=num_decoder_experts,
                        hidden_dim=expert_router_hidden_dim,
                        temperature=expert_temperature,
                    )
                    self.decoder_experts = nn.ModuleList(
                        [DecoderExpertTail(channels=low_skip_dim) for _ in range(num_decoder_experts)]
                    )
        elif decoder_mode == "simple_pyramid":
            self.simple_pyramid_decoder = SimpleFeaturePyramidDecoder(dim=dim, mid_dim=128, low_dim=64)

        if use_tail_refinement:
            self.tail_refine_start = output_len // 2
            self.tail_refiner = TailRefinementHead(
                tail_steps=output_len - self.tail_refine_start,
                hidden_dim=tail_refine_hidden_dim,
            )

    def _embed_input(self, x: torch.Tensor) -> torch.Tensor:
        if not self.use_conv_stem:
            x = self._patchify(x)
            x = self.patch_norm(x)
            x = self.patch_proj(x)
            x = self.patch_out_norm(x)
            return x

        batch_size, steps, channels, height, width = x.shape
        stem = self.conv_stem(x.reshape(batch_size * steps, channels, height, width))
        return stem.reshape(batch_size, steps, -1, self.num_patch_rows, self.num_patch_cols).permute(0, 1, 3, 4, 2)

    def _decode_tokens_to_grid(self, tokens: torch.Tensor) -> torch.Tensor:
        output_patches = self.decoder(tokens.reshape(tokens.shape[0], self.output_len, self.num_patches, -1))
        image_sequence = self._unpatchify(output_patches)
        batch_size, out_steps, channels, height, width = image_sequence.shape
        image_sequence = image_sequence.reshape(batch_size * out_steps, channels, height, width)
        image_sequence = self.final_conv(image_sequence)
        return image_sequence.reshape(batch_size, out_steps, 1, height, width)

    def _patchify_forecast(self, y: torch.Tensor) -> torch.Tensor:
        batch_size, steps, _, _, _ = y.shape
        patches = y.reshape(
            batch_size,
            steps,
            1,
            self.num_patch_rows,
            self.patch_size,
            self.num_patch_cols,
            self.patch_size,
        )
        patches = patches.permute(0, 1, 3, 5, 4, 6, 2).reshape(batch_size, steps, self.num_patches, self.forecast_patch_dim)
        patches = self.forecast_patch_norm(patches)
        patches = self.forecast_patch_proj(patches)
        return self.forecast_patch_out_norm(patches)

    def _encode_features(
        self,
        x: torch.Tensor,
        metadata: dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self._embed_input(x)
        x = x + self.pos_embedding[:, : x.shape[1]]
        if self.use_tile_embedding:
            if metadata is None or "tile_index" not in metadata:
                raise ValueError("tile_index metadata is required when use_tile_embedding=True")
            tile_index = metadata["tile_index"].view(-1).long().clamp_min(0)
            tile_vec = self.tile_embedding(tile_index).view(-1, 1, 1, 1, x.shape[-1])
            x = x + tile_vec
        graph_features = x
        mid_feature = x
        mid_index = max(len(self.blocks) // 2 - 1, 0)
        for layer_index, block in enumerate(self.blocks):
            graph_features = block(graph_features)
            if layer_index == mid_index:
                mid_feature = graph_features
        temporal_features = self.temporal_branch(x)
        fusion = torch.cat([graph_features, temporal_features], dim=-1)
        gate = self.fusion_gate(fusion)
        fused = gate * graph_features + (1.0 - gate) * temporal_features
        return fused, mid_feature, x

    def _future_tokens_plain(self, fused: torch.Tensor) -> torch.Tensor:
        return fused[:, : self.output_len].reshape(fused.shape[0], self.output_len, self.num_patches, -1)

    def _future_tokens_query(self, fused: torch.Tensor) -> torch.Tensor:
        memory = fused.reshape(fused.shape[0], self.input_len * self.num_patches, -1)
        return self.query_decoder(memory)

    def _build_expert_condition(self, x_input: torch.Tensor, metadata: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        if "tile_index" not in metadata:
            raise ValueError("tile_index metadata is required when decoder experts are enabled")
        tile_ids = metadata["tile_index"].view(-1).long().clamp_min(0)
        tile_emb = self.tile_embedding(tile_ids)
        time_mask = x_input[:, :, -1:, :, :]
        disp_hist = x_input[:, :, 0:1, :, :]
        if self.expert_version == "v2":
            vel_hist = x_input[:, :, 1:2, :, :]
            acc_hist = x_input[:, :, 2:3, :, :]
            tail_steps = min(3, time_mask.shape[1])
            stats = torch.stack(
                [
                    time_mask.mean(dim=(1, 2, 3, 4)),
                    time_mask.std(dim=(1, 2, 3, 4), unbiased=False),
                    time_mask[:, -tail_steps:].mean(dim=(1, 2, 3, 4)),
                    time_mask.mean(dim=(1, 3, 4)).std(dim=1, unbiased=False).squeeze(-1),
                    disp_hist.mean(dim=(1, 2, 3, 4)),
                    disp_hist.std(dim=(1, 2, 3, 4), unbiased=False),
                    disp_hist.abs().mean(dim=(1, 2, 3, 4)),
                    vel_hist.mean(dim=(1, 2, 3, 4)),
                    vel_hist.std(dim=(1, 2, 3, 4), unbiased=False),
                    acc_hist.mean(dim=(1, 2, 3, 4)),
                    acc_hist.std(dim=(1, 2, 3, 4), unbiased=False),
                ],
                dim=-1,
            )
            tile_coord = self.tile_coord_table[tile_ids]
            cond = self.expert_descriptor(tile_emb, tile_coord, stats)
        else:
            stats = torch.stack(
                [
                    time_mask.mean(dim=(1, 2, 3, 4)),
                    time_mask.std(dim=(1, 2, 3, 4), unbiased=False),
                    time_mask[:, -min(3, time_mask.shape[1]) :].mean(dim=(1, 2, 3, 4)),
                    disp_hist.mean(dim=(1, 2, 3, 4)),
                    disp_hist.std(dim=(1, 2, 3, 4), unbiased=False),
                ],
                dim=-1,
            )
            cond = self.expert_descriptor(tile_emb, stats)
        return tile_ids, cond

    def _decode_multiscale(
        self,
        future_tokens: torch.Tensor,
        x_input: torch.Tensor,
        mid_feature: torch.Tensor,
        metadata: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor], list[float], dict[str, torch.Tensor]] | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        batch_size = future_tokens.shape[0]
        low_skip = self.low_skip_extractor(x_input[:, -1])
        mid_skip = self.mid_skip_extractor(low_skip)

        feat_s1 = low_skip.unsqueeze(1).expand(-1, self.output_len, -1, -1, -1).reshape(batch_size * self.output_len, low_skip.shape[1], low_skip.shape[2], low_skip.shape[3])
        feat_s2 = mid_skip.unsqueeze(1).expand(-1, self.output_len, -1, -1, -1).reshape(batch_size * self.output_len, mid_skip.shape[1], mid_skip.shape[2], mid_skip.shape[3])

        feat_s3 = future_tokens.reshape(batch_size * self.output_len, self.num_patch_rows, self.num_patch_cols, -1).permute(0, 3, 1, 2)
        if self.use_decoder_tile_norm or self.use_decoder_film:
            if metadata is None or "tile_index" not in metadata:
                raise ValueError("tile_index metadata is required when decoder tile adaptation is enabled")
            tile_ids = metadata["tile_index"].view(-1).long().clamp_min(0).repeat_interleave(self.output_len)
            if self.use_decoder_tile_norm:
                feat_s3 = self.decoder_tile_norm_s3(feat_s3, tile_ids)
                feat_s2 = self.decoder_tile_norm_s2(feat_s2, tile_ids)
            if self.use_decoder_film:
                feat_s3 = self.decoder_film_s3(feat_s3, tile_ids)
                feat_s2 = self.decoder_film_s2(feat_s2, tile_ids)
        if self.use_decoder_adapter:
            feat_s3 = self.decoder_adapter_s3(feat_s3)
            feat_s2 = self.decoder_adapter_s2(feat_s2)
        if self.use_decoder_experts:
            if metadata is None:
                raise ValueError("metadata is required when decoder experts are enabled")
            shared_final_feat, _, _ = self.multiscale_decoder.forward_features(
                feat_s1=feat_s1,
                feat_s2=feat_s2,
                feat_s3=feat_s3,
            )
            _, cond = self._build_expert_condition(x_input, metadata)
            expert_weights, expert_logits = self.expert_router(cond)
            expanded_weights = expert_weights.repeat_interleave(self.output_len, dim=0)
            expert_predictions = torch.stack([expert(shared_final_feat) for expert in self.decoder_experts], dim=1)
            mixed_prediction = (expert_predictions * expanded_weights[:, :, None, None, None]).sum(dim=1)
            y = mixed_prediction.reshape(batch_size, self.output_len, 1, self.height, self.width)
            expert_payload = {
                "expert_weights": expert_weights,
                "expert_logits": expert_logits,
                "expert_balance_weight": torch.tensor(self.expert_balance_weight, device=y.device),
                "expert_entropy_weight": torch.tensor(self.expert_entropy_weight, device=y.device),
            }
            return y, expert_payload
        if self.use_auxiliary_forecast_head:
            final_feat, _, _ = self.multiscale_decoder.forward_features(
                feat_s1=feat_s1,
                feat_s2=feat_s2,
                feat_s3=feat_s3,
            )
            y = self.multiscale_decoder.out_head(final_feat).reshape(batch_size, self.output_len, 1, self.height, self.width)
            y_aux = self.multiscale_aux_head(final_feat).reshape(batch_size, self.output_len, 1, self.height, self.width)
            aux_payload = {
                "aux_prediction": y_aux,
                "aux_loss_weight": torch.tensor(self.auxiliary_loss_weight, device=y.device),
            }
            return y, aux_payload
        decoder_output = self.multiscale_decoder(feat_s1=feat_s1, feat_s2=feat_s2, feat_s3=feat_s3)
        if self.use_deep_supervision:
            y, aux_predictions, aux_weights = decoder_output
            y = y.reshape(batch_size, self.output_len, 1, self.height, self.width)
            aux_predictions = [
                pred.reshape(batch_size, self.output_len, 1, self.height, self.width)
                for pred in aux_predictions
            ]
            return y, aux_predictions, aux_weights, {}
        y = decoder_output
        return y.reshape(batch_size, self.output_len, 1, self.height, self.width)

    def _decode_simple_pyramid(self, future_tokens: torch.Tensor) -> torch.Tensor:
        batch_size = future_tokens.shape[0]
        feat_final = future_tokens.reshape(batch_size * self.output_len, self.num_patch_rows, self.num_patch_cols, -1).permute(0, 3, 1, 2)
        y = self.simple_pyramid_decoder(feat_final)
        return y.reshape(batch_size, self.output_len, 1, self.height, self.width)

    def forward(self, x: torch.Tensor, metadata: dict[str, torch.Tensor] | None = None) -> torch.Tensor | dict[str, torch.Tensor]:
        fused, mid_feature, _ = self._encode_features(x, metadata)

        if self.decoder_mode == "horizon_query" or self.use_self_refinement:
            stage1_tokens = self._future_tokens_query(fused)
        else:
            stage1_tokens = self._future_tokens_plain(fused)

        aux_predictions: list[torch.Tensor] = []
        aux_loss_weights: list[float] = []
        expert_payload: dict[str, torch.Tensor] = {}
        aux_payload: dict[str, torch.Tensor] = {}
        if self.decoder_mode == "multiscale":
            multiscale_output = self._decode_multiscale(stage1_tokens, x, mid_feature, metadata=metadata)
            if self.use_deep_supervision:
                stage1_prediction, aux_predictions, aux_loss_weights, expert_payload = multiscale_output
            elif self.use_decoder_experts:
                stage1_prediction, expert_payload = multiscale_output
            elif self.use_auxiliary_forecast_head:
                stage1_prediction, aux_payload = multiscale_output
            else:
                stage1_prediction = multiscale_output
        elif self.decoder_mode == "simple_pyramid":
            stage1_prediction = self._decode_simple_pyramid(stage1_tokens)
        else:
            stage1_prediction = self._decode_tokens_to_grid(stage1_tokens)

        if not self.use_self_refinement and not self.use_tail_refinement:
            if aux_predictions or expert_payload or aux_payload:
                outputs = {"prediction": stage1_prediction}
                if aux_predictions:
                    outputs["aux_predictions"] = aux_predictions
                    outputs["aux_loss_weights"] = torch.tensor(aux_loss_weights, device=stage1_prediction.device)
                outputs.update(aux_payload)
                outputs.update(expert_payload)
                return outputs
            return stage1_prediction

        if self.use_self_refinement:
            memory = fused.reshape(fused.shape[0], self.input_len * self.num_patches, -1)
            stage1_forecast_tokens = self._patchify_forecast(stage1_prediction).reshape(fused.shape[0], self.output_len * self.num_patches, -1)
            refined_memory = torch.cat([memory, stage1_forecast_tokens], dim=1)
            refine_tokens = self.refine_decoder(refined_memory)
            delta_patches = self.refine_decoder_head(refine_tokens.reshape(refine_tokens.shape[0], self.output_len, self.num_patches, -1))
            delta_sequence = self._unpatchify(delta_patches)
            batch_size, out_steps, channels, height, width = delta_sequence.shape
            delta_sequence = delta_sequence.reshape(batch_size * out_steps, channels, height, width)
            delta_sequence = self.final_conv(delta_sequence).reshape(batch_size, out_steps, 1, height, width)
            final_prediction = stage1_prediction + delta_sequence
            tail_start_index = self.output_len // 2
        else:
            delta_tail = self.tail_refiner(stage1_prediction)
            final_prediction = stage1_prediction.clone()
            final_prediction[:, self.tail_refine_start :] = final_prediction[:, self.tail_refine_start :] + delta_tail
            tail_start_index = self.tail_refine_start

        outputs = {
            "prediction": final_prediction,
            "stage1_prediction": stage1_prediction,
            "stage1_loss_weight": torch.tensor(self.stage1_loss_weight, device=final_prediction.device),
            "tail_loss_weight": torch.tensor(self.refinement_tail_weight, device=final_prediction.device),
            "tail_start_index": torch.tensor(tail_start_index, device=final_prediction.device),
        }
        if aux_predictions:
            outputs["aux_predictions"] = aux_predictions
            outputs["aux_loss_weights"] = torch.tensor(aux_loss_weights, device=final_prediction.device)
        outputs.update(expert_payload)
        return outputs


class APTRound7ForecastTransformer(APTRound5ForecastTransformer):
    def __init__(
        self,
        input_channels: int,
        image_size: tuple[int, int],
        input_len: int,
        output_len: int,
        patch_size: int = 4,
        dim: int = 512,
        depth: int = 6,
        heads: int = 8,
        mlp_dim: int = 512,
        window_t: int = 2,
        window_h: int = 2,
        window_w: int = 2,
        use_shifted_windows: bool = True,
        dropout: float = 0.1,
        use_layerscale: bool = False,
        layerscale_init: float = 1e-5,
        adaptive_graph: bool = True,
        adaptive_graph_dim: int = 32,
        static_graph_strength: float = 0.5,
        adaptive_graph_strength: float = 0.25,
        temporal_dilations: tuple[int, ...] = (1, 2, 4),
        temporal_branch_mode: str = "ssm",
        ssm_state_dim: int = 32,
        ssm_expand: int = 2,
        decoder_width_mult: float = 1.0,
        use_conv_stem: bool = False,
        decoder_mode: str = "multiscale",
        use_tail_refinement: bool = False,
        refinement_tail_weight: float = 0.5,
        stage1_loss_weight: float = 0.25,
        tail_refine_hidden_dim: int = 32,
        use_differential_loss: bool = False,
        diff_lambda_d1: float = 0.2,
        diff_lambda_d2: float = 0.1,
    ):
        super().__init__(
            input_channels=input_channels,
            image_size=image_size,
            input_len=input_len,
            output_len=output_len,
            patch_size=patch_size,
            dim=dim,
            depth=depth,
            heads=heads,
            mlp_dim=mlp_dim,
            window_t=window_t,
            window_h=window_h,
            window_w=window_w,
            use_shifted_windows=use_shifted_windows,
            dropout=dropout,
            use_layerscale=use_layerscale,
            layerscale_init=layerscale_init,
            adaptive_graph=adaptive_graph,
            adaptive_graph_dim=adaptive_graph_dim,
            static_graph_strength=static_graph_strength,
            adaptive_graph_strength=adaptive_graph_strength,
            temporal_dilations=temporal_dilations,
            decoder_width_mult=decoder_width_mult,
            use_conv_stem=use_conv_stem,
            decoder_mode=decoder_mode,
            use_self_refinement=False,
            use_tail_refinement=use_tail_refinement,
            use_deep_supervision=False,
            refinement_tail_weight=refinement_tail_weight,
            stage1_loss_weight=stage1_loss_weight,
            tail_refine_hidden_dim=tail_refine_hidden_dim,
        )
        if temporal_branch_mode not in {"ssm", "tcn"}:
            raise ValueError(f"Unsupported temporal_branch_mode: {temporal_branch_mode}")
        self.temporal_branch_mode = temporal_branch_mode
        self.use_differential_loss = use_differential_loss
        self.diff_lambda_d1 = diff_lambda_d1
        self.diff_lambda_d2 = diff_lambda_d2
        if temporal_branch_mode == "ssm":
            self.temporal_branch = PatchTemporalSSMBranch(
                dim=dim,
                state_dim=ssm_state_dim,
                expand=ssm_expand,
                dropout=dropout,
            )

    def forward(self, x: torch.Tensor, metadata: dict[str, torch.Tensor] | None = None) -> torch.Tensor | dict[str, torch.Tensor]:
        outputs = super().forward(x, metadata)
        if not self.use_differential_loss:
            return outputs

        if isinstance(outputs, dict):
            outputs["differential_loss_weights"] = torch.tensor(
                [self.diff_lambda_d1, self.diff_lambda_d2],
                device=outputs["prediction"].device,
            )
            return outputs

        return {
            "prediction": outputs,
            "differential_loss_weights": torch.tensor(
                [self.diff_lambda_d1, self.diff_lambda_d2],
                device=outputs.device,
            ),
        }


class APTHierarchicalLocalTransformer(nn.Module):
    def __init__(
        self,
        input_channels: int,
        image_size: tuple[int, int],
        input_len: int,
        output_len: int,
        base_patch_size: int = 4,
        dim: int = 512,
        depth: int = 6,
        heads: int = 8,
        mlp_dim: int = 512,
        window_t: int = 2,
        window_h: int = 2,
        window_w: int = 2,
        use_shifted_windows: bool = True,
        dropout: float = 0.1,
    ):
        super().__init__()
        height, width = image_size
        if height % base_patch_size != 0 or width % base_patch_size != 0:
            raise ValueError("Image dimensions must be divisible by base_patch_size")

        self.height = height
        self.width = width
        self.base_patch_size = base_patch_size
        self.output_len = output_len
        self.input_len = input_len
        self.stage1_patch_rows = height // base_patch_size
        self.stage1_patch_cols = width // base_patch_size
        if self.stage1_patch_rows % 2 != 0 or self.stage1_patch_cols % 2 != 0:
            raise ValueError("Hierarchical local transformer requires even stage-1 patch grid dimensions")

        self.effective_patch_size = base_patch_size * 2
        self.stage2_patch_rows = self.stage1_patch_rows // 2
        self.stage2_patch_cols = self.stage1_patch_cols // 2
        self.stage1_dim = max(dim // 2, heads * 8)
        self.stage2_dim = dim
        self.stage1_patch_dim = input_channels * base_patch_size * base_patch_size
        self.stage2_patch_dim = input_channels * self.effective_patch_size * self.effective_patch_size

        stage1_depth = max(1, depth // 2)
        stage2_depth = max(1, depth - stage1_depth)

        self.stage1_norm = nn.LayerNorm(self.stage1_patch_dim)
        self.stage1_proj = nn.Linear(self.stage1_patch_dim, self.stage1_dim)
        self.stage1_out_norm = nn.LayerNorm(self.stage1_dim)
        self.stage1_pos_embedding = nn.Parameter(
            torch.randn(1, input_len, self.stage1_patch_rows, self.stage1_patch_cols, self.stage1_dim)
        )
        self.stage1_blocks = nn.ModuleList(
            [
                LocalWindowAttentionBlock(
                    dim=self.stage1_dim,
                    num_heads=heads,
                    mlp_dim=max(mlp_dim // 2, self.stage1_dim),
                    window_t=window_t,
                    window_h=window_h,
                    window_w=window_w,
                    dropout=dropout,
                    shifted=use_shifted_windows and (layer_index % 2 == 1),
                )
                for layer_index in range(stage1_depth)
            ]
        )

        self.patch_merge = PatchMerging2D(self.stage1_dim, self.stage2_dim)
        self.stage2_pos_embedding = nn.Parameter(
            torch.randn(1, input_len, self.stage2_patch_rows, self.stage2_patch_cols, self.stage2_dim)
        )
        self.stage2_blocks = nn.ModuleList(
            [
                LocalWindowAttentionBlock(
                    dim=self.stage2_dim,
                    num_heads=heads,
                    mlp_dim=mlp_dim,
                    window_t=window_t,
                    window_h=window_h,
                    window_w=window_w,
                    dropout=dropout,
                    shifted=use_shifted_windows and (layer_index % 2 == 1),
                )
                for layer_index in range(stage2_depth)
            ]
        )

        self.decoder = nn.Sequential(nn.LayerNorm(self.stage2_dim), nn.Linear(self.stage2_dim, self.stage2_patch_dim))
        self.final_conv = nn.Conv2d(input_channels, 1, kernel_size=1)

    def _patchify(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, steps, channels, _, _ = x.shape
        x = x.reshape(
            batch_size,
            steps,
            channels,
            self.stage1_patch_rows,
            self.base_patch_size,
            self.stage1_patch_cols,
            self.base_patch_size,
        )
        x = x.permute(0, 1, 3, 5, 4, 6, 2)
        return x.reshape(batch_size, steps, self.stage1_patch_rows, self.stage1_patch_cols, self.stage1_patch_dim)

    def _unpatchify(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.shape[0]
        x = x.reshape(
            batch_size,
            self.output_len,
            self.stage2_patch_rows,
            self.stage2_patch_cols,
            self.effective_patch_size,
            self.effective_patch_size,
            -1,
        )
        x = x.permute(0, 1, 6, 2, 4, 3, 5)
        return x.reshape(batch_size, self.output_len, -1, self.height, self.width)

    def forward(self, x: torch.Tensor, metadata: dict[str, torch.Tensor] | None = None) -> torch.Tensor:
        del metadata
        x = self._patchify(x)
        x = self.stage1_norm(x)
        x = self.stage1_proj(x)
        x = self.stage1_out_norm(x)
        x = x + self.stage1_pos_embedding[:, : x.shape[1]]

        for block in self.stage1_blocks:
            x = block(x)

        x = self.patch_merge(x)
        x = x + self.stage2_pos_embedding[:, : x.shape[1]]

        for block in self.stage2_blocks:
            x = block(x)

        if self.output_len > self.input_len:
            raise ValueError("APTHierarchicalLocalTransformer currently requires output_len <= input_len")

        output_tokens = x[:, : self.output_len].reshape(x.shape[0], self.output_len, self.stage2_patch_rows * self.stage2_patch_cols, -1)
        output_patches = self.decoder(output_tokens)
        image_sequence = self._unpatchify(output_patches)
        batch_size, out_steps, channels, height, width = image_sequence.shape
        image_sequence = image_sequence.reshape(batch_size * out_steps, channels, height, width)
        image_sequence = self.final_conv(image_sequence)
        return image_sequence.reshape(batch_size, out_steps, 1, height, width)


class APTResidualForecaster(nn.Module):
    def __init__(self, backbone: nn.Module, ridge_eps: float = 1e-6, use_revin: bool = False, revin_eps: float = 1e-5):
        super().__init__()
        self.backbone = backbone
        self.linear_head = LinearExtrapolationHead(ridge_eps=ridge_eps)
        self.use_revin = use_revin
        self.revin_eps = revin_eps

    def _normalize_disp_history(self, disp_hist: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean = disp_hist.mean(dim=(1, 2, 3), keepdim=True)
        std = disp_hist.std(dim=(1, 2, 3), keepdim=True, unbiased=False).clamp_min(self.revin_eps)
        normalized = (disp_hist - mean) / std
        return normalized, mean, std

    @staticmethod
    def _expand_revin_stat(stat: torch.Tensor) -> torch.Tensor:
        return stat.unsqueeze(1)

    def forward(self, x: torch.Tensor, metadata: dict[str, torch.Tensor] | None = None) -> dict[str, torch.Tensor]:
        if metadata is None or "hist_times" not in metadata or "fut_times" not in metadata:
            raise ValueError("APTResidualForecaster requires hist_times and fut_times in metadata")

        disp_hist = x[:, :, 0, :, :]
        model_input = x
        backbone_output: torch.Tensor | dict[str, torch.Tensor]
        if self.use_revin:
            disp_hist_norm, mean, std = self._normalize_disp_history(disp_hist)
            model_input = x.clone()
            model_input[:, :, 0, :, :] = disp_hist_norm
            base_prediction_norm = self.linear_head(disp_hist_norm, metadata["hist_times"], metadata["fut_times"])
            backbone_output = self.backbone(model_input, metadata)
            if isinstance(backbone_output, dict):
                residual_prediction_norm = backbone_output["prediction"]
            else:
                residual_prediction_norm = backbone_output
            scale = self._expand_revin_stat(std)
            offset = self._expand_revin_stat(mean)
            base_prediction = base_prediction_norm * scale + offset
            residual_prediction = residual_prediction_norm * scale
        else:
            base_prediction = self.linear_head(disp_hist, metadata["hist_times"], metadata["fut_times"])
            backbone_output = self.backbone(model_input, metadata)
            if isinstance(backbone_output, dict):
                residual_prediction = backbone_output["prediction"]
            else:
                residual_prediction = backbone_output
        outputs = {
            "prediction": base_prediction + residual_prediction,
            "base_prediction": base_prediction,
            "residual_prediction": residual_prediction,
            "use_residual_target": True,
        }
        if isinstance(backbone_output, dict):
            for key, value in backbone_output.items():
                if key != "prediction":
                    outputs[key] = value
        return outputs
