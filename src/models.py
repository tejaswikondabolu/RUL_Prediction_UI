import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=100):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]


class VanillaTransformer(nn.Module):
    def __init__(self, input_size, d_model=128, nhead=8, num_layers=4):
        super().__init__()
        self.input_proj = nn.Linear(input_size, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 4,
            dropout=0.1, batch_first=True, activation='gelu')
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model), nn.Linear(d_model, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, x):
        x = self.input_proj(x)
        x = self.pos_encoder(x)
        x = self.transformer(x)
        return self.head(x[:, -1, :])


class PINN_GRU(nn.Module):
    def __init__(self, input_size, hidden_size=128, num_layers=2):
        super().__init__()
        self.gru = nn.GRU(input_size, hidden_size, num_layers=num_layers,
                          batch_first=True, dropout=0.2)
        self.fc = nn.Sequential(nn.Linear(hidden_size, 64), nn.ReLU(), nn.Linear(64, 1))
        self.alpha = nn.Parameter(torch.tensor(0.1))

    def forward(self, x):
        out, _ = self.gru(x)
        return self.fc(out[:, -1, :])


class PINN_LSTM(nn.Module):
    def __init__(self, input_size, hidden_size=128, num_layers=2):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers=num_layers,
                            batch_first=True, dropout=0.2)
        self.fc = nn.Sequential(nn.Linear(hidden_size, 64), nn.ReLU(), nn.Linear(64, 1))
        self.alpha = nn.Parameter(torch.tensor(0.1))

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])


class HybridCNNTransformer(nn.Module):
    def __init__(self, input_size, d_model=128, nhead=4, num_layers=3):
        super().__init__()
        self.input_proj = nn.Linear(input_size, d_model)
        self.conv1 = nn.Conv1d(input_size, 64, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(64, d_model, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2,
            dropout=0.1, batch_first=True, activation='gelu')
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.attention = nn.MultiheadAttention(d_model, nhead, batch_first=True)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model), nn.Linear(d_model, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, x):
        conv_out = F.gelu(self.bn1(self.conv1(x.permute(0, 2, 1)))).permute(0, 2, 1)
        conv_out = F.gelu(self.bn2(self.conv2(conv_out.permute(0, 2, 1)))).permute(0, 2, 1)
        proj_out = self.input_proj(x)
        fused = self.pos_encoder(conv_out + proj_out)
        x = self.transformer(fused)
        attn, _ = self.attention(x, x, x)
        return self.head(attn.mean(dim=1) + x[:, -1, :])


class HybridLSTMTransformer(nn.Module):
    def __init__(self, input_size, d_model=128, nhead=4, num_layers=2):
        super().__init__()
        self.lstm = nn.LSTM(input_size, d_model // 2, num_layers=2,
                            batch_first=True, dropout=0.2, bidirectional=True)
        self.pos_encoder = PositionalEncoding(d_model, max_len=50)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2,
            dropout=0.1, batch_first=True, activation='gelu')
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model), nn.Linear(d_model, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        lstm_out = self.pos_encoder(lstm_out)
        x = self.transformer(lstm_out)
        return self.head(x.mean(dim=1) + x[:, -1, :])


class TCNBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, dilation=1):
        super().__init__()
        padding = (kernel_size - 1) * dilation // 2
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size,
                              padding=padding, dilation=dilation)
        self.bn = nn.BatchNorm1d(out_channels)

    def forward(self, x):
        return F.relu(self.bn(self.conv(x)))


class TCN(nn.Module):
    def __init__(self, input_size, num_channels=None, kernel_size=3):
        super().__init__()
        if num_channels is None:
            num_channels = [64, 128, 128, 64]
        layers = []
        for i, out_ch in enumerate(num_channels):
            dilation = 2 ** i
            in_ch = input_size if i == 0 else num_channels[i - 1]
            layers.append(TCNBlock(in_ch, out_ch, kernel_size, dilation))
        self.network = nn.Sequential(*layers)
        self.fc = nn.Sequential(nn.Linear(num_channels[-1], 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = self.network(x)
        x = x.mean(dim=2)
        return self.fc(x)


class AttentionLSTM(nn.Module):
    def __init__(self, input_size, hidden_size=128):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True, bidirectional=True)
        self.attention = nn.Sequential(
            nn.Linear(hidden_size * 2, 64), nn.Tanh(),
            nn.Linear(64, 1), nn.Softmax(dim=1))
        self.fc = nn.Sequential(nn.Linear(hidden_size * 2, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        attn_weights = self.attention(lstm_out)
        context = torch.sum(attn_weights * lstm_out, dim=1)
        return self.fc(context)


class EncoderDecoder(nn.Module):
    def __init__(self, input_size, hidden_size=128):
        super().__init__()
        self.encoder = nn.GRU(input_size, hidden_size, batch_first=True, bidirectional=True)
        self.decoder = nn.GRU(hidden_size * 2, hidden_size, batch_first=True)
        self.fc = nn.Sequential(nn.Linear(hidden_size, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x):
        encoder_out, _ = self.encoder(x)
        decoder_out, _ = self.decoder(encoder_out)
        return self.fc(decoder_out[:, -1, :])


# Registry for dynamic loading
MODEL_REGISTRY = {
    'TCN': TCN,
    'PINN_GRU': PINN_GRU,
    'PINN-GRU': PINN_GRU,
    'PINN_LSTM': PINN_LSTM,
    'PINN-LSTM': PINN_LSTM,
    'VanillaTransformer': VanillaTransformer,
    'Vanilla-Transformer': VanillaTransformer,
    'HybridCNNTransformer': HybridCNNTransformer,
    'Hybrid-CNN-Transformer': HybridCNNTransformer,
    'HybridLSTMTransformer': HybridLSTMTransformer,
    'Hybrid-LSTM-Transformer': HybridLSTMTransformer,
    'AttentionLSTM': AttentionLSTM,
    'Attention-LSTM': AttentionLSTM,
    'EncoderDecoder': EncoderDecoder,
    'Encoder-Decoder': EncoderDecoder,
}
