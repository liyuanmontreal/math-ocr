# src/model_img2latex.py
import torch
import torch.nn as nn
import math


def generate_square_subsequent_mask(sz: int, device):
    """Decoder 用的下三角 mask（因果 mask）"""
    mask = torch.triu(torch.ones(sz, sz, device=device), diagonal=1).bool()
    return mask  # True 的地方不让看


class ImgEncoderCNN(nn.Module):
    def __init__(self, d_model: int = 256):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 128x512 -> 64x256

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 64x256 -> 32x128

            nn.Conv2d(64, d_model, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),  # 32x128 -> 16x64
        )

    def forward(self, x):
        """
        x: [B, 1, H, W]
        return: [S, B, C]  其中 S = H'*W'
        """
        feat = self.conv(x)              # [B, C, H', W']
        B, C, H, W = feat.shape
        feat = feat.view(B, C, H * W)    # [B, C, S]
        feat = feat.permute(2, 0, 1)     # [S, B, C]
        return feat


class PositionalEncoding(nn.Module):
    """
    自动扩展位置编码，不再受 max_len 限制。
    只要输入长度 T 超过已有长度，就动态扩展 pe。
    """
    def __init__(self, d_model, max_len=512):
        super().__init__()
        self.d_model = d_model
        self.register_buffer("pe", self._create_pe(max_len))  # [max_len, d_model]

    def _create_pe(self, max_len):
        pe = torch.zeros(max_len, self.d_model)  # [max_len, d_model]
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, self.d_model, 2) * (-math.log(10000.0) / self.d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(1)  # [max_len, 1, d_model]
        return pe  # buffer

    def _extend_pe(self, new_len, device):
        """当 T 超过当前 pe 长度时自动扩展"""
        old_len = self.pe.size(0)
        if new_len <= old_len:
            return

        # 创建新的更大的 pe
        new_pe = self._create_pe(new_len).to(device)

        # 拷贝旧的 pe
        new_pe[:old_len] = self.pe.clone().to(device)

        # 替换 buffer
        self.pe = new_pe

    def forward(self, x):
        """
        x: [T, B, d_model]
        """
        T = x.size(0)
        device = x.device

        # 自动扩展
        if T > self.pe.size(0):
            self._extend_pe(T, device)

        return x + self.pe[:T]


class Img2LatexModel(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 256,
        num_encoder_layers: int = 2,
        num_decoder_layers: int = 2,
        nhead: int = 4,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
        max_len: int = 256,
        pad_id: int = 0,
    ):
        super().__init__()
        self.pad_id = pad_id
        self.d_model = d_model

        # 图像编码器
        self.encoder_cnn = ImgEncoderCNN(d_model=d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=False,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_encoder_layers)

        # 文本嵌入 + 位置编码
        self.token_emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.pos_enc = PositionalEncoding(d_model, max_len=max_len)

        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=False,
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_decoder_layers)

        self.out_proj = nn.Linear(d_model, vocab_size)

    def encode(self, images):
        """
        images: [B, 1, H, W]
        return: memory [S, B, d_model]
        """
        feat = self.encoder_cnn(images)           # [S, B, d_model]
        memory = self.encoder(feat)               # [S, B, d_model]
        return memory

    def decode(self, tgt_input, memory, tgt_key_padding_mask=None):
        """
        tgt_input: [B, T] (已 padding，好比 teacher forcing 输入)
        memory: [S, B, d_model]
        """
        B, T = tgt_input.shape
        device = tgt_input.device

        # [B, T] -> [T, B]
        tgt = tgt_input.transpose(0, 1)  # [T, B]
        tgt = self.token_emb(tgt) * math.sqrt(self.d_model)
        tgt = self.pos_enc(tgt)  # [T, B, d_model]

        # causal mask
        tgt_mask = generate_square_subsequent_mask(T, device)  # [T, T]

        # key padding mask: [B, T]，True = PAD
        out = self.decoder(
            tgt,
            memory,
            tgt_mask=tgt_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
        )  # [T, B, d_model]

        logits = self.out_proj(out)  # [T, B, vocab_size]
        return logits

    def forward(self, images, tgt_input, tgt_key_padding_mask=None):
        memory = self.encode(images)
        logits = self.decode(tgt_input, memory, tgt_key_padding_mask)
        return logits
