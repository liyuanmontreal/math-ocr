# src/dataset_hme100k.py
import os
from typing import List, Tuple

import torch
from torch.utils.data import Dataset

from .preprocess import preprocess_hme100k_image


def read_label_file(label_path: str) -> List[Tuple[str, str]]:
    """
    读取 HME100K 的 label 文件：
    每行格式： 文件名 \t latex
    例如： train_2.jpg\t\\frac { 5 } { 1 4 } = \\frac { 1 } { x }
    """
    data = []
    with open(label_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            # 只 split 第一个 tab
            img_name, latex = line.split("\t", 1)
            data.append((img_name, latex))
    return data


class LaTeXTokenizer:
    """
    非常简单的字符级 tokenizer：
    - PAD = 0
    - SOS = 1
    - EOS = 2
    其他字符从 3 开始
    """
    def __init__(self):
        self.pad_token = "<PAD>"
        self.sos_token = "<SOS>"
        self.eos_token = "<EOS>"

        self.stoi = {
            self.pad_token: 0,
            self.sos_token: 1,
            self.eos_token: 2,
        }
        self.itos = {i: s for s, i in self.stoi.items()}

    def build_vocab(self, texts: List[str]):
        idx = len(self.stoi)
        for t in texts:
            for ch in t:
                if ch not in self.stoi:
                    self.stoi[ch] = idx
                    self.itos[idx] = ch
                    idx += 1

    @property
    def pad_id(self):
        return self.stoi[self.pad_token]

    @property
    def sos_id(self):
        return self.stoi[self.sos_token]

    @property
    def eos_id(self):
        return self.stoi[self.eos_token]

    def encode(self, text: str):
        ids = [self.sos_id]
        ids.extend(self.stoi[ch] for ch in text)
        ids.append(self.eos_id)
        return ids


class HME100KDataset(Dataset):
    def __init__(self, image_dir: str, label_file: str, tokenizer: LaTeXTokenizer,
                 img_h: int = 128, img_w: int = 512):
        """
        image_dir: train_images 或 test_images 文件夹路径
        label_file: train_labels.txt 或 test_labels.txt
        """
        self.image_dir = image_dir
        self.pairs = read_label_file(label_file)  # list[(img_name, latex)]
        self.tokenizer = tokenizer
        self.img_h = img_h
        self.img_w = img_w

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        img_name, latex = self.pairs[idx]
        img_path = os.path.join(self.image_dir, img_name)

        # 图像预处理
        img = preprocess_hme100k_image(img_path, self.img_h, self.img_w)
        img = torch.from_numpy(img).float() / 255.0  # [H, W]
        img = img.unsqueeze(0)  # -> [1, H, W]

        # 文本编码
        token_ids = torch.tensor(self.tokenizer.encode(latex), dtype=torch.long)
        return img, token_ids


def collate_fn_hme100k(batch, pad_id: int):
    """
    DataLoader 的 collate_fn:
    - 把不同长度的 token 序列 padding 成 batch 张量
    返回:
      images: [B, 1, H, W]
      seqs:   [B, T] (已经 padding 好)
      padding_mask: [B, T]，True 表示是 PAD
    """
    imgs = [b[0] for b in batch]
    seqs = [b[1] for b in batch]

    images = torch.stack(imgs, dim=0)  # [B, 1, H, W]

    max_len = max(s.size(0) for s in seqs)
    B = len(seqs)
    padded = torch.full((B, max_len), pad_id, dtype=torch.long)
    padding_mask = torch.ones((B, max_len), dtype=torch.bool)  # 先全 True

    for i, s in enumerate(seqs):
        L = s.size(0)
        padded[i, :L] = s
        padding_mask[i, :L] = False  # 非 PAD

    return images, padded, padding_mask
