# src/train_hme100k.py
import os
import argparse
import json
import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt

from .dataset_hme100k import (
    LaTeXTokenizer,
    HME100KDataset,
    collate_fn_hme100k,
    read_label_file,
)
from .model_img2latex import Img2LatexModel


def set_seed(seed: int = 42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def plot_curve(values, title, save_path):
    """绘制训练曲线"""
    plt.figure(figsize=(7, 5))
    plt.plot(values, label=title, marker="o")
    plt.xlabel("Epoch")
    plt.ylabel(title)
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


@torch.no_grad()
def evaluate(model, dataloader, criterion, tokenizer, device):
    """验证集评估，返回平均 loss"""
    model.eval()
    total_loss, total_tokens = 0, 0

    for images, seqs, padding_mask in dataloader:
        images = images.to(device)
        seqs = seqs.to(device)
        padding_mask = padding_mask.to(device)

        tgt_input = seqs[:, :-1]       # [B, T-1]
        tgt_output = seqs[:, 1:]       # [B, T-1]
        tgt_pad_mask = padding_mask[:, :-1]

        logits = model(
            images,
            tgt_input,
            tgt_key_padding_mask=tgt_pad_mask
        )  # [T-1, B, vocab]

        Tm1, B, V = logits.shape
        logits = logits.permute(1, 0, 2).reshape(-1, V)  # [(B*(T-1)), V]
        tgt_output = tgt_output.reshape(-1)

        loss = criterion(logits, tgt_output)

        non_pad = tgt_output.ne(tokenizer.pad_id).sum().item()
        total_loss += loss.item() * non_pad
        total_tokens += non_pad

    return total_loss / max(total_tokens, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, default="data/HME100K")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--max_len", type=int, default=600)
    args = parser.parse_args()

    set_seed(42)

    train_dir = os.path.join(args.data_root, "train")
    train_img_dir = os.path.join(train_dir, "train_images")
    train_label_path = os.path.join(train_dir, "train_labels.txt")

    # 1. 构造 tokenizer
    pairs = read_label_file(train_label_path)
    all_texts = [latex for _, latex in pairs]
    tokenizer = LaTeXTokenizer()
    tokenizer.build_vocab(all_texts)
    vocab_size = len(tokenizer.stoi)
    pad_id = tokenizer.pad_id

    print(f"Vocab size: {vocab_size}")

    # 2. Dataset & DataLoader
    train_dataset = HME100KDataset(
        image_dir=train_img_dir,
        label_file=train_label_path,
        tokenizer=tokenizer,
        img_h=128,
        img_w=512,
    )

    def collate(batch):
        return collate_fn_hme100k(batch, pad_id)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=collate,
    )

    # 没有单独测试集，因此我们划部分做验证
    val_size = int(0.05 * len(train_dataset))
    train_subset, val_subset = torch.utils.data.random_split(
        train_dataset, [len(train_dataset) - val_size, val_size]
    )
    val_loader = DataLoader(
        val_subset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate,
    )

    # 3. 模型
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Img2LatexModel(
        vocab_size=vocab_size,
        d_model=256,
        num_encoder_layers=2,
        num_decoder_layers=2,
        nhead=4,
        dim_feedforward=512,
        dropout=0.1,
        max_len=args.max_len,
        pad_id=pad_id,
    ).to(device)

    # 损失函数
    criterion = nn.CrossEntropyLoss(ignore_index=pad_id)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    # 记录训练过程
    train_losses = []
    val_losses = []
    log = {"train_loss": [], "val_loss": []}

    # 4. 训练循环
    for epoch in range(1, args.epochs + 1):

        # ======== Train ========
        model.train()
        total_loss, total_tokens = 0, 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}")

        for images, seqs, padding_mask in pbar:
            images = images.to(device)
            seqs = seqs.to(device)
            padding_mask = padding_mask.to(device)

            tgt_input = seqs[:, :-1]
            tgt_output = seqs[:, 1:]
            tgt_pad_mask = padding_mask[:, :-1]

            logits = model(
                images,
                tgt_input,
                tgt_key_padding_mask=tgt_pad_mask,
            )

            Tm1, B, V = logits.shape
            logits = logits.permute(1, 0, 2).reshape(-1, V)
            tgt_output = tgt_output.reshape(-1)

            loss = criterion(logits, tgt_output)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # 统计
            non_pad = tgt_output.ne(pad_id).sum().item()
            total_loss += loss.item() * non_pad
            total_tokens += non_pad
            pbar.set_postfix(loss=loss.item())

        avg_train_loss = total_loss / max(total_tokens, 1)
        train_losses.append(avg_train_loss)
        log["train_loss"].append(avg_train_loss)

        # ======== Validation ========
        val_loss = evaluate(model, val_loader, criterion, tokenizer, device)
        val_losses.append(val_loss)
        log["val_loss"].append(val_loss)

        print(f"\nEpoch {epoch}: Train Loss={avg_train_loss:.4f}, Val Loss={val_loss:.4f}")

    # 保存模型
    os.makedirs("results", exist_ok=True)
    torch.save(model.state_dict(), "results/img2latex_hme100k_light.pt")

    # 保存日志
    with open("results/training_log.json", "w", encoding="utf-8") as f:
        json.dump(log, f, indent=2, ensure_ascii=False)

    # 绘制曲线图
    plot_curve(train_losses, "Train Loss", "results/train_loss.png")
    plot_curve(val_losses, "Val Loss", "results/val_loss.png")

    print("\n训练完成！模型与曲线图已保存到 results/")


if __name__ == "__main__":
    main()

