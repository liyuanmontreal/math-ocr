# src/infer_hme100k.py
import os
import torch
import torch.nn.functional as F
import argparse

from .preprocess import preprocess_hme100k_image
from .dataset_hme100k import LaTeXTokenizer
from .model_img2latex import Img2LatexModel


@torch.no_grad()
def greedy_decode(model, memory, tokenizer, max_len=256, device="cpu"):
    """
    使用贪心搜索（greedy search）逐步生成 LaTeX 序列。
    memory: 编码器输出  [S, B, d_model]
    返回字符串。
    """
    model.eval()

    # 初始输入 <SOS>
    cur_token = torch.tensor([[tokenizer.sos_id]], dtype=torch.long, device=device)  # [1, 1]

    decoded = []

    for _ in range(max_len):
        # tgt_input: [B=1, T]
        tgt_input = cur_token  # 第一次为 [[SOS]]

        # key padding mask: 全 False
        tgt_pad_mask = torch.zeros_like(tgt_input, dtype=torch.bool, device=device)

        logits = model.decode(tgt_input, memory, tgt_key_padding_mask=tgt_pad_mask)
        # logits: [T, B, vocab]
        next_token_logits = logits[-1, 0]   # 最后一个 step 的输出 → [vocab]

        next_id = torch.argmax(next_token_logits).item()

        if next_id == tokenizer.eos_id:
            break

        decoded.append(tokenizer.itos[next_id])

        # 扩张输入
        cur_token = torch.cat(
            [cur_token, torch.tensor([[next_id]], device=device)],
            dim=1
        )

    return "".join(decoded)


def load_tokenizer_from_labels(label_file):
    from .dataset_hme100k import read_label_file
    pairs = read_label_file(label_file)
    texts = [latex for _, latex in pairs]
    tokenizer = LaTeXTokenizer()
    tokenizer.build_vocab(texts)
    return tokenizer


def infer_single_image(
    model_path,
    image_path,
    label_file_for_vocab,
    img_h=128,
    img_w=512,
    max_len=256,
):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. 载入 tokenizer（从 train_labels.txt 构造字符表）
    tokenizer = load_tokenizer_from_labels(label_file_for_vocab)
    vocab_size = len(tokenizer.stoi)
    pad_id = tokenizer.pad_id

    # 2. 载入模型
    model = Img2LatexModel(
        vocab_size=vocab_size,
        d_model=256,
        num_encoder_layers=2,
        num_decoder_layers=2,
        nhead=4,
        dim_feedforward=512,
        dropout=0.1,
        max_len=max_len,
        pad_id=pad_id,
    ).to(device)

    state = torch.load(model_path, map_location=device)
    model.load_state_dict(state)
    model.eval()

    # 3. 图像预处理
    img = preprocess_hme100k_image(image_path, target_h=img_h, target_w=img_w)
    img = torch.from_numpy(img).float() / 255.0
    img = img.unsqueeze(0).unsqueeze(0)  # [1, 1, H, W]
    img = img.to(device)

    # 4. Encode
    memory = model.encode(img)  # [S, 1, d_model]

    # 5. Decode（greedy）
    pred_latex = greedy_decode(
        model=model,
        memory=memory,
        tokenizer=tokenizer,
        max_len=max_len,
        device=device,
    )

    return pred_latex


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="results/img2latex_hme100k_light.pt",
                        help="路径：训练好的模型")
    parser.add_argument("--image", type=str, required=True,
                        help="要预测的 test image 路径")
    parser.add_argument("--train_labels", type=str,
                        default="data/HME100K/train/train_labels.txt",
                        help="用于构建 tokenizer 的 train_labels.txt")
    parser.add_argument("--max_len", type=int, default=256)

    args = parser.parse_args()

    latex = infer_single_image(
        model_path=args.model,
        image_path=args.image,
        label_file_for_vocab=args.train_labels,
        max_len=args.max_len,
    )

    print("预测结果：")
    print(latex)
