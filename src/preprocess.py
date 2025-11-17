# src/preprocess.py
import cv2
import numpy as np


def load_image_gray(path: str):
    """读取灰度图像"""
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Cannot load image: {path}")
    return img


def resize_with_aspect_ratio(img, target_h=128, target_w=512):
    """
    等比例缩放后，放到一个固定大小的画布上（白底）。
    HME100K 是整条公式，这样不会被拉扯变形太严重。
    """
    h, w = img.shape
    # 按比例缩放
    scale = min(target_h / h, target_w / w)
    new_h, new_w = int(h * scale), int(w * scale)
    img_resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

    # 填充到固定大小（白色背景）
    canvas = np.ones((target_h, target_w), dtype=np.uint8) * 255
    canvas[:new_h, :new_w] = img_resized
    return canvas


def binarize_otsu(img):
    """可选 OTSU 二值化"""
    _, th = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return th


def preprocess_hme100k_image(path: str, target_h=128, target_w=512, use_binarize=False):
    """
    HME100K 用的预处理入口：
    - 读灰度
    - 缩放 + 填充
    - （可选）二值化
    返回: uint8, shape [H, W]
    """
    img = load_image_gray(path)
    img = resize_with_aspect_ratio(img, target_h, target_w)
    if use_binarize:
        img = binarize_otsu(img)
    return img
