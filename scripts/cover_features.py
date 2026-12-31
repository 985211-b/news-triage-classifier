"""封面视觉特征提取器（40 维，PIL + numpy 轻量实现）

对应《新闻选题潜力初筛分类器 · 课程实验报告》第四节「封面多模态特征融合与消融」：
封面为发布时上传的图像，属于预测时刻可得信息；提取 40 维视觉特征，
开发集内标准化后以 PCA 降至 10 维入模。

特征分组（严格 40 维）：
  A. HSV 颜色直方图        18 维  H 12 bins + S 3 bins + V 3 bins
  B. 亮度与饱和度统计       8 维  V/S 各 mean, std, p10, p90
  C. 边缘密度               2 维  全图 / 中心区（Sobel 梯度阈值）
  D. 色系占比               4 维  红 / 黄 / 蓝 / 暖色
  E. 左右与上下构图差异     4 维  左右亮度差、左右边缘差、上下亮度差、上下饱和度差
  F. 中心区域文字密度启发式 3 维  亮暗跳变、高对比边缘、白/黄大字色块占比
  G. 量化颜色数             1 维  RGB 4bit 量化后唯一颜色数 / 4096

与报告「封面人工复核记录.csv」的对齐字段：
  自动_亮度均值 = V_mean；自动_饱和度均值 = S_mean；
  自动_边缘密度 = edge_density_full；
  自动_红色占比 = ratio_red；自动_暖色占比 = ratio_warm。

用法：
  python scripts/cover_features.py --self-test
  python scripts/cover_features.py --input <目录或单图> --out cover_features.csv
  python scripts/cover_features.py --input <含 bvid,cover_path 的 csv> --out cover_features.csv
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True

# 与报告人工复核字段直接对应的索引
ALIGN_KEYS = {
    "自动_亮度均值": "v_mean",
    "自动_饱和度均值": "s_mean",
    "自动_边缘密度": "edge_density_full",
    "自动_红色占比": "ratio_red",
    "自动_暖色占比": "ratio_warm",
}

FEATURE_NAMES = (
    # A. HSV 颜色直方图（18）
    *[f"h_hist_{i:02d}" for i in range(12)],
    *[f"s_hist_{i:02d}" for i in range(3)],
    *[f"v_hist_{i:02d}" for i in range(3)],
    # B. 亮度与饱和度统计（8）
    "v_mean", "v_std", "v_p10", "v_p90",
    "s_mean", "s_std", "s_p10", "s_p90",
    # C. 边缘密度（2）
    "edge_density_full", "edge_density_center",
    # D. 色系占比（4）
    "ratio_red", "ratio_yellow", "ratio_blue", "ratio_warm",
    # E. 左右与上下构图差异（4）
    "diff_lr_value", "diff_lr_edge", "diff_tb_value", "diff_tb_sat",
    # F. 中心区域文字密度启发式（3）
    "center_text_jump", "center_text_edge", "center_text_color",
    # G. 量化颜色数（1）
    "quantized_color_ratio",
)
assert len(FEATURE_NAMES) == 40, f"特征维度必须为 40，当前 {len(FEATURE_NAMES)}"
assert len(set(FEATURE_NAMES)) == 40, "特征名不得重复"

S_EDGES = (0.25, 0.60)
V_EDGES = (0.25, 0.60)
EDGE_THRESH = 0.20
TEXT_EDGE_THRESH = 0.35
IMG_MAX_SIDE = 512  # 仅降采样大图以控制开销，不改变统计量口径


def _sobel_magnitude(gray: np.ndarray) -> np.ndarray:
    """3x3 Sobel 梯度幅值，归一化到约 [0, 1]。"""
    p = np.pad(gray, 1, mode="edge")
    gx = (
        -p[:-2, :-2] + p[:-2, 2:]
        - 2 * p[1:-1, :-2] + 2 * p[1:-1, 2:]
        - p[2:, :-2] + p[2:, 2:]
    ) / 4.0
    gy = (
        -p[:-2, :-2] - 2 * p[:-2, 1:-1] - p[:-2, 2:]
        + p[2:, :-2] + 2 * p[2:, 1:-1] + p[2:, 2:]
    ) / 4.0
    return np.sqrt(gx * gx + gy * gy)


def _center(arr: np.ndarray) -> np.ndarray:
    """中心 50% × 50% 区域。"""
    h, w = arr.shape[:2]
    y0, y1 = h // 4, h - h // 4
    x0, x1 = w // 4, w - w // 4
    return arr[y0:y1, x0:x1]


def extract_cover_features(image: str | Path | Image.Image) -> np.ndarray:
    """输入图片路径或 PIL.Image，返回长度 40 的 float32 向量。"""
    if isinstance(image, Image.Image):
        im = image.convert("RGB")
    else:
        with Image.open(image) as src:
            im = src.convert("RGB")
    w, h = im.size
    if max(w, h) > IMG_MAX_SIDE:
        scale = IMG_MAX_SIDE / max(w, h)
        im = im.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.BILINEAR)

    rgb = np.asarray(im, dtype=np.float32) / 255.0
    hsv = np.asarray(im.convert("HSV"), dtype=np.float32) / 255.0
    H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]  # H∈[0,1) 对应 0~360°
    Hdeg = H * 360.0
    feats: list[float] = []

    # A. HSV 直方图（18）
    feats.extend(np.histogram(Hdeg, bins=12, range=(0, 360), density=False)[0] / H.size)
    feats.extend(np.histogram(S, bins=[0.0, *S_EDGES, 1.0001])[0] / S.size)
    feats.extend(np.histogram(V, bins=[0.0, *V_EDGES, 1.0001])[0] / V.size)

    # B. 亮度与饱和度统计（8）
    for arr in (V, S):
        feats.extend([arr.mean(), arr.std(), np.percentile(arr, 10), np.percentile(arr, 90)])

    # C. 边缘密度（2）
    edge = _sobel_magnitude(V)
    edge_full = float((edge > EDGE_THRESH).mean())
    edge_center = float((_center(edge) > EDGE_THRESH).mean())
    feats.extend([edge_full, edge_center])

    # D. 色系占比（4）
    chroma = (S >= 0.25) & (V >= 0.20)
    ratio_red = float((chroma & ((Hdeg < 15) | (Hdeg > 345))).mean())
    ratio_yellow = float((chroma & (Hdeg >= 40) & (Hdeg < 70)).mean())
    ratio_blue = float((chroma & (Hdeg >= 190) & (Hdeg < 250)).mean())
    ratio_warm = float(((chroma & (Hdeg < 70)) | (chroma & (Hdeg > 345))).mean())
    feats.extend([ratio_red, ratio_yellow, ratio_blue, ratio_warm])

    # E. 左右与上下构图差异（4）
    mid_x, mid_y = V.shape[1] // 2, V.shape[0] // 2
    feats.extend([
        abs(float(V[:, :mid_x].mean()) - float(V[:, mid_x:].mean())),
        abs(float((edge[:, :mid_x] > EDGE_THRESH).mean()) - float((edge[:, mid_x:] > EDGE_THRESH).mean())),
        abs(float(V[:mid_y, :].mean()) - float(V[mid_y:, :].mean())),
        abs(float(S[:mid_y, :].mean()) - float(S[mid_y:, :].mean())),
    ])

    # F. 中心区域文字密度启发式（3）
    cV, cS, cHdeg, cHsv = _center(V), _center(S), _center(Hdeg), _center(edge)
    jump = np.abs(np.diff(cV, axis=1)) > 0.35
    text_color = (cV > 0.75) & ((cS < 0.25) | ((cS > 0.50) & (cHdeg >= 40) & (cHdeg < 70)))
    feats.extend([
        float(jump.mean()),
        float((cHsv > TEXT_EDGE_THRESH).mean()),
        float(text_color.mean()),
    ])

    # G. 量化颜色数（1）
    q = np.floor(rgb * 16).astype(np.uint8)  # 4bit/通道 -> 最多 4096 色
    uniq = len(np.unique(q.reshape(-1, 3), axis=0))
    feats.append(uniq / 4096.0)

    vec = np.asarray(feats, dtype=np.float32)
    assert vec.shape == (40,) and np.isfinite(vec).all(), "特征维度或数值异常"
    return vec


def build_feature_table(items: list[tuple[str, str]], out_path: Path) -> None:
    """items: [(bvid, image_path), ...] -> CSV(bvid + f00..f39)。"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8-sig", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(["bvid", *FEATURE_NAMES])
        ok = 0
        for bvid, img in items:
            try:
                vec = extract_cover_features(img)
                w.writerow([bvid, *[round(float(x), 6) for x in vec]])
                ok += 1
            except Exception as exc:  # 单张损坏不应中断整批
                print(f"[WARN] 跳过 {bvid} ({img}): {exc}")
        print(f"写出 {ok}/{len(items)} 条 40 维封面特征 -> {out_path}")


def _load_items(input_path: Path) -> list[tuple[str, str]]:
    if input_path.suffix.lower() in (".csv", ".tsv"):
        delim = "\t" if input_path.suffix.lower() == ".tsv" else ","
        with input_path.open(encoding="utf-8-sig", newline="") as fp:
            rows = list(csv.DictReader(fp, delimiter=delim))
        col_bvid = next((c for c in ("bvid", "id", "sample_id") if c in rows[0]), None)
        col_path = next((c for c in ("cover_path", "image_path", "path", "cover") if c in rows[0]), None)
        if col_bvid is None or col_path is None:
            raise SystemExit("CSV 需含 bvid 与 cover_path 两列")
        return [(r[col_bvid], r[col_path]) for r in rows if r.get(col_path)]
    if input_path.is_dir():
        exts = ("*.jpg", "*.jpeg", "*.png", "*.webp", "*.bmp")
        return [(p.stem, str(p)) for ext in exts for p in sorted(input_path.glob(ext))]
    return [(input_path.stem, str(input_path))]


def self_test() -> None:
    rng = np.random.default_rng(20261231)
    # 合成一张「暗底黄字」与一张「亮底红字」封面，验证 40 维与方向性
    dark = np.zeros((90, 160, 3), dtype=np.uint8)
    dark[25:60, 30:130] = (230, 220, 40)  # 黄色大字（RGB）
    bright = np.full((90, 160, 3), 235, dtype=np.uint8)
    bright[:, :60] = (220, 60, 60)        # 左侧红色块（RGB）
    for label, arr in (("暗底黄字", dark), ("亮底红块", bright)):
        v = extract_cover_features(Image.fromarray(arr, mode="RGB"))
        d = dict(zip(FEATURE_NAMES, v))
        assert len(v) == 40 and np.isfinite(v).all()
        print(f"{label}: dim={len(v)} v_mean={d['v_mean']:.3f} s_mean={d['s_mean']:.3f} "
              f"edge={d['edge_density_full']:.3f} red={d['ratio_red']:.3f} "
              f"yellow={d['ratio_yellow']:.3f} warm={d['ratio_warm']:.3f} "
              f"colors={d['quantized_color_ratio']:.4f}")
    noise = rng.integers(0, 256, (90, 160, 3), dtype=np.uint8)
    assert len(extract_cover_features(Image.fromarray(noise, mode="RGB"))) == 40
    print("SELF-TEST PASS: 40 维特征提取器可用（合成图仅验证代码路径，不作为实验指标）")


def main() -> None:
    ap = argparse.ArgumentParser(description="提取 40 维封面视觉特征（PIL/numpy）")
    ap.add_argument("--input", help="图片目录、单图，或含 bvid,cover_path 的 CSV")
    ap.add_argument("--out", default="cover_features.csv", help="输出 CSV 路径")
    ap.add_argument("--self-test", action="store_true", help="用合成图验证代码路径")
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return
    if not args.input:
        ap.error("请提供 --input 或使用 --self-test")
    items = _load_items(Path(args.input))
    if not items:
        raise SystemExit("未找到图片文件")
    build_feature_table(items, Path(args.out))


if __name__ == "__main__":
    main()
