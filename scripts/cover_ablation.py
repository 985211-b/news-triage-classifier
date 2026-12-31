"""封面多模态特征融合与消融实验（严格防泄漏，沿用研究包有序嵌套分解口径）

输入：
  --data             labeled_data.csv（含 bvid/up_name/title/description/tag/pubdate/.../label）
  --cover-features   cover_features.py 生成的 CSV（bvid + 40 维视觉特征）
  --out              输出目录

防泄漏硬约束：
  1. X 白名单仅含预测时刻可得信息；play/danmaku/like/comment/favorite/heat_score/
     q25/q75/label 一列都不入模（q25/q75 参与标签构造，故亦排除）。
  2. TF-IDF、StandardScaler、PCA、阈值全部只在开发集拟合；锁死测试集只 transform / 评估一次。
  3. 按账号内时间前 70% 开发 / 后 30% 锁死测试；开发集 GroupKFold(5, 按 up_name) 调阈值。
  4. 模型结构沿用 MODEL_CARD：有序嵌套分解 h1(Y≥1) + h2(Y=2 | Y≥1)，
     阈值在 OOF decision_function 上按岗位代价矩阵 [[0,1,2],[1,0,1],[4,3,0]] 选定。

无真实封面特征时的行为：
  - 默认只跑不含封面的 A0/A1/A2 阶梯，并提示补 --cover-features；
  - --demo-synthetic 仅用于验证代码路径，输出目录强制带 _SYNTHETIC_DO_NOT_USE，
    任何合成指标严禁写入报告或答辩材料。
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=FutureWarning)
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from scipy import sparse
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler

COST = np.array([[0, 1, 2], [1, 0, 1], [4, 3, 0]], dtype=float)  # 报告岗位误判代价
LABELS = [0, 1, 2]
FORBIDDEN = {
    "play", "danmaku", "like", "comment", "favorite", "crawl_time", "age_days",
    "heat_score", "heat_score_equal_weight", "label", "label_equal_weight",
    "q25", "q75", "score", "y", "y_propagation_ratio", "y_likes",
}
from cover_features import FEATURE_NAMES  # 40 维特征名


# ------------------------------------------------------------------ 数据准备
def load_data(data_path: Path) -> pd.DataFrame:
    df = pd.read_csv(data_path, dtype={"bvid": str})
    df["pubdate"] = pd.to_numeric(df["pubdate"], errors="coerce")
    df["pub_date"] = pd.to_datetime(df["pub_date"], errors="coerce")
    df = df.dropna(subset=["label", "pubdate", "up_name"]).copy()
    df["label"] = df["label"].astype(int)
    return df


def split_temporal(df: pd.DataFrame, split_file: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """默认账号内时间前 70% 开发 / 后 30% 锁死测试；也可传锁死测试 bvid 清单。"""
    if split_file is not None:
        locked = set(pd.read_csv(split_file, dtype=str)["bvid"].astype(str))
        test = df[df["bvid"].isin(locked)].reset_index(drop=True)
        dev = df[~df["bvid"].isin(locked)].reset_index(drop=True)
        return dev, test
    idx_dev, idx_test = [], []
    for _, g in df.groupby("up_name", sort=False):
        g = g.sort_values("pubdate")
        cut = max(1, int(round(len(g) * 0.70)))
        idx_dev.extend(g.index[:cut].tolist())
        idx_test.extend(g.index[cut:].tolist())
    return df.loc[idx_dev].reset_index(drop=True), df.loc[idx_test].reset_index(drop=True)


def build_context(df: pd.DataFrame, fit: pd.DataFrame | None = None) -> np.ndarray:
    """发布前可得上下文特征：账号历史中位数、时长、时段、标题结构与题材。"""
    d = df.copy()
    ts = pd.to_datetime(d["pubdate"], unit="s", utc=True).dt.tz_convert("Asia/Shanghai")
    hour = ts.dt.hour.to_numpy()
    dow = ts.dt.day_of_week.to_numpy()
    title = d["title"].fillna("").astype(str)
    dur = pd.to_numeric(d["duration"], errors="coerce")
    if dur.isna().any():  # "8:36" 形式解析为秒
        parts = d["duration"].fillna("0:0").astype(str).str.split(":", expand=True)
        h = pd.to_numeric(parts.get(0), errors="coerce").fillna(0)
        m = pd.to_numeric(parts.get(1), errors="coerce").fillna(0)
        dur = dur.fillna(h * 3600 + m * 60)
    X = np.column_stack([
        np.log1p(pd.to_numeric(d["up_median_like"], errors="coerce").fillna(0).to_numpy()),
        np.log1p(pd.to_numeric(d["up_median_comment"], errors="coerce").fillna(0).to_numpy()),
        np.log1p(pd.to_numeric(d["up_median_favorite"], errors="coerce").fillna(0).to_numpy()),
        np.log1p(dur.to_numpy()),
        np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24),
        np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7),
        title.str.len().to_numpy(),
        title.str.count(r"\d").to_numpy(),
        title.str.count(r"[？?！!]").to_numpy(),
        title.str.count(r"最|第一|重磅|全球|必须|彻底|真相|风暴|暴击").to_numpy(),
    ])
    # 题材 one-hot，仅在开发集拟合类别
    if fit is None:
        enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        typ = enc.fit_transform(d[["typename"]].fillna("未知"))
    else:
        enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        enc.fit(fit[["typename"]].fillna("未知"))
        typ = enc.transform(d[["typename"]].fillna("未知"))
    return np.hstack([X, typ]).astype(np.float32)


def build_text(df: pd.DataFrame, vec: TfidfVectorizer | None = None, full: bool = False):
    field = (df["title"].fillna("") + " " + df["description"].fillna("") + " " + df["tag"].fillna("")) if full else df["title"].fillna("")
    if vec is None:
        vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), min_df=2, max_features=3000, sublinear_tf=True)
        return vec.fit_transform(field), vec
    return vec.transform(field), vec


def load_cover(cover_path: Path | None, dev: pd.DataFrame, test: pd.DataFrame, synthetic: bool, seed: int):
    """返回 (dev_pca10, test_pca10, meta)。无真实文件时返回 None。"""
    if cover_path is None and not synthetic:
        return None
    if cover_path is not None:
        cv = pd.read_csv(cover_path, dtype={"bvid": str})
        missing = [c for c in FEATURE_NAMES if c not in cv.columns]
        if missing:
            raise SystemExit(f"cover_features.csv 缺少列: {missing[:6]} ... 共 {len(missing)} 列")
        cv = cv.drop_duplicates("bvid").set_index("bvid")
        cols = list(FEATURE_NAMES)
        dev40 = cv.reindex(dev["bvid"])[cols].to_numpy(dtype=np.float32)
        test40 = cv.reindex(test["bvid"])[cols].to_numpy(dtype=np.float32)
        if np.isnan(dev40).any() or np.isnan(test40).any():
            raise SystemExit("封面特征缺失：请为开发与测试集中每个 bvid 提取 40 维特征")
        source = f"真实封面特征 {cover_path.name}（40 维 → 开发集标准化 + PCA10）"
    else:
        rng = np.random.default_rng(seed)

        def synth(ids):
            # 按 bvid 哈希确定随机种子，保证同 bvid 稳定复现，仅测代码路径
            keys = np.array([int(hashlib.md5(str(x).encode()).hexdigest()[:8], 16) % (2**31) for x in ids])
            out = np.empty((len(keys), 40), dtype=np.float32)
            for i, k in enumerate(keys):
                np.random.seed(k)
                out[i] = np.random.beta(2, 5, 40)
            return out

        dev40, test40 = synth(dev["bvid"]), synth(test["bvid"])
        source = "【合成占位特征 · 严禁用于报告/答辩】仅验证代码路径"
    scaler = StandardScaler().fit(dev40)
    pca = PCA(n_components=10, random_state=seed).fit(scaler.transform(dev40))
    return pca.transform(scaler.transform(dev40)), pca.transform(scaler.transform(test40)), source


# ------------------------------------------------------------------ 有序嵌套模型
class NestedOrdinal:
    """h1: Y≥1 vs Y=0；h2: 在 Y≥1 上判 Y=2 vs Y=1。"""

    def __init__(self, C: float = 1.0):
        self.h1 = LogisticRegression(C=C, solver="liblinear", max_iter=500)
        self.h2 = LogisticRegression(C=C, solver="liblinear", max_iter=500)
        self.t1, self.t2 = 0.0, 0.0

    def fit(self, X, y):
        self.h1.fit(X, (y >= 1).astype(int))
        m = y >= 1
        self.h2.fit(X[m], (y[m] == 2).astype(int))
        return self

    def scores(self, X):
        return self.h1.decision_function(X), self.h2.decision_function(X)

    def predict(self, X, t1: float | None = None, t2: float | None = None):
        s1, s2 = self.scores(X)
        t1 = self.t1 if t1 is None else t1
        t2 = self.t2 if t2 is None else t2
        pred = np.zeros(len(s1), dtype=int)
        pos = s1 >= t1
        pred[pos] = 1 + (s2[pos] >= t2).astype(int)
        return pred


def expected_cost(y_true, y_pred) -> float:
    return float(np.mean([COST[t, p] for t, p in zip(y_true, y_pred)]))


def select_thresholds(dev_X, y, groups, seed: int):
    """只在开发集 5 折 OOF 上按岗位代价选 t1/t2。"""
    gkf = GroupKFold(n_splits=5)
    oof_s1 = np.zeros(len(y))
    oof_s2 = np.zeros(len(y))
    for tr, va in gkf.split(dev_X, y, groups):
        m = NestedOrdinal().fit(dev_X[tr], y[tr])
        oof_s1[va], oof_s2[va] = m.scores(dev_X[va])
    grid = list(itertools.product(np.linspace(-1.5, 1.5, 31), np.linspace(-1.5, 1.5, 31)))
    def cost(t1, t2):
        pred = np.where(oof_s1 >= t1, 1 + (oof_s2 >= t2).astype(int), 0)
        return float(COST[y, pred].mean())
    best = min(grid, key=lambda th: cost(*th))
    return best, oof_s1, oof_s2


def _apply(t1: float, t2: float, s1: np.ndarray, s2: np.ndarray) -> np.ndarray:
    pred = np.zeros(len(s1), dtype=int)
    pos = s1 >= t1
    pred[pos] = 1 + (s2[pos] >= t2).astype(int)
    return pred


def cv5_macro_f1(X, y, groups) -> tuple[float, float]:
    scores = []
    for tr, va in GroupKFold(n_splits=5).split(X, y, groups):
        m = NestedOrdinal().fit(X[tr], y[tr])
        p = m.predict(X[va])
        scores.append(precision_recall_fscore_support(y[va], p, labels=LABELS, average="macro", zero_division=0)[2])
    return float(np.mean(scores)), float(np.std(scores))


def evaluate(name: str, y_true, y_pred, cv: tuple[float, float] | None, note: str = "") -> dict:
    p, r, f1, sup = precision_recall_fscore_support(y_true, y_pred, labels=LABELS, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=LABELS)
    return {
        "阶梯": name, "Accuracy": (y_true == y_pred).mean(),
        "Macro-F1": f1.mean(), "Kappa": cohen_kappa_score(y_true, y_pred),
        "Spearman": 0.0 if np.std(y_pred) == 0 else spearmanr(y_true, y_pred).statistic,
        "CV5_MacroF1": cv[0] if cv else None, "CV5_std": cv[1] if cv else None,
        "期望代价": expected_cost(y_true, y_pred),
        "混淆矩阵": cm.tolist(),
        "分类明细": {LABELS[i]: {"P": p[i], "P分子分母": f"{int(round(p[i]*sup[i]))}/{int((y_pred==LABELS[i]).sum())}",
                              "R": r[i], "R分子分母": f"{int(round(r[i]*sup[i]))}/{int(sup[i])}", "F1": f1[i]} for i in range(3)},
        "备注": note,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="封面多模态特征融合与消融（防泄漏）")
    ap.add_argument("--data", default="group-deliverables/选题潜力初筛研究包/labeled_data.csv")
    ap.add_argument("--cover-features", help="cover_features.py 输出的 40 维 CSV")
    ap.add_argument("--split-file", help="可选：锁死测试集 bvid 清单 CSV，与报告 SHA256 锁定集对齐")
    ap.add_argument("--out", default="results/cover_ablation")
    ap.add_argument("--demo-synthetic", action="store_true", help="仅合成占位特征跑通代码路径")
    ap.add_argument("--seed", type=int, default=20261231)
    args = ap.parse_args()

    out = Path(args.out)
    if args.demo_synthetic and "_SYNTHETIC_DO_NOT_USE" not in out.name:
        out = out.parent / (out.name + "_SYNTHETIC_DO_NOT_USE")
    out.mkdir(parents=True, exist_ok=True)

    df = load_data(Path(args.data))
    dev, test = split_temporal(df, Path(args.split_file) if args.split_file else None)
    if len(df) != 1326:
        print(f"[口径提醒] 当前数据 {len(df)} 条，报告正文口径为 1326 条有效打标 / 924 开发 / 402 锁死测试；"
              "本输出仅对应当前输入数据，不得直接替换报告 L1~L4 指标。")
    y_dev, y_test = dev["label"].to_numpy(), test["label"].to_numpy()
    groups_dev = dev["up_name"].to_numpy()

    print(f"样本：总 {len(df)} | 开发 {len(dev)} | 锁死测试 {len(test)}")
    print("X 白名单：发布前账号历史中位数/时长/时段/星期/标题结构/题材 + 标题或全文 TF-IDF + 封面 PCA10")
    print("已排除发布后列：", ", ".join(sorted(FORBIDDEN & set(df.columns))))

    ctx_dev = build_context(dev)
    ctx_test = build_context(test, fit=dev)
    ctx_scaler = StandardScaler().fit(ctx_dev)  # 仅在开发集拟合，保证 decision_function 尺度稳定
    ctx_dev = ctx_scaler.transform(ctx_dev).astype(np.float32)
    ctx_test = ctx_scaler.transform(ctx_test).astype(np.float32)
    title_dev, vec_t = build_text(dev, full=False)
    title_test, _ = build_text(test, vec_t, full=False)
    full_dev, vec_f = build_text(dev, full=True)
    full_test, _ = build_text(test, vec_f, full=True)
    cover = load_cover(Path(args.cover_features) if args.cover_features else None, dev, test, args.demo_synthetic, args.seed)

    csr_ctx_dev, csr_ctx_test = sparse.csr_matrix(ctx_dev), sparse.csr_matrix(ctx_test)
    blocks = {
        "A0_仅上下文": (csr_ctx_dev, csr_ctx_test),
        "A1_上下文+标题": (sparse.hstack([csr_ctx_dev, title_dev]).tocsr(),
                          sparse.hstack([csr_ctx_test, title_test]).tocsr()),
        "A2_上下文+全文": (sparse.hstack([csr_ctx_dev, full_dev]).tocsr(),
                          sparse.hstack([csr_ctx_test, full_test]).tocsr()),
    }
    if cover is not None:
        c_dev, c_test, cover_source = cover
        sc_dev, sc_test = sparse.csr_matrix(c_dev), sparse.csr_matrix(c_test)
        blocks.update({
            "A3_上下文+标题+封面PCA10": (sparse.hstack([csr_ctx_dev, title_dev, sc_dev]).tocsr(),
                                          sparse.hstack([csr_ctx_test, title_test, sc_test]).tocsr()),
            "A4_上下文+全文+封面PCA10": (sparse.hstack([csr_ctx_dev, full_dev, sc_dev]).tocsr(),
                                          sparse.hstack([csr_ctx_test, full_test, sc_test]).tocsr()),
            "A5_仅封面PCA10": (sc_dev, sc_test),
            "A6_上下文+封面PCA10": (sparse.hstack([csr_ctx_dev, sc_dev]).tocsr(),
                                   sparse.hstack([csr_ctx_test, sc_test]).tocsr()),
        })
        print("封面来源：", cover_source)
    else:
        print("未提供 --cover-features：跳过封面相关阶梯；补图后运行 cover_features.py 再重跑本脚本。")

    results = []
    for name, (Xd, Xt) in blocks.items():
        (t1, t2), s1_oof, s2_oof = select_thresholds(Xd, y_dev, groups_dev, args.seed)
        model = NestedOrdinal().fit(Xd, y_dev)
        model.t1, model.t2 = t1, t2
        pred = model.predict(Xt)
        cv = cv5_macro_f1(Xd, y_dev, groups_dev)
        res = evaluate(name, y_test, pred, cv, f"t1={t1:.2f}, t2={t2:.2f}（开发集OOF按岗位代价选定）")
        results.append(res)
        print(f"{name:28s} Macro-F1={res['Macro-F1']:.4f} Acc={res['Accuracy']:.4f} "
              f"CV5={cv[0]:.3f}±{cv[1]:.3f} 代价={res['期望代价']:.4f} 阈值=({t1:.2f},{t2:.2f})")

    rows = [{k: v for k, v in r.items() if k not in ("混淆矩阵", "分类明细")} for r in results]
    pd.DataFrame(rows).to_csv(out / "ablation_metrics.csv", index=False, encoding="utf-8-sig")
    with (out / "confusion_matrices.csv").open("w", encoding="utf-8-sig", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(["阶梯", "真实\\预测", "低效(0)", "常规(1)", "爆款(2)"])
        for r in results:
            for i, lab in enumerate(["低效(0)", "常规(1)", "爆款(2)"]):
                w.writerow([r["阶梯"], lab, *r["混淆矩阵"][i]])
    with (out / "pr_by_class.csv").open("w", encoding="utf-8-sig", newline="") as fp:
        w = csv.writer(fp)
        w.writerow(["阶梯", "档位", "Precision", "P分子/分母", "Recall", "R分子/分母", "F1"])
        for r in results:
            for lab, d in r["分类明细"].items():
                w.writerow([r["阶梯"], lab, f"{d['P']:.3f}", d["P分子分母"],
                            f"{d['R']:.3f}", d["R分子分母"], f"{d['F1']:.3f}"])

    lines = ["# 封面多模态特征融合与消融结果", "",
             f"- 数据：`{args.data}`｜开发 {len(dev)} / 锁死测试 {len(test)}",
             "- 模型：有序嵌套分解 h1(Y≥1) + h2(Y=2|Y≥1)，中文字符 2–4 gram TF-IDF",
             "- 防泄漏：TF-IDF / StandardScaler / PCA(10) / 阈值均只在开发集拟合；发布后指标列不入模",
             f"- 封面来源：{cover[2] if cover else '未提供真实封面特征，仅跑了无封面阶梯'}", ""]
    if args.demo_synthetic:
        lines += ["> ⚠️ **本次使用合成占位视觉特征，仅验证代码路径，指标严禁写入报告或答辩材料。**", ""]
    lines += ["| 阶梯 | Accuracy | Macro-F1 | Kappa | Spearman | CV5 | 期望代价 | 阈值 |",
              "|---|---|---|---|---|---|---|---|"]
    for r in results:
        cv = f"{r['CV5_MacroF1']:.3f}±{r['CV5_std']:.3f}" if r["CV5_MacroF1"] is not None else "—"
        lines.append(f"| {r['阶梯']} | {r['Accuracy']:.3f} | {r['Macro-F1']:.3f} | {r['Kappa']:.3f} | "
                     f"{r['Spearman']:.3f} | {cv} | {r['期望代价']:.4f} | {r['备注']} |")
    (out / "ablation_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"结果已写入 {out.resolve()}")


if __name__ == "__main__":
    main()
