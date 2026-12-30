# -*- coding: utf-8 -*-
"""新闻线索分诊一键评估：防泄漏三档对照 + 混淆矩阵 + P/R/Macro-F1 + 分组审计 + 错例导出。

用法：
    py -3.12 scripts/evaluate.py --data data/annotated.csv --out results
    py -3.12 scripts/evaluate.py --data data/annotated.csv --out results --generic-pred results/generic_pred.csv
"""
import argparse
import json
import warnings
from pathlib import Path

warnings.filterwarnings('ignore', category=FutureWarning)
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

LABELS = ['actionable', 'followup', 'noise']
CONTEXT_CAT = ['context_form', 'context_time_slot', 'account_tier', 'topic_hotness']
CONTEXT_NUM = ['account_history_median']
ALLOWED_X = CONTEXT_CAT + CONTEXT_NUM + ['text']
FORBIDDEN_X = {
    'y_propagation_ratio', 'y_likes', 'y_comments', 'y_shares', 'y_favorites',
    'y_completion_rate', 'likes', 'comments', 'shares', 'favorites',
    'completion_rate', 'view_count', 'views', 'reads', 'play_count',
    'collect_count', 'retweet_count', 'reply_count', 'engagement',
}
COST_FN = 3   # 漏报一条 actionable 的岗位代价
COST_FP = 1   # 误报一条非 actionable 的岗位代价


class PickText(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X['text'].fillna('').astype(str).values


def guard_leakage(df):
    """硬边界：确认特征白名单不含任何发布后结果列。"""
    assert not (FORBIDDEN_X & set(ALLOWED_X)), '白名单与禁止列冲突'
    present = sorted(FORBIDDEN_X & set(df.columns))
    print('[防泄漏] 后验列已强制排除出 X：', present if present else '（数据中无）')
    cols = [c for c in ALLOWED_X if c in df.columns]
    X = df[cols].copy()
    assert not (FORBIDDEN_X & set(X.columns)), '检测到禁止列进入 X，终止'
    return X


def ctx_pipe():
    return ColumnTransformer([
        ('cat', OneHotEncoder(handle_unknown='ignore'), CONTEXT_CAT),
        ('num', StandardScaler(), CONTEXT_NUM),
    ], remainder='drop')


def make_model(level):
    assert level in ('dummy', 'context', 'full')
    if level == 'dummy':
        return DummyClassifier(strategy='most_frequent')
    if level == 'context':
        return Pipeline([
            ('ctx', ctx_pipe()),
            ('clf', LogisticRegression(max_iter=1000, class_weight='balanced')),
        ])
    text_pipe = Pipeline([
        ('pick', PickText()),
        ('tfidf', FeatureUnion([
            ('word', TfidfVectorizer(analyzer='word', ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
            ('char', TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), min_df=3,
                                     max_features=20000, sublinear_tf=True)),
        ], transformer_weights={'word': 1.0, 'char': 0.5})),
    ])
    return Pipeline([
        ('feats', FeatureUnion([('ctx', ctx_pipe()), ('txt', text_pipe)])),
        ('clf', LogisticRegression(max_iter=2000, C=2.0, class_weight='balanced')),
    ])


def prf_detail(y_true, y_pred):
    """返回每类 Precision/Recall/F1 及分子分母，外加 macro 与 accuracy。"""
    p, r, f1, s = precision_recall_fscore_support(
        y_true, y_pred, labels=LABELS, average=None, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=LABELS)
    rows = {}
    for i, lab in enumerate(LABELS):
        tp = int(cm[i, i])
        fp = int(cm[:, i].sum() - tp)
        fn = int(cm[i, :].sum() - tp)
        rows[lab] = {
            'support': int(s[i]),
            'precision': float(p[i]), 'p_frac': f'{tp}/{tp + fp}',
            'recall': float(r[i]), 'r_frac': f'{tp}/{tp + fn}',
            'f1': float(f1[i]),
        }
    return {
        'per_class': rows,
        'macro_precision': float(p.mean()),
        'macro_recall': float(r.mean()),
        'macro_f1': float(f1.mean()),
        'accuracy': float(accuracy_score(y_true, y_pred)),
        'confusion_matrix': cm.tolist(),
    }


def evaluate_probs(y_true, y_pred, probs=None):
    m = prf_detail(y_true, y_pred)
    if probs is not None and 'actionable' in LABELS:
        idx = LABELS.index('actionable')
        p_act = probs[:, idx]
        y_act = (np.asarray(y_true) == 'actionable')
        yhat_act = (np.asarray(y_pred) == 'actionable')
        m['actionable_fn'] = int((y_act & ~yhat_act).sum())
        m['actionable_fp'] = int((~y_act & yhat_act).sum())
        m['actionable_cost'] = COST_FN * m['actionable_fn'] + COST_FP * m['actionable_fp']
        m['actionable_prob'] = p_act.tolist()
    return m


def threshold_sweep(y_true, probs):
    """在开发集 OOF 概率上选阈值，禁止对锁死测试集调参。"""
    idx = LABELS.index('actionable')
    y_act = (np.asarray(y_true) == 'actionable')
    rows = []
    for th in np.arange(0.05, 0.96, 0.05):
        pred = np.where(probs[:, idx] >= th, 'actionable', 'followup')
        fp = int((~y_act & (pred == 'actionable')).sum())
        fn = int((y_act & (pred != 'actionable')).sum())
        rows.append({'threshold': round(float(th), 2), 'FP': fp, 'FN': fn,
                     'cost': COST_FN * fn + COST_FP * fp})
    best = min(rows, key=lambda r: r['cost'])
    return pd.DataFrame(rows), best


def group_audit(df, y_true, y_pred, dims=('account_tier', 'topic_hotness', 'style', 'context_form')):
    rows = []
    y_act = (np.asarray(y_true) == 'actionable')
    p_act = (np.asarray(y_pred) == 'actionable')
    for dim in dims:
        if dim not in df.columns:
            continue
        for val, sub in df.groupby(dim, dropna=False):
            mask = sub.index
            pos = y_act[mask]
            neg = ~pos
            fn = int((pos & ~p_act[mask]).sum())
            tn = int((neg & ~p_act[mask]).sum())
            fp = int((neg & p_act[mask]).sum())
            tp = int((pos & p_act[mask]).sum())
            rows.append({
                'dimension': dim, 'group': str(val), 'n': len(sub),
                'FNR_actionable': round(fn / (fn + tp), 4) if (fn + tp) else None,
                'FPR_actionable': round(fp / (fp + tn), 4) if (fp + tn) else None,
                'FN': fn, 'FP': fp, 'TP': tp, 'TN': tn,
            })
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data/annotated.csv')
    ap.add_argument('--out', default='results')
    ap.add_argument('--generic-pred', default=None, help='通用模型在锁死测试集上的预测 CSV: sample_id,pred')
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.data, dtype={'sample_id': str, 'account_id': str})
    X = guard_leakage(df)
    y = df['label'].astype(str).values

    # 时间切分：前 70% 训练 / 后 30% 锁死测试
    order = pd.to_datetime(df['publish_time']).argsort().values
    n_train = int(len(df) * 0.7)
    tr_idx, te_idx = order[:n_train], order[n_train:]
    X_tr, X_te = X.iloc[tr_idx].reset_index(drop=True), X.iloc[te_idx].reset_index(drop=True)
    y_tr, y_te = y[tr_idx], y[te_idx]
    df_te = df.iloc[te_idx].reset_index(drop=True)

    pd.DataFrame({'sample_id': df_te['sample_id'], 'publish_time': df_te['publish_time'],
                  'label': y_te}).to_csv(out / 'test_locked_ids.csv', index=False, encoding='utf-8-sig')
    print(f'[切分] 开发训练 {len(tr_idx)} 条 / 锁死测试 {len(te_idx)} 条（按时间）')

    # 开发集 5 折 GroupKFold by account_id，产出 OOF 用于选阈值
    gkf = GroupKFold(n_splits=5)
    groups = df.iloc[tr_idx]['account_id'].astype(str).values
    oof_pred = np.empty(len(tr_idx), dtype=object)
    oof_prob = np.zeros((len(tr_idx), len(LABELS)))
    fold_scores = []
    for fold, (a, b) in enumerate(gkf.split(X_tr, y_tr, groups), 1):
        m = make_model('full')
        m.fit(X_tr.iloc[a], y_tr[a])
        oof_pred[b] = m.predict(X_tr.iloc[b])
        if hasattr(m, 'predict_proba'):
            probs = m.predict_proba(X_tr.iloc[b])
            classes = list(m.classes_)
            for j, lab in enumerate(LABELS):
                if lab in classes:
                    oof_prob[b, j] = probs[:, classes.index(lab)]
        fold_scores.append(prf_detail(y_tr[b], oof_pred[b])['macro_f1'])
        print(f'  [GroupKFold {fold}/5] Macro-F1={fold_scores[-1]:.4f}')

    sweep, best = threshold_sweep(y_tr, oof_prob)
    sweep.to_csv(out / 'threshold_sweep.csv', index=False, encoding='utf-8-sig')
    threshold = best['threshold']
    print(f'[阈值] 开发集 OOF 选定 actionable 阈值={threshold}（代价={best["cost"]}）')

    # 三档在锁死测试集上的最终评估
    metrics = {'split': 'time_70_30', 'n_train': len(tr_idx), 'n_test': len(te_idx),
               'groupkf_dev_macro_f1': f'{np.mean(fold_scores):.4f} ± {np.std(fold_scores):.4f}',
               'threshold_actionable': threshold, 'cost_fn': COST_FN, 'cost_fp': COST_FP,
               'models': {}}
    cm_rows = []
    preds_full = None
    probs_full = None

    for level in ('dummy', 'context', 'full'):
        m = make_model(level)
        m.fit(X_tr, y_tr)
        pred = m.predict(X_te)
        prob = m.predict_proba(X_te) if hasattr(m, 'predict_proba') else None
        if prob is not None:
            classes = list(m.classes_)
            aligned = np.zeros((len(pred), len(LABELS)))
            for j, lab in enumerate(LABELS):
                if lab in classes:
                    aligned[:, j] = prob[:, classes.index(lab)]
            prob = aligned
        res = evaluate_probs(y_te, pred, prob)
        metrics['models'][level] = res
        if level == 'full':
            preds_full, probs_full = pred, prob
        for i, rt in enumerate(LABELS):
            for j, pt in enumerate(LABELS):
                cm_rows.append({'model': level, 'true': rt, 'pred': pt, 'count': res['confusion_matrix'][i][j]})
        print(f'[测试集] {level:8s} Macro-F1={res["macro_f1"]:.4f} Acc={res["accuracy"]:.4f}')

    # 应用固定阈值到 full 模型，作为最终建议输出
    if probs_full is not None:
        pred_th = np.where(probs_full[:, LABELS.index('actionable')] >= threshold,
                           'actionable', preds_full)
        metrics['models']['full_thresholded'] = evaluate_probs(y_te, pred_th, probs_full)
    else:
        pred_th = preds_full

    # 通用模型并列对照（如提供）
    if args.generic_pred:
        gp = pd.read_csv(args.generic_pred, dtype={'sample_id': str})
        merged = df_te[['sample_id']].merge(gp, on='sample_id', how='inner')
        if len(merged) != len(df_te):
            raise SystemExit('通用模型预测与锁死测试集样本不匹配')
        res = evaluate_probs(y_te, merged['pred'].astype(str).values)
        metrics['models']['generic'] = res
        print(f'[测试集] generic  Macro-F1={res["macro_f1"]:.4f}')

    pd.DataFrame(cm_rows).to_csv(out / 'confusion_matrices.csv', index=False, encoding='utf-8-sig')
    group_audit(df_te, y_te, pred_th).to_csv(out / 'group_audit.csv', index=False, encoding='utf-8-sig')
    (out / 'metrics.json').write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding='utf-8')

    # 错例导出（FP + FN），供人工抽查 ≥20 条归类错因
    err = []
    for i, row in df_te.iterrows():
        yt, yp = y_te[i], pred_th[i]
        if yt == yp:
            continue
        kind = '漏报 FN' if (yt == 'actionable' and yp != 'actionable') else (
            '误报 FP' if (yt != 'actionable' and yp == 'actionable') else '类间混淆')
        err.append({'sample_id': row['sample_id'], 'error_type': kind, 'true': yt, 'pred': yp,
                    'confidence_actionable': round(float(probs_full[i, 0]), 4) if probs_full is not None else None,
                    'account_tier': row.get('account_tier', ''), 'topic_hotness': row.get('topic_hotness', ''),
                    'style': row.get('style', ''), 'text': str(row['text'])[:200],
                    '错因归类（人工填）': '', '备注（人工填）': ''})
    err_df = pd.DataFrame(err)
    err_df.to_csv(out / 'error_cases.csv', index=False, encoding='utf-8-sig')
    print(f'[错例] 共 {len(err_df)} 条已导出至 error_cases.csv（请人工抽查 ≥20 条归类错因）')

    # 生成人类可读报告
    md = ['# 评估指标（自动复算）', '',
          f"- 切分：{metrics['split']}，训练 {len(tr_idx)} / 锁死测试 {len(te_idx)}",
          f"- 开发集 5 折 GroupKFold Macro-F1：{metrics['groupkf_dev_macro_f1']}",
          f"- actionable 阈值（开发集 OOF 定）：{threshold}，代价函数 = {COST_FN}×FN + {COST_FP}×FP", '',
          '## 三档并列对照（锁死测试集）', '',
          '| 档位 | Accuracy | Macro-P | Macro-R | Macro-F1 | actionable P (分子/分母) | actionable R (分子/分母) | FN | FP |',
          '|------|----------|---------|---------|----------|--------------------------|--------------------------|----|----|']
    for name, r in metrics['models'].items():
        a = r['per_class']['actionable']
        md.append(f"| {name} | {r['accuracy']:.4f} | {r['macro_precision']:.4f} | {r['macro_recall']:.4f} | "
                  f"{r['macro_f1']:.4f} | {a['precision']:.4f} ({a['p_frac']}) | {a['recall']:.4f} ({a['r_frac']}) | "
                  f"{r.get('actionable_fn', '-')} | {r.get('actionable_fp', '-')} |")
    md += ['', '## 混淆矩阵（具体条数）', '']
    for level, r in metrics['models'].items():
        if level not in ('dummy', 'context', 'full', 'generic'):
            continue
        md += [f'**{level}**（行=真实，列=预测）', '',
               '| 真实\\预测 | ' + ' | '.join(LABELS) + ' |',
               '|---|---:|---:|---:|']
        for i, rt in enumerate(LABELS):
            md.append(f'| {rt} | ' + ' | '.join(str(r['confusion_matrix'][i][j]) for j in range(len(LABELS))) + ' |')
        md.append('')
    md += ['## 相对基线的真实变化', '']
    base = metrics['models']['dummy']['macro_f1']
    ctx = metrics['models']['context']['macro_f1']
    full = metrics['models']['full']['macro_f1']
    md += [f'- ③ 相对 ① 最笨基线：ΔMacro-F1 = {full - base:+.4f}',
           f'- ③ 相对 ② 仅上下文基线：ΔMacro-F1 = {full - ctx:+.4f}',
           f'- ② 相对 ①：ΔMacro-F1 = {ctx - base:+.4f}', '',
           '## 配套文件',
           '- `confusion_matrices.csv` — 各档混淆矩阵具体条数',
           '- `threshold_sweep.csv` — 开发集阈值扫描（含 FN/FP/代价）',
           '- `group_audit.csv` — 分组 FPR/FNR 公平性审计',
           '- `error_cases.csv` — 误报/漏报明细，供人工抽查 ≥20 条归类',
           '- `test_locked_ids.csv` — 锁死测试集 ID 清单（不得用于调参）', '']
    (out / 'metrics.md').write_text('\n'.join(md), encoding='utf-8')
    print('\n'.join(md[:12]))

if __name__ == '__main__':
    main()
