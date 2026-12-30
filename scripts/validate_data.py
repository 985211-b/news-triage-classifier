# -*- coding: utf-8 -*-
"""数据校验：行数、去重、标签、后验列隔离、稳定观察窗。"""
import argparse
import re
from pathlib import Path
import pandas as pd

REQUIRED = ['sample_id', 'platform', 'account_id', 'publish_time', 'text',
            'context_form', 'context_time_slot', 'account_tier',
            'account_history_median', 'topic_hotness', 'style', 'label']
LABELS = {'actionable', 'followup', 'noise'}
POST = ['y_propagation_ratio', 'y_likes', 'y_comments', 'y_shares',
        'y_favorites', 'y_completion_rate', 'likes', 'comments', 'shares',
        'favorites', 'completion_rate', 'view_count', 'views', 'reads']

def norm(s):
    return re.sub(r'\s+', '', str(s)).strip()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data/annotated.csv')
    ap.add_argument('--min-rows', type=int, default=900)
    ap.add_argument('--out', default='results/data_report.md')
    args = ap.parse_args()

    df = pd.read_csv(args.data, dtype={'sample_id': str, 'account_id': str})
    lines = ['# 数据校验报告', '']
    ok = True

    lines.append(f'- 总行数：{len(df)}（门槛 ≥ {args.min_rows}）')
    if len(df) < args.min_rows:
        lines.append('- ❌ 样本量未达标')
        ok = False
    else:
        lines.append('- ✅ 样本量达标')

    missing = [c for c in REQUIRED if c not in df.columns]
    lines.append(f'- 必需列缺失：{missing if missing else "无"}')
    if missing:
        ok = False

    dup_id = int(df['sample_id'].duplicated().sum()) if 'sample_id' in df else 0
    dup_text = int(df['text'].map(norm).duplicated().sum()) if 'text' in df else 0
    lines.append(f'- 重复 sample_id：{dup_id}；重复文本（归一化后）：{dup_text}')
    if dup_id or dup_text:
        lines.append('- ❌ 请先清洗去重再标注/评估')
        ok = False

    if 'label' in df:
        bad = sorted(set(df['label'].dropna()) - LABELS)
        lines.append(f'- 非法标签值：{bad if bad else "无"}')
        dist = df['label'].value_counts()
        lines.append('- 标签分布：\n\n| 标签 | 条数 |\n|---|---:|')
        lines += [f'| {k} | {int(v)} |' for k, v in dist.items()]
        if bad or df['label'].isna().any():
            ok = False

    present_post = [c for c in POST if c in df.columns]
    lines.append(f'- 检出的后验结果列（仅可作 y，严禁入模）：{present_post if present_post else "无"}')

    if 'stable_window' in df.columns and any(c in df for c in ('y_propagation_ratio', 'y_likes')):
        n = int((df['stable_window'] == 0).sum())
        lines.append(f'- 未满稳定观察窗需剔除传播标签的行：{n}')

    if 'publish_time' in df.columns:
        try:
            t = pd.to_datetime(df['publish_time'])
            lines.append(f'- 时间范围：{t.min().date()} ~ {t.max().date()}（用于时间切分）')
        except Exception as e:
            lines.append(f'- ⚠️ publish_time 解析失败：{e}')
            ok = False

    lines.append('')
    lines.append('**结论**：' + ('✅ 通过，可运行 evaluate.py' if ok else '❌ 未通过，请先修正上述问题'))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text('\n'.join(lines), encoding='utf-8')
    print('\n'.join(lines))
    if not ok:
        raise SystemExit(1)

if __name__ == '__main__':
    main()
