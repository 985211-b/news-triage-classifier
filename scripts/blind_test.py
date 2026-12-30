# -*- coding: utf-8 -*-
"""生成 20 条匿名盲测表 + 密封金标准 + 模型建议。

操作流程（不可颠倒）：
1. 打印 blind_test_sheet.csv，遮住右侧「模型建议」及之后所有列；
2. 成员独立判断每条并填写「纯人工判断 / 耗时 / 打分时间戳」，保存为原始凭证（带时间戳截图或手写拍照）；
3. 展开右侧「模型建议」，逐条重判并填写「看建议后重判 / 耗时 / 打分时间戳」；
4. 对照 blind_test_key.csv 计算准确率与耗时变化，找出 ≥1 例盲信偏差或人工纠偏。
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from evaluate import ALLOWED_X, LABELS, guard_leakage, make_model

N_SAMPLES = 20
SEED = 42


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data/annotated.csv')
    ap.add_argument('--out', default='results')
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.data, dtype={'sample_id': str, 'account_id': str})
    locked = pd.read_csv(out / 'test_locked_ids.csv', dtype={'sample_id': str})
    sub = df[df['sample_id'].isin(locked['sample_id'])].copy()
    if len(sub) < N_SAMPLES:
        raise SystemExit(f'锁死测试集仅 {len(sub)} 条，不足 {N_SAMPLES} 条')

    # 分层抽样，固定种子保证可复现
    counts = sub['label'].value_counts(normalize=True) * N_SAMPLES
    n_each = {k: max(1, int(round(v))) for k, v in counts.items()}
    diff = N_SAMPLES - sum(n_each.values())
    for k in counts.index:
        if diff == 0:
            break
        n_each[k] += 1
        diff -= 1
    picked = []
    for lab, n in n_each.items():
        pool = sub[sub['label'] == lab]
        picked.append(pool.sample(min(n, len(pool)), random_state=SEED))
    sample = pd.concat(picked).sample(frac=1, random_state=SEED).head(N_SAMPLES).reset_index(drop=True)

    # 在训练切分上拟合 full 模型，给盲测样本出建议（不接触这些样本的真实标签）
    X = guard_leakage(df)
    order = pd.to_datetime(df['publish_time']).argsort().values
    n_train = int(len(df) * 0.7)
    tr_idx = order[:n_train]
    m = make_model('full')
    m.fit(X.iloc[tr_idx], df['label'].astype(str).values[tr_idx])
    prob = m.predict_proba(X.loc[sample.index])
    classes = list(m.classes_)
    act_idx = classes.index('actionable') if 'actionable' in classes else 0
    conf = prob[:, act_idx]
    pred = m.predict(X.loc[sample.index])

    ids = [f'BT-{i:02d}' for i in range(1, len(sample) + 1)]
    sheet = pd.DataFrame({
        '匿名编号': ids,
        '评论文本': sample['text'].astype(str).str[:200],
        '内容形式': sample.get('context_form', ''),
        '时段': sample.get('context_time_slot', ''),
        '账号体量': sample.get('account_tier', ''),
        '议题热度': sample.get('topic_hotness', ''),
        '纯人工判断（actionable/followup/noise）': '',
        '纯人工耗时（秒）': '',
        '纯人工打分时间戳（必填凭证）': '',
        '模型建议（先做完左列再看）': pred,
        '模型置信度(actionable)': np.round(conf, 4),
        '看建议后重判': '',
        '重判耗时（秒）': '',
        '重判打分时间戳（必填凭证）': '',
        '是否盲信偏差或人工纠偏': '',
        '纠偏说明（至少写 1 例）': '',
    })
    sheet.to_csv(out / 'blind_test_sheet.csv', index=False, encoding='utf-8-sig')

    key = pd.DataFrame({'匿名编号': ids, 'sample_id': sample['sample_id'],
                        '金标准（密封，勿在打分前打开）': sample['label'],
                        '模型建议': pred})
    key.to_csv(out / 'blind_test_key.csv', index=False, encoding='utf-8-sig')

    guide = ['# 20 条盲测操作与汇总', '',
             '1. 打开 `blind_test_sheet.csv`（勿打开 `blind_test_key.csv`）。',
             '2. **先遮住「模型建议」及之后所有列**，独立判断并填「纯人工判断 / 耗时 / 打分时间戳」。',
             '3. 保存带时间戳的原始凭证：Excel 编辑时间截图、在线表单提交时间截图或手写拍照，命名 `blind_test_evidence.*`。',
             '4. 展开模型建议，逐条重判并记录重判耗时与时间戳。',
             '5. 对照 `blind_test_key.csv` 填写下表：', '',
             '| 指标 | 纯人工独立 | 模型辅助重判 | 变化 |',
             '|---|---:|---:|---:|',
             '| 准确率（正确条数/20） | 待填 | 待填 | 待填 |',
             '| 总耗时（秒） | 待填 | 待填 | 待填 |',
             '| actionable 漏报条数 | 待填 | 待填 | 待填 |', '',
             '**盲信偏差 / 人工纠偏（至少 1 例，写匿名编号 + 经过）**：待填', '',
             '**结论**：模型建议是在帮编辑提速，还是在诱导盲信？待填', '']
    (out / 'blind_test_guide.md').write_text('\n'.join(guide), encoding='utf-8')
    print(f'已生成 {len(sheet)} 条匿名盲测表：{out / "blind_test_sheet.csv"}')
    print('金标准已密封至：', out / 'blind_test_key.csv')


if __name__ == '__main__':
    main()
