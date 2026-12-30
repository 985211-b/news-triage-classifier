# 新闻线索分诊分类器（3 人组课程项目）

**任务类型**：线索分诊 —— 一行 = 1 条评论/留言，判断其能否发展成有价值的新闻报道。
**样本门槛**：清洗去重后 ≥ 900 条（3 人组）。

## 目录结构

```
news-triage-classifier/
├── README.md                  # 本文件（含一键复现命令）
├── DATA_CARD.md               # 数据来源、字段、切分、防泄漏说明
├── MODEL_CARD.md              # 三档模型、指标、适用范围与底线
├── LABEL_GUIDE.md             # 标注规范与三类判定标准
├── data/
│   ├── raw/                   # 原始采集文件（脱敏后存放）
│   └── annotated.csv          # 清洗去重后的标注总表（≥900 行）
├── scripts/
│   ├── validate_data.py       # 数据校验：行数/去重/禁止特征/观察窗
│   ├── evaluate.py            # 一键复现：三档对照+混淆矩阵+审计+错例
│   └── blind_test.py          # 生成 20 条匿名盲测样本与配对表
└── results/                   # 脚本自动产出的指标与凭证模板
```

## 一条复现命令

```bash
py -3.12 scripts/evaluate.py --data data/annotated.csv --out results
```

在 `data/annotated.csv` 就位后运行，会复算出报告里的全部核心指标：三档对照的 Precision / Recall / Macro-F1、各组混淆矩阵（含具体条数）、分组误差审计（FPR/FNR）、以及 20 条典型错例清单。

如需与通用模型并列对比，先由小组获得通用模型在锁死测试集上的预测 `results/generic_pred.csv`（列 `sample_id,pred`），再执行：

```bash
py -3.12 scripts/evaluate.py --data data/annotated.csv --out results --generic-pred results/generic_pred.csv
```

## 硬边界（写死在代码里）

- **X 白名单**：预测时刻已拿得到的信息才能入模；点赞、评论、转发、收藏、完播率、阅读量等发布后结果只能用于构造 y，脚本检测到这些列参与特征会直接报错退出。
- **防泄漏切分**：默认按 `publish_time` 时间切分（前 70% 训练 / 后 30% 锁死测试）；开发调试用 `GroupKFold` 按 `account_id` 分组交叉验证。锁死测试集不得用于调参或改提示词。
- **观察窗**：传播类标签只采用已满稳定观察窗的内容，未满窗口的行在 `validate_data.py` 中标记剔除。
- **相对倍率**：传播表现打标使用「相对同账号此前历史中位数的倍率」，不使用绝对值跨平台比较。

## 分工与协作留痕（3 人组）

| 成员 | 建议承担 | 必须留痕 |
|------|----------|----------|
| A | 采集 + 标注规范 + DATA_CARD | ≥1 个关联真实 Issue 的 PR |
| B | 建模 + 三档对照 + MODEL_CARD | ≥1 个关联真实 Issue 的 PR |
| C | 分组审计 + 20 条错例 + 盲测凭证 | ≥1 个关联真实 Issue 的 PR |

互审：每人至少对另外一人的 PR 提出 1 条围绕**数据质量 / 切分 / 指标 / 公平性**的实质意见。代码版本统一走 GitHub，不通过微信群传。

## 必须由人完成、不可代生成的部分

原始数据的人工标注、20 条错例的错因归类、20 条纯人工 vs 模型辅助盲测的打分与**带时间戳的原始凭证**（Excel/表单截图或手写拍照），均须由本组成员真实完成，禁止事后补编。
