# MODEL CARD — 新闻线索分诊三档分类器

> 指标数值在 `data/annotated.csv` 就位后由 `scripts/evaluate.py` 自动填入「待填」处。

## 1. 模型用途与边界

| 项 | 内容 |
|----|------|
| 用途 | 对评论/留言做新闻线索初筛，给编辑提供优先级建议 |
| 不是 | 不替代编辑拍板；不做事实核查；不判断真伪 |
| 输入 | 预测时刻可得的文本 + 上下文（见 DATA_CARD 白名单） |
| 输出 | 三分类 + 置信度；建议阈值见下方 |

## 2. 三档阶梯对照

| 档位 | 特征 | 算法 | 说明 |
|------|------|------|------|
| ① 最笨基线 | 无 | DummyClassifier(`most_frequent`) | 全预测多数类，作为地板 |
| ② 仅上下文基线 | `account_tier`、`account_history_median`、`context_time_slot`、`context_form`、`topic_hotness` | OneHot + StandardScaler + LogisticRegression | 不使用正文文字，检验「只靠账号/时段能否分」 |
| ③ 上下文 + 文本（自研） | ② + `text` TF-IDF（词 1–2 gram + 字 3–5 gram） | LogisticRegression(`class_weight=balanced`) | 相对②的真实增量由 evaluate.py 给出 ΔMacro-F1 |
| ④ 通用模型对照 | 由小组外部产出 | 待填（通用模型名称与调用方式） | 与③在同一锁死测试集上并列汇报 |

## 3. 核心指标（测试集）

| 档位 | Precision（macro） | Recall（macro） | Macro-F1 | 相对①变化 | 相对②变化 |
|------|--------------------|-----------------|----------|-----------|-----------|
| ① | 待填 | 待填 | 待填 | — | — |
| ② | 待填 | 待填 | 待填 | 待填 | — |
| ③ | 待填 | 待填 | 待填 | 待填 | 待填 |
| ④ | 待填 | 待填 | 待填 | 待填 | 待填 |

混淆矩阵（含具体条数）见 `results/confusion_matrices.csv`，各项指标的分子分母见 `results/metrics.md`。

## 4. 阈值选取与岗位误判代价

| 误判类型 | 岗位代价 | 阈值倾向 |
|----------|----------|----------|
| 漏报（actionable → noise） | 高：错过有价值新闻线索，直接影响选题 | 提高 actionable 的召回，宁可多转人工复核 |
| 误报（noise → actionable） | 中：消耗编辑核查工时 | 通过置信度阈值二次过滤 |

**选取依据（待填）**：在 `results/threshold_sweep.csv` 上按「漏报代价 = 3 × 误报代价」选取使综合代价最低的阈值，并写明选中的具体数值。

## 5. 分组公平性审计

按账号体量（small/medium/large）、议题热度（hot/non_hot）、表达风格四个维度对比 FPR / FNR，结果见 `results/group_audit.csv`。若某子群体漏报率显著高于整体，须在报告中写明原因与是否上线限制。

## 6. 人工兜底底线

- 涉及未成年人、人身伤害、公共安全、突发事件的线索，一律不自动判为 `noise`；
- 模型置信度低于阈值的样本全部进人工复核队列；
- 所有最终选题决定由编辑签字确认。
