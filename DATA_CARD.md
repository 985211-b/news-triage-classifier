# DATA CARD — 新闻线索分诊数据

> 简明填实即可，完成后把「待填」替换为实际值。

## 1. 基本信息

| 项 | 内容 |
|----|------|
| 分析单元 | 1 行 = 1 条评论或留言 |
| 任务 | 三分类：actionable / followup / noise |
| 数据来源 | 待填（平台名称 + 采集方式 + 采集时间段） |
| 采集人 / 标注人 | 待填（3 人分工） |
| 清洗去重后条数 | 待填（≥ 900 条） |
| 标注一致性 | 待填（如：双人独立标注 N 条，Cohen's κ = ?） |

## 2. 字段表

| 列名 | 含义 | 类型 | 入模 |
|------|------|------|------|
| `sample_id` | 样本唯一编号 | str | 否（标识） |
| `platform` | 平台 | str | 否（分组） |
| `account_id` | 来源账号脱敏 ID | str | 否（分组切分） |
| `publish_time` | 采集/发布时间 ISO8601 | str | 否（时间切分） |
| `text` | 评论或留言正文 | str | **是（文本特征）** |
| `context_form` | 内容形式：text/image/video | str | **是（上下文）** |
| `context_time_slot` | 时段：morning/afternoon/evening/night | str | **是（上下文）** |
| `account_tier` | 账号体量：small/medium/large（此前历史） | str | **是（上下文）** |
| `account_history_median` | 该账号此前历史传播中位数（滚动计算） | float | **是（上下文）** |
| `topic_hotness` | 议题热度：hot/non_hot（预测时刻判定） | str | **是（上下文）** |
| `style` | 表达风格：statement/question/tipoff/emotional | str | 否（分组审计） |
| `label` | 人工标注标签 | str | 否（y） |
| `y_propagation_ratio` | 发布后传播量 ÷ 同账号此前历史中位数 | float | **严禁入模**（仅造标签/对照） |
| `y_likes` / `y_comments` / `y_shares` / `y_favorites` / `y_completion_rate` | 发布后结果指标 | float | **严禁入模** |

## 3. 防泄漏声明

- 所有 `y_*` 列与传播结果仅在标签构造和事后分析中使用，不进入任何特征管道。
- `account_history_median` 严格使用**预测时刻之前**的历史滚动计算，不含本条及之后的数据。
- 已满稳定观察窗才允许计算传播倍率；未满窗口的样本剔除（字段 `stable_window` 为 `0` 的行不计入传播标签样本）。
- 切分：时间切分（前 70% 开发训练 / 后 30% 锁死测试）；开发阶段用 `GroupKFold(account_id)` 5 折。锁死测试集只评估一次最终模型。

## 4. 采样偏差与未采集混杂因素（待人工补全）

| 偏差项 | 说明 |
|--------|------|
| 平台采样偏差 | 待填 |
| 未采到的混杂因素 | 待填（如：账号推荐机制、地域分布、发布时热点事件） |
| 编辑人工拍板底线 | 待填（哪些情形绝不自动决策） |
