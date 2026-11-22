# 种子论文调研标准

给负责调研种子论文的 agent 使用。初始的 9 个方向按它调研；以后用户新增方向时，也按同一个标准执行。

## 1. 种子论文是做什么用的

种子论文是闸门（每个方向一个逻辑回归）的初始正例。闸门只看论文「标题 + 摘要」的向量，所以种子论文的**标题和摘要**要能代表这个方向的核心。第一天闸门只有种子论文可学，种子选得好不好，直接决定前几周兴趣卡片准不准。

## 2. 输入

- 方向的 `id`、`name`、`description`（来自 `user/<user_id>/profile.yaml`）
- 用户给的提示（可选）：一定要包含的论文、明确不要的论文或子方向
- 画像里的 `quality_preferences` 和 `negative_constraints`
- 其他方向已经确定的种子论文（用来避免重叠）

## 3. 好的种子论文

| 要求 | 说明 |
|---|---|
| 正中方向 | 论文的核心问题或方法就是 `description` 描述的内容；只是用到相关技术、或者摘要里顺带提到的不算 |
| 覆盖各个侧面 | 先把 `description` 拆成 2–4 个侧面（例如 ICL 的「机制」「理论」「能力边界」），每个侧面至少 1 篇 |
| 以近年为主 | 至少一半来自最近 3 年，因为闸门要给新论文排序，用词和问题会随时间变；可以有 1–2 篇奠基性的经典论文 |
| 质量可靠 | 发表在顶会或顶刊上，或者引用数在同期论文里明显较高；符合用户 `quality_preferences.prefer` 的优先（例如有原理的方法、理论） |
| 摘要具体 | 摘要清楚说明了问题和方法；只有宣传性语句、看不出在做什么的摘要不选 |
| 不重复 | 同一组作者的续作、同一方法的变体只留一篇 |

不选的论文：

- 综述、立场论文：摘要太宽泛，会把闸门拉向泛泛的主题
- 纯 benchmark 或数据集论文，除非这个方向本身就是关于评测的
- 命中 `negative_constraints` 或 `quality_preferences.avoid` 的论文
- 已经是其他方向种子的论文；一篇论文明显同时属于两个方向时，只放进最贴切的那个，或者干脆不选

## 4. 步骤

1. **拆侧面**：读 `description`，写出 2–4 个侧面，每个侧面写一句话说明。
2. **找候选**（15–25 篇）：
   - 每个侧面用 2–3 组关键词，在 Semantic Scholar、arXiv、OpenReview 上检索；
   - 从 1–2 篇公认的代表作出发，看它的被引和推荐论文；
   - 用户给的必选论文直接放进候选。
3. **逐篇读标题和摘要**，记录：所属侧面、年份、发表处、引用数、是否正中方向、排除理由（如果排除）。
4. **选出 5–8 篇**，满足第 3 节的全部要求。
5. **核对标识**：每篇有 arXiv id 的，用 arXiv API 查一次，归一化标题必须完全一致；没有 arXiv id 的，用 DOI 或 OpenReview id 确认标题，种子写成 `title:` 形式。PaperFlow 按 arXiv、OpenReview、PubMed、Semantic Scholar 的顺序按标题解析，取第一个归一化标题完全一致且有摘要的结果。**不能凭记忆写 id。**
6. **写报告**（第 5 节）。

## 5. 输出

每个方向一个文件 `user/<user_id>/seed-proposals/<topic_id>.md`，包含：

1. **可以直接粘贴的 YAML**：

   ```yaml
   seeds:
     - arxiv:2401.00001
     - title: "Exact Title Of A Paper Without arXiv Id"
   ```

2. **种子表**：标识、标题、年份、发表处、引用数、侧面、一句话入选理由。
3. **接近但排除的论文** 3–5 篇，各附排除理由。用户可以据此判断方向的边界划得对不对。
4. **方向描述的修改建议**（如果有）：调研中发现 `description` 太宽、太窄或漏了重要的侧面，就写出建议的改法。

Show the proposed diff and get confirmation before writing seeds to
`user/<user_id>/profile.yaml`.

## 6. 验收

- [ ] 5–8 篇，每篇的标识都核对过
- [ ] 每个侧面至少 1 篇
- [ ] 至少一半来自最近 3 年
- [ ] 没有综述、立场论文、重复的变体，没有命中 `negative_constraints` 或 `avoid`
- [ ] 和其他方向的种子不重叠
- [ ] 有「接近但排除」的论文列表

## 7. Validate the approved seeds

After writing the approved profile diff, run `paperflow check` to resolve and
embed the seeds immediately. Verify that at least five seeds resolve per active
topic. Investigate any unresolved seed and confirm the diff for any replacement
before writing it and rerunning `paperflow check`.

Use `paperflow gate-status` and `user/<user_id>/data/gate/<topic_id>.yaml` to review a trained
gate. For the latest training that includes these seeds, check that each entry
under `seeds` has `status: ok` and that at least seven titles in
`metrics.pool_top10` fit the topic. If the ranking misses the topic, propose
revisions to the seeds or description and get confirmation before editing the
profile.

## 8. 约束

- PaperFlow 进程内的 arXiv API、HTML 和 PDF 请求共用限速器，间隔至少 3 秒。用其他工具查询 arXiv 时也保持至少 3 秒间隔。Semantic Scholar 带 key 时每秒最多 1 个请求。
- 检索词只用和研究方向有关的内容，不带用户的姓名、邮箱等个人信息。
- 多个方向可以逐个调研，最后统一检查一遍方向之间有没有重叠。
