# `ctrl_bench` 协议 v0 草案：不等合作者代码，用公开组件自建

> **状态**：✅ 已裁决并由 [`ctrl_bench_protocol_v1.md`](ctrl_bench_protocol_v1.md) 取代（2026-12-26；§四.3 用户改裁为“自己先重写 RE-Control”）。以下为裁决时的原文。2026-12-26 用户决定：zip 里没有 harness 就先按公开方案尝试，同时等合作者回应。
> 上级规格 [`ctrl_bench_rerun_plan.md`](ctrl_bench_rerun_plan.md)（臂表、统计、死亡条件不变）。本页替代其 §二 审计作为协议来源；合作者代码到了再补审计。
> 这是**新的基准实验，不是旧 Table 2 的复现**：旧表的轮数、题量、指标都没有记录，新数字不得与旧数字对照或混排。

## 一、公开组件（2026-12-26 实际克隆核对）

| 组件 | 来源与版本 | 许可 | 能否直接用 |
|---|---|---|---|
| IFBench + IFEval 检查器 | `allenai/IFBench` `36e538d`，一个包含两套检查器 | Apache-2.0（数据 ODC-BY-1.0） | 能 |
| IFBench 多轮数据 | HF `allenai/IFBench_multi-turn` | ODC-BY-1.0 | 能。首轮问题与回复已给定，约束在第 2 轮给出 |
| IFEval 数据 | HF `google/IFEval`，541 题 | Apache-2.0 | 能 |
| COLLIE | `princeton-nlp/Collie` `efce1c8` | 有 LICENSE | 能。数据是 pickle，加载会执行代码，须隔离转成 JSON 后再用 |
| TMPC | `rl-bandits-lab/TMPC` `bc2c497`（v2） | MIT | 能。自带 Qwen3-4B（关 thinking）配置；要把奖励模型换成检查器分数 |
| RE-Control | `Lingkai-Kong/RE-Control` `f897869` | **无 LICENSE 文件** | 不能直接用：只支持 LLaMA / Vicuna，须按论文自己写 Qwen3 版，不拷贝代码 |

**两条能回答审稿的事实**：
- **多轮反馈有先例**：COLLIE 原文 §5.2 对 GPT-4 做了 4 轮（首轮 + 3 轮模板反馈，反馈里报告实测值），仓库带完整日志。IFBench 官方也有两轮设定。
- **TMPC 不是白盒**：公开代码与论文算法只用生成文本和奖励分数，没有读激活的步骤。论文的 white-box 标签应改；RE-Control 的白盒标签成立。

## 二、子任务与公开题量

| 列 | 约束 id | 来源 | 题量 |
|---|---|---|---|
| IFBench WC / UWC | `count:word_count_range` / `count:unique_word_count` | 多轮数据 `ifbench_constraints` | 57 / 59 |
| IFBench NS / NP | `length_constraints:number_sentences` / `number_paragraphs` | 多轮数据 `ifeval_constraints` | 139 / 133 |
| IFEval KF / WC / NS / NP | `keywords:frequency` / `number_words` / `number_sentences` / `number_paragraphs` | IFEval 541 题 | 42 / 52 / 52 / 27（只含单一约束的仅 12 / 11 / 13 / 10） |
| COLLIE Word / Sent. / Para. | word01–03 / sent01–04 / para01–05 | COLLIE-v1 | 待安全转换后计数 |

- IFBench 官方单轮测试集只有 11 / 9 道 WC / UWC，且没有 NS、NP 约束。旧表这两列的来源只能推测是多轮数据，**待合作者确认**。
- **功效偏低**：IFEval 四列每列只有 27–52 题，再分出拟合题后更少，单列对比多半分不开。结论只看 Avg 与逐基准差，不逐列下结论。

## 三、建议取值

| 项 | 建议 | 依据 |
|---|---|---|
| 轮数 | T = 5 | 合作者发布代码的句长控制是五轮（`context_control.py`）；比 COLLIE 先例多一轮 |
| 约束何时给出 | 第 1 次受控回复起就给出；IFBench 沿用数据自带的首轮前缀 | 官方数据格式 |
| 后续轮内容 | 报告上轮实测值 + 本轮要求的数值，四个黑盒臂同模板 | COLLIE 反馈模板；`core` 模板 |
| 参考值 $r$ | 精确值取该值；区间取中点；「至少 / 少于 N」取 N 与 N−1 | 检查器定义 |
| 候选命令 | $r$ 附近的 9 个整数点，跨度 ±40%，裁到合法范围 | 待 pilot 前定死 |
| $L$、$H$ | L = 1，H = 3 | T = 5 时 Table 1 的同一规则；发布代码默认 `horizon=3` |
| 拟合数据 | `excite` 臂，拟合题与评测题按题分开；读数与命令除以 $r$ 后跨题合并拟合 | 规格 §四 |
| 主指标 | 第 T 轮官方检查器通过率，不早停 | 与多轮属性追踪的定位一致 |
| 副指标 | 前 t 轮内至少通过一次；归一化误差 | 对应「达标即停」的用法 |
| 解码 | 见 §四.1 | — |
| 生成预算 | 每臂报告每题生成次数。TMPC 公开配置每题 24 次，另给一个 5 次的等预算版 | 等预算主张的前提 |

## 四、待用户裁决

1. **解码（与 E3b 同一决定）**：建议主结果用模型默认采样（T=0.7 / top_p=0.8 / top_k=20，关 thinking）、seed 0/1/2 控制采样，**辨识数据用同一解码重新采**；另跑一趟 greedy 单次放附录做稳健性。理由：
   - 方法里的算子定义是条件期望 $\mathbb{E}[f(s_{t+1})\mid s_t,c_t]$，采样才有这个期望要平均的随机性；闭环反馈的用处也正是应对这种扰动。
   - greedy 下确定性臂的三个 seed 完全相同，标准差为 0，答不了审稿人要的「多 seed 与区间」。换 prompt 子集得到的是题目抽样误差，不是重复实验，还会把每个 seed 的题量切小。
   - `constraint` 与 `tsar_cefr` 的 Qwen 闭环已经用这组采样参数，E3b 用同一口径才能写「三个可辨识任务」。
   - 代价：IFBench 官方用温度 0，方差也更大；辨识数据若仍用 greedy，会被质疑模型与闭环分布不一致，所以要重采。
2. **主指标**：末轮通过率（建议），还是达标即停。
3. **RE-Control**：自己写 Qwen3 版（工作量最大、且会被质疑复现质量），还是先跑五个黑盒臂 + TMPC，RE-Control 等合作者代码。建议后者。
4. **T、候选集、$r$ 的取法**是否按 §三。

签字后冻结为 `ctrl_bench_protocol_v1.md`，再写 runner、单测和 pilot 的 sbatch 干跑；GPU 仍需单独批准。
