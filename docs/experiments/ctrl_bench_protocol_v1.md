# `ctrl_bench` 协议 v1

> **状态**：单侧约束的目标已由 [`ctrl_bench_protocol_v2.md`](ctrl_bench_protocol_v2.md) 取代，其余条目仍有效。冻结于 2026-12-26。用户裁决：解码、主指标、其余取值按 v0 草案 §三 / §四 建议；RE-Control **自己重写**。
> 上级规格 [`ctrl_bench_rerun_plan.md`](ctrl_bench_rerun_plan.md)（臂表、统计、D-C1–D-C3 不变）。改任何一项 = 协议 v2。
> 这是新基准实验，**不是旧 Table 2 的复现**，新旧数字不得对照或混排。标 ★ 的条目是实现时定下的细节，v0 没写，用户 2026-12-26 已全部同意。

## 一、模型、解码、种子

| 项 | 取值 |
|---|---|
| 被控模型 | Qwen3-4B、Qwen3-8B（第二模型族待主计划 §六.3） |
| 解码（主） | T=0.7 / top_p=0.8 / top_k=20，关 thinking，`max_new_tokens`=2048 |
| 种子 | 0 / 1 / 2。★ 采样种子由（seed，题，轮）决定，与臂无关：各臂共用随机数，第 1 轮回复每个 seed 只生成一次 |
| 附录稳健性 | greedy 单次（`--decoding greedy`） |

## 二、题目（`datasets/ctrl_bench/v1/`，973 题：拟合 322 / 评测 651）

| 列 | 单位 | 拟合题 | 评测题 |
|---|---|---|---|
| `collie_Para` | sentence | 50 | 100 |
| `collie_Sent` | character | 13 | 27 |
| `collie_Sent` | word | 37 | 73 |
| `collie_Word` | character | 37 | 75 |
| `ifbench_NP` | paragraph | 44 | 89 |
| `ifbench_NS` | sentence | 46 | 93 |
| `ifbench_UWC` | unique word | 20 | 39 |
| `ifbench_WC` | word | 19 | 38 |
| `ifeval_KF` | keyword | 13 | 29 |
| `ifeval_NP` | paragraph | 9 | 18 |
| `ifeval_NS` | sentence | 17 | 35 |
| `ifeval_WC` | word | 17 | 35 |

- 来源：`allenai/IFBench_multi-turn`、`google/IFEval`、COLLIE-v1；源文件 sha256 在 `manifest.json`。由 `scripts/ctrl_bench/data.py` 生成。
- ★ 按首条用户消息分题，拟合 1/3、评测 2/3；同一题不会两边都出现。
- ★ COLLIE 只取**有数值目标**的结构：c01–c03、c04、c05、c06a、c09–c12。c07（含指定词）、c08（首词）、c14 没有可调的数，排除。各结构等额抽样，每列至多 150 题；去掉逐字重复的题，以及自带参考文本过不了自己检查器的题。
- ★ IFBench NP 的题面写分隔符 `* * *`，官方检查器只认 `***`，照题面做必然判错（133/133 题）。题面统一改为 `***`。
- 一道 IFEval 题可能带多个约束；**只判目标约束**。

## 三、多轮构造与命令

| 项 | 取值 |
|---|---|
| 轮数 | T = 5。第 1 轮是基准原题（IFBench 带自带的首轮问答前缀），各臂相同，$c_1=r$ |
| 后续轮指令 | 四个黑盒臂同一句：“Your previous response had {y} {unit}. Rewrite it so that it has exactly {c} {unit}. …”，只有 $c$ 不同 |
| $r$ | 精确值取该值；区间取中点；至少 N 取 N；少于 N 取 N−1 |
| 候选集 | $r$ 的 ±40% 内 9 个等距整数。★ $r$ 小到不足 5 个不同整数时，补 $r\pm1,\pm2$；下限 1（关键词频次为 0） |
| 状态 | L = 1，$s_t=[y_t,y_{t-1}]$；读数与命令都除以 $r$。★ 第 1 轮没有 $y_0$，用 $y_1$ 补 |
| 拟合 | `excite` 臂（候选集均匀抽）的岭回归 $K,B,b$，α=1e-6。★ 每个 seed、每个（列，单位）各拟合一份 |
| 选命令 | $\arg\min_c\sum_{h=1}^H(\hat y_{t+h}-r)^2$，候选在滚动内保持不变，$w_h=1$。`kompas` H=3，`greedy_h1` H=1。★ 平手取最靠近 $r$ 的候选 |

控制器是 `src/koopman_ae/command_mpc.py`，E3b 与 E7(b) 用同一份。

## 四、白盒 / 搜索基线

| 臂 | 取值 |
|---|---|
| `base` | 第 1 轮回复，不再追问 |
| `tmpc` | 公开代码 `bc2c497` 原样调用，配置不动（24 次生成），奖励换成检查器分数；交付得分最高的一次。**它在测试时能查检查器选优，黑盒臂不能**，表注必须写明 |
| `tmpc5` | 同上，日程 [2,1,1,1]，共 5 次生成，与黑盒臂等生成次数（另有准则提议的调用，单独报 token） |
| `re_control` | `scripts/ctrl_bench/re_control.py`，按论文自写，未拷贝原代码（无许可）。读末层激活，**白盒标签成立** |

- 检查器分数 = 通过（0/1）− 到合格区间的相对距离（截到 1）。
- ★ RE-Control：拟合题每题采 8 个回复；价值网络 4096 隐层，Adam 1e-4，100 轮；测试时每个 token 做 30 步梯度上升；步长在 {0.1, 0.3, 1, 3} 中按 1/4 拟合题的平均分数选。单次回复，无反馈轮。论文里必须写“我们的重新实现”。

## 五、指标

- **主**：第 5 轮回复的官方检查器通过率，不早停。单次回复的臂用它交付的那一条。
- 副：前 t 轮内至少通过一次；归一化误差 $|y-r|/\max(r,1)$。
- 每臂同时报每题生成次数与 token 数。
- 功效：IFEval 四列各只有 18–35 道评测题，不逐列下结论。

## 六、事前须知：D-C2 很可能判“删 key insight”

命令直接作用在 $y_{t+1}$ 上，所以命令没有顶到候选集边界时，单步 argmin 一步就能把预测读数对到 $r$，再看远也不会更好。
合成扫描（控制器拿到真实模型，546 个稳定二阶系统，20 个种子，`results/synthetic_planning_scan/`）：

| 命令系数 $b$ | 系统数 | H=3 显著更好 | H=3 显著更差 | 单步好于固定日程 |
|---|---|---|---|---|
| 0.73（`sentence_length` 实测量级） | 182 | 0 | 181 | 182 |
| 0.3 | 182 | 0 | 181 | 182 |
| 0.1 | 182 | 9 | 167 | 182 |

9 个例外都是强振荡系统（$a_1\ge1.4$，$a_2\le-0.7$），代价最多降 13%。**这不是实现错误，是“候选命令在滚动内保持不变”这一写法的性质。**
E1 若测出 `kompas` ≤ `greedy_h1`，与此一致；可守的主张是“拟合动力学后选命令”优于固定日程（D-C3），不是多步规划。

## 七、代码与测试

`scripts/ctrl_bench/`：`data.py`、`checkers.py`、`common.py`、`run.py`、`re_control.py`、`pilot_check.py`。
测试 `tests/test_ctrl_bench.py`、`tests/test_command_mpc.py`。pilot：`slurm/run_ctrl_bench_pilot.sbatch`（2026-12-26 批准提交，job id 见 LEDGER §十一）。
