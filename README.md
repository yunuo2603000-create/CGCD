# CGCD 流量版运行指南

流量入口为 `D:\桌面\CGCD-Traffic\train_traffic.py`。在 PowerShell 中运行以下命令即可使用本机的 Anaconda 环境。脚本直接调用 `D:\DL\CGCD\python.exe`，不依赖系统 PATH。

```powershell
Set-Location -LiteralPath 'D:\桌面\CGCD-Traffic'
.\run_traffic.cmd
```

默认运行种子 42、43、44 的四组诊断和两组增量训练，复用本地表征缓存。再次运行会更新同一输出目录的结果。需要保留原结果时，可追加 `--out traffic_runs_v2`。

| 用途 | 在项目目录内运行 |
|---|---|
| 仅重建数据清单 | `.\run_traffic.cmd --prepare-only` |
| 运行单个种子的 MLP 基线 | `.\run_traffic.cmd --branch mlp --seeds 42` |
| 运行单个种子的冻结 TabPFN 方案 | `.\run_traffic.cmd --branch tabpfn --seeds 42` |
| 确定配置后执行完整独立测试 | `.\run_traffic.cmd --score-test` |
| 运行回归测试 | `& 'D:\DL\CGCD\python.exe' -m unittest -v test_traffic` |

完整评分会重新训练，在提取每个种子的测试特征前保存配置、代码和模型摘要，输出至 `traffic_runs\locked`。每个种子需处理 160,540 条测试记录，CPU 推理耗时比默认流程长。可重复相同命令复用已完成的特征批次。更改配置后请另设输出目录，避免覆盖先前的记录。

## 目录说明

本目录包含完整的 UNSW-NB15 数据集（8 个 CSV）、流量版代码、TabPFN 权重和三组种子训练结果。数据、权重和结果均使用本目录内的独立副本。运行时使用已有的 Conda 环境。

## 环境与代码

- 本机使用 Anaconda Python 3.10.22、PyTorch 2.8.0+cpu、TabPFN 2.2.1 和 scikit-learn 1.6.1。IDE 解释器选择 `D:\DL\CGCD\python.exe`。在 Anaconda Prompt 中也可运行 `conda activate D:\DL\CGCD`。本机 Conda 创建时提示用户环境登记失败，按完整路径启动和 `conda run -p` 均已验证。
- `conda-win64.txt` 保存 Conda 基础包，`requirements-traffic.txt` 列出直接依赖，`requirements-traffic.lock.txt` 固定 pip 安装版本。换机时可在新的 Windows 路径执行 `conda create -p D:\DL\CGCD-copy --file conda-win64.txt`，再用新解释器运行 `python -m pip install -r requirements-traffic.lock.txt`。启动脚本里的解释器路径按新环境调整。
- `weights\tabpfn-v2-classifier-v2_default.ckpt` 对应 [Prior Labs 公布的分类权重](https://huggingface.co/Prior-Labs/TabPFN-v2-clf/blob/main/tabpfn-v2-classifier-v2_default.ckpt)。运行前校验 SHA-256，推理在本机完成，禁用遥测。权重的使用遵循模型发布方许可。
- `traffic\data.py` 处理数据与划分，`features.py` 提取表征和校验缓存，`discovery.py` 负责新旧精分和聚类，`learn.py` 实现训练与增量更新，`evaluate.py` 仅用于离线评分。本项目的 `losses.py` 改为设备无关的代理初始化和独热编码，保留原代理锚点损失公式。此目录仅保留流量版，原图像训练入口仍在原项目中。

## 数据边界与配额

使用项目内 `UNSW-NB15` 的 `UNSW_NB15_training-set.csv` 和 `UNSW_NB15_testing-set.csv`。按文件名读取，分别为 82,332 和 175,341 行。42 个输入字段不含 id、label、attack_cat。按全部输入字段生成指纹，训练文件剔除 575 个跨类别冲突组共 8,809 行，再去掉 20,152 行重复记录。测试集只保留六类，排除与原训练文件重叠的 9,792 行后保留自然频数。

DoS 清洗后剩 1,174 条。按方案将六类配额由每类 1,500 条统一降到 1,174 条。保留 C、V 的绝对配额，每个旧类约 20% 进入 D1，其余分给 P。抽样无放回。

| 集合 | 每个旧类 | 每个新类 | 总数 |
|---|---:|---:|---:|
| C 固定上下文 | 256 | 0 | 1,024 |
| P 投影训练 | 563 | 0 | 2,252 |
| V 阈值校准 | 120 | 0 | 480 |
| D1 增量混合集 | 235 | 1,174 | 3,288 |

旧类编号 0–3 依次为 Normal、Generic、Exploits、Fuzzers。新类 4–5 为 DoS、Reconnaissance。类别字典、数值填补与原始特征缩放只在 C 上拟合。V 只用于计算相似度第 5 百分位。D1 训练阶段只用伪标签，真值用于训练后的诊断和新簇一对一匹配。独立测试沿用该映射，未匹配簇计错。

## 实现与结果

A 为独热编码和标准化的原始特征。B 为在 C 和 P 上训练的 MLP。原图像仓库没有上一版流量 MLP 的定义，因此 B 采用与 D 相同的 256 维 ReLU 隐层和 64 维归一化输出。C 组直接诊断冻结的 TabPFN 向量。D 组固定 C 上下文，按 256 行一批提取 192 维向量，仅以 P 拟合向量标准化器并训练投影层。

B 和 D 各训练 20 轮，精分后用 AP 从至多 1,000 个候选点估计簇数，再进行 10 轮增量训练。旧锚点回放与旧样本投影蒸馏同时生效。AP 未收敛或候选不足时记为扩类失败。固定两个簇的 K-Means 仅用于离线诊断。

| D1 开发集指标，三次均值 ± 样本标准差 | B · MLP | D · TabPFN |
|---|---:|---:|
| 新旧精分 F1 | 0.427 ± 0.336 | 0.715 ± 0.085 |
| 旧类误判为新类 | 47.84% ± 10.56 个百分点 | 66.28% ± 10.81 个百分点 |
| 实际扩展的簇数，按种子顺序 | 66、44、26 | 46、56、48 |

D 组精分 F1 较高，旧类误判也更多。两组都将候选样本分成了大量小簇。仅凭这组结果无法判断两类新攻击的识别准确率或旧类遗忘，也无法推断真实零日攻击检测能力。独立测试评分路径已用模拟数据验证，实际独立测试尚未运行。

- `traffic_runs\audit.json` 保存源文件摘要、字段和清洗统计。每个种子目录保存划分清单、编码参数、向量一致性检查和离线真值。
- `traffic_runs\paired.csv` 与 `summary.csv` 分别是逐次指标和分组统计。每个种子的 `development.json` 保存诊断、阈值、迭代记录及损失。B 和 D 子目录包含模型、伪标签、投影向量和匹配表。
- 完整评分后在 `traffic_runs\locked` 查看六类 Macro-F1、新类具体类别准确率、旧类准确率降幅和 `decision.json`。仅当三个配对种子中至少两次新类准确率提高、平均 Macro-F1 未下降且旧类平均降幅未扩大时，按方案选 D。三组配对不齐时保持 pending。

