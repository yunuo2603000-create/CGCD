# CGCD 流量版运行指南

## 语义微簇合并与 CLEAR 式回放

在项目目录运行以下命令。首次运行请按下文准备环境、两个 UNSW-NB15 CSV 和 TabPFN 权重。默认的 `--branch both` 运行原基线，新增的 `semantic` 单独输出 S 组。

```powershell
# 开发集，先查一个种子
.\run_traffic.cmd --branch semantic --seeds 42
# DeepSeek Flash 在线选词，第二次复用相同缓存并关闭回放
.\run_traffic.cmd --branch semantic --chat-model deepseek-flash --score-test
.\run_traffic.cmd --branch semantic --chat-model deepseek-flash --score-test --no-replay
# 三个种子的独立测试，依次比较自动选词和离线大模型选词
.\run_traffic.cmd --branch semantic --score-test
.\run_traffic.cmd --branch semantic --descriptor-file profiles/semantic-42-44.json --score-test
# 关闭语义回放，保留蒸馏
.\run_traffic.cmd --branch semantic --no-replay --score-test
.\run_traffic.cmd --branch semantic --descriptor-file profiles/semantic-42-44.json --no-replay --score-test
& 'D:\DL\CGCD\python.exe' -m unittest -v test_traffic test_semantic
```

1. 在 C 上拟合分箱，将协议、服务、状态、流量强度、双向包数与字节数、方向占比和近期连接计数转成 21 个字段词。连续量的零值单列，正值按 25%、75%、95% 分位数分箱。冻结的 TabPFN 数值分支接可训练投影头。文本分支用可训练的词嵌入、均值池化和投影头。P 的真实旧类标签训练余弦分类头，P 和无标签 D1 的成对表示做双向对比学习，批内相同模板共享正例。
2. 以 P 为邻居库，结合五近邻距离与旧类分类不确定性，在 V 上标定分数。低于第 55 百分位的样本使用旧类伪标签，高于第 90 百分位的样本进入微簇分析，中间样本暂缓监督。V 只参与校准和训练后的一致性记录。
3. AP 提取微簇，未收敛时回退到 K-Means。每个微簇汇总各字段众数和占比，自动模式选取比候选池更常见的前七个词。用同一文本编码器编码摘要，以 65% 联合流量中心和 35% 摘要余弦相似度进行球面 K-Means 合并。K 的上限为 8，依据轮廓系数与四次子采样的 ARI 稳定性选取。缺少可靠拆分时保留一组。按中心相似度差筛选并加权，支持数不足 12 的组暂缓扩类。无合格新组时沿用旧模型。
4. 回放参考 CLEAR 第 3.3.2 节，随机保留最多 1,000 条 P 的真实特征及标签，以语义相似度、类别稀有程度和模板词频 KL 漂移调整抽样概率。约 60% 的更新批次样本来自 D1，其余为回放。旧类同时做表示蒸馏和分类分布蒸馏。当前实验包含一次增量更新，采用轻量文本编码器和特征回放。

**大模型描述**　离线文件由 gpt-6.3-astra 从三个开发集种子共 219 份微簇摘要中选词。每次仅从富集度排名前十的众数属性中保留 3～7 个，按完整摘要的 SHA-256 匹配。离线文件用于复现本次 CPU 运行。数据、模型或运行环境改变导致摘要不匹配时，程序会中止并提示重新生成。自动模式可从头处理新数据。

**DeepSeek Flash**　`--chat-model deepseek-flash` 专用路径调用 [DeepSeek 官方接口](https://api-docs.deepseek.com/)，优先读取环境变量 `DEEPSEEK_API_KEY`。Windows 还支持当前用户的 DPAPI 文件。首次配置可在 PowerShell 运行以下两行，按提示隐藏输入密钥。

```powershell
New-Item -ItemType Directory -Force -Path "$env:LOCALAPPDATA\CGCD-Traffic" | Out-Null
Read-Host 'DeepSeek API key' -AsSecureString | ConvertFrom-SecureString | Set-Content -Encoding ascii -LiteralPath "$env:LOCALAPPDATA\CGCD-Traffic\deepseek.dpapi"
```

服务收到每个微簇富集度前十的属性及其在簇内和候选池中的占比。每批最多八份，响应只能选择这些属性的 3～7 个不重复下标。首次运行和缓存未命中会产生 API 用量。成功批次按模型、提示词和内容缓存在 `traffic_runs/cache/descriptors`，开关回放共享缓存。中途失败后可重跑同一命令。三个种子的 DeepSeek 完整评分位于 `traffic_runs/locked/semantic/chat_7d963f65d1ed`。

其他兼容服务使用 `--chat-model 模型名`，与离线文件互斥。默认请求本机 `http://127.0.0.1:11434/v1/chat/completions`。可用环境变量 `CGCD_CHAT_URL` 设置兼容的完整端点，`CGCD_CHAT_KEY` 设置可选的鉴权令牌。该模式逐个发送各字段众数及其在微簇和候选池中的占比，程序核对每个返回词是否来自输入。

开发结果位于 `traffic_runs/semantic`，独立评分位于 `traffic_runs/locked/semantic`。离线选词、在线选词、关闭回放和部分种子均使用独立子目录。每个种子的 `S/microclusters.json` 保存摘要、选词、分组、候选 K 分数与代理映射，`S/discovery.npz` 保存置信度和伪标签（-1 表示暂缓）。只在训练结束后用 D1 真实标签做一对一映射，测试时冻结映射，多余簇计错。

### 实测结果

相同三组种子和 160,540 条测试记录。表中为三次均值。新类准确率要求区分具体类别。旧类降幅按增量前准确率减去增量后准确率计算。逐种子数据见 [实验汇总](results/semantic.csv)。

| 方法 | 新增类别数（42 / 43 / 44） | 六类 Macro-F1 | 新类准确率 | 旧类降幅（百分点） |
|---|---|---:|---:|---:|
| 原 TabPFN + AP | 46 / 56 / 48 | 22.24% | 5.10% | 51.53 |
| 自动选词，关闭回放 | 3 / 3 / 3 | 52.00% | 20.66% | 8.40 |
| 自动选词，启用回放 | 3 / 3 / 3 | 55.19% | 17.23% | 3.22 |
| 离线大模型选词，关闭回放 | 3 / 6 / 3 | 51.29% | 18.97% | 9.24 |
| 离线大模型选词，启用回放 | 3 / 6 / 3 | 54.64% | 16.38% | 3.12 |
| DeepSeek Flash，关闭回放 | 3 / 3 / 3 | 51.23% | 19.02% | 8.53 |
| DeepSeek Flash，启用回放 | 3 / 3 / 3 | 54.61% | 16.02% | 3.08 |

三种选词方式启用回放后都减少了旧类遗忘，同时降低了新类准确率。真实新类别为两类，自动估计仍有过度拆分。三个种子复用同一测试集，两组大模型选词都是在查看自动版汇总后追加的探索性比较。原 AP 到语义方案同时改变了筛选、表示、聚类和更新方式，回放效果应比较同一选词方式的两行。DeepSeek 两组共用 29 批缓存，重新调用在线模型可能产生不同选词。

## 原始基线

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

本机目录有完整数据、权重和训练缓存。克隆仓库后请自行将下文两个 CSV 放入 `UNSW-NB15/`，将模型文件放入 `weights/`。运行时使用已有的 Conda 环境。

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

D 组精分 F1 较高，旧类误判也更多。两组都将候选样本分成了大量小簇。原始独立测试见 [基线逐种子结果](traffic_runs/locked/paired.csv)。

- `traffic_runs\audit.json` 保存源文件摘要、字段和清洗统计。每个种子目录保存划分清单、编码参数、向量一致性检查和离线真值。
- `traffic_runs\paired.csv` 与 `summary.csv` 分别是逐次指标和分组统计。每个种子的 `development.json` 保存诊断、阈值、迭代记录及损失。B 和 D 子目录包含模型、伪标签、投影向量和匹配表。
- 完整评分后在 `traffic_runs\locked` 查看六类 Macro-F1、新类具体类别准确率、旧类准确率降幅和 `decision.json`。仅当三个配对种子中至少两次新类准确率提高、平均 Macro-F1 未下降且旧类平均降幅未扩大时，按方案选 D。三组配对不齐时保持 pending。

