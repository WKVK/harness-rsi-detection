# Harness-RSI · 冻结 YOLOv8n 的目标检测闭环

在 COCO val2017 上，系统根据当前检测误差提案，只改 JSON 推理配置。候选的开发集 mAP 严格提升才会传给下一轮。检测器、提案模型、数据和评测器保持固定。

- [技术报告 PDF](output/pdf/Harness-RSI.pdf) 和 [Markdown 源稿](docs/report.md)
- [离线迭代回放](runs/main/results/explorer.html) 可下载后直接用浏览器打开。切换组别、种子与轮次，查看补丁、提案前反馈、选项分数和回滚。
- [结果表](runs/main/results/summary.csv)、[分类 AP](runs/main/results/per_class.csv)、[测试集配对区间](runs/main/results/bootstrap.json) 和 [评测重放记录](runs/main/results/verification_accepted.json)

完整反馈组 3 个种子、每个 15 轮，平均开发集 mAP 从 39.34 升至 41.18。密封测试集从 40.99 升至 43.87，随机搜索为 43.91，无错误签名组为 43.53。没有观察到完整反馈相对两种对照的稳定优势。完整反馈组的平均测试 F1 从 53.58 降至 52.27。

![逐轮分数](runs/main/results/curves.png)

## 一分钟内检查随附实验

在仓库根目录运行下列命令。仅需 Python 3.12 或更高版本的标准库，无需安装模型或联网。

```powershell
python -m scripts.verify --run runs/main --mode logs
```

看到 `PASS logs 14 traces` 即完成 210 轮日志审计。程序从 v0 重建每轮菜单、提示词与字母选择，核对配置哈希和快照，检查严格择优、拒绝后状态、开发图 ID、封存配置与测试摘要。此模式使用记录的模型分数和评测结果。重新推理并核对数值请用下文的 `accepted` 或 `all`。

## 环境和数据

实测环境为 Windows x64、Python 3.12.13、CPU 四个 PyTorch 线程。推荐在独立环境中安装。安装后每条命令都可以把 `python` 换成 `.venv\Scripts\python.exe`。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-win-py312.lock
python -m pip check
python -m unittest discover -s tests -v
```

其他平台可用 `python3.12 -m venv .venv` 和 `source .venv/bin/activate`，安装 `python -m pip install -r requirements.txt`。主依赖已锁定，Windows 锁文件还固定了独立环境中的传递依赖。测试不依赖 COCO 数据、权重或网络。

```powershell
python -m scripts.prepare --with-lm
```

脚本从 [COCO 的 S3 存储桶](https://cocodataset.org/#download) 读取标注 ZIP 中的 val2017 条目，按排序 ID 和种子 42 抽取 500 张 dev 和 500 张 test，检查 `configs/split.json` 与抽样结果相符。下载 [YOLOv8n.pt](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt) 和 [Qwen2.5-0.5B-Instruct](https://modelscope.cn/models/Qwen/Qwen2.5-0.5B-Instruct) 并校验摘要。数据和模型合计约 1.2 GB，独立于依赖安装与缓存。未将第三方权重和图片打包入仓库。

- 只重评日志或跑随机搜索，可省略 `--with-lm`。如网络不支持 Range，手动解压 [官方标注](https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip) 和 [验证图像](https://s3.amazonaws.com/images.cocodataset.org/zips/val2017.zip)。
- 已有数据时将 `instances_val2017.json`、`yolov8n.pt` 置于 `data/`，图片直接放在 `data/val2017/`。本地提案需要 `data/qwen/` 下的 config.json、generation_config.json、tokenizer.json、tokenizer_config.json、model.safetensors。运行 `python -m scripts.prepare --offline --with-lm` 核验。
- 生成小划分时给出新的路径，例如 `python -m scripts.prepare --size 8 --split configs/quick.json`。小划分只用于流程自检，不能与正式结果混合。

## 复现正式实验

在同一环境依次执行。默认设置和随附实验一致，新输出写入 `runs/repro`，已存在且非空的目录会被拒绝。

```powershell
python -m src.loop --run runs/repro
python -m scripts.finalize --run runs/repro
python -m scripts.verify --run runs/repro --mode accepted
python -m scripts.explorer --run runs/repro
0,1,2 | ForEach-Object { python -m scripts.counterfactual --run runs/repro --seed $_ }
```

1. `src.loop` 只对 dev 评分。full、no_feedback、random 各跑 3 个种子，no_memory、imgsz、tta、nms、rules 各跑种子 0。每次 15 轮，初始 v0 单独计为第 0 轮。全部结束后才生成 `sealed.json`。
2. `scripts.finalize` 先审计轨迹，再在 test 上统一评测所有封存配置。相同有效配置只算一次。脚本生成 `test.json` 和 `receipt.json`，拒绝重复正式评测。完整反馈种子 0 相对 v0 的区间由 1,000 次图像配对 bootstrap 得到。表格与曲线也可单独用 `python -m scripts.analyze --run runs/repro` 重建。
3. `scripts.verify` 的 `accepted` 模式独立运行评测器，检查基线、所有接受版本、末次回滚和各组最终测试指标。改成 `all` 可额外检验所有拒绝候选。AP 和 F1 容差为 1e-6。将目录换成 `runs/main` 即可重评随附实验。独立验证不会把测试结果反馈给搜索器。
4. `scripts.counterfactual` 固定每个已观测状态和随机数，重跑原提案和删去错误摘要的提案，比较选择是否改变。非 PowerShell 环境可分别运行三次并指定 `--seed 0`、`--seed 1`、`--seed 2`。

只跑一次小规模真实检测可以执行以下命令，不需要 Qwen。

```powershell
python -m scripts.prepare --size 8 --split configs/quick.json
python -m src.loop --split configs/quick.json --run runs/quick --groups random --seeds 0 --rounds 4
python -m scripts.finalize --run runs/quick
python -m scripts.verify --run runs/quick --mode all
```

## 可追溯的实现

| 文件或字段 | 含义 |
|---|---|
| `configs/harness_v0.json`、`configs/allowed_ops.json`、`src/harness.py` | 初始配置、写入白名单、完整校验及补丁应用 |
| `src/detector.py` | 冻结前向、几何变换、翻转还原、多视图 NMS、磁盘缓存 |
| `src/evaluator.py`、`src/diagnose.py` | COCOeval、图像重采样、分类别工作点 F1 和错误签名 |
| `src/proposer.py`、`src/loop.py` | 受限解码、对照菜单、接受和回滚 |
| `runs/main/manifest.json`、`split.json` | 版本、权重摘要、实验计划、精确图像划分 |
| `full/seed0/iter02.json` | 第 2 轮的 request、response、ops、候选分数和接受状态 |
| `full/seed0/snapshots/harness_02.json` | 这一轮结束后保留的实际配置 |
| `results/counterfactual_seed0.json` | 原状态下有无错误摘要的成对选择及模型打分 |

**选择规则**　`candidate` 存候选的完整开发集评测，`current` 存决策后的评测。第 t 轮实际输入来自第 t−1 轮的 `current`。种子 0 用最大分数，1、2 用温度 0.7。从最近 5 轮尝试中排除操作，若无可选项则恢复全部合法项。无记忆组同时取消历史和去重。可设置 `--patience 5` 开启早停。每轮使用一项合法操作，架构允许最多三项，测试覆盖越权与非法补丁。字母与补丁一一对应，模型没有自由生成代码的入口。

**成本和复现边界**　`api_calls` 指本地语言模型调用，未使用外部 API。下载完成后可断网运行。检测输出按权重、图像内容、推理环境、长边和翻转缓存至 `.cache/boxes/`，保留 NMS 之前的低阈值框。正式运行预计算了 dev 的 10 种视图，部分预计算与首轮并行。`cost.actual` 仅计当前调用的缓存未命中次数，不包含预计算。`cost.logical` 是不考虑缓存的图像前向次数，适合比较各方案。相同提案轮数不保证相同计算量。跨平台的算子和量化实现可能使微小分差或选择变化，随附响应可离线重放。

**报告排版**　`docs/report.md` 是可编辑源稿。Windows 上安装可选依赖 `python -m pip install reportlab==4.4.9`，再运行 `python docs/render.py` 即可生成 PDF，默认使用系统微软雅黑字体。实验与验证不依赖 PDF 工具。
