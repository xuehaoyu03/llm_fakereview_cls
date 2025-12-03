## 基于 DeBERTa + 情感/文体特征的虚假评论检测

本项目实现了一个结合预训练模型 DeBERTa 与手工构造情感/文体特征的虚假评论检测（fake review classification）系统。  
整体思路是：在 DeBERTa 文本编码的基础上，自动挖掘“偏真实 / 偏虚假”的情感词典，提取一系列情感与文体特征，并通过一个轻量级 MLP 头与 DeBERTa 的输出进行融合，从而提升对虚假评论的识别效果。模型微调部分使用 LoRA 进行参数高效微调。

---

### 环境准备

- **Python**: 建议 3.9 或 3.10（与 `torch`、`transformers` 等库兼容）
- **依赖安装方式一：使用 Conda 环境**

```bash
conda env create -f environment.yml
conda activate llm_fakereview_cls   # 根据 environment.yml 中的名字
```

- **依赖安装方式二：使用 pip**

```bash
pip install -r requirements.txt
```

`requirements.txt` 中的主要依赖包括：

- `torch` (>=2.1)
- `transformers` (>=4.41)
- `scikit-learn`
- `pandas`
- `numpy`
- `tqdm`
- `pyyaml`
- `joblib`
- `peft`（通过 `transformers`/环境安装或自行安装）

> **注意**：`config.yaml` 中的 `model.path` 需要指向本地已有的 DeBERTa 模型路径，例如 `/home/xuehaoyu/models/deberta-large`，请根据自己的机器路径进行修改。

---

### 数据说明

项目默认使用的 CSV 数据文件放在 `data/` 目录下：

- `train_data.csv`：训练集，需至少包含：
  - `text`：评论文本
  - `label`：标签，取值为 `'fake'` 或 `'real'`
- `val_data.csv`：验证集，字段与训练集相同
- `test_data_no_label-new.csv`：测试集（无标签），需至少包含：
  - `id`：样本编号
  - `text`：评论文本

在 `config.yaml` 中，数据相关配置如下（如字段名/路径不同，请自行修改）：

```yaml
data:
  train_csv: ./data/train_data.csv
  val_csv: ./data/val_data.csv
  test_csv: ./data/test_data.csv      # 训练脚本用的测试路径，如需统一可修改
  text_column: text
  label_column: label
```

`test_emotion.py` 中会单独指定实际的测试文件路径与 ID 列名，可以根据需要修改：

```python
CONFIG_PATH = "config.yaml"
MODEL_DIR = "/home/xuehaoyu/work/llm_fakereview_cls/output_emotion2/final_model"
DATA_DIR = "/home/xuehaoyu/work/llm_fakereview_cls/data"
TEST_CSV = os.path.join(DATA_DIR, "test_data_no_label-new.csv")
ID_COL = "id"
```

---

### 模型与方法简介

- **预训练模型**：DeBERTa（通过 `config.yaml` 中的 `model.path` 指定）
- **参数高效微调**：使用 LoRA（`peft`），针对 `query_proj`、`value_proj`、`key_proj`、`dense` 等模块插入低秩适配层。
- **数据驱动情感词典**：
  - 在训练集上自动挖掘“偏真实 / 偏虚假”的特征词 (`build_data_driven_lexicon`)
  - 为每个词计算一个 real/fake 倾向分数，得到 `real_words` / `fake_words` 及 `scores` 字典
- **情感/文体特征**（`extract_emotion_features` & `add_emotion_features`）：
  - 强正向/强负向情感词计数
  - 感叹号、问号数量
  - 大写字母比例
  - 极端词（always/never 等）使用情况
  - 人称代词使用情况
  - 俚语标记（gonna、lol 等）
  - 句子长度、修饰词密度
  - 与数据驱动情感词典相关的 real/fake 倾向特征（`real_word_count`、`fake_word_count`、`real_fake_score_sum`）
- **模型结构**：`DebertaWithEmotion`
  - 使用 LoRA-DeBERTa 输出的 `logits_text`
  - 使用情感/文体特征经过 MLP 得到 `logits_feat`
  - 最终 `logits_total = logits_text + logits_feat`
  - 支持带类别权重的交叉熵损失，用于缓解类别不平衡

---

### 训练流程

主训练脚本：`train_emotion.py`，入口函数为 `main()`。

1. **加载配置**

```python
config = load_config("config.yaml")
```

2. **加载训练/验证数据并构建情感词典与特征**

- 读取 `train_data.csv` 和 `val_data.csv`
- 将原始标签 `'fake'` / `'real'` 映射为 `0` / `1`
- 在训练集上构建数据驱动情感词典
- 为训练集、验证集添加情感/文体特征列

3. **构造数据集**

- 使用 `EnhancedReviewDataset` 将文本 + 情感特征封装为 `torch.utils.data.Dataset`

4. **加载 DeBERTa + 配置 LoRA**

- `AutoModelForSequenceClassification.from_pretrained(config['model']['path'])`
- 使用 `LoraConfig` & `get_peft_model` 包装为可微调模型

5. **构造融合模型**

- 使用 `DebertaWithEmotion` 将 LoRA-DeBERTa 与情感特征 MLP 融合

6. **训练 & 评估**

- 使用自定义 `CustomTrainer` 训练，评估指标包括：
  - 准确率 `accuracy`
  - 宏平均 F1 `f1_macro`
  - 加权 F1 `f1_weighted`
- 每个 epoch 的评估结果会记录到 `config['output']['result_csv']` 中
- 训练完成后：
  - 保存最终模型权重与 tokenizer 到 `output_emotion2/final_model/`
  - 在验证集上生成详细分类报告与预测文件

7. **可选：在训练脚本中也可以对测试集进行预测**（若 `config['data']['test_csv']` 存在）

---

### 训练命令示例

在项目根目录下运行：

```bash
python train_emotion.py
```

运行前请确认：

- `config.yaml` 中的路径（模型路径、数据路径、输出路径）已经根据你的环境修改正确；
- 数据文件已放置在 `data/` 目录且字段名与配置一致。

---

### 推理与生成提交结果

推理脚本：`test_emotion.py`，用于对无标签的测试集进行预测并生成 `result.csv`。

1. **确认路径与文件名**

在 `test_emotion.py` 顶部根据自己的环境修改以下变量：

```python
CONFIG_PATH = "config.yaml"
MODEL_DIR = "/home/xuehaoyu/work/llm_fakereview_cls/output_emotion2/final_model"  # 训练时保存的模型目录
DATA_DIR = "/home/xuehaoyu/work/llm_fakereview_cls/data"
TEST_CSV = os.path.join(DATA_DIR, "test_data_no_label-new.csv")
ID_COL = "id"
```

2. **运行推理**

在项目根目录下执行：

```bash
python test_emotion.py
```

脚本将：

- 使用训练集重新构建情感词典；
- 为测试集添加情感/文体特征；
- 加载已训练好的 `DebertaWithEmotion` 模型；
- 对每条测试样本进行推理，输出标签 `'fake'` 或 `'real'`；
- 在 `MODEL_DIR` 下生成 `result.csv`，格式类似：

```text
id,label
1,fake
2,real
...
```

---

### 配置文件说明（config.yaml）

核心字段如下：

```yaml
model:
  path: /home/xuehaoyu/models/deberta-large   # 预训练 DeBERTa 模型路径
  max_seq_length: 384
  gradient_checkpointing: false
  num_labels: 2

lora:
  r: 8
  lora_alpha: 32
  lora_dropout: 0.1
  target_modules: ["query_proj", "value_proj", "key_proj", "dense"]
  bias: "none"

training:
  batch_size: 8
  eval_batch_size: 32
  num_epochs: 10
  learning_rate: 2e-5
  weight_decay: 0.1
  warmup_ratio: 0.06
  max_grad_norm: 0.5
  seed: 42
  fp16: false

data:
  train_csv: ./data/train_data.csv
  val_csv: ./data/val_data.csv
  test_csv: ./data/test_data.csv
  text_column: text
  label_column: label

output:
  dir: ./output_emotion2
  result_csv: ./output_emotion2/result.csv
  save_total_limit: 5
```

如需调整训练轮数、学习率、batch size 等，直接修改对应字段即可。

---

### 常见问题（FAQ）

- **Q: DeBERTa 模型路径报错找不到？**  
  **A:** 请确保已在本地下载好对应的 DeBERTa 模型，并在 `config.yaml` 中把 `model.path` 改为实际路径；或使用 `transformers` 的在线加载，然后将模型缓存路径填入。

- **Q: 显存不足怎么办？**  
  **A:** 可以尝试：
  - 减小 `batch_size`
  - 减小 `max_seq_length`
  - 打开 `fp16`（如果显卡支持），或使用 `gradient_checkpointing: true`

- **Q: 想在自己的数据集上微调？**  
  **A:** 按照相同字段格式准备好 `train_data.csv` / `val_data.csv` / 测试集 CSV，并在 `config.yaml` 和 `test_emotion.py` 中改成新的路径和列名即可。

---

### 目录结构

```text
LLM_fakereview_cls/
  ├── config.yaml
  ├── train_emotion.py         # 训练脚本
  ├── test_emotion.py          # 推理/生成 result.csv 脚本
  ├── README.md
  ├── requirements.txt
  ├── environment.yml
  ├── data/
  │   ├── train_data.csv
  │   ├── val_data.csv
  │   └── test_data_no_label-new.csv
  └── output_emotion2/         # 训练后生成（模型、日志、结果等）
      └── final_model/         # 训练好的 DebertaWithEmotion 模型与 tokenizer
```


