# 中文命名实体识别（NER）项目

基于 BERT 的中文命名实体识别系统，用于识别文本中的人名、地名和组织名等实体。

## 项目简介

本项目使用预训练的 BERT 中文模型（bert-base-chinese）进行命名实体识别任务。支持识别以下实体类型：

- **PER**：人名（Person）
- **LOC**：地点（Location）
- **ORG**：组织机构（Organization）

## 技术栈

- **PyTorch**：深度学习框架
- **Transformers**：Hugging Face 预训练模型库
- **BERT**：bert-base-chinese 预训练模型
- **scikit-learn**：模型评估指标
- **tqdm**：训练进度条显示

## 项目结构

```
ner/
├── ner.py                  # 主程序文件
├── requirements.txt        # 项目依赖
├── README.md              # 项目说明文档
├── data/                  # 数据目录
│   ├── train.txt         # 训练数据
│   └── test.txt          # 测试数据
└── bert-base-chinese/    # 本地 BERT 模型文件（可选）
```

## 数据格式

训练和测试数据采用 CoNLL 格式，每行包含一个字符和对应的标签，句子之间用空行分隔：

```
当	O
希	O
望	O
工	O
程	O

中	B-LOC
国	I-LOC
```

### 标签说明

- `O`：非实体
- `B-PER`：人名开始
- `I-PER`：人名中间/结尾
- `B-LOC`：地名开始
- `I-LOC`：地名中间/结尾
- `B-ORG`：组织名开始
- `I-ORG`：组织名中间/结尾

## 安装依赖

### 1. 创建虚拟环境（推荐）

```bash
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
# 或
.venv\Scripts\activate     # Windows
```

### 2. 安装依赖包

```bash
pip install -r requirements.txt
```

## 使用方法

### 训练模型

直接运行主程序即可开始训练：

```bash
python ner.py
```

### 主要参数配置

在 [ner.py](ner.py) 文件中可以调整以下参数：

```python
max_len = 128           # 最大序列长度
batch_size = 16         # 批次大小
epochs = 3              # 训练轮数
learning_rate = 2e-5    # 学习率
```

### 模型选择

程序默认从 Hugging Face 下载 `bert-base-chinese` 模型。如果已有本地模型，可以修改路径：

```python
pretrained_model_name = "path/to/local/bert-base-chinese"
```

## 训练流程

1. **数据加载**：读取训练和测试数据
2. **数据分割**：将训练集按 9:1 分为训练集和验证集
3. **模型训练**：使用 AdamW 优化器和线性学习率调度
4. **验证评估**：每个 epoch 结束后在验证集上评估
5. **测试评估**：训练完成后在测试集上最终评估

## 评估指标

训练过程中会输出以下评估指标：

- **Precision**（精确率）
- **Recall**（召回率）
- **F1-Score**（F1 分数）
- 针对每个实体类型的详细指标

## 硬件要求

- **推荐**：NVIDIA GPU（支持 CUDA）
- **最低**：CPU（训练速度较慢）

程序会自动检测 GPU 可用性并选择合适的设备。

## 常见问题

### 1. 内存不足

尝试减小 `batch_size` 或 `max_len` 参数。

### 2. 模型下载失败

可以手动下载 bert-base-chinese 模型到本地，然后修改 `pretrained_model_name` 路径。

### 3. 数据格式错误

确保数据文件格式正确：每行一个字符和标签，用制表符或空格分隔，句子之间用空行分隔。

## 许可证

本项目仅供学习和研究使用。

## 贡献

欢迎提交 Issue 和 Pull Request 来改进项目！

## 联系方式

如有问题或建议，欢迎通过 GitHub Issues 联系。
