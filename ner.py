import torch
from torch.utils.data import Dataset, DataLoader, random_split
from transformers import BertTokenizerFast, BertForTokenClassification
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup
from sklearn.metrics import classification_report
from tqdm import tqdm


class NERDataset(Dataset):
    def __init__(self, file_path, tokenizer, max_len):
        self.sentences, self.labels = self.read_ner_data(file_path)
        self.tokenizer = tokenizer
        self.max_len = max_len

    def read_ner_data(self, file_path):
        with open(file_path, "r", encoding="utf-8") as file:
            data = file.read().strip().split("\n\n")

        sentences = []
        labels = []
        for block in data:
            tokens_labels = block.split("\n")
            sentence = []
            label = []
            for token_label in tokens_labels:
                if token_label.strip():
                    parts = token_label.split()
                    if len(parts) >= 2:
                        token = " ".join(parts[:-1])  # 处理token中含空格的情况
                        tag = parts[-1]
                        sentence.append(token)
                        label.append(tag)
            if sentence:  # 只添加非空句子
                sentences.append(sentence)
                labels.append(label)

        return sentences, labels

    def __len__(self):
        return len(self.sentences)

    def __getitem__(self, idx):
        sentence = self.sentences[idx]
        labels = self.labels[idx]

        encoding = self.tokenizer(
            sentence,
            is_split_into_words=True,
            padding="max_length",
            truncation=True,
            max_length=self.max_len,
        )

        labels = [tag2id[label] for label in labels]
        label_ids = [-100] * self.max_len
        for i, label in enumerate(labels):
            if i < self.max_len - 1:
                label_ids[i + 1] = label

        encoding["labels"] = label_ids
        return {key: torch.tensor(val) for key, val in encoding.items()}


# 标签到ID的映射
tag2id = {
    "O": 0,
    "B-ORG": 1,
    "I-ORG": 2,
    "B-PER": 3,
    "I-PER": 4,
    "B-LOC": 5,
    "I-LOC": 6,
}
id2tag = {v: k for k, v in tag2id.items()}


# 参数设置
train_file_path = "data/train.txt"  # 修复：使用独立的训练数据
test_file_path = "data/test.txt"
# pretrained_model_name = "C:/Users/cyrui/.cache/huggingface/hub/models--bert-base-chinese/snapshots/8f23c25b06e129b6c986331a13d8d025a92cf0ea"
pretrained_model_name = "bert-base-chinese"
max_len = 128
batch_size = 16
epochs = 3
learning_rate = 2e-5
# 加载预训练模型和分词器
tokenizer = BertTokenizerFast.from_pretrained(pretrained_model_name)
model = BertForTokenClassification.from_pretrained(
    pretrained_model_name, num_labels=len(tag2id)
)

# 创建数据集和数据加载器
train_dataset = NERDataset(train_file_path, tokenizer, max_len)
test_dataset = NERDataset(test_file_path, tokenizer, max_len)
train_size = int(0.9 * len(train_dataset))
val_size = len(train_dataset) - train_size
train_dataset, val_dataset = random_split(train_dataset, [train_size, val_size])
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size)
test_loader = DataLoader(test_dataset, batch_size=batch_size)
# 设置优化器和学习率调度器
optimizer = AdamW(model.parameters(), lr=learning_rate)
total_steps = len(train_loader) * epochs
scheduler = get_linear_schedule_with_warmup(
    optimizer, num_warmup_steps=0, num_training_steps=total_steps
)


# 评估模型
def evaluate_model(loader, dataset_type="Validation", device="cuda"):
    model.eval()
    true_labels = []
    pred_labels = []

    with torch.no_grad():
        for batch in loader:
            inputs = {key: val.to(device) for key, val in batch.items()}
            outputs = model(**inputs)
            logits = outputs.logits

            predictions = torch.argmax(logits, dim=-1)
            for i in range(predictions.shape[0]):
                true_labels.extend(
                    inputs["labels"][i][inputs["labels"][i] != -100].tolist()
                )
                pred_labels.extend(predictions[i][inputs["labels"][i] != -100].tolist())

    report = classification_report(
        true_labels,
        pred_labels,
        target_names=[id2tag[i] for i in range(len(tag2id))],
        zero_division=0,
    )
    print(f"{dataset_type} metrics:\n{report}")


# 训练模型
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

for epoch in range(epochs):
    model.train()
    for batch in tqdm(train_loader, desc=f"Training Epoch {epoch+1}"):
        inputs = {key: val.to(device) for key, val in batch.items()}

        outputs = model(**inputs)

        loss = outputs.loss
        loss.backward()

        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()

    # 在每个epoch结束时评估验证集
    evaluate_model(val_loader, "Validation", device)

print("Training complete.")

# 测试模型
evaluate_model(test_loader, "Test", device)
