"""
中文命名实体识别（NER）测试演示脚本

功能：
1. 加载训练好的 BERT-NER 模型
2. 对输入文本进行实体识别
3. 可视化展示识别结果（带颜色高亮）
4. 支持批量测试多个样例

实体类型：
- PER (人名)
- LOC (地点)
- ORG (组织机构)
"""

import os
import sys
import torch
from transformers import BertTokenizerFast, BertForTokenClassification
from typing import List, Dict, Tuple
import warnings
warnings.filterwarnings('ignore')

# Windows 控制台默认 GBK 编码，强制改为 UTF-8 以正常显示中文和 emoji
if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
    except (AttributeError, ValueError):
        pass


# ============= 配置 =============
# MODEL_PATH = '/kaggle/working/output'  # 训练后保存的模型路径
# 如果在本地测试，修改为实际路径，例如：
MODEL_PATH = './output'

tag2id = {'O': 0, 'B-ORG': 1, 'I-ORG': 2, 'B-PER': 3, 'I-PER': 4, 'B-LOC': 5, 'I-LOC': 6}
id2tag = {v: k for k, v in tag2id.items()}

# 实体类型颜色映射（ANSI 颜色代码）
COLORS = {
    'PER': '\033[94m',  # 蓝色
    'LOC': '\033[92m',  # 绿色
    'ORG': '\033[93m',  # 黄色
    'RESET': '\033[0m',
}


# ============= 模型加载 =============
class NERPredictor:
    """命名实体识别预测器"""

    def __init__(self, model_path: str):
        """
        初始化预测器

        Args:
            model_path: 训练好的模型路径
        """
        print(f"正在加载模型: {model_path}")
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"使用设备: {self.device}")

        self.tokenizer = BertTokenizerFast.from_pretrained(model_path)
        self.model = BertForTokenClassification.from_pretrained(model_path)
        self.model.to(self.device)
        self.model.eval()
        print("✅ 模型加载完成\n")

    def predict(self, text: str, max_len: int = 128) -> List[Tuple[str, str]]:
        """
        对输入文本进行 NER 预测

        Args:
            text: 输入的中文文本
            max_len: 最大序列长度

        Returns:
            List[Tuple[字符, 标签]]，例如 [('北', 'B-LOC'), ('京', 'I-LOC')]
        """
        # 分词（字符级）
        chars = list(text)

        # Tokenize
        encoding = self.tokenizer(
            chars,
            is_split_into_words=True,
            padding='max_length',
            truncation=True,
            max_length=max_len,
            return_tensors='pt'
        )

        # 移到设备
        input_ids = encoding['input_ids'].to(self.device)
        attention_mask = encoding['attention_mask'].to(self.device)

        # 预测
        with torch.no_grad():
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
            predictions = torch.argmax(outputs.logits, dim=-1)

        # 解码预测结果
        pred_labels = predictions[0].cpu().numpy()
        word_ids = encoding.word_ids(0)

        results = []
        for i, word_idx in enumerate(word_ids):
            if word_idx is not None and word_idx < len(chars):
                # 确保每个字符只取第一个 subword 的预测
                if not results or results[-1][0] != chars[word_idx]:
                    label = id2tag[pred_labels[i]]
                    results.append((chars[word_idx], label))

        return results

    def extract_entities(self, predictions: List[Tuple[str, str]]) -> Dict[str, List[str]]:
        """
        从预测结果中提取实体

        Args:
            predictions: predict() 返回的结果

        Returns:
            字典，key 为实体类型，value 为实体列表
        """
        entities = {'PER': [], 'LOC': [], 'ORG': []}
        current_entity = []
        current_type = None

        for char, label in predictions:
            if label.startswith('B-'):
                # 开始新实体
                if current_entity:
                    entities[current_type].append(''.join(current_entity))
                current_type = label.split('-')[1]
                current_entity = [char]
            elif label.startswith('I-'):
                # 继续当前实体
                entity_type = label.split('-')[1]
                if current_type == entity_type:
                    current_entity.append(char)
                else:
                    # 类型不匹配，开始新实体
                    if current_entity:
                        entities[current_type].append(''.join(current_entity))
                    current_type = entity_type
                    current_entity = [char]
            else:
                # O 标签，结束当前实体
                if current_entity:
                    entities[current_type].append(''.join(current_entity))
                current_entity = []
                current_type = None

        # 处理最后一个实体
        if current_entity and current_type:
            entities[current_type].append(''.join(current_entity))

        return entities

    def format_output(self, text: str, predictions: List[Tuple[str, str]]) -> str:
        """
        格式化输出，高亮显示实体

        Args:
            text: 原始文本
            predictions: 预测结果

        Returns:
            带颜色高亮的文本
        """
        result = []
        for char, label in predictions:
            if label.startswith('B-') or label.startswith('I-'):
                entity_type = label.split('-')[1]
                color = COLORS.get(entity_type, '')
                result.append(f"{color}{char}{COLORS['RESET']}")
            else:
                result.append(char)

        return ''.join(result)


# ============= 测试样例 =============
TEST_SAMPLES = [
    "北京大学的李明教授在人民大会堂发表了重要讲话。",
    "马云创立的阿里巴巴集团总部位于杭州西湖区。",
    "习近平主席访问了美国华盛顿，会见了拜登总统。",
    "清华大学和麻省理工学院签署了合作协议。",
    "王小明在上海浦东新区的腾讯公司工作。",
    "张伟和李娜一起去了故宫博物院参观。",
    "中国科学院院士钱学森在加州理工学院学习过。",
    "联合国秘书长在纽约联合国总部召开记者会。",
]


# ============= 主函数 =============
def main():
    """主测试函数"""
    print("="*80)
    print("中文命名实体识别（Chinese NER）测试演示".center(70))
    print("="*80)
    print()

    # 初始化预测器
    try:
        predictor = NERPredictor(MODEL_PATH)
    except Exception as e:
        print(f"❌ 模型加载失败: {e}")
        print(f"请确保模型路径正确: {MODEL_PATH}")
        return

    # 图例
    print("📋 实体类型图例:")
    print(f"  {COLORS['PER']}蓝色{COLORS['RESET']}: 人名 (PER)")
    print(f"  {COLORS['LOC']}绿色{COLORS['RESET']}: 地点 (LOC)")
    print(f"  {COLORS['ORG']}黄色{COLORS['RESET']}: 组织机构 (ORG)")
    print()
    print("="*80)
    print()

    # 逐个测试
    for idx, text in enumerate(TEST_SAMPLES, 1):
        print(f"【测试样例 {idx}】")
        print(f"原始文本: {text}")
        print()

        # 预测
        predictions = predictor.predict(text)

        # 提取实体
        entities = predictor.extract_entities(predictions)

        # 高亮显示
        highlighted = predictor.format_output(text, predictions)
        print(f"识别结果: {highlighted}")
        print()

        # 显示提取的实体
        print("提取实体:")
        has_entity = False
        for entity_type in ['PER', 'LOC', 'ORG']:
            if entities[entity_type]:
                has_entity = True
                entity_list = ', '.join(entities[entity_type])
                print(f"  {entity_type}: {entity_list}")

        if not has_entity:
            print("  (未识别到实体)")

        print()
        print("-"*80)
        print()

    # 统计信息
    print("="*80)
    print("测试完成！".center(70))
    print("="*80)
    print()
    print("💡 提示:")
    print("  - 如需测试自定义文本，修改 TEST_SAMPLES 列表")
    print("  - 如需交互式测试，可调用 predictor.predict(your_text)")
    print()


def interactive_test():
    """交互式测试模式"""
    print("="*80)
    print("交互式 NER 测试".center(70))
    print("="*80)
    print()

    predictor = NERPredictor(MODEL_PATH)

    print("输入中文文本进行实体识别（输入 'q' 退出）:")
    print()

    while True:
        text = input("请输入文本: ").strip()

        if text.lower() == 'q':
            print("退出测试。")
            break

        if not text:
            continue

        predictions = predictor.predict(text)
        entities = predictor.extract_entities(predictions)
        highlighted = predictor.format_output(text, predictions)

        print()
        print(f"识别结果: {highlighted}")
        print()
        print("提取实体:")
        for entity_type in ['PER', 'LOC', 'ORG']:
            if entities[entity_type]:
                entity_list = ', '.join(entities[entity_type])
                print(f"  {entity_type}: {entity_list}")
        print()
        print("-"*80)
        print()


if __name__ == '__main__':
    # 运行批量测试
    main()

    # 如需交互式测试，取消下面的注释
    # interactive_test()
