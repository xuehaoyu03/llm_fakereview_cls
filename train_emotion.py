# -*- coding: utf-8 -*-
import os
import re
import math
import yaml
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from typing import Dict, List
from collections import Counter

from sklearn.metrics import accuracy_score, f1_score, classification_report

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
    set_seed
)
from transformers.modeling_outputs import SequenceClassifierOutput

from peft import (
    get_peft_model,
    LoraConfig,
    TaskType,
)

from torch.utils.data import Dataset
import logging

# ======================
# 日志配置
# ======================
logging.basicConfig(
    format='%(asctime)s - %(levelname)s - %(message)s',
    level=logging.INFO
)
logger = logging.getLogger(__name__)


# ======================
# 1. 数据驱动情感词典
# ======================
def build_data_driven_lexicon(
    df: pd.DataFrame,
    text_col: str = "text",
    label_col: str = "label_num",
    real_label: int = 1,
    fake_label: int = 0,
    min_df: int = 10,      # 该词至少在多少条样本中出现
    top_k: int = 200       # 每个类别选多少个“强倾向词”
):
    """
    利用训练集自动挖掘“偏 real / 偏 fake”的特征词
    返回：
        {
          'real_words': [...],
          'fake_words': [...],
          'scores': { word: score }
        }
    score > 0 越大 -> 越偏 real
    score < 0 越小 -> 越偏 fake
    """
    real_counts = Counter()
    fake_counts = Counter()
    total_real_docs = 0
    total_fake_docs = 0

    for text, label in zip(df[text_col], df[label_col]):
        text = str(text)
        tokens = set(re.findall(r"[A-Za-z']+", text.lower()))
        if label == real_label:
            total_real_docs += 1
            real_counts.update(tokens)
        elif label == fake_label:
            total_fake_docs += 1
            fake_counts.update(tokens)

    vocab = set(real_counts.keys()) | set(fake_counts.keys())
    word_scores = {}
    alpha = 1.0  # Laplace 平滑

    for w in vocab:
        real_df = real_counts[w]
        fake_df = fake_counts[w]
        if real_df + fake_df < min_df:
            continue

        p_real = (real_df + alpha) / (total_real_docs + 2 * alpha)
        p_fake = (fake_df + alpha) / (total_fake_docs + 2 * alpha)
        score = math.log(p_real) - math.log(p_fake)
        word_scores[w] = score

    sorted_words = sorted(word_scores.items(), key=lambda x: x[1], reverse=True)
    real_words = [w for w, s in sorted_words[:top_k]]
    fake_words = [w for w, s in sorted_words[-top_k:]]

    logger.info(f"Top real-leaning words (sample): {real_words[:20]}")
    logger.info(f"Top fake-leaning words (sample): {fake_words[:20]}")

    return {
        "real_words": real_words,
        "fake_words": fake_words,
        "scores": word_scores
    }


# ======================
# 2. 情感 / 文体特征提取
# ======================
def extract_emotion_features(text: str, lexicon=None) -> Dict:
    """
    提取情感 / 文体特征
    如果给了 lexicon，会额外统计 real/fake 倾向词特征
    """
    text = str(text)
    text_lower = text.lower()
    
    # 原始手写情感词 —— 可以看成 seed
    strong_positive = [
        'amazing', 'awesome', 'excellent', 'perfect', 'fantastic', 'wonderful',
        'love', 'best', 'great', 'incredible', 'outstanding'
    ]
    strong_negative = [
        'terrible', 'horrible', 'awful', 'worst', 'hate', 'disgusting',
        'pathetic', 'ridiculous', 'garbage', 'trash'
    ]
    
    strong_pos_count = sum(1 for w in strong_positive if w in text_lower)
    strong_neg_count = sum(1 for w in strong_negative if w in text_lower)

    exclamation_count = text.count('!')
    question_count = text.count('?')
    capital_ratio = sum(1 for c in text if c.isupper()) / max(len(text), 1)

    extreme_words = ['always', 'never', 'all', 'none', 'every', 'nothing', 'everything']
    extreme_count = sum(1 for w in extreme_words if w in text_lower)

    personal_pronouns = ['i', 'me', 'my', 'mine', 'we', 'us', 'our']
    personal_count = sum(text_lower.split().count(w) for w in personal_pronouns)

    slang_markers = ['gonna', 'wanna', 'gotta', 'yeah', 'nah', 'yep', 'lol', 'omg']
    slang_count = sum(1 for w in slang_markers if w in text_lower)

    word_list = text_lower.split()
    word_count = len(word_list)

    modifiers = [
        'very', 'really', 'quite', 'extremely', 'absolutely', 'totally',
        'completely', 'definitely', 'certainly'
    ]
    modifier_count = sum(1 for w in modifiers if w in text_lower)
    modifier_density = modifier_count / max(word_count, 1)

    # 数据驱动词典相关特征
    real_word_count = 0
    fake_word_count = 0
    real_fake_score_sum = 0.0

    if lexicon is not None:
        scores = lexicon.get("scores", {})
        tokens = re.findall(r"[A-Za-z']+", text_lower)
        for w in tokens:
            if w in scores:
                s = scores[w]
                real_fake_score_sum += s
                if s > 0:
                    real_word_count += 1
                elif s < 0:
                    fake_word_count += 1

    return {
        'strong_pos_count': strong_pos_count,
        'strong_neg_count': strong_neg_count,
        'emotion_intensity': strong_pos_count + strong_neg_count,
        'exclamation_count': exclamation_count,
        'question_count': question_count,
        'capital_ratio': capital_ratio,
        'extreme_count': extreme_count,
        'personal_count': personal_count,
        'slang_count': slang_count,
        'word_count': word_count,
        'modifier_density': modifier_density,
        'real_word_count': real_word_count,
        'fake_word_count': fake_word_count,
        'real_fake_score_sum': real_fake_score_sum,
    }


def add_emotion_features(df: pd.DataFrame, lexicon=None) -> pd.DataFrame:
    """
    为数据集添加情感特征（可使用数据驱动词典）
    """
    logger.info("提取情感 / 文体特征...")
    
    features = df['text'].apply(lambda x: extract_emotion_features(x, lexicon))
    feature_df = pd.DataFrame(features.tolist())
    
    df = pd.concat([df.reset_index(drop=True), feature_df], axis=1)
    
    # 打印特征统计
    if 'label' in df.columns:
        logger.info("\n情感特征统计（按真实标签分组）:")
        for col in feature_df.columns:
            logger.info(f"\n{col}:")
            logger.info(df.groupby('label')[col].describe())
    
    return df


# ======================
# 3. Dataset
# ======================
class EnhancedReviewDataset(Dataset):
    """增强的评论数据集类，包含情感特征"""
    def __init__(self, texts: List[str], labels: List[int], tokenizer, max_length: int,
                 emotion_features: np.ndarray = None):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.emotion_features = emotion_features

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]

        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )

        item = {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }
        
        if self.emotion_features is not None:
            item['emotion_features'] = torch.tensor(
                self.emotion_features[idx],
                dtype=torch.float32
            )
        
        return item


# ======================
# 4. 配置 & 数据加载
# ======================
def load_config(config_path: str) -> Dict:
    """加载配置文件并确保数值类型正确"""
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    if 'training' in config:
        for key in ['learning_rate', 'weight_decay', 'warmup_ratio', 'max_grad_norm']:
            if key in config['training']:
                config['training'][key] = float(config['training'][key])
        for key in ['batch_size', 'eval_batch_size', 'num_epochs', 'seed']:
            if key in config['training']:
                config['training'][key] = int(config['training'][key])
    
    if 'lora' in config:
        if 'lora_dropout' in config['lora']:
            config['lora']['lora_dropout'] = float(config['lora']['lora_dropout'])
        for key in ['r', 'lora_alpha']:
            if key in config['lora']:
                config['lora'][key] = int(config['lora'][key])
    
    if 'model' in config:
        if 'max_seq_length' in config['model']:
            config['model']['max_seq_length'] = int(config['model']['max_seq_length'])
        if 'num_labels' in config['model']:
            config['model']['num_labels'] = int(config['model']['num_labels'])
    
    return config


def load_data(config: Dict):
    """加载训练和验证数据，并构建 lexicon + 特征"""
    train_df = pd.read_csv(config['data']['train_csv'])
    val_df = pd.read_csv(config['data']['val_csv'])
    
    label_map = {'fake': 0, 'real': 1}
    train_df['label'] = train_df[config['data']['label_column']]
    val_df['label'] = val_df[config['data']['label_column']]
    train_df['label_num'] = train_df['label'].map(label_map)
    val_df['label_num'] = val_df['label'].map(label_map)
    
    # 先用训练集构建数据驱动情感词典
    lexicon = build_data_driven_lexicon(
        train_df,
        text_col=config['data']['text_column'],
        label_col='label_num',
        real_label=1,
        fake_label=0,
        min_df=10,
        top_k=200
    )
    
    # 再用统一的 lexicon 计算 train / val 特征
    train_df = add_emotion_features(train_df, lexicon)
    val_df = add_emotion_features(val_df, lexicon)
    
    logger.info(f"\n训练集大小: {len(train_df)}")
    logger.info(f"验证集大小: {len(val_df)}")
    logger.info(f"训练集标签分布:\n{train_df['label_num'].value_counts()}")
    
    return train_df, val_df, lexicon


# ======================
# 5. metrics & Trainer
# ======================
def compute_metrics(eval_pred):
    """计算评估指标"""
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=1)
    
    accuracy = accuracy_score(labels, predictions)
    f1_macro = f1_score(labels, predictions, average='macro')
    f1_weighted = f1_score(labels, predictions, average='weighted')
    
    return {
        'accuracy': accuracy,
        'f1_macro': f1_macro,
        'f1_weighted': f1_weighted
    }


class CustomTrainer(Trainer):
    """自定义Trainer，用于保存每个epoch的指标到 CSV"""
    def __init__(self, *args, result_csv_path: str, **kwargs):
        super().__init__(*args, **kwargs)
        self.result_csv_path = result_csv_path
        self.results = []
        
    def evaluate(self, *args, **kwargs):
        output = super().evaluate(*args, **kwargs)
        
        epoch = self.state.epoch if self.state.epoch is not None else 0
        
        train_loss = 0
        if self.state.log_history:
            for log_item in reversed(self.state.log_history):
                if 'loss' in log_item:
                    train_loss = log_item['loss']
                    break
        
        result = {
            'epoch': int(epoch),
            'accuracy': output.get('eval_accuracy', 0),
            'f1_macro': output.get('eval_f1_macro', 0),
            'f1_weighted': output.get('eval_f1_weighted', 0),
            'eval_loss': output.get('eval_loss', 0),
            'train_loss': train_loss
        }
        self.results.append(result)
        
        df = pd.DataFrame(self.results)
        df.to_csv(self.result_csv_path, index=False)
        logger.info(
            f"Epoch {epoch}: "
            f"Acc={result['accuracy']:.4f}, "
            f"F1_Macro={result['f1_macro']:.4f}, "
            f"F1_Weighted={result['f1_weighted']:.4f}"
        )
        
        return output


# ======================
# 6. 把情感特征接到 DeBERTa 上
# ======================
class DebertaWithEmotion(nn.Module):
    """
    在 LoRA-DeBERTa 的基础上，额外接入情感特征的头：
    logits_total = logits_text + MLP(emotion_features)
    """
    def __init__(
        self,
        base_model: nn.Module,
        feature_dim: int,
        num_labels: int,
        class_weight: torch.Tensor = None,   # ✅ 新增：类别权重
    ):
        super().__init__()
        self.base_model = base_model
        self.num_labels = num_labels

        # 保存类别权重（注意：这里先放在 CPU，forward 里再搬到 device 上）
        self.class_weight = class_weight

        self.feature_proj = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Linear(feature_dim, feature_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(feature_dim, num_labels)
        )
        # 无权重版本的 loss，可以在没传 class_weight 时用
        self.ce_loss = nn.CrossEntropyLoss()

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        labels=None,
        emotion_features=None,
        **kwargs
    ):
        kwargs.pop("num_items_in_batch", None)
        
        # 调用 LoRA 之后的 DeBERTa
        outputs = self.base_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=None,  # 我们自己算 loss
            **kwargs
        )
        logits = outputs.logits  # [B, num_labels]

        # 情感特征映射到 num_labels 并加到 logits 上
        if emotion_features is not None:
            feat_logits = self.feature_proj(emotion_features)
            logits = logits + feat_logits

        loss = None
        if labels is not None:
            # ✅ 如果有 class_weight，用带权重的 CrossEntropyLoss
            if self.class_weight is not None:
                loss_fct = nn.CrossEntropyLoss(
                    weight=self.class_weight.to(logits.device)
                )
            else:
                loss_fct = self.ce_loss

            loss = loss_fct(
                logits.view(-1, self.num_labels),
                labels.view(-1)
            )

        return SequenceClassifierOutput(
            loss=loss,
            logits=logits,
            hidden_states=outputs.hidden_states if hasattr(outputs, "hidden_states") else None,
            attentions=outputs.attentions if hasattr(outputs, "attentions") else None,
        )

    # ================== 关键修改：保存 + 加载 ==================
    def save_pretrained(self, save_directory: str):
        """
        保存完整模型：
        1）LoRA + DeBERTa 主体 -> 标准 peft/save_pretrained
        2）emotion feature head -> 单独一个文件 emotion_head.pt
        """
        os.makedirs(save_directory, exist_ok=True)

        # 1) 保存带 LoRA 的文本模型
        self.base_model.save_pretrained(save_directory)

        # 2) 保存情感特征头
        head_state = {
            "feature_proj": self.feature_proj.state_dict(),
            "num_labels": self.num_labels,
        }
        torch.save(head_state, os.path.join(save_directory, "emotion_head.pt"))

    @classmethod
    def from_pretrained(
        cls,
        save_directory: str,
        feature_dim: int,
        num_labels: int,
        class_weight: torch.Tensor = None,
        **kwargs,
    ):
        """
        从 save_pretrained 保存的目录中，恢复完整 DebertaWithEmotion：
        - AutoPeftModelForSequenceClassification 加载 LoRA + DeBERTa
        - 再加载 emotion_head.pt
        """
        from peft import AutoPeftModelForSequenceClassification

        # 1) 载入 LoRA+DeBERTa 主体
        base_model = AutoPeftModelForSequenceClassification.from_pretrained(
            save_directory,
            **kwargs,
        )

        # 2) 构造 DebertaWithEmotion
        model = cls(
            base_model=base_model,
            feature_dim=feature_dim,
            num_labels=num_labels,
            class_weight=class_weight,
        )

        # 3) 载入 emotion head
        head_path = os.path.join(save_directory, "emotion_head.pt")
        if os.path.exists(head_path):
            head_state = torch.load(head_path, map_location="cpu")
            if "feature_proj" in head_state:
                model.feature_proj.load_state_dict(head_state["feature_proj"])
        else:
            logger.warning(f"[Warning] emotion_head.pt not found in {head_path}, "
                           f"emotion head will remain randomly initialized.")

        return model



# ======================
# 7. main
# ======================
def main():
    # 读取配置
    config = load_config('config.yaml')
    
    # 你也可以这里手动再微调一下 lr，比如：
    # config['training']['learning_rate'] = 2e-5
    
    set_seed(config['training']['seed'])
    
    os.makedirs(config['output']['dir'], exist_ok=True)
    
    # 加载数据 & 词典
    train_df, val_df, lexicon = load_data(config)
    
    # 全部情感特征列
    emotion_feature_cols = [
        'strong_pos_count', 'strong_neg_count', 'emotion_intensity',
        'exclamation_count', 'question_count', 'capital_ratio',
        'extreme_count', 'personal_count', 'slang_count',
        'word_count', 'modifier_density',
        'real_word_count', 'fake_word_count', 'real_fake_score_sum'
    ]
    
    train_emotion_features = train_df[emotion_feature_cols].values
    val_emotion_features = val_df[emotion_feature_cols].values
    
    # tokenizer
    logger.info("加载 tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(config['model']['path'])
    
    # Dataset
    train_dataset = EnhancedReviewDataset(
        texts=train_df[config['data']['text_column']].tolist(),
        labels=train_df['label_num'].tolist(),
        tokenizer=tokenizer,
        max_length=config['model']['max_seq_length'],
        emotion_features=train_emotion_features
    )
    
    val_dataset = EnhancedReviewDataset(
        texts=val_df[config['data']['text_column']].tolist(),
        labels=val_df['label_num'].tolist(),
        tokenizer=tokenizer,
        max_length=config['model']['max_seq_length'],
        emotion_features=val_emotion_features
    )
    
    # DeBERTa 基模型
    logger.info("加载 DeBERTa 模型...")
    base_model = AutoModelForSequenceClassification.from_pretrained(
        config['model']['path'],
        num_labels=config['model']['num_labels'],
        problem_type="single_label_classification"
    )
    
    # LoRA
    logger.info("配置 LoRA...")
    lora_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=config['lora']['r'],
        lora_alpha=config['lora']['lora_alpha'],
        lora_dropout=config['lora']['lora_dropout'],
        target_modules=config['lora']['target_modules'],
        bias=config['lora']['bias'],
        inference_mode=False
    )
    
    peft_model = get_peft_model(base_model, lora_config)
    peft_model.print_trainable_parameters()

    # ✅ 在这里统计标签数量，并计算 class_weight
    num_fake = int((train_df['label_num'] == 0).sum())
    num_real = int((train_df['label_num'] == 1).sum())
    logger.info(f"标签计数: fake={num_fake}, real={num_real}")

    if num_fake > 0 and num_real > 0:
        raw_ratio = num_real / num_fake          # 原始 real:fake 比例
        weight_fake = min(raw_ratio, 2.5)        # ✅ 给 fake 的权重设个上限 4.0
        weight_real = 1.0
    else:
        weight_fake = 1.0
        weight_real = 1.0

    class_weight = torch.tensor([weight_fake, weight_real], dtype=torch.float32)
    logger.info(f"class_weight = {class_weight.tolist()}")

    feature_dim = train_emotion_features.shape[1]
    model = DebertaWithEmotion(
        base_model=peft_model,
        feature_dim=feature_dim,
        num_labels=config['model']['num_labels'],
        class_weight=class_weight,   # 这里照旧传进去
    )

    
    
    # TrainingArguments
    training_args = TrainingArguments(
        output_dir=config['output']['dir'],
        num_train_epochs=config['training']['num_epochs'],
        per_device_train_batch_size=config['training']['batch_size'],
        per_device_eval_batch_size=config['training']['eval_batch_size'],
        learning_rate=config['training']['learning_rate'],
        weight_decay=config['training']['weight_decay'],
        warmup_ratio=config['training']['warmup_ratio'],
        max_grad_norm=config['training']['max_grad_norm'],
        fp16=config['training']['fp16'],
        eval_strategy="epoch",          # ✅ 正确参数名
        save_strategy="epoch",
        save_total_limit=config['output']['save_total_limit'],
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        logging_dir=f"{config['output']['dir']}/logs",
        logging_steps=50,
        seed=config['training']['seed'],
        report_to="none",
        gradient_checkpointing=config['model']['gradient_checkpointing']
    )
    
    trainer = CustomTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        compute_metrics=compute_metrics,
        result_csv_path=config['output']['result_csv'],
        callbacks=[EarlyStoppingCallback(early_stopping_patience=5)]
    )
    
    # 训练
    logger.info("开始训练...")
    trainer.train()
    
    # 保存模型（保存的是带 LoRA 的底层模型）
    logger.info("保存模型...")
    model.save_pretrained(f"{config['output']['dir']}/final_model")
    tokenizer.save_pretrained(f"{config['output']['dir']}/final_model")
    
    # 最终评估
    logger.info("最终评估...")
    final_metrics = trainer.evaluate()
    logger.info(f"最终指标: {final_metrics}")
    
    # 验证集报告
    logger.info("生成验证集详细报告...")
    val_predictions = trainer.predict(val_dataset)
    val_pred_labels = np.argmax(val_predictions.predictions, axis=1)
    val_true_labels = val_df['label_num'].tolist()
    
    label_names = ['fake', 'real']
    report = classification_report(val_true_labels, val_pred_labels, target_names=label_names)
    logger.info(f"\n验证集分类报告:\n{report}")
    
    val_df['predicted_label'] = [label_names[l] for l in val_pred_labels]
    val_df.to_csv(f"{config['output']['dir']}/val_predictions.csv", index=False)
    
    # 测试集预测（如果存在）
    if os.path.exists(config['data']['test_csv']):
        logger.info("对测试集进行预测...")
        test_df = pd.read_csv(config['data']['test_csv'])
        # 防止测试集没有 label 列，这里造一个 dummy 的
        if config['data']['label_column'] in test_df.columns:
            test_df['label'] = test_df[config['data']['label_column']]
        else:
            test_df['label'] = 'fake'
        
        test_df = add_emotion_features(test_df, lexicon)
        test_emotion_features = test_df[emotion_feature_cols].values
        
        test_dataset = EnhancedReviewDataset(
            texts=test_df[config['data']['text_column']].tolist(),
            labels=[0] * len(test_df),
            tokenizer=tokenizer,
            max_length=config['model']['max_seq_length'],
            emotion_features=test_emotion_features
        )
        
        predictions = trainer.predict(test_dataset)
        pred_labels = np.argmax(predictions.predictions, axis=1)
        
        label_map_reverse = {0: 'fake', 1: 'real'}
        test_df['predicted_label'] = [label_map_reverse[l] for l in pred_labels]
        
        test_df.to_csv(f"{config['output']['dir']}/test_predictions.csv", index=False)
        logger.info(f"测试集预测完成，结果保存至 {config['output']['dir']}/test_predictions.csv")
    
    logger.info("训练完成！")


if __name__ == "__main__":
    main()
