# test_emotion.py
# -*- coding: utf-8 -*-
import os
import torch
import pandas as pd
from torch.utils.data import DataLoader
from tqdm import tqdm

from transformers import AutoTokenizer

# 引入训练脚本里的函数 / 类
from train_emotion import (
    load_config,
    build_data_driven_lexicon,
    add_emotion_features,
    EnhancedReviewDataset,
    DebertaWithEmotion,
)

# 和训练时一致的情感特征列
EMOTION_FEATURE_COLS = [
    'strong_pos_count', 'strong_neg_count', 'emotion_intensity',
    'exclamation_count', 'question_count', 'capital_ratio',
    'extreme_count', 'personal_count', 'slang_count',
    'word_count', 'modifier_density',
    'real_word_count', 'fake_word_count', 'real_fake_score_sum'
]


def main():
    # ================== 路径与配置 ==================
    CONFIG_PATH = "config.yaml"
    MODEL_DIR = "/home/xuehaoyu/work/llm_fakereview_cls/output_emotion2/final_model"
    DATA_DIR = "/home/xuehaoyu/work/llm_fakereview_cls/data"
    TEST_CSV = os.path.join(DATA_DIR, "test_data_no_label-new.csv")   # 如果文件名不是 test.csv，这里改
    OUTPUT_CSV = os.path.join(MODEL_DIR, "result.csv")

    ID_COL = "id"   # 测试集里样本编号列名，如果不是 id，在这里改

    config = load_config(CONFIG_PATH)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    # ============ 1. 用训练集重新构建 lexicon ============
    train_df = pd.read_csv(config["data"]["train_csv"])
    label_map = {"fake": 0, "real": 1}
    train_df["label"] = train_df[config["data"]["label_column"]]
    train_df["label_num"] = train_df["label"].map(label_map)

    lexicon = build_data_driven_lexicon(
        train_df,
        text_col=config["data"]["text_column"],
        label_col="label_num",
        real_label=1,
        fake_label=0,
        min_df=10,
        top_k=200,
    )

    # ============ 2. 读取测试集，抽取情感特征 ============
    # 编码有问题的话可以试 encoding="latin1" 或 "gbk"
    test_df = pd.read_csv(TEST_CSV, encoding="latin1")
    if ID_COL not in test_df.columns:
        raise ValueError(f"测试集文件 {TEST_CSV} 中没有列 '{ID_COL}'，请检查列名。")

    test_df = add_emotion_features(test_df, lexicon)
    test_emotion_features = test_df[EMOTION_FEATURE_COLS].values

    # ============ 3. 构造 Dataset & DataLoader ============
    tokenizer = AutoTokenizer.from_pretrained(config["model"]["path"])

    dummy_labels = [0] * len(test_df)  # 推理用不上 label，随便造个
    test_dataset = EnhancedReviewDataset(
        texts=test_df[config["data"]["text_column"]].tolist(),
        labels=dummy_labels,
        tokenizer=tokenizer,
        max_length=config["model"]["max_seq_length"],
        emotion_features=test_emotion_features,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=config["training"]["eval_batch_size"],
        shuffle=False,
    )

    # ============ 4. 加载完整 DebertaWithEmotion ============
    feature_dim = len(EMOTION_FEATURE_COLS)

    model = DebertaWithEmotion.from_pretrained(
        MODEL_DIR,
        feature_dim=feature_dim,
        num_labels=config["model"]["num_labels"],
        class_weight=None,   # 推理不需要 loss 权重
        torch_dtype=torch.float16 if config["training"].get("fp16", False) else None,
    )

    model.to(device)
    model.eval()

    # ============ 5. 推理 ============
    all_preds = []

    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Predicting"):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            emotion_features = batch["emotion_features"].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                emotion_features=emotion_features,
            )
            logits = outputs.logits
            preds = torch.argmax(logits, dim=-1)
            all_preds.extend(preds.cpu().tolist())

    # 0 -> fake, 1 -> real
    id_list = test_df[ID_COL].tolist()
    label_map_reverse = {0: "fake", 1: "real"}
    pred_labels = [label_map_reverse[p] for p in all_preds]

    # ============ 6. 保存为 result.csv ============
    result_df = pd.DataFrame({
        "id": id_list,
        "label": pred_labels,
    })
    result_df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")
    print(f"预测结果已保存到: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
