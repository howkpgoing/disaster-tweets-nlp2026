import torch
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from tqdm import tqdm

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"目前使用的運算設備: {device}")

# 1. 讀取與處理資料 (回歸純文字，不加干擾特徵)
print("Loading data...")
train_df = pd.read_csv("train.csv")
test_df = pd.read_csv("test.csv")
submission = pd.read_csv("sample_submission.csv")

train_df['text'] = train_df['text'].fillna("")
test_df['text'] = test_df['text'].fillna("")

# 2. Tokenizer 與 Dataset 定義
tokenizer = AutoTokenizer.from_pretrained('roberta-base')

class TweetDataset(Dataset):
    def __init__(self, texts, labels=None, max_length=64):
        self.texts = texts
        self.labels = labels
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        encoding = tokenizer(
            text, add_special_tokens=True, max_length=self.max_length,
            padding='max_length', truncation=True, return_tensors='pt'
        )
        
        item = {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten()
        }
        
        if self.labels is not None:
            item['labels'] = torch.tensor(self.labels[idx], dtype=torch.long)
            
        return item

# 3. 5-Fold 交叉驗證與訓練設定
N_SPLITS = 5
BATCH_SIZE = 8
EPOCHS = 2

skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=42)
oof_preds = np.zeros(len(train_df))
test_preds_probs = np.zeros(len(test_df)) 

test_dataset = TweetDataset(test_df['text'].tolist())
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

print(f"\n啟動 {N_SPLITS}-Fold 交叉驗證訓練...")

# 開始 5 輪迴圈
for fold, (train_idx, val_idx) in enumerate(skf.split(train_df, train_df['target'])):
    print(f"\n{'='*20} Fold {fold + 1} {'='*20}")
    
    # 切分此 Fold 的訓練與驗證資料
    train_texts = train_df['text'].iloc[train_idx].tolist()
    train_labels = train_df['target'].iloc[train_idx].tolist()
    val_texts = train_df['text'].iloc[val_idx].tolist()
    val_labels = train_df['target'].iloc[val_idx].tolist()
    
    train_dataset = TweetDataset(train_texts, train_labels)
    val_dataset = TweetDataset(val_texts, val_labels)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    # 初始化全新模型 (確保每個 Fold 都是從頭開始學)
    model = AutoModelForSequenceClassification.from_pretrained('roberta-base', num_labels=2, use_safetensors=True)
    model.to(device)
    optimizer = AdamW(model.parameters(), lr=2e-5)
    
    # 訓練階段
    for epoch in range(EPOCHS):
        model.train()
        for batch in tqdm(train_loader, desc=f"Fold {fold+1} - Epoch {epoch+1} 訓練中"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            optimizer.zero_grad()
            outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss
            loss.backward()
            optimizer.step()
            
    # 驗證階段 (取得預測機率)
    model.eval()
    val_fold_preds = []
    with torch.no_grad():
        for batch in tqdm(val_loader, desc=f"Fold {fold+1} 驗證中"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            outputs = model(input_ids, attention_mask=attention_mask)
            
            probs = torch.softmax(outputs.logits, dim=1)[:, 1].cpu().numpy()
            val_fold_preds.extend(probs)
            
    oof_preds[val_idx] = val_fold_preds
    
    fold_f1 = f1_score(val_labels, (np.array(val_fold_preds) >= 0.5).astype(int))
    print(f"Fold {fold+1} 驗證 F1: {fold_f1:.4f}")
    
    # 測試集預測階段 (模型投票)
    fold_test_preds = []
    with torch.no_grad():
        for batch in tqdm(test_loader, desc=f"Fold {fold+1} 預測測試集"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            outputs = model(input_ids, attention_mask=attention_mask)
            
            probs = torch.softmax(outputs.logits, dim=1)[:, 1].cpu().numpy()
            fold_test_preds.extend(probs)
            
    # 累積投票機率
    test_preds_probs += np.array(fold_test_preds) / N_SPLITS

# 4. 輸出總結果
overall_f1 = f1_score(train_df['target'], (oof_preds >= 0.5).astype(int))
print(f"\n{'='*40}")
print(f" 5-Fold 交叉驗證總 F1 分數: {overall_f1:.4f}")
print(f"{'='*40}")

submission['target'] = (test_preds_probs >= 0.5).astype(int)
submission.to_csv("submission_roberta_5fold.csv", index=False)
print("5-Fold RoBERTa 預測檔 submission_roberta_5fold.csv 儲存成功！")