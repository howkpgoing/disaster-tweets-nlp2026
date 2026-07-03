# 1. 匯入套件與設定
import torch
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from tqdm import tqdm

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"目前使用的運算設備: {device}")

# 2. 讀取與處理資料 (特徵拼接)
print("Loading data...")
train_df = pd.read_csv("train.csv")
test_df = pd.read_csv("test.csv")
submission = pd.read_csv("sample_submission.csv")

def create_combined_text(df):
    df['text'] = df['text'].fillna("")
    # 🚀 壯士斷腕：拔掉所有會破壞文法結構的 keyword 與 location
    # 既然 RoBERTa 有「文法潔癖」，我們就只餵給它最原汁原味的自然推文！
    df['combined_text'] = df['text']
    return df

train_df = create_combined_text(train_df)
test_df = create_combined_text(test_df)

train_texts, val_texts, train_labels, val_labels = train_test_split(
    train_df['combined_text'].tolist(), 
    train_df['target'].tolist(), 
    test_size=0.2, 
    random_state=42, 
    stratify=train_df['target']
)
test_texts = test_df['combined_text'].tolist()

print(f"訓練集數量: {len(train_texts)}, 驗證集數量: {len(val_texts)}")

# 3. Tokenizer 與 Dataset
print("載入 RoBERTa Tokenizer...")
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
            text,
            add_special_tokens=True,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        item = {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten()
        }
        
        if self.labels is not None:
            item['labels'] = torch.tensor(self.labels[idx], dtype=torch.long)
            
        return item

BATCH_SIZE = 8
train_dataset = TweetDataset(train_texts, train_labels)
val_dataset = TweetDataset(val_texts, val_labels)
test_dataset = TweetDataset(test_texts)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

# 4. 載入模型與優化器
print("載入預訓練的 RoBERTa 模型...")
model = AutoModelForSequenceClassification.from_pretrained(
    'roberta-base', 
    num_labels=2,
    use_safetensors=True 
)
model.to(device) 

optimizer = AdamW(model.parameters(), lr=2e-5)
EPOCHS = 2 

# 5. 訓練迴圈
print("開始訓練神經網路...")
for epoch in range(EPOCHS):
    model.train()
    total_train_loss = 0
    
    train_progress = tqdm(train_loader, desc=f"Epoch {epoch+1} 訓練中")
    
    for batch_idx, batch in enumerate(train_progress):
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)
        
        optimizer.zero_grad() 
        
        outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
        loss = outputs.loss
        
        loss.backward()
        optimizer.step()
        
        total_train_loss += loss.item()
        train_progress.set_postfix({'Loss': f"{loss.item():.4f}"})
            
    avg_train_loss = total_train_loss / len(train_loader)
    
    # 驗證階段
    model.eval()
    val_preds = []
    val_true = []
    
    with torch.no_grad():
        for batch in tqdm(val_loader, desc=f"Epoch {epoch+1} 驗證中"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            outputs = model(input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            
            val_preds.extend(preds)
            val_true.extend(labels.cpu().numpy())
            
    val_f1 = f1_score(val_true, val_preds)
    print(f"\n=== Epoch {epoch+1} 結束 | Avg Train Loss: {avg_train_loss:.4f} | Validation F1: {val_f1:.4f} ===\n")

# 6. 預測與輸出
print("預測測試集資料...")
model.eval()
test_preds = []

with torch.no_grad():
    for batch in tqdm(test_loader, desc="預測測試集中"):
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        
        outputs = model(input_ids, attention_mask=attention_mask)
        logits = outputs.logits
        preds = torch.argmax(logits, dim=1).cpu().numpy()
        test_preds.extend(preds)

submission['target'] = test_preds
submission.to_csv("submission_roberta.csv", index=False)
print("RoBERTa 預測檔 submission_roberta.csv 儲存成功！")

# 7. 錯題本分析
print("\n" + "="*40)
print("=== 錯題本分析 ===")
print("="*40)

val_analysis_df = pd.DataFrame({
    'text': val_texts,
    'true_label': val_true,
    'pred_label': val_preds
})

fp_df = val_analysis_df[(val_analysis_df['true_label'] == 0) & (val_analysis_df['pred_label'] == 1)]
fn_df = val_analysis_df[(val_analysis_df['true_label'] == 1) & (val_analysis_df['pred_label'] == 0)]

print(f"\n[假警報 False Positives] 真實沒事，但判定為災難 (共 {len(fp_df)} 筆)")
for idx, row in fp_df.sample(min(5, len(fp_df)), random_state=42).iterrows():
    print(f"- {row['text']}")

print(f"\n[漏報 False Negatives] 真實災難，但沒發現 (共 {len(fn_df)} 筆)")
for idx, row in fn_df.sample(min(5, len(fn_df)), random_state=42).iterrows():
    print(f"- {row['text']}")