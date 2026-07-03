# %% 
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler # 🚀 引入特徵縮放工具
import scipy.sparse as sp


# %% 
print("Loading data...")
train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")
submission = pd.read_csv("sample_submission.csv")

train['text'] = train['text'].fillna("")
test['text'] = test['text'].fillna("")
print(f"Train shape: {train.shape}, Test shape: {test.shape}")

# %% 
N_SPLITS = 5
skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=42)

oof_preds = np.zeros(len(train))
test_preds = np.zeros(len(test))

# %% 
# ... existing code ...
# %% 
# 3. 開始 5-Fold 循環訓練 (加入人工特徵工程)

print(f"Starting {N_SPLITS}-Fold Cross Validation with Feature Engineering...")

# 🚀 【新增特徵 1】計算每條推文的字元長度
train['text_len'] = train['text'].apply(len)
test['text_len'] = test['text'].apply(len)

# 🚀 【新增特徵 2】計算推文包含幾個單字
train['word_count'] = train['text'].apply(lambda x: len(x.split()))
test['word_count'] = test['text'].apply(lambda x: len(x.split()))

for fold, (train_idx, val_idx) in enumerate(skf.split(train, train['target'])):
    
    # 切分訓練集與驗證集
    X_train_text = train['text'].iloc[train_idx]
    y_train = train['target'].iloc[train_idx]
    X_val_text = train['text'].iloc[val_idx]
    y_val = train['target'].iloc[val_idx]
    
    # 切分我們剛做好的手動特徵
    X_train_manual = train[['text_len', 'word_count']].iloc[train_idx].values
    X_val_manual = train[['text_len', 'word_count']].iloc[val_idx].values
    X_test_manual = test[['text_len', 'word_count']].values
    
    # 🚀 【關鍵修復：特徵縮放】
    # 把長度和字數「壓縮」到跟 TF-IDF 相似的比例，避免模型被大數字誤導
    scaler = StandardScaler()
    X_train_manual_scaled = scaler.fit_transform(X_train_manual)
    X_val_manual_scaled = scaler.transform(X_val_manual)
    X_test_manual_scaled = scaler.transform(X_test_manual)
    
    # 文字轉向量 (TF-IDF)
    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    X_train_tfidf = vectorizer.fit_transform(X_train_text)
    X_val_tfidf = vectorizer.transform(X_val_text)
    X_test_tfidf = vectorizer.transform(test['text'])
    
    # 🚀 【矩陣拼接】注意！這裡要改拼 "_scaled" 壓縮過後的手動特徵
    X_train_combined = sp.hstack((X_train_tfidf, X_train_manual_scaled))
    X_val_combined = sp.hstack((X_val_tfidf, X_val_manual_scaled))
    X_test_combined = sp.hstack((X_test_tfidf, X_test_manual_scaled))
    
    # 宣告模型並訓練
    model = LogisticRegression(C=1.0, max_iter=2000)
    model.fit(X_train_combined, y_train)
    
    # 預測並儲存機率
    val_pred = model.predict_proba(X_val_combined)[:, 1]
    oof_preds[val_idx] = val_pred
    
    # 🚀 確保有這一行！取得當前這 1 折的 Test 預測機率
    test_pred = model.predict_proba(X_test_combined)[:, 1]
    
    # 把當前這 1 折的機率除以 5，累加進總得分板
    test_preds += test_pred / N_SPLITS
    
    # 計算當前 fold 分數
    fold_score = f1_score(y_val, (val_pred >= 0.5).astype(int))
    print(f"Fold {fold} - F1 Score: {fold_score:.4f}")
# %% 
cv_score = f1_score(train['target'], (oof_preds >= 0.5).astype(int))
print(f"\n::: Overall Local CV F1 Score: {cv_score:.4f} :::")

submission['target'] = (test_preds >= 0.5).astype(int)
submission.to_csv("submission_baseline.csv", index=False)
print("Submission file saved successfully!")

'''
# 找出模型完全猜錯的極端案例
# %% 
train['pred_prob'] = oof_preds
errors = train[(train['target'] == 1) & (train['pred_prob'] < 0.2)]
print(errors[['text', 'pred_prob']].head(10))
'''
'''
# %% 
# 4. 自動化網格搜尋與 5-Fold CV 完整實作
print("\n=== 啟動自動化參數搜尋 ===")

# 定義你想測試的參數範圍
features_to_test = [3000, 5000, 8000]
ngrams_to_test = [(1, 1), (1, 2), (1, 3)]

best_cv = 0
best_config = {}

# 外層迴圈：遍歷所有的參數組合
for max_f in features_to_test:
    for ngram in ngrams_to_test:
        print(f"\n[測試組合] max_features={max_f}, ngram_range={ngram}")
        
        # 每次測試新的參數組合，都要準備一個乾淨的 OOF 陣列
        oof_preds_search = np.zeros(len(train))
        
        # 內層迴圈：核心的 5 折交叉驗證 (KFold)
        for fold, (train_idx, val_idx) in enumerate(skf.split(train, train['target'])):
            
            # 1. 切分訓練集與驗證集
            X_train_fold = train['text'].iloc[train_idx]
            y_train_fold = train['target'].iloc[train_idx]
            X_val_fold = train['text'].iloc[val_idx]
            y_val_fold = train['target'].iloc[val_idx]
            
            # 2. 特徵工程 (載入外層迴圈正在測試的參數)
            vectorizer = TfidfVectorizer(
                max_features=max_f, 
                ngram_range=ngram,
                stop_words='english', # 加上我們剛剛學到的停用詞過濾
                min_df=2
            )
            # 注意：fit_transform 只能用在訓練集，驗證集只能 transform
            X_train_vec = vectorizer.fit_transform(X_train_fold)
            X_val_vec = vectorizer.transform(X_val_fold)
            
            # 3. 宣告模型並訓練
            model = LogisticRegression(C=1.0, max_iter=1000)
            model.fit(X_train_vec, y_train_fold)
            
            # 4. 預測驗證集，並將機率填入對應的 OOF 索引位置
            val_pred = model.predict_proba(X_val_vec)[:, 1]
            oof_preds_search[val_idx] = val_pred
            
        # 5. 當 5 折全部跑完後，計算這組參數的整體 OOF 分數
        current_cv = f1_score(train['target'], (oof_preds_search >= 0.5).astype(int))
        print(f"-> 該組合 Overall Local CV F1: {current_cv:.4f}")
        
        # 6. 如果分數破紀錄，就更新最佳配置
        if current_cv > best_cv:
            best_cv = current_cv
            best_config = {'max_features': max_f, 'ngram_range': ngram}

# %%
# 輸出最終的冠軍參數
print(f"\n🏆 自動搜尋完成！")
print(f"最完美配方為: {best_config}")
print(f"最高 Local CV 分數: {best_cv:.4f}")
'''