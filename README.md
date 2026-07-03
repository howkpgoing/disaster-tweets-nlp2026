# Kaggle: Natural Language Processing with Disaster Tweets

本專案為 Kaggle 競賽 [NLP with Disaster Tweets](https://www.kaggle.com/c/nlp-getting-started) 的實作紀錄。專案目標是透過機器學習與深度學習模型進行二元分類任務，判斷 Twitter 推文是否在描述真實的災難事件。

最終透過 5-Fold 交叉驗證 (Ensemble) 策略，模型在 Public Leaderboard 取得了 **0.84891** 的卓越成績！

## 專案簡介 (Project Overview)

本專案記錄了從傳統機器學習 (TF-IDF) 至預訓練語言模型 (Pre-trained Language Models) 的實驗過程。包含特徵工程、硬體資源限制下的超參數調整、梯度異常處理，以及基於錯誤分析 (Error Analysis) 進行的模型特徵最佳化。

## 技術堆疊 (Tech Stack)

* **語言:** Python
* **深度學習框架:** PyTorch
* **自然語言處理:** Hugging Face `transformers` (BERT, DeBERTa, RoBERTa)
* **傳統機器學習:** Scikit-learn (Logistic Regression, TF-IDF, K-Fold)
* **資料處理:** Pandas, NumPy

## 歷程與策略演進 (Strategy Evolution)

### 1. 基準模型建立 (TF-IDF + Logistic Regression)
* **策略：** 使用傳統 NLP 技術建立基準線 (Baseline)。
* **特徵工程：** 針對文字屬性，手動加入 `text_len` 與 `word_count` 特徵，並配合 `StandardScaler` 進行數值特徵縮放。
* **結果：** 模型驗證分數 (F1 Score) 約為 0.74。

### 2. 預訓練語言模型導入 (BERT)
* **策略：** 導入 `bert-base-uncased` 模型以提取語意特徵。
* **硬體適配：** 在顯示卡記憶體 (VRAM) 限制下，將 `max_length` 設為 64 並調降 Batch Size 以符合硬體規格。
* **結果：** Public Score 提升至 0.827。

### 3. 模型轉換與環境相容性處理 (DeBERTa)
* **相容性處理：** 測試 `microsoft/deberta-v3-base` 模型時，處理了權重讀取的安全限制 (CVE-2025-32434) 與 CUDA 版本匹配問題，設定 `use_safetensors=True`。
* **訓練穩定性調整：** 針對訓練過程中出現的梯度異常 (NaN) 與收斂停滯現象，實作了調降 Learning Rate、Gradient Clipping (梯度裁剪) 與 Learning Rate Warmup 等設定。

### 4. 最終模型選擇與特徵實驗 (RoBERTa)
* **策略轉換：** 考量訓練穩定性，最終選擇 `roberta-base` 模型作為主要架構。
* **錯誤分析 (Error Analysis)：** 建立分析腳本，比對 False Positives 與 False Negatives，以檢視資料集潛在的標籤雜訊 (Label Noise)。
* **特徵拼接實驗：** 曾嘗試將 `keyword` 與 `location` 欄位透過分隔符號拼接到推文內文前，但導致 Validation F1 下降。評估後認為，過度人為干預的結構化標記破壞了自然語言的原始語法結構，進而影響注意力機制 (Attention Mechanism) 的表現。
* **最終設定：** 移除所有拼接特徵，僅輸入原始文字。該單一模型最終之 Public Score 為 0.83236。

### 5. 極限榨取：5-Fold 交叉驗證 (Ensemble) 實驗
* **策略：** 為了進一步提升模型泛化能力並降低過擬合風險，實作了 5-Fold Cross Validation，並將 5 個 RoBERTa 模型的預測結果進行投票平均 (Ensemble)。
* **結果觀察：** 在本地端嚴格驗證下，5-Fold 的整體 OOF (Out-of-Fold) F1 Score 落於 0.7928 左右，看似低於單一最佳模型。
* **實戰洞察 (The Breakthrough)：** 儘管本地 CV 分數下降，但 Ensemble 投票機制在未知的測試集 (Public Leaderboard) 上展現了強大的穩定性與容錯率。這印證了 Kaggle 實戰中「Local CV 不完全等於 LB」的經驗法則。
* **最終結果：** 模型在 Kaggle Public Leaderboard 上的分數一舉暴衝至 **0.84891**，達成重大突破！

## 專案結構 (Project Structure)
```text
disaster_tweets/
│
├── README.md                  # 專案說明與歷程紀錄
├── baseline.py                # 傳統 ML 基準模型 (TF-IDF + LR)
├── bert_pytorch_baseline.py   # PyTorch LLM 模型 (包含 RoBERTa 訓練與錯題本分析)
├── kaggle_journey_summary.md  # 實驗過程與學習筆記
└── data/                      # 存放 train.csv, test.csv (未上傳至 GitHub)
```

## 如何執行 (How to Run)

1. 複製本專案：
   ```bash
   git clone [https://github.com/你的帳號/disaster-tweets-nlp2026.git](https://github.com/你的帳號/disaster-tweets-nlp.git)
   cd disaster-tweets-nlp
   ```
2. 安裝依賴套件：
   ```bash
   pip install torch pandas numpy scikit-learn transformers tqdm
   ```
3. 執行 RoBERTa 模型訓練與錯題本分析：
   ```bash
   python bert_pytorch_baseline.py
   ```
