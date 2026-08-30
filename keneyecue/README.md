# KenEyeCue 盲測管線 v1.0

三步驟盲測流程，驗證「眉眼校準」前後第一印象感受差異。

## 流程

```
validate_photos.py → build_survey.py → [蒐集回應] → analyze.py
```

### Step 1 — 驗證照片 (`validate_photos.py`)

檢查每一案件的 before/after 照片：
- 檔案存在、可讀取
- 解析度 >= 800×600
- 前後長寬比一致（5% 容差）
- 前後曝光一致（25% 容差）
- 臉部角度/距離一致（mediapipe，選裝，降級為 WARN）

```bash
cd keneyecue
python validate_photos.py --cases cases.csv
```

### Step 2 — 建立盲測問卷 (`build_survey.py`)

- 以 SHA-256 雜湊產生匿名 ID（不遞增、不含日期或案號）
- 洗牌並確保同案 before/after 至少間隔 3 個位置
- 輸出：`survey/*.jpg`、`out/survey_manifest.csv`、`keys/answer_key_<seed>.csv`

```bash
python build_survey.py --cases cases.csv --seed 42
```

### Step 3 — 分析回應 (`analyze.py`)

- 支援長格式與寬格式回應 CSV
- 偵測並排除 straightliner（所有分數相同的評分者）
- 解盲、計算每案每指標的 before/after 差值
- 輸出：`out/<case_id>_delta.png`、`out/<case_id>_delta.csv`、`out/<case_id>_block.md`、`out/aggregate.csv`

```bash
python analyze.py --responses responses.csv --answer-key keys/answer_key_42.csv
```

## 安全護欄

| 條件 | 處理 |
|------|------|
| `consent_signed != Y` | 永不納入問卷 |
| 有效評分人數 < 30 | 標記「僅供內部參考」 |
| 累積案例數 < 20 | 標記「不足以進行統計推論」 |
| 每份輸出 | 附加固定免責聲明 |

## 目錄結構

```
keneyecue/
  cases.csv              ← 案件清單（case_id, consent_signed, notes）
  photos/<case_id>/      ← before.jpg + after.jpg
  survey/                ← 盲測照片（匿名檔名）  ← .gitignore
  out/                   ← 分析輸出              ← .gitignore
  keys/                  ← 解答鍵（密封）        ← .gitignore
```

## 評分指標

1. 專業感
2. 親和力
3. 可信賴度
4. 精緻感
5. 整體第一印象

全程無任何命理欄位、命理語言或命理輸出。

## 安裝

```bash
pip install -r requirements.txt
```

mediapipe 與 opencv-python 為選裝，未安裝時臉部檢查降級為 WARN。
