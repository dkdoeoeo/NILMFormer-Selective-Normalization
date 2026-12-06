# NILMFormer：基於電器特性的選擇性平穩化

資料探勘（Data Mining）期末專題。以 KDD 2025 論文 [NILMFormer: Non-Intrusive Load Monitoring that Accounts for Non-Stationarity](https://doi.org/10.1145/3711896.3737251) 為基礎，分析輸入標準化（`z_norm`）及輸出統計量投影（ProjStats）的效益，並探索依電器功耗特性選擇模型配置的依據。

原始專案：[adrienpetralia/NILMFormer](https://github.com/adrienpetralia/NILMFormer)。

## 1. 研究內容

- 冰箱四組消融：獨立控制輸入 `z_norm` 與輸出 ProjStats。四組均保留 TokenStats。
- 將 Original 與 NoInputNorm 延伸至 UKDALE 五種電器，使用 Seed 0、1、2。
- Exp 1：分析完整 ON 事件的長度及運作期間的變異係數（CV）。
- Exp 2：對各電器的 ON 功耗各自進行 K-means（主要 K=2，K=3 為敏感度分析），計算 Persistent Multi-state Run Ratio（PMR）。

| Variant | z_norm | ProjStats | 模型檔案（`baseline_backup/` 下） |
|---|---|---|---|
| Original | ON | ON | `model_original.py` |
| NoInputNorm | OFF | ON | `model_noinputnorm.py` |
| NoOutputDenorm | ON | OFF | `model_nooutputdenorm.py` |
| NoInstanceNorm | OFF | OFF | `model_nonorm.py` |

## 2. 實驗環境
| 項目 | 版本／設備 |
| 作業系統 | Windows（PowerShell） |
| Python | 3.12.14 |
| uv | 0.12.20 |
| PyTorch | 2.6.0+cu126 |
| CUDA（PyTorch build） | 12.6 |
| GPU | NVIDIA GeForce RTX 3060 Laptop GPU |
| xformers | `0.0.29.post3`（pyproject.toml 指定版本） |

先 clone **本課程專案的公開 GitHub repository**（不要 clone 原作者的 repository 來執行本研究）。進入專案根目錄後執行：

```powershell
python -m pip install uv
uv sync --locked
uv run --locked python --version
uv run --locked python -c "import torch; print(torch.__version__); print(torch.version.cuda); print(torch.cuda.is_available())"
```

## 3. 資料集準備

### UKDALE（正式實驗必需）
- 來源：[UK-DALE / Jack Kelly](https://jack-kelly.com/data/)。
- 原專案的下載與解壓說明：[data/UKDALE/README.MD](data/UKDALE/README.MD)。
- 使用含個別電器 `channel_*.dat` 與 `labels.dat` 的版本，依原專案要求將五個家庭放至 `data/UKDALE/House1` 至 `House5`。

```text
data/
└── UKDALE/
    ├── House1/
    │   ├── labels.dat
    │   ├── channel_1.dat
    │   └── ...
    ├── House2/
    │   ├── labels.dat
    │   ├── channel_1.dat
    │   └── ...
    ├── House3/
    ├── House4/
    └── House5/
```

**Dishwasher 標籤修正：** 原始 UKDALE 的 `dish_washer` 與 NILMFormer 預期的 `dishwasher` 可能不一致。本專案 `src/helpers/preprocessing.py` 已在讀取標籤時將前者映射為後者。EDA 的獨立標籤檢查亦使用相同映射，因此無須手動改寫原始 `labels.dat`。確認 House 2 的洗碗機對應 channel 13，且有非零功耗與有效 ON 事件。早期錯誤標籤的洗碗機訓練結果不納入正式比較；彙整表使用 `FIXED_LABELS`。

## 4. 模型實驗設定

依目前 `configs/expes.yaml` 與訓練程式：

| 參數 | 設定 |
|---|---|
| Dataset | UKDALE |
| Sampling rate | 1 min |
| Window size | 128（由本研究執行指令指定，覆蓋 YAML 目前的 256） |
| Seeds | 0, 1, 2 |
| Epochs | 最大 50 |
| Batch size | 64 |
| Early stopping patience | 10 |
| LR scheduler patience | 5 |
| Warm-up epochs | 0 |
| Power / appliance scaling | MaxScaling / SameAsPower |
| Exogenous variables | minute, hour, dow, month |
| Device | cuda |

## 5. 重現 36 次模型實驗

### 5.1 單一實驗

```powershell
uv run --locked -m scripts.run_report_experiment --appliance Fridge --variant noinputnorm --seed 0
```
新權重儲存於 `result_reproduction/`，例如：

```text
result_reproduction/result_noinputnorm/UKDALE_Fridge_1min/128/NILMFormer_0.pt
result_reproduction/result_dishwasher_fixed_noinputnorm/UKDALE_Dishwasher_1min/128/NILMFormer_0.pt
```

預設不覆蓋已存在的 checkpoint。若需要另一次重現，可指定 `--result-root result_reproduction_v2`。

### 5.2 全部正式實驗（PowerShell，需較長運算時間）

```powershell
foreach ($app in @('Fridge','Microwave','Kettle','WashingMachine','Dishwasher')) {
    $variants = @('original','noinputnorm')
    if ($app -eq 'Fridge') { $variants += @('nooutputdenorm','nonorm') }
    foreach ($variant in $variants) {
        foreach ($seed in 0,1,2) {
            uv run --locked -m scripts.run_report_experiment --appliance $app --variant $variant --seed $seed
            if ($LASTEXITCODE -ne 0) { throw "Experiment failed: $app / $variant / $seed" }
        }
    }
}
```
### 5.3 彙整重現結果

```powershell
uv run --locked -m scripts.report_reproduced_results
```
- `result_reproduction/nilmformer_metrics_by_seed.csv`
- `result_reproduction/nilmformer_metrics_summary.csv`

**不需要重新訓練就可以查看本報告原始結果**：repository 根目錄的兩份 `nilmformer_metrics_*.csv` 為已完成實驗的彙整表。請勿直接在沒有舊 checkpoint 的新 clone 中執行舊版 `report_nilmformer_results.py`，它可能用空的或不完整的結果覆寫根目錄 CSV。`compare_seeds.py` 也僅適用於早期指定的洗衣機 checkpoint。

## 6. 重現資料探勘實驗（不需模型權重）

以下指令使用 House 2，並將新輸出寫到獨立目錄，保護已提交的正式分析圖表。

### Exp 1：使用時間與功耗穩定度

```powershell
uv run --locked -m scripts.eda01_appliance_features --house 2 --out result_reproduction/eda01
```

使用原作者的 DataBuilder，以每分鐘功耗及 ON label 為分析單位；接合時間連續的視窗，不跨越缺失時間，排除起訖不明的截尾 ON 事件。比較連續 ON 時間、Duty Cycle、Active Window Ratio、On-state CV 及單次事件內 CV。CV = ON 功耗標準差 / ON 功耗平均值，使用 `ddof=0`。

### Exp 2：K-means 與 PMR

```powershell
uv run --locked -m scripts.eda02_kmeans_only --house 2 --seed 42 --max-fit 1500 --out result_reproduction/eda02_kmeans
```

每種電器各自對 ON 功耗分群，主要 K=2、敏感度 K=3，`n_init=10`。每個情境的擬合筆數取 1500 與符合條件之電器最少 ON 樣本數的較小值；模型擬合後，再將全部 ON 樣本指派到群集。PMR 為一次完整 ON 事件中至少有兩種不同功耗群，各自連續出現至少兩個一分鐘取樣點的事件比例。另比較 Threshold ON、共同有效觀測時間及至少四分鐘事件。

主要輸出：`kmeans_summary.csv`、`kmeans_states.csv`、`coverage.csv`、`label_inventory.csv`、`01_pmr_comparison.png`、`02_power_states.png`。

## 7. 主要結果與限制

以三個 seed 的平均 Test MAE 比較，正值表示移除 `z_norm` 後誤差降低。CV、PMR 使用 House 2、Builder ON、全部有效觀測資料，PMR 使用 K=2。

| 電器 | Original MAE (W) | NoInputNorm MAE (W) | 改善率 | CV | PMR |
|---|---:|---:|---:|---:|---:|
| Fridge | 36.289 | 25.862 | +28.73% | 0.171 | 0.00% |
| Microwave | 6.875 | 5.795 | +15.71% | 0.449 | 1.79% |
| Kettle | 18.118 | 17.457 | +3.64% | 0.371 | 0.13% |
| WashingMachine | 9.643 | 10.217 | −5.95% | 1.296 | 100% |
| Dishwasher | 19.701 | 25.000 | −26.89% | 0.927 | 100% |

目前結果支持低 CV、低 PMR 與移除輸入標準化的平均 MAE 改善方向具有關聯；高 CV、高 PMR 則可能適合保留標準化。這是依五種電器、單一測試家庭事後提出的候選策略，不是已獨立驗證的分類器或因果證明。部分模型結果具有 seed 敏感性，洗衣機的 MR 有所提升；冰箱的 PMR 亦可能因 ON 定義及 K-means 強制分群而偏高。PMR 仍受事件長度及取樣間隔影響。
