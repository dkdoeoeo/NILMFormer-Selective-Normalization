# NILMFormer：基於電器特性的選擇性平穩化

資料探勘（Data Mining）期末專題。以 KDD 2025 論文 [NILMFormer: Non-Intrusive Load Monitoring that Accounts for Non-Stationarity](https://doi.org/10.1145/3711896.3737251) 為基礎，分析輸入標準化（`z_norm`）及輸出統計量投影（ProjStats）的效益，並探索依電器功耗特性選擇模型配置的依據。

原始專案：[adrienpetralia/NILMFormer](https://github.com/adrienpetralia/NILMFormer)。本 repository 為課程改良版本，非原作者的官方發行版；原始 README 另存為 [README_upstream.md](README_upstream.md)。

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

正式模型實驗共 12 組配置 × 3 seeds = 36 次訓練。`model_rawbranch.py` 及早期 GMM 分析為探索版本，不納入正式比較。

## 2. 實驗環境

下表為整理時確認的本機環境，非所有平台的最低需求。

| 項目 | 版本／設備 |
|---|---|
| 作業系統 | Windows（PowerShell） |
| Python | 3.12.14 |
| uv | 0.12.20 |
| PyTorch | 2.6.0+cu126 |
| CUDA（PyTorch build） | 12.6 |
| GPU | NVIDIA GeForce RTX 3060 Laptop GPU |
| xformers | `0.0.29.post3`（pyproject.toml 指定版本） |

使用 `pyproject.toml`、`uv.lock` 及 `.python-version` 管理環境。建議 NVIDIA CUDA 相容環境；目前未驗證 CPU-only 或其他平台的訓練流程。

先 clone **本課程專案的公開 GitHub repository**（不要 clone 原作者的 repository 來執行本研究）。進入專案根目錄後執行：

```powershell
python -m pip install uv
uv sync --locked
uv run --locked python --version
uv run --locked python -c "import torch; print(torch.__version__); print(torch.version.cuda); print(torch.cuda.is_available())"
```

如果鎖定檔不相容、CUDA 無法使用或套件無法安裝，先檢查 Python 版本、NVIDIA driver 及 `uv.lock`，不要直接將版本全部更新後宣稱與原實驗完全一致。`--locked` 避免悄悄更新鎖定檔。

## 3. 資料集準備

原始資料、虛擬環境及訓練權重不放入 Git。請自行下載公開資料集並遵守其授權條件。

### UKDALE（正式實驗必需）

- 來源：[UK-DALE / Jack Kelly](https://jack-kelly.com/data/)。
- 原專案的下載與解壓說明：[data/UKDALE/README.MD](data/UKDALE/README.MD)。
- 使用含個別電器 `channel_*.dat` 與 `labels.dat` 的版本，依原專案要求將五個家庭放至 `data/UKDALE/House1` 至 `House5`（注意大小寫；若下載內容使用其他名稱請調整資料夾名稱）。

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

### REFIT（選用）

[REFIT Electrical Load Measurements (Cleaned)](https://pureportal.strath.ac.uk/en/datasets/refit-electrical-load-measurements-cleaned)。依 [data/REFIT/README.MD](data/REFIT/README.MD) 將 `CLEAN_HOUSE*.csv` 放至 `data/REFIT/RAW_DATA_CLEAN/`，保留原專案提供的 `HOUSES_Labels`。本報告的消融、五電器比較與 EDA 均使用 UKDALE，故重現正式結果不需下載 REFIT。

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

模型超參數由 `configs/models.yaml` 讀取，家庭切分由 `configs/datasets.yaml` 讀取。原始訓練程式使用 House 1、3、4、5 的資料作為訓練與驗證來源，依 seed 以 `perc_house_test=0.2` 切分；House 2 為測試資料。訓練程式也保留原本以 `data`（五個家庭資料）呼叫 scaler 的做法，未改變縮放流程。若需要嚴格的 training-only fit 實驗，應另外設計、重新訓練，不可與本報告數值混為一談。

所有種子會設定 NumPy、Python random、PyTorch 與 CUDA 的 seed，並設定 cuDNN deterministic、關閉 benchmark。這不能保證不同 GPU、套件版本或資料版本得到逐位完全相同的結果。

## 5. 重現 36 次模型實驗

過去實驗透過手動替換 `src/nilmformer/model.py` 切換版本；整理時該檔案為 NoInputNorm 版本，因此正式重現請使用以下新入口，而非直接執行舊入口。為方便重現，新增 `scripts/run_report_experiment.py`：它直接載入 `baseline_backup/` 中既有模型類別，沿用 `scripts/run_one_expe.py` 的訓練流程，並使用獨立的結果路徑。這個整理不改動四種模型的 forward 或初始化（包含原有的 NoInstanceNorm 與 NoOutputDenorm 在 ProjStats2 宣告上的差異）。

### 5.1 先檢查設定（不訓練、不寫檔）

```powershell
uv run --locked -m scripts.run_report_experiment --appliance Fridge --variant original --seed 0 --dry-run
uv run --locked -m scripts.run_report_experiment --appliance Dishwasher --variant noinputnorm --seed 0 --dry-run
```

### 5.2 單一實驗

```powershell
uv run --locked -m scripts.run_report_experiment --appliance Fridge --variant noinputnorm --seed 0
```

移除 `--dry-run` 才會真正訓練。允許的電器名稱：`Fridge`、`Microwave`、`Kettle`、`WashingMachine`、`Dishwasher`。允許的版本：`original`、`noinputnorm`、`nooutputdenorm`、`nonorm`（後兩者只用於冰箱）。

新權重儲存於 `result_reproduction/`，例如：

```text
result_reproduction/result_noinputnorm/UKDALE_Fridge_1min/128/NILMFormer_0.pt
result_reproduction/result_dishwasher_fixed_noinputnorm/UKDALE_Dishwasher_1min/128/NILMFormer_0.pt
```

預設不覆蓋已存在的 checkpoint。若需要另一次重現，可指定 `--result-root result_reproduction_v2`。正式報告的舊權重、舊 CSV 不會被這個訓練入口改寫。

### 5.3 全部正式實驗（PowerShell，需較長運算時間）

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

已有 checkpoint 時不要直接執行整個迴圈，請只補跑缺少的組別或使用新的 `--result-root`。

### 5.4 彙整重現結果

```powershell
uv run --locked -m scripts.report_reproduced_results
```

若訓練時指定其他 `--result-root`，此處也要指定同一個路徑。彙整程式先檢查 36 個 checkpoint，之後沿用 `report_nilmformer_results.py` 的指標讀取與 mean ± sample SD 計算。新 CSV 會留在結果根目錄內：

- `result_reproduction/nilmformer_metrics_by_seed.csv`
- `result_reproduction/nilmformer_metrics_summary.csv`

只載入自己產生或可信任來源的 `.pt` 檔案，原彙整程式使用 `torch.load(..., weights_only=False)`。

**不需要重新訓練就可以查看本報告原始結果**：repository 根目錄的兩份 `nilmformer_metrics_*.csv` 為已完成實驗的彙整表。請勿直接在沒有舊 checkpoint 的新 clone 中執行舊版 `report_nilmformer_results.py`，它可能用空的或不完整的結果覆寫根目錄 CSV。`compare_seeds.py` 也僅適用於早期指定的洗衣機 checkpoint。

## 6. 重現資料探勘實驗（不需模型權重）

以下指令使用 House 2，並將新輸出寫到獨立目錄，保護已提交的正式分析圖表。

### Exp 1：使用時間與功耗穩定度

```powershell
uv run --locked -m scripts.eda01_appliance_features --house 2 --out result_reproduction/eda01
```

使用原作者的 DataBuilder，以每分鐘功耗及 ON label 為分析單位；接合時間連續的視窗，不跨越缺失時間，排除起訖不明的截尾 ON 事件。比較連續 ON 時間、Duty Cycle、Active Window Ratio、On-state CV 及單次事件內 CV。CV = ON 功耗標準差 / ON 功耗平均值，使用 `ddof=0`。

主要輸出：`appliance_features.csv`、`activation_runs.csv`、`label_inventory.csv`、`01_power_waveforms.png`、`02_activation_durations.png`。逐事件時間紀錄 `activation_runs.csv` 可本機重新產生，不隨 repository 公開。

### Exp 2：K-means 與 PMR

```powershell
uv run --locked -m scripts.eda02_kmeans_only --house 2 --seed 42 --max-fit 1500 --out result_reproduction/eda02_kmeans
```

每種電器各自對 ON 功耗分群，主要 K=2、敏感度 K=3，`n_init=10`。每個情境的擬合筆數取 1500 與符合條件之電器最少 ON 樣本數的較小值；模型擬合後，再將全部 ON 樣本指派到群集。PMR 為一次完整 ON 事件中至少有兩種不同功耗群，各自連續出現至少兩個一分鐘取樣點的事件比例。另比較 Threshold ON、共同有效觀測時間及至少四分鐘事件。

主要輸出：`kmeans_summary.csv`、`kmeans_states.csv`、`coverage.csv`、`label_inventory.csv`、`01_pmr_comparison.png`、`02_power_states.png`。

原本 GMM/BIC 版本保留在 `scripts/eda02_power_states.py` 與 `eda_results/exp02_house2/` 作為探索紀錄，**正式報告使用 K-means，不使用 GMM 結果**。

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

## 8. 檔案結構

```text
baseline_backup/       # 四種歷史消融模型（含早期探索版本）
configs/               # 模型、資料集、訓練設定
src/                   # 原始 NILMFormer、baselines、資料前處理與訓練器
scripts/               # 原訓練入口、新重現入口、EDA
eda_results/           # 已完成的分析結果與圖表
results/               # 原作者的實驗結果與說明
nilmformer_metrics_by_seed.csv
nilmformer_metrics_summary.csv
report_nilmformer_results.py
pyproject.toml
uv.lock
README.md
README_upstream.md
LICENSE
LICENSE-APACHE-2.0.txt
```

## 9. 授權、來源與修改說明

原程式著作權：© 2025 EDF。保留原始 [LICENSE](LICENSE)，並附 Apache License 2.0 的[完整條款](LICENSE-APACHE-2.0.txt)。本課程專案的修改包含模型消融、實驗種子及環境設定、Dishwasher 別名修正、結果彙整、描述統計與 K-means/PMR 分析，以及便於重現的執行入口。原作者的程式碼與著作權聲明予以保留。資料集的權利與使用條件獨立於程式碼授權。

```bibtex
@inproceedings{petralia2025nilmformer,
  author = {Petralia, Adrien and Charpentier, Philippe and Kadhi, Youssef and Palpanas, Themis},
  title = {NILMFormer: Non-Intrusive Load Monitoring that Accounts for Non-Stationarity},
  year = {2025},
  publisher = {Association for Computing Machinery},
  doi = {10.1145/3711896.3737251},
  booktitle = {Proceedings of the 31st ACM SIGKDD Conference on Knowledge Discovery and Data Mining V.2},
  series = {KDD '25}
}
```
