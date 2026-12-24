# zVision Lab

[English](README.md) | [繁體中文（台灣）](readme_TW.md)

在同一個視窗裡拍攝動物、用 YOLO 辨識、追蹤每一隻，並修正追蹤錯誤。支援 UVC 相機、影片與照片序列，介面有繁體中文（台灣）、英文、日文。

zVision Lab 在 0.3 版以前叫做 **UVC Lab**，取代已停止維護的 `yolo_tracker_GUI`。

![辨識與追蹤](docs/ui-zh_TW.png)

*本頁圖片為模擬孔盤。*

## Windows 直接下載

到[發布頁](https://github.com/LBK888/zVision/releases/tag/zvision-lab-v0.4.0)下載 **`zVision-Lab-0.4.0-Windows-x64.exe`** 後直接執行，不需安裝 Python 或 FFmpeg。程式啟動時會先解壓縮，第一次請稍等。

下載後預設用 CPU 運算。要使用顯示卡與 idtracker.ai，請在**「設定與工具」→「AI 元件」**安裝一次：會下載約 3 GB，安裝過程需要 12 GB 可用空間，不會更動電腦上其他的 Python。NVIDIA GPU 與 Intel NPU 都要裝好元件才能選用。

EXE 沒有程式碼簽章，可用發布頁的 SHA-256 核對。設定、模型與紀錄放在 `%LOCALAPPDATA%\zVision Lab`（用過舊版的電腦沿用 `%LOCALAPPDATA%\UVC Lab`）。

## 使用方式

**檔案可以拖到視窗任何地方**，不管目前在哪一步：影片、照片資料夾、模型、實驗資料夾、設定檔、追蹤檔都可以。從哪一步開始都行。

| 步驟 | 做什麼 |
|---|---|
| 01 相機 | 搜尋相機，設定解析度、曝光、焦點，開啟即時畫面 |
| 02 範圍與校正 | 直接在畫面上畫範圍、分格，或按「自動找孔」。拉一條已知長度的線就能設定比例尺 |
| 03 拍攝與儲存 | 間隔、總時間、要存什麼 |
| 04 辨識與追蹤 | 選模型，按「自動偵測」數隻數，在畫面上確認後開始分析 |
| 05 追蹤查驗與編輯 | 逐一檢查可疑的時刻並修正 |
| 06 硬體與紀錄 | 外部移動裝置、溫溼度感測、工作紀錄 |
| 07 結果 | 回放、匯出 Excel、重製影片 |

能從檔案得知的設定會先填好：影片 FPS、照片間隔（依序看檔名、EXIF、檔案時間，不會是 0）、孔數、隻數，以及最快的可用裝置。數字不對再修改即可。

### 每個 ROI 的隻數

每格都是 3 隻就填 `3`；第 1 列第 2 欄有 5 隻、第 2 列第 3 欄是空的，就填 `3, r01_c02=5, r02_c03=0`。填了之後，不論用哪種追蹤方式，ID 都固定為 1 到 N。不知道隻數就留空。

「自動偵測」會看 12 張畫面並填好隻數。請直接在畫面上修正：點選物體後按 Delete 刪除、拉框補上漏掉的、或指定 ID。

### 追蹤方式

| 方式 | 用途 |
|---|---|
| **混合模式**（預設） | 每格都跑 UKF、固定隻數與 idtracker.ai，採用較可靠的結果。最耗時 |
| idtracker.ai | 依外觀辨認個體。只適用已知隻數、至少 300 張的影片 |
| UKF、SORT、ByteTrack | 快速，只看位置 |

混合模式只有在 idtracker.ai 自己的品質指標夠高時才採用它（silhouette ≥ 0.91、自估準確率 ≥ 0.95、涵蓋率 ≥ 0.90），否則採用固定隻數的結果。沒填隻數時只跑 UKF。結果頁會列出每格採用了哪個結果與原因。

以 12 孔、20 FPS 斑馬魚影片測試（共 38 隻，偵測結果相同）：

| 方式 | IDF1 | 認錯魚的次數 |
|---|---|---|
| UKF | 16.7% | 9（但產生 1,929 個 ID，應為 38） |
| 固定隻數 | 86.5% | 23 |
| 每孔都用 idtracker.ai 並補空缺 | 91.2% | 68 |
| **混合模式** | **97.0%** | **8** |

規則是參考同一批 12 孔訂出的，對照標準也只在可疑時刻逐一核對，其他影片的成績可能較低。[詳細數據與限制](docs/validation.md)

耗時：75 秒、6 孔的影片在 RTX 5090 上共 11 分鐘，其中 idtracker.ai 約 7 分鐘。

### 追蹤查驗與編輯

![追蹤查驗與編輯](docs/editor-zh_TW.png)

步驟 05 會列出追蹤器意見不同、瞬間位移、交會與中斷的時刻。每一項都可以重播、採用建議，或維持目前結果。如果都不對，可以自己截斷、合併、交換、刪除或畫框，每一步都能復原。

按「套用到分析結果」會把修正寫回實驗並更新 Excel 與影片，原始偵測仍會保留。其他軟體產生的追蹤也能編輯：把影片和它的 Excel、CSV 或 SQLite 追蹤檔拖進來即可。

### 模型

模型選單會列出電腦裡的模型，以及實驗室 [Hugging Face](https://huggingface.co/leobk/zVision) 上的模型；選後者會自動下載並核對檔案。也可以把自己的 `.pt` 拖進視窗。內附的兩個 YOLO26 模型只認得日常物品，用途是試用程式。

### 更新

程式每天第一次啟動時會到 GitHub 檢查，有新版就顯示按鈕；也可以在「設定與工具」自行檢查。EXE 會下載到目前程式旁邊並核對檔案；原始碼版使用 `git pull --ff-only`，不會覆蓋你修改過的內容。

## 用原始碼執行

```powershell
cd uvc_cam_pack
.\install.ps1
.\start.bat
```

需要 Python 3.12 以上；錄影需要 FFmpeg 在 `PATH` 中。`python -m uvc_lab --demo` 可用模擬相機試用。Python 套件名仍是 `uvc_lab`，既有的腳本不受影響。

[用 Colab GPU 分析 Google Drive 裡的影片](https://colab.research.google.com/github/LBK888/zVision/blob/main/uvc_cam_pack/notebooks/uvc_lab_colab.ipynb)（Colab 上沒有 idtracker.ai）。

## 不開視窗執行

```powershell
python -m uvc_lab --config profiles/demo.json --capture
python -m uvc_lab --config your-settings.json --analyze G:\experiment
```

```json
{"tracker": "hybrid", "animals_per_roi": 3, "animals_by_roi": {"r01_c02": 5, "r02_c03": 0}}
```

`profiles/` 是拍攝設定的起點，不保證相機做得到。給 Agent 用的 MCP 工具與 Excel 欄位見 [docs/agents.md](docs/agents.md)。

## 輸出

```text
settings.json       完整設定（API token 已移除）
manifest.json       狀態、版本、相機設定、每個 ROI 的追蹤摘要
records.sqlite      影格、偵測、軌跡、各追蹤器的結果、感測資料
models.json         使用的模型與 SHA-256
report.xlsx         Spots、Frames、Detections、Tracks、Keypoints、Segments、Environment
videos/             畫上框與 ID 的影片，每個 ROI 一支
roi/                每個 ROI 的影片，供步驟 05 與 idtracker.ai 使用（照片則存在 base/）
idtracker/          idtracker.ai 的檔案
edits/              步驟 05 的編輯進度
```

超過 1,000 張影像時，Excel 不列輪廓座標與完整紀錄，否則會有數百萬列。`records.sqlite` 一定保有全部資料。

## 已知限制

- 兩隻接觸或同時消失後，ID 仍可能互換，請在步驟 05 檢查這些時刻。
- idtracker.ai 需要個體外觀有差異。長得太像時品質指標會偏低，混合模式會改用固定隻數。
- 這一版沒有接實體 UVC 相機測試。相機控制、FPS、USB 負載與長時間拍攝，請在你的設備上實測。
- 多台相機由軟體協調，不是硬體同步曝光。
- 「原圖」是解碼後未處理的 8-bit 影像，不是感光元件原始資料。
- 要得到實際長度或面積，必須先在校正後的畫面上設定比例尺。

## 開發

```powershell
python -m pip install -e '.[ai,test]'
python -m pytest -q
python tools/render_ui.py
```

[Windows 建置](packaging/README.md) · [硬體 API](docs/hardware-api.md) · [設計說明](docs/analysis-design.md) · [驗證紀錄](docs/validation.md) · [第三方軟體](THIRD_PARTY.md)
