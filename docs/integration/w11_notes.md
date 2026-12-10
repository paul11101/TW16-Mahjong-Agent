# 整合 W11 筆記（盧冠宇）

## 1. 指令（專案根目錄，PowerShell）

| 用途 | 指令 |

|---|---|
| W11 新增測試 | `python -m pytest tests/test_model_verify.py tests/test_step_trace.py -v` |
| 全部 pytest | `python -m pytest -v -m "not slow"` |
| 核對 bc_v2（雜湊、輸出格式） | `python -m src.control.model_verify models\bc_v2.pt --sha256 9eda083d` |
| 核對 bc_v2（含策略端合法出牌範例） | `python -m src.control.model_verify models\bc_v2.pt --sha256 9eda083d --samples <範例檔>.json --out logs\w11_model_verify.json` |
| 自製頁錄一手出牌（固定種子） | `python -m test_interface.run_full_game --delay 3 --seed 7 --policy model --checkpoint models\bc_v2.pt --trace --trace-shots --max-steps 1` |
| 真人桌（模型版） | `python -m test_interface.run_real_loop --delay 3 --policy model --checkpoint models\bc_v2.pt --trace --trace-shots --max-steps 5` |
| 看追蹤紀錄 | `python -m src.control.step_trace show logs\<game_id>.trace.jsonl [--step N]` |
| 標記人工改選／人工開局 | `python -m src.control.step_trace annotate logs\<game_id>.trace.jsonl --step N --override <動作id> --note "..."` |
| 拆驗證耗時 | `Get-Content logs\<game_id>.jsonl \| ForEach-Object { $e = $_ \| ConvertFrom-Json; if ($e.event_type -in 'action_completed','action_failed') { $e.metadata.verification \| Select-Object phase, step, change_ratio, elapsed_ms, polls } }` |

自製頁批次前：`uvicorn test_interface.app:app`，瀏覽器開 `http://127.0.0.1:8000/?scenario=game`（Ctrl+F5，不要最小化）。

## 2. W11 交付

| 日 | 項目 | 位置 | 狀態 |

|---|---|---|---|
| D1 | 核對 bc_v2 的雜湊、輸出格式、合法出牌範例 | `src/control/model_verify.py`、`tests/test_model_verify.py` | 工具與測試完成；已實跑（見第 3 節）；預期動作核對待策略端交付範例 |
| D2 | 以局號、步號對齊建議、實選、點擊、前後截圖；標場地、人工改選、代打 | `src/control/step_trace.py`、`tests/test_step_trace.py`；接入 `test_interface/live_game.py`、`run_real_loop.py`（`--trace`、`--trace-shots`、`--venue`） | 完成，真人桌已實測 |
| D3 | 自製頁固定種子錄一手出牌 | 同上（指令見第 1 節） | 待實跑 |
| D4 | 用錄影與日誌展示一手 | `step_trace show` 輸出＋螢幕錄影（手動錄） | 待展示 |
| D5 | 真人桌試打 | `run_real_loop --policy model`（見第 3.1 節） | 已跑 5 步 |

## 3. D1 核對結果（models\bc_v2.pt）

| 項目 | 結果 |

|---|---|
| sha256 | ✅ `9eda083d32bc18b8e2aa39c7f6c6ab6a3b2d95b98784f4d52926161ee648be62`，與策略端交付一致 |
| 輸出格式 | ✅ shape=(1, 125)、dtype=float32、全為有限值 |
| 策略版本 | `model_bc_v2-9eda083d`，與真人桌追蹤檔表頭相同 |
| 合法出牌範例 | 0/0（未給 `--samples`，預期動作尚未核對） |
| 退回 baseline | 0 次 |

## 3.1 D5 真人桌登記（realloop_20261208_081328）

| 項目 | 內容 |

|---|---|
| 場地 | real_table（愛台灣打麻將桌面版） |
| 桌次／對手 | （待填） |
| 策略版本 | `model_bc_v2-9eda083d`，sha256 前 12 碼 `9eda083d32bc`（追蹤檔表頭） |
| 步數 | 5 步（步號 0～4），全是自己回合出牌，無反應步 |
| 結果 | 5 次 UI 動作全成功、畫面驗證 5/5、重試 0、多餘點擊 0 |
| 代打（baseline） | 0 次 |
| 人工改選／接手／人工開局 | 0／0／0 |
| 首個失敗步 | 無 |
| 最後成功步 | 步號 4 |
| 結算 | 未到結算，`--max-steps 5` 停止 |

模型實選與建議：

| 步 | 實選 | 模型 logit（前兩名） | UI latency（ms） |

|---|---|---|---|
| 0 | discard_27 | 27: 1.878／19: 1.041 | 1593 |
| 1 | discard_19 | 19: 0.855／32: 0.158 | 1477 |
| 2 | discard_32 | 32: 0.545／33: 0.325 | 1738 |
| 3 | discard_33 | 33: 0.465／20: -1.412 | 1774 |
| 4 | discard_29 | 29: 1.068／20: -1.291 | 1473 |

- 5 步 UI 動作 latency 平均 1611 ms、p95（最近排名）1774 ms；樣本只有 5 筆，不作結論。
- 建議與實選一致，因為目前沒有人工改選機制介入；若人工改打，用 `annotate --override` 事後標記。

## 4. 觀察與限制

| 項目 | 說明 |

|---|---|
| UI 動作 latency 偏高 | 1473～1774 ms，已超過企劃書「操作與確認 1.2 秒」的分段，尚未加辨識與策略時間。**推測**出牌連點兩下（hover 0.15 秒、間隔 0.25 秒、pyautogui 每次點擊後預設停頓 0.1 秒）佔約 0.7 秒以上，**尚未驗證**；驗證方式：用第 1 節最後一條指令拆出驗證 `elapsed_ms`，與 latency 相減。 |
| 之後調整方向 | 試縮 `--click-gap`、`--hover-delay`，每次只改一個，實機確認牌仍能打出；是遊戲對連點間隔的容忍度問題，不能只看數字。 |
| 真人桌模型輸入與訓練不同 | 真人桌整合端只讀得到自己的手牌：剩餘牌數為未知（編碼 -1.0），河牌、副露、花牌特徵為空。bc_v2 的訓練資料有這些資訊，所以真人桌表現不能直接與模擬 1,000 局成績比較。 |
| 統計口徑 | 真人桌樣本與自製頁、模擬各自計數，不併入 W14 的 ≥ 1,000 次 UI 動作分母（見 `w10_notes.md` 第 6 節）。 |
| 追蹤步號 | `step_trace` 的步號與 `.game.json` 的 `index` 相同，可直接對照。 |
| 追蹤檔重跑 | 同一 game_id 重跑時，舊 `.trace.jsonl` 會改名為 `.bak`，不接續寫。 |

## 5. 待其他成員確認

### 策略（李品劭）

- 請交 bc_v2 的「合法出牌範例」（格式見 `model_verify.py` 檔頭），整合端才能做預期動作核對。
- 請確認真人桌輸入差異（見第 4 節）是否可接受，或是否需要用「只有手牌」的情境另外評估。

### 視覺（李佳興）

- 河牌、副露的辨識輸出（上述輸入差異需要）。
- 真實畫面反應按鈕「可不可點」資訊（W12 驗槓牌前必須有）。

### 規則（沈世翔）

- 沒有新缺口。

## 6. 尚未做

- 驗證耗時拆解（確認 latency 來源）。
