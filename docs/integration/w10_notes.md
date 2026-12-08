# 整合 W10 筆記（盧冠宇）

## 1. 指令（專案根目錄，PowerShell）

| 用途 | 指令 |
|---|---|
| 模型逾時／斷路／暖機／TimedPolicy 測試 | `python -m tests.test_model_timeout` |
| 策略比較（compare_reports、/api/compare）測試 | `python -m tests.test_compare_reports` |
| turn_ms／decision_ms、性能報告測試 | `python -m tests.test_perf_report` |
| 全部 pytest | `python -m pytest -v` |
| 模型決策延遲拆解（假模型，驗證流程） | `python -m test_interface.measure_model_latency --fake --games 5` |
| 模型決策延遲拆解（真模型） | `python -m test_interface.measure_model_latency --checkpoint models\bc_v1.pt --games 20` |
| 批次實機（baseline） | `python -m test_interface.run_batch --delay 3 --games 20 --seed-start 2000 --batch-id w10_base --policy baseline` |
| 批次實機（模型） | `python -m test_interface.run_batch --delay 3 --games 20 --seed-start 2000 --batch-id w10_bc_v1 --policy model --checkpoint models\bc_v1.pt` |
| 模型決策延遲拆解（V2） | `python -m test_interface.measure_model_latency --checkpoint models\bc_v2.pt --games 20` |
| 批次實機（模型 V2） | `python -m test_interface.run_batch --delay 3 --games 20 --seed-start 2000 --batch-id w10_bc_v2 --policy model --checkpoint models\bc_v2.pt` |
| 失敗分析（V2，查慢動作佔比） | `python -m src.control.failure_analysis logs --batch w10_bc_v2 --out logs\w10_v2_analysis.txt` |
| 模型無回應演練 | `python -m test_interface.run_batch --delay 3 --games 2 --seed-start 2000 --batch-id w10_timeout --policy model --checkpoint models\bc_v1.pt --model-timeout 0.001 --trip-after 3 --cooldown 5` |
| 失敗分析（可多批） | `python -m src.control.failure_analysis logs --batch w10_base w10_bc_v1 --out logs\w10_analysis.txt` |
| 性能報告（Markdown） | `python -m src.control.perf_report --batch w10_base w10_bc_v1 --out docs\integration\w10_perf_report.md` |
| 策略比較頁 | 瀏覽器開 `http://127.0.0.1:8000/dashboard`，捲到「策略比較」 |

批次實機前：`uvicorn test_interface.app:app`，瀏覽器開 `http://127.0.0.1:8000/?scenario=game`（Ctrl+F5，不要最小化）。

## 2. W10 交付

| 日 | 項目 | 位置 |
|---|---|---|
| D1 | 量測模型推論延遲（編碼／推論／其餘三段） | `test_interface/measure_model_latency.py` |
| D2 | 量測端到端延遲：每步記 `turn_ms`（整個回合）與 `decision_ms`（策略） | `game_runner.py`（`StepRecord`）、`live_game.py`（`TimedPolicy`）、`failure_analysis.py` |
| D3 | 資料轉換開銷：action mask 由已算好的索引產生、載入後暖機 | `model_adapter.py` |
| D3 | 策略比較頁：並排兩批 `.batch.json` | `batch.py`（`compare_reports`、`batch_strategy_version`）、`app.py`（`/api/compare`）、`dashboard_page.py` |
| D4 | 模型無回應 fallback：逾時、連續失敗斷路 | `model_adapter.py`（`call_with_timeout`、`ModelPolicy`） |
| D5 | 性能報告 | `src/control/perf_report.py` |

新增測試：`tests/test_model_timeout.py`、`tests/test_compare_reports.py`、`tests/test_perf_report.py`。

## 3. 設計規則

- 逾時：`--model-timeout`（預設 0.5 秒，0 = 不限時）。推論在 daemon 執行緒跑，超時就退回 baseline，卡住的執行緒不擋程式結束。
- 斷路：模型連續失敗 `--trip-after`（預設 5）次後，接下來 `--cooldown`（預設 20）次決策直接用 baseline，不再等模型；冷卻結束再試一次，失敗就立刻再斷路。
- 啟動載入失敗仍直接報錯，不悄悄換成 baseline（W9 規則不變）。
- `decision_ms`：一個回合內策略 `decide` 的累計耗時；`turn_ms`：整個回合函式（重拍＋決策＋點擊＋驗證）。略過的反應不計入。
- 舊的 `.game.json` 沒有這兩個欄位，分析時當作沒有資料，不會出錯。

## 4. 實測結果（自製測試網頁）

### 4.1 20 局對照（seed 2000 起，牌山相同）

| 項目 | w10_base（baseline） | w10_bc_v1（模型 V1） | w10_bc_v2（模型 V2） |
|---|---|---|---|
| 無介入完成 | 20/20 | 20/20 | 20/20 |
| UI 動作／成功率 | 349／100% | 435／100% | 417／100% |
| 重複點擊、重試 | 0、0 | 0、0 | 0、0 |
| UI 動作 latency 平均／p95／最大 | 379／1125／1228 ms | 368／403／1222 ms | －／1181／－ ms |
| 整個回合 平均／p95／最大 | 573／1247／1555 ms | 536／709／1440 ms | － |
| 策略決策 平均／p95／最大 | 49／214／345 ms | 7／11／19 ms | － |
| Agent 胡牌／流局（20 局） | 13／7（W9 數字） | 1／19 | 4／16 |

V2 欄的「－」是還沒有該批的失敗分析輸出；補跑 `failure_analysis --batch w10_bc_v2` 後可填。

### 4.2 模型決策延遲拆解（`measure_model_latency`，n = 421）

| 階段 | 平均 | p95 | 最大 |
|---|---:|---:|---:|
| 特徵編碼 | 0.025 | 0.032 | 0.060 |
| 模型推論 | 0.193 | 0.281 | 0.480 |
| 其餘轉換 | 0.047 | 0.066 | 0.090 |
| 整次決策 | 0.265 | 0.359 | 0.630 |

整次決策 p95 0.36 ms（預算 300 ms）。與 W9 的 0.3 ms 吻合。

V2（`model_bc_v2-9eda083d`，n = 428）：

| 階段 | 平均 | p95 | 最大 |
|---|---:|---:|---:|
| 特徵編碼 | 0.025 | 0.031 | 0.082 |
| 模型推論 | 0.299 | 0.385 | 0.759 |
| 其餘轉換 | 0.045 | 0.066 | 0.083 |
| 整次決策 | 0.368 | 0.477 | 0.848 |

整次決策 p95 0.48 ms，比 V1 多約 0.12 ms，差異在推論（0.19 → 0.30 ms）。其餘轉換佔 12%。

### 4.3 模型無回應演練（`--model-timeout 0.001`，2 局）

- 2/2 無介入完成，失敗步驟 0、重試 0。
- 策略決策平均 24 ms、p95 102 ms、最大 188 ms，接近 baseline 的耗時，代表大部分決策確實退回 baseline。
- 逾時與斷路的次數沒有留下紀錄（看終端機最後 `describe()` 那行，這次沒有保存）。

### 4.4 V2 接入（`bc_v2.pt`）

- 格式驗證通過（輸出 `[1, 125]` float32），整合端程式不需要修改。
- 20 局（seed 2000 起，與 V1、baseline 同牌山）：20/20 無介入完成、UI 417 次全部成功、重複點擊 0、重試 0。
- 決策 p95 0.48 ms（預算 300 ms）。
- 同步動作確認 p95 1181 ms，比 V1 的 403 ms 高 778 ms，但**不是 V2 造成**：決策只多 0.12 ms；baseline 批次 p95 也是 1125 ms，W8 三批也出現 404／1144／1152 ms 的跳動。較合理的解釋是 p95 在約 400 ms 與約 1150 ms 兩種水位間跳動，取決於落在約 1.2 秒的慢動作是否超過 5%。這是推測，驗證方式見第 5 節。
- Agent 胡牌 4／20、流局 16／20（V1 為 1／20、19／20）。方向與 W9 發現的「bc_v1 棄牌弱」一致，但 20 局統計意義很弱，**不作牌力結論**，牌力以策略端 1,000 局評測為準。
- `torch.jit.load` 出現 `FutureWarning`（建議改 `torch.export`），目前仍可用。
- `training.json`（V2）：`model_sha256` 前 8 碼 `9eda083d` 與整合端記錄的 `strategy_version`（`model_bc_v2-9eda083d`）一致，交付檔與紀錄對得上。訓練 3 epoch、資料集 v1（train 79,840／val 9,774／test 10,298 筆）、匯出誤差 0.0。
- 驗證集 `choice_accuracy`（合法動作 ≥ 2 個的決策）只有 57.0%，整體 `accuracy` 85.6% 包含只有一個合法動作的決策，數字偏高。`raw_illegal_rate` 約 99.6%，代表模型原始輸出的最高分幾乎都是非法動作，整合端一律只在合法動作中取最高分（W9 規則），不可改成直接取原始 argmax。訓練 loss 仍在下降（val 0.475 → 0.434 → 0.414），仍是早期訓練，教師是 baseline，所以牌力上限預期接近 baseline，與 20 局胡牌率 4／20 的方向一致，但不作結論。

## 5. 觀察與需要更正的地方

| 項目 | 說明 |
|---|---|
| 更正 | 曾誤判「W9 的 0.3 ms 已經不準」。拆解實測 p95 0.36 ms，W9 的數字是對的，報告請引用 0.36 ms |
| 整合批次 decision_ms（平均 6.9 ms）高於離線拆解（0.27 ms） | 兩者量的區間不同。多出的約 6 ms 推測與逾時執行緒的啟動／切換有關，**尚未驗證**。驗證方式：`measure_decision` 分別加 `--model-timeout 0` 與 `--model-timeout 0.5` 比較 p95。離預算仍差 40 倍以上，不處理也可以 |
| 優化結論 | 編碼加其餘轉換只佔平均決策時間 18%（約 0.07 ms），推論本身是大宗，沒有可優化的空間 |
| baseline 決策較慢 | 平均 49 ms、最大 345 ms 超過 300 ms 子預算（預算以 p95 判定，p95 214 ms 在預算內）。原因推測是預設 `ActionPolicy()` 會對所有候選重算評分。屬策略端，整合端不改 |
| 整個回合比 UI 動作多約 150～160 ms | 回合前準備（讀牌框、重拍、比對手牌）。企劃書的 p95 ≤ 2 秒只看 UI 動作；接真實遊戲後要再加上辨識時間 |
| 最慢動作集中在 1200～1228 ms | 與 W8 觀察相同，像固定的等待上限。約佔 5% 以下。推測是驗證逾時邊緣，**尚未驗證**；可看慢動作 `.game.json` 的 `verification.change_ratio`。留到 W12 長時間穩定性再處理 |
| 同步動作確認 p95 在批次間跳動 | baseline 1125、V1 403、V2 1181 ms（W8 三批：1139／632／1133）。與模型無關，推測是 1.2 秒慢動作佔比是否超過 5%，**尚未驗證**。驗證方式：`failure_analysis --batch w10_bc_v2`，看最慢動作是否仍集中在 1200 ms 附近，以及 `my_turn`、`reaction` 哪個 p95 高。仍遠低於 2000 ms 預算，W12 一併查 |

## 6. 統計口徑

- W10 的批次（`w10_base`、`w10_bc_v1`、`w10_bc_v2`）與 `w10_timeout` 只算整合驗證，**不計入** W14 的 ≥ 1,000 次 UI 動作分母；W14 要用最終正式策略重跑。
- 牌力（胡牌率、放槍率）以策略端的 1,000 局評測為準；這 20 局只作整合驗證參考。
- 其餘口徑不變（見 `w7_notes.md` 第 3 節）。

## 7. 尚未做／限制

- 以上都是自製測試網頁，沒有辨識時間；真實遊戲（愛台灣打麻將）的延遲要另外量。
- 逾時／斷路的次數沒有寫進 JSONL，只印在終端機（`describe()`）。若 W12 要統計，需要把 `fallback_decisions`、`timeouts`、`trips` 寫進 `.batch.json`。
- `mvp_manifest.json` 仍對不上現在的程式，`release verify` 會報改動。W12 鎖定整合候選版時再重新 freeze，不要現在凍結。
- V2（`bc_v2.pt`）已接入並跑完 20 局，整合端無需修改（見第 4.4 節）。是否正式採用 V2，由策略端的 1,000 局評測決定；`--policy model --checkpoint` 已能切換版本，W12 的「模型版本選擇」以此為基礎。
- V2 批次的失敗分析（`failure_analysis --batch w10_bc_v2`）尚未跑，第 4.1 節 V2 欄的 UI 動作與回合延遲細項待補。

## 8. 待其他成員確認

### 策略（李品劭）

V2 已交付且格式驗證通過（輸入 555 維、輸出 `[1, 125]` float32、TorchScript）。正式版請確認或附上：

- 輸入特徵是否仍為 555 維。若加 `last_discard` 之類的新特徵，`Observation` 與 `encode_observation` 要一起改；整合端可提供反應事件裡的 `last_discard.player_id`、`tile_id`。
- 輸出是否仍為 `float32 [B, 125]` 原始 logits（無 softmax）。三種槓若改成各自獨立的輸出，動作表、mask、資料標籤要一起更新。
- 匯出格式是否仍為 TorchScript。若改 ONNX 或 `torch.export`，整合端只需新增一個 backend 類別。
- `training.json` 已寫入 `torch_version`（V2：2.14.0+cpu）、`output_type`（raw_logits）、`export_max_abs_error`（0.0），W9 的要求已完成。
- 聽牌維持率列為評測指標（W9 建議，W10 請同步列出）。
- `torch.jit.load` 現在會出 `FutureWarning`，建議改 `torch.export`。若正式版要改，請事先通知，整合端只需新增一個 backend 類別。

新模型放到 `models\` 後的驗證流程（V2 已照此跑過，不需要改程式；以 `bc_v2` 為例）：

```powershell
python -c "import torch; m=torch.jit.load('models/bc_v2.pt', map_location='cpu').eval(); o=m(torch.zeros(1,555)); print(o.shape, o.dtype)"
python -m test_interface.measure_model_latency --checkpoint models\bc_v2.pt --games 20
python -m test_interface.run_batch --delay 3 --games 20 --seed-start 2000 --batch-id w10_bc_v2 --policy model --checkpoint models\bc_v2.pt
```

第一行必須印出 `torch.Size([1, 125]) torch.float32`。再於 dashboard 的「策略比較」並排 `w10_bc_v1` 與 `w10_bc_v2`。

### 規則（沈世翔）、視覺（李佳興）

沒有新缺口，維持 `open_items.md`。視覺端真實畫面按鈕「可不可點」資訊仍未提供，W12 之前需要。