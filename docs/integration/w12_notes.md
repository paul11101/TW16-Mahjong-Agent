# 整合 W12 筆記（盧冠宇）

## 1. 指令（專案根目錄，PowerShell）

| 用途 | 指令 |
|---|---|
| 槓牌與暫停恢復測試 | `python -m pytest tests/test_vision_kong.py tests/test_real_loop_resume.py -q` |
| 真人桌連打（會實際點擊） | `python -m test_interface.run_real_loop --delay 5 --policy model --checkpoint models\bc_v2.pt --trace --trace-shots --max-steps 5` |
| 核對每步建議、實選與截圖 | `python -m src.control.step_trace show logs\<game_id>.trace.jsonl` |

## 2. W12 交付

| 日 | 功能 | 位置 | 狀態 |
|---|---|---|---|
| D1 | 同座連續棄牌，每步重拍並保存前後截圖 | `test_interface/run_real_loop.py` | `realloop_20261214_140105` 連續棄牌 4 次、過 1 次，驗證 5/5，操作 p95 1618 ms |
| D2 | `--auto-melds` 支援可確認的明槓、暗槓、加槓，單點後核對副露與補牌 | `src/control/vision_turns.py`、`vision_kong.py` | 離線通過。待視覺組確認槓鈕可用狀態及真人槓後畫面 |
| D3 | 啟動等補花、暫停後重拍、已點擊不重送 | `vision_adapter.py`、`game_runner.py`、`controller.py`、`mouse.py`、`action_executor.py` | 真人桌 `realloop_20261215_114255` 暫停恢復 2 次，5 步無重送。補花時機未確認 |
| D4 | 自製頁連跑 20 局，逐步比對桌面辨識 | `test_interface/run_batch.py` | 無頭 Edge 網頁觀察 20/20 局無介入完成，417/417 次成功，操作 p95 1084 ms。桌面模板手牌相符 0/417 步 |
| D5 | 模型切版，核對權重雜湊與出場順序 | | 待做 |

## 3. 操作注意

- D4 批次 `w12_d4_bc_v2` 用 WebObserver 決策。第 1 局第 0 步手牌位於桌面模板搜尋區外，網頁有 17 張、模板讀到 0 張。自製頁的辨識接入待視覺組確認。
- 真人桌從尚無副露時啟用 `--auto-melds`。槓鈕缺少 `enabled=True` 或槓型不明時停手。
- 首次有效觀察前，發牌、補花和畫面未穩定最多等 10 秒。擷取失敗仍按原限制處理。
- `Ctrl+Alt+P` 暫停、`Ctrl+Alt+R` 恢復、`Ctrl+Alt+S` 停止。已送出第一下就不重點原畫面。手動開新局時重新啟動，使用新局號。
