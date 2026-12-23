# 整合 W12 筆記（盧冠宇）

## 1. 指令（專案根目錄，PowerShell）

| 用途 | 指令 |
|---|---|
| 槓牌與暫停恢復測試 | `python -m pytest tests/test_vision_kong.py tests/test_real_loop_resume.py -q` |
| 真人桌連打（舊版 bc_v2，會實際點擊） | `python -m test_interface.run_real_loop --delay 5 --policy model --checkpoint models\bc_v2.pt --trace --trace-shots --max-steps 5` |
| 核對每步建議、實選與截圖 | `python -m src.control.step_trace show logs\<game_id>.trace.jsonl` |
| 真人經驗收集（會實際點擊，桌號請換成約定代號） | `python -m test_interface.run_real_loop --delay 5 --policy model --checkpoint models\bc_v2.pt --auto-melds --record-round --table-id T001 --trace-shots --max-steps 100` |
| 真人經驗離線測試 | `python -B -m pytest -q -p no:cacheprovider tests/test_real_round.py` |

## 2. W12 交付

| 日 | 功能 | 位置 | 狀態 |
|---|---|---|---|
| D1 | 同座連續棄牌，每步重拍並保存前後截圖 | `test_interface/run_real_loop.py` | `realloop_20261214_140105` 連續棄牌 4 次、過 1 次，驗證 5/5，操作 p95 1618 ms |
| D2 | `--auto-melds` 支援可確認的明槓、暗槓、加槓，單點後核對副露與補牌 | `src/control/vision_turns.py`、`vision_kong.py` | 12/16 已修正碰誤判為槓，原始截圖回歸通過。吃碰槓顯示即視為可用。三種槓單點及補牌已用假滑鼠驗證，真人桌槓後畫面待驗 |
| D3 | 啟動等補花、暫停後重拍、已點擊不重送 | `vision_adapter.py`、`game_runner.py`、`controller.py`、`mouse.py`、`action_executor.py` | 真人桌 `realloop_20261215_114255` 暫停恢復 2 次，5 步無重送。補花時機未確認 |
| D4 | 自製頁連跑 20 局，逐步比對桌面辨識 | `test_interface/run_batch.py` | 無頭 Edge 網頁觀察 20/20 局無介入完成，417/417 次成功，操作 p95 1084 ms。桌面模板手牌相符 0/417 步 |
| D5 | 模型切版，核對權重雜湊與出場順序 | `test_interface/run_model_switch.py`、`run_batch.py` | 100k → 1m → 100k 切回一致。自製頁 6/6 局無介入，操作驗證 121/121，p95 1154 ms。真人同組對手待約 |

## 3. 操作注意

- D4 批次 `w12_d4_bc_v2` 用 WebObserver 決策。第 1 局第 0 步手牌位於桌面模板搜尋區外，網頁有 17 張、模板讀到 0 張。自製頁的辨識接入待視覺組確認。
- 真人桌從尚無副露時啟用 `--auto-melds`。《愛台灣》只在可以操作時顯示吃、碰、槓。缺少 `enabled` 欄位時視為可用，若有欄位只接受布林 `True`。槓仍須唯一、重拍確認，單點後核對副露及補牌。
- 首次有效觀察前，發牌、補花和畫面未穩定最多等 10 秒。擷取失敗仍按原限制處理。
- `Ctrl+Alt+P` 暫停、`Ctrl+Alt+R` 恢復、`Ctrl+Alt+S` 停止。已送出第一下就不重點原畫面。手動開新局時重新啟動，使用新局號。

## 4. D5 切版（2026-12-16）

- 從專案根目錄執行。協作包放在 `$d`，離線驗證用 `python -B "$d/run_model_switch.py" --out "$d/check_01.json"`，每次指定新檔名。完整指令見協作包的 README.md。
- A 為 100,094 筆，來源 `69a6b841`，部署 `e485c4fa`。B 為 1,000,028 筆，來源 `4cb5e61c`，部署 `a135e35a`。完整 SHA-256 見 model_manifest.json。兩版原始 last.pt 須先匯出，部署檔依組別分目錄。
- 每版使用同一批 12 筆公開觀察及合法選項，對照各自原始 checkpoint，輸出最大絕對誤差 0。兩版的 12 筆分數均不同，實選相同，切回 A 分數與動作均一致。模型組尚未另交這兩版的預期動作。
- 自製頁以 WebObserver 決策，座位 0，固定 SimTable 其餘三家，每次跑 2100、2101。三批依序 41、39、41 次操作，零代打、重試、人工介入及多餘點擊。2101 第 0 步截圖完全相同，實選依序為 discard_4、discard_8、discard_4。逐局核對見 games.csv。此批僅驗切版，不評牌力。
- 真人桌預排見 match_schedule.csv，G01 為暫用代號。日期、人員、實際座位及版本仍待確認，未發邀約。
- 槓牌誤判原始紀錄見 W12_D5/kong_report.json。修正後見 W12_D2_fix/button_report.json。原圖槓候選框內複核縮放後的碰模板，game_stream_02/frame_00013.png 已辨識碰、槓、取消。73 張原圖及其正規化版本中，只有同畫面的兩份原圖結果改變。同一張截圖離線重播兩次，首幀未穩定時阻擋，第二次穩定後可由腳本策略選擇明槓 kong_19。詳見 W12_D2_enabled/replay.json。未操作真人桌，實際槓牌及補牌待驗。

## 5. 模型組 W12 D4 真人經驗

- 從新局第一次決策前啟動，確認上一局結算已關閉，自己尚無副露。座位依桌面相對位置編碼，自己為 0。同一桌多局沿用同一桌號，每局重新啟動。與模型組約定哪些桌號用於訓練或保留。
- `--record-round` 自動開啟 trace，需搭配模型與 `--auto-melds`。建議保留重拍及驗證。每步記錄模型實際使用的觀察與候選，反應重拍不重複計步。未確認風位、剩餘牌數保持未知。桌面使用已辨識的公開資訊，不含完整牌河歷史。
- 達步數上限、略過、操作失敗、無法確認反應來源、代打、人工改選或規則直接出手均不可交付。模型選擇需另選組合的吃法時仍不自動選組合。若為維持胡牌優先或安全過牌而改用規則決策，整局排除。
- 結算後輸入我方本局實際淨分，正負整數或 0，再輸入 y 確認。未完整記錄、有人接手或無法確認分數時按 Enter。程式正常收尾時保存本機草稿，只有通過 `src.strategy.experience.read_round()` 才發布正式檔。
- 只私傳同局的 `<game_id>.trace.jsonl` 與 `<game_id>.round.json`。不要傳草稿、截圖或整個 logs。舊局 `realloop_20261216_122539` 僅 10 步且未結算，保留為操作證據。
