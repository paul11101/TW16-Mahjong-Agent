# VLOG-BC 批次資料生成 v1

本流程以固定 seed、對手池權重、規則版本及資料生成版本產生 JSONL 分片，並逐片驗證。相同程式版本、相同設定與 seed 可重現相同對局流程。

## 版本與設定

- `DATA_GEN_VERSION`: `1.0.0`，由生成器與驗證器共用，並寫入每筆決策紀錄。
- `RULESET_VERSION`: `1.0.0`，需與凍結的台麻規則一致。
- 共用教師：`WeightedPolicyWrapper`，版本 `baseline_style_wrapper_v1`。可用 `--teacher-version` 或設定檔中的 `teacher_version` 指定；目前只接受此實作版本，避免 Manifest 標記與實際策略不符。
- 對手池設定：[configs/opponent_pool_v1.json](../configs/opponent_pool_v1.json)。數值是相對抽樣權重，不要求加總為 1；每個座位各自依比例抽選。
- 每局使用 `base_seed + 局序號` 作為種子，四個座位的風格由該局 seed 決定並記錄在 `game_metadata.bot_styles`。
- 每次生成只使用一組對手池權重；權重及正規化後比例、實際每局風格陣容都記錄在 Manifest 與分檔 sidecar。不同教師版本或風格配比請指定不同輸出目錄，避免混用資料集。

| 風格 | 對手池權重 | baseline | 向聽推進 | 吃偏好 | 碰偏好 | 槓偏好 | 保留字牌 | 保留安全牌 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `aggressive` | 1.0 | 0.25 | 1.0 | 2.0 | 2.0 | 1.5 | 0.0 | 0.0 |
| `menzen_defensive` | 1.0 | 0.5 | 0.5 | -2.0 | -1.5 | -0.5 | 1.0 | 2.0 |
| `balanced` | 1.0 | 1.0 | 0.25 | 0.25 | 0.25 | 0.25 | 0.1 | 0.25 |

「對手池權重」控制該風格被抽中的相對機率；其餘策略權重是 `BotStyleConfig` 的行為偏好。負的鳴牌偏好降低該動作排序，並不會產生或放行非法動作。

## 標準生成

從 repository 根目錄執行。輸出目錄必須尚不存在同名分片；生成器不覆寫既有檔案，建議每批使用新的輸出目錄。

```powershell
python .\scripts\generate_batch_data.py `
  --num-games 10000 `
  --batch-size 100 `
  --base-seed 20261125 `
  --output-dir .\data\batch_vlog_bc_v1 `
  --opponent-pool-config .\configs\opponent_pool_v1.json
```

每個 `.jsonl` 分片最多包含 `batch-size` 局；不足一批的最後分片仍會寫出。要確認腳本版本可執行：

```powershell
python .\scripts\generate_batch_data.py --version
python .\scripts\validate_dataset.py --version
```

若要重跑相同資料，保留相同的 generator 版本、規則版本、權重設定檔內容、局數、批次大小與 `base_seed`，並使用乾淨的輸出目錄。JSONL 會記錄每筆決策所用的規則／資料生成版本、seed、策略版本、Bot 風格、Observation、legal actions 與 action；每局最後一筆另含終局結算摘要。

### 依有效決策筆數生成

要直接生成百萬筆有效決策，可改用 `--target-decisions`。生成器逐局統計唯一 `(game_id, decision_id)`；僅在整局完成後檢查目標，故會超收最後一整局而不會留下殘局。目標模式只接受空輸出目錄並要求單一 worker，確保在第一局達標處停止；未指定教師風格時使用預設風格配比。

```powershell
python .\scripts\generate_batch_data.py `
  --target-decisions 1000000 `
  --batch-size 100 `
  --base-seed 20270000 `
  --output-dir .\data\raw_million_shards `
  --opponent-pool-config .\configs\opponent_pool_v1.json
```

完成後會再次驗證局號、seed、決策序號、動作合法性與終局結算；只有有效決策數達標才會寫入總 Manifest。`manifest.json` 的 `effective_decisions`、`complete_games` 和逐分檔 SHA-256／seed 區間均以通過驗證的輸出計算。目標模式使用 `--workers 1`；若需並行，請使用固定局數模式並再以 validator 清點。

### 從上一批續產

以既有 `manifest.json` 為續產來源；目標是新舊合計的有效決策數。續產會先驗證清單中每個舊分檔的 SHA-256、教師版本、風格配比、局號、決策序號、seed 及完整結算，再從舊批次最大已使用 seed（含 `quarantined_games` 記錄）的下一個值開始分配新 seed。新分檔先在暫存目錄完整生成與驗證，移入續產子目錄後才以原子替換更新 Manifest；中斷時舊清單不會登記半成品。

```powershell
python .\scripts\generate_batch_data.py `
  --continue-from .\data\batch_vlog_bc_v1\manifest.json `
  --continue-to-decisions 10000000 `
  --batch-size 100 `
  --workers 4
```

續產會沿用清單中的教師與固定風格權重；若指定 `--opponent-pool-config` 或 `--teacher-version`，必須與舊批次一致。也可用 `--num-games` 明確指定本次新增局數；否則依舊批次平均每局決策數估算，必要時會超過目標，以保留最後完整牌局。完成後會再次確認舊檔雜湊未變且新舊 seed 交集為空，才提交新 Manifest。

成功生成後，輸出目錄包含 `manifest.json` 及每個 JSONL 分片對應的 `.meta.json` sidecar。總 Manifest 和 sidecar 都記錄教師名稱／版本、風格權重及比例、seed 區間、完整局數、有效決策數、分檔 SHA-256 與首局索引；被隔離的牌局以 `quarantined_games` 記錄，不列入正常分檔或有效筆數。`first_game.file` 和 `first_game.line` 可直接定位第一筆資料；分檔的 SHA-256 是對原始 JSONL 位元組計算，並存放於 sidecar/Manifest，避免自我包含雜湊造成循環定義。JSONL 決策列的既有格式不變。

## 一致性驗證

可直接將資料目錄或多個 JSONL 一起傳入，validator 會跨分檔核對唯一局號、決策鍵、seed、終局結算，並將不完整／異常局、重複資料、預留驗證集 seed 與非約定教師版本排除於有效筆數之外：

```powershell
python .\scripts\validate_dataset.py .\data\batch_vlog_bc_v1 `
  --teacher-version baseline_style_wrapper_v1 `
  --reserved-seeds 20261215,20261216
```

報告列出約定教師的「有效決策筆數」與距離 1,000,000 筆的缺額。預留 seed 檔可用 JSON 整數陣列或逗號／換行分隔文字。若有缺額，可以指定獨立且為空的補足輸出目錄；生成器只追加完整對局，達標時不會截斷最後一局：

```powershell
python .\scripts\validate_dataset.py .\data\batch_vlog_bc_v1 `
  --teacher-version baseline_style_wrapper_v1 `
  --reserved-seeds 20261215,20261216 `
  --top-up `
  --top-up-output .\data\batch_vlog_bc_topup `
  --opponent-pool-config .\configs\opponent_pool_v1.json `
  --top-up-workers 2
```

通過標準為 **0 個錯誤**。驗證器逐筆檢查：

1. `data_gen_version` 與 `ruleset_version` 均存在且符合目前版本。
2. `action` 與 `legal_actions` 欄位形狀正確，且所選 action 與清單中項目完全相同。
3. Observation 僅包含模型 `Observation` schema 的可見欄位，沒有牌牆或他家暗手牌等額外欄位；特徵編碼維度為 555。
4. 每局紀錄連續且 `decision_id` 由 0 遞增；終局摘要只在最後一筆，決策數、WIN 座位、四家分數與結算資料一致。
5. JSONL 每列均可作為 UTF-8 JSON 讀取，並符合欄位與型別規範。

### 教師重播抽樣

對新增分檔抽樣重新跑相同四家風格教師與 Rules 引擎，逐步比較實選動作，並核對終局四家分數：

```powershell
python .\scripts\validate_dataset.py .\data\batch_vlog_bc_v1 `
  --teacher-version baseline_style_wrapper_v1 `
  --replay-sample-games 20 `
  --replay-seed 20261215
```

`--replay-seed` 固定抽樣結果以便重現。首個不一致會停止該局重播，輸出 `[隔離檔]`、分檔路徑、局號、seed、0 起算的出錯步號及差異；若差異在分數，步號指終局決策。該檔會列入 `ReplayVerificationReport.quarantined_files`，CLI 回傳非零狀態碼，來源 JSONL 不會被改寫。

### W13 千萬筆交接報表

新批次 Manifest 會記錄實際生成耗時與有效決策／小時。將所有待交接分檔與最近一批 Manifest 一起提供，會整檔隔離有驗證錯誤、重複局號／seed、預留 seed 重疊或重播失敗的檔案，僅合併正常檔；速度可由 Manifest 讀取，也可用 `--measured-decisions-per-hour` 明確覆寫：

```powershell
python .\scripts\validate_dataset.py .\data\batch_vlog_bc `
  --latest-batch-manifest .\data\batch_vlog_bc_latest\manifest.json `
  --handoff-target-decisions 10000000 `
  --handoff-report .\reports\W13_dataset_handoff.json `
  --replay-sample-games 20 `
  --replay-seed 20261215
```

JSON 交接報表包含可讀正常檔、隔離原因、完整局數、唯一 seed 數、有效決策總數、缺額、最近批次實測速度與剩餘工時。對舊版 Manifest 若沒有速度欄位，請提供實測速度覆寫，否則無法產生要求工時估算的交接報表。

### W13 訓練／隔離清單

百萬分檔資料可用下列命令，對照生成 `manifest.json`、`validation_summary.json` 完成標記及 W12 設定中的 `val_seeds`／`test_seeds`，產生供資料載入端使用的 shard JSON 清單：

```powershell
python .\scripts\validate_dataset.py --w13-split
```

預設輸出 `reports/w13_available_shards.json` 與 `reports/w13_quarantined_shards.json`。任一分檔只要含有一個保留 seed，就會整檔隔離；清單逐檔列出路徑、SHA-256、完整局數、有效決策數及 seed。可用清單的 `effective_decisions` 等於 `shards[*].effective_decisions` 加總，並在執行時再次核對。可用及隔離清單也都保留可供載入端讀取的 `shards` 陣列。

若資料不在預設位置，可用 `--generation-manifest`、`--completion-marker`、`--reserved-seed-config` 指定來源，並用 `--available-list`／`--quarantine-list` 指定輸出位置。

續產後，原完成標記可能只涵蓋舊分檔。此時必須有涵蓋完整 manifest 的 `handoff.json`；程式預設讀取 manifest 同目錄的報表，也可用 `--completion-handoff` 指定。原標記與交接報表分別逐檔比對，之後仍會重新驗證每個分檔及其 SHA-256。`--reserved-seeds` 和 `--reserved-seeds-file` 可追加保留種子，不會取代設定中的驗證／測試種子。

若重新驗證導致可用分檔與既有 handoff 不一致，仍會輸出兩份清單、設定 `handoff_reconciled` 為 `false`，並以狀態碼 1 提醒重新交接。清單中的總筆數是可用分檔的加總；原 manifest 總數則等於可用與隔離分檔的原始計數之和。這些是原始牌譜索引，不是模型可直接解碼的 `TrainingSample` JSONL；訓練前仍需依既有轉檔流程處理。

## JSONL 紀錄範例

以下為單筆紀錄形狀範例；實際資料每局會有多筆決策，只有最後一筆包含 `game_metadata.terminal`。

```json
{
  "data_gen_version": "1.0.0",
  "game_id": "evaluation_20261125_0",
  "decision_id": "0",
  "base_seed": 20261125,
  "bot_style": "aggressive",
  "game_metadata": {
    "seat_names": ["east", "south", "west", "north"],
    "bot_styles": ["aggressive", "balanced", "menzen_defensive", "aggressive"],
    "terminal": {
      "completed": true,
      "decision_count": 1,
      "result": {
        "round_number": 1,
        "round_label": "東風場第 1 局",
        "round_wind": 0,
        "dealer_seat": 0,
        "lianzhuang_count": 0,
        "winner_seats": [],
        "loser_seat": null,
        "win_type": "draw",
        "total_fans": null,
        "fan_details": [],
        "winner_fan_results": {},
        "score_delta": {"0": 0, "1": 0, "2": 0, "3": 0},
        "scores_dict": {"0": 20000, "1": 20000, "2": 20000, "3": 20000}
      }
    }
  },
  "observation": {
    "hand": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
    "melds": [[], [], [], []],
    "flowers": [[], [], [], []],
    "discards": [[], [], [], []],
    "remaining_tiles": 50,
    "current_player": 0,
    "seat": 0,
    "round_wind": 0,
    "seat_wind": 0,
    "reserved_wall_tiles": 14
  },
  "legal_actions": [
    {"id": "discard-0", "action": "discard", "tile": 0, "tiles": [], "kong_type": null}
  ],
  "action": {
    "id": "discard-0",
    "action": "discard",
    "tile": 0,
    "tiles": [],
    "kong_type": null
  },
  "ruleset_version": "1.0.0",
  "strategy_version": "baseline_style_wrapper_v1"
}
```
