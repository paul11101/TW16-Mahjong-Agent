# W13 真人交叉試打與還原

新增 test_interface/w13_ab.py 和 tests/test_w13_ab.py。既有 run_real_loop、視覺組和模型組程式不變。從專案根目錄執行，沿用已套用 --hand-reuse 的版本。本次更新含隨機桌，請將三份完整檔案按原相對路徑一起套用。

## 1. 先做離線驗收

```powershell
Set-Location 'C:\Users\lu941\Downloads\Ex\TW16-Mahjong-Agent'
$env:PYTHONUTF8 = '1'
$py = '.\.venv\Scripts\python.exe'
& $py -B -m pytest -q -p no:cacheprovider tests/test_w13_ab.py tests/test_model_switch.py tests/test_step_trace.py tests/test_release.py tests/test_real_round.py
$batch = 'logs\W13_random_01'
& $py -B -m test_interface.w13_ab $batch init
& $py -B -m test_interface.w13_ab $batch play --random-table
& $py -B -m test_interface.w13_ab $batch restore 'logs\W13_restored_random_01'
```

預期 75 項通過。套用新版後工具雜湊會變動，請保留舊的 W13_G01，另開 W13_random_01。init 只執行一次，批次和還原目的地都要是新目錄。之後再開 PowerShell 只需重設目錄、$py 和 $batch。預覽不點擊、不占用出場編號。開始時缺一版可預覽和試打現有版本，單版不計配對。兩版都缺或交付雜湊不符會停止。請使用本機可信的專案及自行建立的備份。

版本清單 versions.json 含規則版本、控制、策略、視覺與模板等檔案雜湊、套件、A/B 和穩定版 SHA-256。開局前重查，變動後另開批次。snapshot 保存 src 與 test_interface 的 Python 檔、辨識模板、兩版部署權重、原穩定版及驗證資料。restore 只複製到全新目錄，逐檔核對，並用該目錄的驗證程式實載 models/bc_v2.pt。這是本機桌面執行所用的備份，沿用原有 .venv，不含訓練分檔、瀏覽器服務、歷史牌局或完整開發環境。穩定版指前兩局使用的權重，程式取自建立批次時的版本。

## 2. 真人試打

### 2.1 隨機配桌

首次完成第 1 節的 init。之後每次沿用同一個 $batch，不重建批次。以下第一行只顯示下一版，第二行會開啟真人桌操作並實際點擊，一次執行一局。每次手動開新局時，再執行第二行。

```powershell
& $py -B -m test_interface.w13_ab $batch play --random-table
& $py -B -m test_interface.w13_ab $batch play --random-table --live
```

- 自動重複 A（十萬筆）、B（百萬筆）、B、A。輪替格與嘗試編號分開，結算一律使用嘗試編號。預覽、固定桌、啟動失敗沒有產生牌局、零次 UI 操作均不推進。正常收尾有操作的中止局會推進，即使沒有填分數。缺一版只試現有版。若強制終止導致沒有 exit.json，先確認舊程序已結束，保留舊紀錄另開批次。
- 不填 slot、--players 或 --changed。知道實際座位時可加 --seat 南，省略會保留未知。座位欄只供統計，不推定自風與圈風。可另傳 --dealer、--round-wind、--delay 和 --max-steps。
- 參照 random_schedule.csv。每局從新局首次決策前、自己尚無副露時啟動。模型載入後預設不倒數（可用 `--delay 5` 恢復 5 秒倒數）、最多 40 步，沿用 --auto-melds、--hand-reuse、--template-workers 4、--trace，不開逐步截圖。Ctrl+Alt+P 暫停、Ctrl+Alt+R 恢復、Ctrl+Alt+S 停止。勿同時啟動多個程序。
- 局後依第 3 節登記結算。report.json 的 random_totals 依 A、B 分開列啟動次數、實際出手局數、完成與未完成、結算數、淨分總和、代打、介入、UI 成功率及延遲 P95。P95 合併該版全部有效操作耗時樣本，含失敗操作。未結算不當零分。games.csv 的 table=random，players 留空。正式配對的 totals、pairs、missing_pairs 和 crossover_complete 不計隨機桌，因此只打隨機桌時會保留 2 組正式缺配對。對手未受控制，結果僅作操作與表現觀察。

### 2.2 固定對手交叉試打

schedule.csv 沿用 W12 的四個預排位置。G01 是暫用組別，未預約真人對手。每局使用相同三位真人的固定匿名代號，順序為右、上、左。桌內 A/B 需同座同順序，跨桌輪座時對手相對位置可改變。--seat 是實際試打座位，不會改動控制程式中自己的相對位置 0。只有確定時才另傳 --dealer 0 到 3（自己、右、上、左）及 --round-wind 0 到 3（東、南、西、北）。

| slot | 桌次 | 實際目標座位 | 版本 | 訓練筆數 | 部署權重開頭 |
|---|---|---|---|---:|---|
| 1 | T01 | 東 | A | 100,094 | e485c4fa |
| 2 | T01 | 東 | B | 1,000,028 | a135e35a |
| 3 | T02 | 南 | B | 1,000,028 | a135e35a |
| 4 | T02 | 南 | A | 100,094 | e485c4fa |

**下列 --live 指令會啟動真人桌及實際點擊。** 每次只跑一個 slot，從新局第一次決策前、自己尚未副露時啟動。先換掉範例代號並確認座位。換人時填實際代號並加 --changed。模型載入後預設不倒數（可用 `--delay 5` 恢復 5 秒倒數）、最多 40 步，沿用原驗證及熱鍵，開啟 trace、--auto-melds、--template-workers 4、--hand-reuse。不開逐步截圖及影子分析。Ctrl+Alt+P 暫停，Ctrl+Alt+R 恢復，Ctrl+Alt+S 停止。手動開下一局後重新啟動。不要同時啟動多個真人桌程序。

```powershell
& $py -B -m test_interface.w13_ab $batch play 1 --seat 東 --players P01 P02 P03 --live
```

第 2 局改 play 2，仍為東。第 3、4 局分別改 play 3 與 play 4，改成 --seat 南。重試使用同一 slot，會新增嘗試編號。若前一局未完成，請先補完同一位置再進下一個。每一次都在 $batch 下以 001、002 等編號分資料夾。中止、上限、介入等保留主程式退出碼，先查實際紀錄。此工具用於操作及試打記錄，不會產生模型組訓練 round。

## 3. 局後登記及配對

只在實際結算後輸入。settle 後的第一個數字是嘗試編號，第二個是我方本局淨分，可正、負或 0。以下為格式範例，請換成真實結果。可選自摸、胡牌、放槍、流局、其他。若有人接手，加 --takeover。已填的檔案不會被覆寫。

```powershell
& $py -B -m test_interface.w13_ab $batch settle 1 -4 --result 放槍
& $py -B -m test_interface.w13_ab $batch report
```

未完成不填分數。中止也可用 takeover 1 標記接手。人工改選或人工開下一局沿用 step_trace 的事後標記，步號從 0 開始。只有確實發生時才執行相應指令。

```powershell
$trace = (Get-Item "$batch\001\*.trace.jsonl").FullName
& $py -B -m src.control.step_trace annotate $trace --step 3 --override discard_12
& $py -B -m src.control.step_trace annotate $trace --step 0 --manual-start
& $py -B -m test_interface.w13_ab $batch report
```

games.csv 為逐局表，report.json 含兩版次數、完成、中止、代打、改選、接手、介入、缺配對及異常。報表可由原始檔重建，不要直接改匯出表。固定桌實際配對須 game_over、有分數、正確順序及座位、同桌同對手，並排除換人、代打、改選、接手、介入、操作異常及未驗證。這些是本工具的保守統計條件。每桌先採最早合格配對，再查兩桌是否同組且依序完成。若換組或重排出場順序，另開新批次。配對成功也不足以單憑四局推論模型強弱。規則直接取消（包括尚未支援的聽牌）不等於模型逾時代打，需對回原始 trace 檢查。

## 4. D5 與 W14

W14 的分場地預排見 w14.csv。D1、D2 是自製頁測試，D3、D4 是真人桌試打及交件，D5 分場封存。正式候選、對照及日期待團隊確認。沒有將 W13 的 A/B 直接定為 W14 交件。

W12 的獨立模型切版可另行重跑，指定全新報告檔名。此驗證另需兩組原始 last.pt、training_summary.json 及部署 training.json。

```powershell
& $py -B -m test_interface.run_model_switch --bundle models/W12 --out "$batch\switch_check.json"
```

前一輪離線 A/B/A 各 12 筆，分數向量 12 筆不同、實選 0 筆不同，切回 A 一致。穩定版 9eda083d 還原後 12/12 通過且零代打。兩局 163825、164112 均為該穩定版且於 max_steps 結束，不列入 A/B。未開新真人局、未聯絡對手。
