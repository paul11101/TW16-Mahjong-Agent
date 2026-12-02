# Evaluation Environment v1 Freeze

## 固定版本

- 評測環境提交：`6328d119a72d15e775803721c6d1b9d9a38feb72`
- Repository：`paul11101/TW16-Mahjong-Agent`
- 評測腳本：`scripts/eval_bc_agent.py`
- 評測設定：`configs/eval_suite.json`
- 固定規則：台灣 16 張麻將，規則版本 `1.0.0`
- 固定莊家：座位 0
- 固定座位輪換：東、南、西、北，每個 `wall_seed` 輪換 4 局
- 固定牌山：使用設定檔中的 25 個 seed；長度千局資料由 `0..249` 的固定 seed 與座位輪換產生

評測提交是將對手設定、座位輪換與新增的非法動作統計收斷在 `6328d11`。之後的版本若只修改文件或無關程式，不應沿用本環境時直接稱為新的評測環境；重新凍結時要更新本文件的 commit。

## 評測設定包含

設定檔固定以下六種對手陣容：

- `baseline_3`
- `aggressive_3`
- `menzen_defensive_3`
- `balanced_3`
- `mixed_styles`
- `seeded_random_3`

加權參數、種子偏移、規則機制與座位輪換均由 `configs/eval_suite.json` 與 `scripts/eval_bc_agent.py` 驗證。

## 重跑方式

在專案根目錄執行：

```powershell
python scripts\eval_bc_agent.py `
  --agent model `
  --checkpoint models\bc_v1.pt `
  --model-version bc_v1 `
  --suite configs\eval_suite.json `
  --cycles 25 `
  --output reports\bc_v1_eval_suite_v1.json `
  --csv reports\bc_v1_eval_suite_v1.csv
```

若要重跑 v2：

```powershell
python scripts\eval_bc_agent.py `
  --agent model `
  --checkpoint models\bc_v2.pt `
  --model-version bc_v2 `
  --suite configs\eval_suite.json `
  --cycles 25 `
  --output reports\bc_v2_eval_suite_v1.json `
  --csv reports\bc_v2_eval_suite_v1.csv
```

只跑指定對手陣容時可重複加入 `--lineup`，例如：

```powershell
python scripts\eval_bc_agent.py --agent baseline --lineup mixed_styles --cycles 25
```

## Day 4 實測觀察

實際保存在以下報告：

- [BC v1 固定隨機千局報告](../reports/bc_v1_eval_20261201_194358_682638.json)
- [BC v2 固定隨機千局報告](../reports/bc_v2_eval_20261201_194543_609725.json)
- [Day 4 摘要快照](../reports/day4_bc_fixed_random_observation.json)

在種子 `0..249`、三家固定隨機策略、四方位輪換的 1,000 局中：

| 模型 | 完成局數 | 胡牌 | 胡牌率 | 放槍 | 流局 | 平均淨得分 | fallback 代打 |
|---|---:|---:|---:|---:|---:|---:|---:|
| bc_v1 | 1,000 | 20 | 2.0% | 0 | 977 | +3.8 | 0 |
| bc_v2 | 1,000 | 228 | 22.8% | 1 | 770 | +54.4 | 0 |

規則相關觀察：

- 流局數量很高：bc_v1 為 977／1,000，bc_v2 為 770／1,000。
- bc_v2 比 bc_v1 多胡 208 局，平均淨得分也比 bc_v1 多 50.6 分。
- 原始報告沒有逐局 `draw_tenpai`／`tenpai_by_seat` 欄位，因此無法從這批 JSON 指出「流局時共有幾局聽牌」；重跑時必須保留這些欄位。
- 這批實測是固定隨機策略對手，不是新設定檔中的六個加權／Baseline 陣容實測。不要把這批 1,000 局表述成已跑完 `eval_suite.json` 的全部對手。

## 同一個 bc_v2 對不同加權對手的比較

正式比較只接受 `bc_v2` 針對下列兩個陣容使用完全相同的 25 個牌山種子：

- `aggressive_3`：三家積極鳴牌型。
- `menzen_defensive_3`：三家門清防守型。

每個陣容各有 25 × 4 = 100 局；合計 200 局。待測座位輪換東、南、西、北，莊家固定為座位 0。
兩組報告應逐一比較：

- `agent_deal_in`：待測模型放槍次數與放槍率。
- `draw_tenpai`：流局時待測模型是否聽牌。
- `summary.deal_in_rate`
- `summary.draw_tenpai_rate`

重跑命令：

```powershell
# 積極鳴牌型
python scripts\eval_bc_agent.py `
  --agent model `
  --checkpoint models\bc_v2.pt `
  --model-version bc_v2 `
  --suite configs\eval_suite.json `
  --lineup aggressive_3 `
  --cycles 25 `
  --output reports\bc_v2_aggressive_eval_v1.json `
  --csv reports\bc_v2_aggressive_eval_v1.csv

# 門清防守型
python scripts\eval_bc_agent.py `
  --agent model `
  --checkpoint models\bc_v2.pt `
  --model-version bc_v2 `
  --suite configs\eval_suite.json `
  --lineup menzen_defensive_3 `
  --cycles 25 `
  --output reports\bc_v2_menzen_defensive_eval_v1.json `
  --csv reports\bc_v2_menzen_defensive_eval_v1.csv
```

目前工作區沒有 `models\bc_v2.pt`，因此尚未產出這兩份實測 JSON；下列結論在兩份報告產出前均不得聲稱已驗證：

1. 積極鳴牌型與門清防守型哪一種使 bc_v2 放槍率較高。
2. 哪一種對手陣容使 bc_v2 流局聽牌率較高。
3. 放槍率與流局聽牌率是否因對手行為而發生明顯變化。

## 可重跑驗證

凍結環節至少執行：

```powershell
python -m pytest tests\test_eval_bc_agent.py
python scripts\eval_bc_agent.py --help
```
