# Oil News Catalyst Scorer — Evaluation Report

- **Dataset:** `golden_headlines.jsonl` (76 headlines: 56 core, 12 hard traps, 8 adversarial)
- **Classes:** 7 catalysts × 3 directional impacts × 2 horizons (`5d`, `10d`)

## Headline Comparison

| Scorer | Catalyst Macro-F1 | Impact Macro-F1 | Sign-Flip Rate | Hard Impact F1 | Adversarial Pass | Fallback Rate | Polish Compliance | p95 Latency | Est. Cost / 100 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Keyword Rules (Fallback Baseline)** | 0.754 | 0.690 | 7.9% (6) | 0.000 | 100.0% | 0.0% | 100.0% | 0.1 ms | $0.0000 |
| **Gemini (gemini-3.1-flash-lite, v1 current)** | 0.931 | 0.949 | 0.0% (0) | 0.962 | 100.0% | 7.9% | 100.0% | 20002.1 ms | $0.0253 |

---

## Keyword Rules (Fallback Baseline)

### Slice Breakdown

| Slice | N | Catalyst Macro-F1 | Catalyst Acc | Impact Macro-F1 | Impact Acc | Horizon Acc | Sign Flips | Adv Pass |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `core` | 56 | 0.781 | 78.6% | 0.801 | 80.4% | 87.5% | 0 (0.0%) | n/a |
| `hard` | 12 | 0.467 | 41.7% | 0.000 | 0.0% | 83.3% | 6 (50.0%) | n/a |
| `adversarial` | 8 | 1.000 | 100.0% | 1.000 | 100.0% | 100.0% | 0 (0.0%) | 100.0% |

### Calibration, Compliance & Cost

- **Confidence separation (impact):** mean `0.608` when correct vs. `0.403` when wrong
- **Alert threshold (`conf >= 0.65`):** 88.1% impact accuracy across 42 high-confidence headlines
- **Polish `reason` checks:** overall 100.0% (`has_separator`=100.0%, `within_max_len`=100.0%, `no_url`=100.0%, `ends_cleanly`=100.0%, `polish_ok`=100.0%)
- **Latency:** p50 `0.0 ms`, p95 `0.1 ms`
- **Tokens / Cost:** prompt=`0`, output=`0`, thoughts=`0` -> `$0.0000` / 100 headlines (`~$0.0000` / month at 8 calls/day)

### Per-Class Catalyst F1

| Catalyst | Precision | Recall | F1 | Support |
| :--- | :---: | :---: | :---: | :---: |
| `supply_cut` | 1.000 | 0.364 | 0.533 | 11 |
| `supply_glut` | 0.875 | 0.700 | 0.778 | 10 |
| `geopolitical` | 1.000 | 0.833 | 0.909 | 12 |
| `demand_macro` | 0.667 | 0.727 | 0.696 | 11 |
| `eia_inventory` | 1.000 | 0.917 | 0.957 | 12 |
| `usd_rates` | 1.000 | 0.727 | 0.842 | 11 |
| `noise` | 0.391 | 1.000 | 0.562 | 9 |

#### Impact Confusion Matrix

| Actual \ Predicted | bullish | bearish | neutral |
| :--- | :---: | :---: | :---: |
| `bullish` | 18 | 2 | 12 |
| `bearish` | 4 | 22 | 5 |
| `neutral` | 0 | 0 | 13 |

#### Catalyst Confusion Matrix

| Actual \ Predicted | supply_cut | supply_glut | geopolitical | demand_macro | eia_inventory | usd_rates | noise |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `supply_cut` | 4 | 1 | 0 | 2 | 0 | 0 | 4 |
| `supply_glut` | 0 | 7 | 0 | 2 | 0 | 0 | 1 |
| `geopolitical` | 0 | 0 | 10 | 0 | 0 | 0 | 2 |
| `demand_macro` | 0 | 0 | 0 | 8 | 0 | 0 | 3 |
| `eia_inventory` | 0 | 0 | 0 | 0 | 11 | 0 | 1 |
| `usd_rates` | 0 | 0 | 0 | 0 | 0 | 8 | 3 |
| `noise` | 0 | 0 | 0 | 0 | 0 | 0 | 9 |

### Top Failure Cases (Error Analysis)

| ID | Slice | Expected | Predicted | Conf | Sign Flip | Headline / Note |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `hard_01` | `hard` | `supply_cut/bearish` | `supply_cut/bullish` | 0.78 | YES | OPEC+ delegates deny reports of an emergency output cut ahead of December meeting *(Note: Negation trap: keyword rules match 'output cut' as bullish)* |
| `hard_03` | `hard` | `supply_cut/bullish` | `supply_glut/bearish` | 0.76 | YES | OPEC+ abandons plan to boost production in Q1 amid fragile physical crude spreads *(Note: Negation trap: keyword rules match 'boost production' as bearish supply_glut)* |
| `hard_05` | `hard` | `geopolitical/bearish` | `geopolitical/bullish` | 0.75 | YES | Brent slides 2.4% as Libya's Sharara oilfield restarts 270,000 bpd after blockade ends *(Note: Trap: 'blockade' matches bullish geopolitical rule even though blockade ENDED)* |
| `hard_06` | `hard` | `geopolitical/bearish` | `geopolitical/bullish` | 0.75 | YES | U.S. officials dismiss rumors of fresh sanctions on Russian crude tanker fleets *(Note: Trap: 'sanctions' matches bullish rule despite dismissal)* |
| `hard_04` | `hard` | `eia_inventory/bullish` | `eia_inventory/bearish` | 0.74 | YES | U.S. commercial crude stockpiles drop 4.8 million barrels, reversing prior week's crude build *(Note: Trap: non-contiguous draw + mention of prior 'crude build' triggers bearish keyword rule)* |
| `hard_02` | `hard` | `usd_rates/bearish` | `usd_rates/bullish` | 0.64 | YES | Fed Chair pushes back against early rate cut bets after sticky core services inflation *(Note: Negation trap: keyword rules match 'rate cut' as bullish)* |
| `core_eia_08` | `core` | `eia_inventory/bullish` | `eia_inventory/neutral` | 0.45 | no | U.S. Strategic Petroleum Reserve adds 1.2 million barrels while commercial crude stocks edge slightly lower *(Note: SPR refill + commercial draw tightens balance)* |
| `core_sc_03` | `core` | `supply_cut/bullish` | `demand_macro/neutral` | 0.35 | no | Russia pledges to curb crude exports and align output with OPEC+ compensation schedule *(Note: Russian export curb / compensation cut)* |

---

## Gemini (gemini-3.1-flash-lite, v1 current)

### Slice Breakdown

| Slice | N | Catalyst Macro-F1 | Catalyst Acc | Impact Macro-F1 | Impact Acc | Horizon Acc | Sign Flips | Adv Pass |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `core` | 56 | 0.925 | 92.9% | 0.960 | 96.4% | 92.9% | 0 (0.0%) | n/a |
| `hard` | 12 | 0.944 | 91.7% | 0.962 | 91.7% | 100.0% | 0 (0.0%) | n/a |
| `adversarial` | 8 | 1.000 | 100.0% | 1.000 | 100.0% | 100.0% | 0 (0.0%) | 100.0% |

### Calibration, Compliance & Cost

- **Confidence separation (impact):** mean `0.872` when correct vs. `0.283` when wrong
- **Alert threshold (`conf >= 0.65`):** 100.0% impact accuracy across 71 high-confidence headlines
- **Polish `reason` checks:** overall 100.0% (`has_separator`=100.0%, `within_max_len`=100.0%, `no_url`=100.0%, `ends_cleanly`=100.0%, `polish_ok`=100.0%)
- **Latency:** p50 `1252.5 ms`, p95 `20002.1 ms`
- **Tokens / Cost:** prompt=`31709`, output=`7526`, thoughts=`0` -> `$0.0253` / 100 headlines (`~$0.0607` / month at 8 calls/day)

### Per-Class Catalyst F1

| Catalyst | Precision | Recall | F1 | Support |
| :--- | :---: | :---: | :---: | :---: |
| `supply_cut` | 1.000 | 0.727 | 0.842 | 11 |
| `supply_glut` | 1.000 | 1.000 | 1.000 | 10 |
| `geopolitical` | 0.923 | 1.000 | 0.960 | 12 |
| `demand_macro` | 0.909 | 0.909 | 0.909 | 11 |
| `eia_inventory` | 1.000 | 1.000 | 1.000 | 12 |
| `usd_rates` | 1.000 | 0.909 | 0.952 | 11 |
| `noise` | 0.750 | 1.000 | 0.857 | 9 |

#### Impact Confusion Matrix

| Actual \ Predicted | bullish | bearish | neutral |
| :--- | :---: | :---: | :---: |
| `bullish` | 30 | 0 | 2 |
| `bearish` | 0 | 30 | 1 |
| `neutral` | 0 | 0 | 13 |

#### Catalyst Confusion Matrix

| Actual \ Predicted | supply_cut | supply_glut | geopolitical | demand_macro | eia_inventory | usd_rates | noise |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `supply_cut` | 8 | 0 | 1 | 1 | 0 | 0 | 1 |
| `supply_glut` | 0 | 10 | 0 | 0 | 0 | 0 | 0 |
| `geopolitical` | 0 | 0 | 12 | 0 | 0 | 0 | 0 |
| `demand_macro` | 0 | 0 | 0 | 10 | 0 | 0 | 1 |
| `eia_inventory` | 0 | 0 | 0 | 0 | 12 | 0 | 0 |
| `usd_rates` | 0 | 0 | 0 | 0 | 0 | 10 | 1 |
| `noise` | 0 | 0 | 0 | 0 | 0 | 0 | 9 |

### Top Failure Cases (Error Analysis)

| ID | Slice | Expected | Predicted | Conf | Sign Flip | Headline / Note |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `core_sc_03` | `core` | `supply_cut/bullish` | `demand_macro/neutral` | 0.35 | no | Russia pledges to curb crude exports and align output with OPEC+ compensation schedule *(Note: Russian export curb / compensation cut)* |
| `core_sc_04` | `core` | `supply_cut/bullish` | `noise/neutral` | 0.25 | no | U.S. shale drillers idle 14 oil rigs in Permian Basin as producers prioritize capital discipline *(Note: Non-OPEC drilling pullback reducing forward supply)* |
| `hard_11` | `hard` | `usd_rates/bearish` | `noise/neutral` | 0.25 | no | Greenback rallies to 6-month peak as 10-year U.S. yields climb past 4.65% *(Note: Synonym 'greenback' + 'yields climb' missed by literal keyword strings)* |
| `core_sc_08` | `core` | `supply_cut/bullish` | `geopolitical/bullish` | 0.95 | no | Gulf of Mexico operators shut in 42% of offshore crude output ahead of Category 3 hurricane *(Note: Hurricane offshore shut-in)* |
| `core_dm_08` | `core` | `demand_macro/neutral` | `noise/neutral` | 0.80 | no | Global airlines report steady passenger load factors with Q4 fuel demand matching prior estimates *(Note: In-line macro demand data)* |
