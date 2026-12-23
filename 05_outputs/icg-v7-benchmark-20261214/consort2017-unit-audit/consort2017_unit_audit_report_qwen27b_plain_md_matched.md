# CONSORT 2017-Informed Aggregation-Unit Audit Report (`dev_54`)
_Model: `qwen27b` | Input Format: `plain_md_matched` | Generated: 2026-12-16T16:42:23.496617+00:00_

## 1. Overall Comparison vs ICG v7.1 Gold & Batch 1 Baselines

| System / Condition | Comparison Role | N | Unit Accuracy | Cohen's κ | Gold-Macro F1 | Union-Macro F1 | Quote Grounded | Schema-valid |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Batch 1: `dev54_27b_v0_rep_r1` | **Matched Primary** | 54 | 74.07% (40/54) | NA | NA | NA | NA | NA |
| Batch 1: `dev54_27b_v3_r1` | Descriptive (cross-format/model) | 54 | 72.22% (39/54) | NA | NA | NA | NA | NA |
| Batch 1: `dev54_9b_v0_rep_r1` | Descriptive (cross-format/model) | 54 | 68.52% (37/54) | NA | NA | NA | NA | NA |
| Unit Auditor: **`consort2017_pure`** | Controlled Intervention | 54 | **85.19% (46/54)** | 0.7934 | 0.6242 | 0.6242 | 94.4% | 54/54 |
| Unit Auditor: **`consort2017_icg_policy`** | Controlled Intervention | 54 | **74.07% (40/54)** | 0.6437 | 0.4993 | 0.4993 | 87.0% | 54/54 |
| Unit Auditor: **`consort2017_icg6`** | Controlled Intervention | 54 | **81.48% (44/54)** | 0.7450 | 0.6040 | 0.5177 | 90.7% | 53/54 |

## 2. Accuracy by Clinical Trial Design

| Design | N | `consort2017_pure` | `consort2017_icg_policy` | `consort2017_icg6` |
|---|---:|---:|---:|---:|
| 안과 양안 비교 | 22 | 90.9% (20/22, κ=0.48) | 90.9% (20/22, κ=0.48) | 95.5% (21/22, κ=0.82) |
| 안과 평행군 | 4 | 100.0% (4/4, κ=NA) | 100.0% (4/4, κ=NA) | 100.0% (4/4, κ=NA) |
| 치과 분할구강 | 24 | 79.2% (19/24, κ=0.64) | 54.2% (13/24, κ=0.31) | 66.7% (16/24, κ=0.44) |
| 치과 평행군 | 4 | 75.0% (3/4, κ=0.00) | 75.0% (3/4, κ=0.00) | 75.0% (3/4, κ=0.00) |

## 3. Matched Paired Change vs Batch 1 (`dev54_27b_v0_rep_r1`)

- **`consort2017_pure`**: Net `+6` (`+8` gained: `['PMID33169543_Q01', 'PMID43017259_Q01', 'PMID42646217_Q01', 'PMID30962853_Q01', 'PMID32040462_Q01', 'PMID29657529_Q01', 'PMID37615697_Q01', 'PMID42718940_Q01']`, `-2` lost: `['PMID42591458_Q01', 'PMID31849400_Q01']`)
- **`consort2017_icg_policy`**: Net `+0` (`+6` gained: `['PMID42646217_Q01', 'PMID30962853_Q01', 'PMID32040462_Q01', 'PMID29657529_Q01', 'PMID37615697_Q01', 'PMID42718940_Q01']`, `-6` lost: `['PMID41585985_Q01', 'PMID42591458_Q01', 'PMID29390529_Q01', 'PMID36339386_Q01', 'PMID32342053_Q01', 'PMID31849400_Q01']`)
- **`consort2017_icg6`**: Net `+4` (`+8` gained: `['PMID43017259_Q01', 'PMID42646217_Q01', 'PMID30962853_Q01', 'PMID32040462_Q01', 'PMID29657529_Q01', 'PMID37615697_Q01', 'PMID27418806_Q01', 'PMID42718940_Q01']`, `-4` lost: `['PMID31531367_Q01', 'PMID41585985_Q01', 'PMID42591458_Q01', 'PMID31849400_Q01']`)

## 4. Benchmark QA Disagreement Audit

- **Paired comparison (`consort2017_pure` -> `consort2017_icg6`, both schema-valid `n=53`)**:
  - Fixed (`consort2017_pure` wrong -> `consort2017_icg6` right): `1` `['PMID27418806_Q01']`
  - Regressed (`consort2017_pure` right -> `consort2017_icg6` wrong): `3` `['PMID31531367_Q01', 'PMID33169543_Q01', 'PMID41585985_Q01']`
  - **Both agree against Gold (High-priority QA / systematic-bias review)**: `6` `['PMID27994310_Q01', 'PMID31849400_Q01', 'PMID32994868_Q01', 'PMID38812655_Q01', 'PMID38863249_Q01', 'PMID42591458_Q01']`
  - Both wrong with different predictions: `0` `[]`
  - Invalid / transport-failed in any active condition: `1` `['PMID25276652_Q01']`

| Question ID | Design | Gold | Batch1 | `consort2017_pure` | `consort2017_icg_policy` | `consort2017_icg6` | Denom Entity (`consort2017_icg6`) | Ambiguous? | Evidence Quote (`consort2017_icg6`) |
|---|---|---|---|---|---|---|---|---:|---|
| `PMID27994310_Q01` | 치과 분할구강 | **other** | `tooth` | `tooth` | `tooth` | `tooth` | restoration | no | at 12-month time period, 37 restorations were evaluated in each group |
| `PMID31849400_Q01` | 치과 분할구강 | **quadrant** | `quadrant` | `patient` | `patient` | `patient` | patient | YES | Two quadrants were randomly chosen by coin flip: in one of the quadrants, only SRP was conducted (control side |
| `PMID32994868_Q01` | 치과 분할구강 | **other** | `tooth` | `tooth` | `tooth` | `tooth` | tooth | no | The total average time for surgeries was 21.76 (SD±7.68) minutes. Table 1 shows how, in each of the parts the  |
| `PMID38812655_Q01` | 치과 분할구강 | **site** | `tooth` | `tooth` | `patient` | `tooth` | tooth | YES | patients allowing at least 2 symmetrical same-group teeth (incisor or premolar) in the same mandible for NSPT  |
| `PMID38863249_Q01` | 치과 평행군 | **site** | `tooth` | `patient` | `patient` | `patient` | index teeth (n = 90 MT / n = 94 PT) | YES | The individual participant was the unit of analysis. The primary outcome parameter was the mean change of GR a |
| `PMID42591458_Q01` | 치과 분할구강 | **site** | `site` | `patient` | `patient` | `patient` | patient | no | The primary endpoint, 12-month marginal bone loss (MBL), was analyzed using a paired t-test at α = 0.05. |
| `PMID31531367_Q01` | 치과 분할구강 | **site** | `site` | `site` | `site` | `patient` | patient | no | Ten subjects were recruited and completed the study. Descriptive statistics (e.g., means, standard deviations, |
| `PMID33169543_Q01` | 치과 분할구강 | **patient** | `tooth` | `patient` | `other` | `site` | membrane | YES | In a split-mouth design, five test membranes (e-PTFE) with a dual-layer configuration and five control membran |
| `PMID41585985_Q01` | 치과 분할구강 | **site** | `site` | `site` | `patient` | `patient` | patient | no | Healing scores rated excellent in 4 patients in Site I and 3 patients in Site II, whereas healing score rated  |
| `PMID27418806_Q01` | 안과 양안 비교 | **site** | `eye` | `eye` | `eye` | `site` | eyelid | YES | Scar appearance was assessed for each eye separately on a 6-point scale by erythema (0= no erythema, 1= mild e |
| `PMID25276652_Q01` | 안과 양안 비교 | **site** | `eye` | `eye` | `eye` | `INVALID` |  | no |  |

## 5. Confusion Matrices (Gold rows × Pred cols)

### `consort2017_pure`
```json
{
  "patient": {
    "patient": 11
  },
  "site": {
    "site": 14,
    "patient": 2,
    "tooth": 1,
    "eye": 2
  },
  "quadrant": {
    "quadrant": 1,
    "patient": 1
  },
  "other": {
    "tooth": 2
  },
  "tooth": {
    "tooth": 1
  },
  "eye": {
    "eye": 19
  }
}
```
### `consort2017_icg_policy`
```json
{
  "patient": {
    "other": 1,
    "patient": 10
  },
  "site": {
    "site": 10,
    "patient": 6,
    "tooth": 1,
    "eye": 2
  },
  "quadrant": {
    "quadrant": 1,
    "patient": 1
  },
  "other": {
    "tooth": 2
  },
  "tooth": {
    "patient": 1
  },
  "eye": {
    "eye": 19
  }
}
```
### `consort2017_icg6`
```json
{
  "patient": {
    "site": 1,
    "patient": 10
  },
  "site": {
    "patient": 4,
    "site": 13,
    "tooth": 1,
    "INVALID": 1
  },
  "quadrant": {
    "quadrant": 1,
    "patient": 1
  },
  "other": {
    "tooth": 2
  },
  "tooth": {
    "tooth": 1
  },
  "eye": {
    "eye": 19
  }
}
```
