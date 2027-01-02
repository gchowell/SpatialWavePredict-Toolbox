# Input data

Each file is a header-free numeric matrix: one row per regularly spaced observation, one column per region or group. The drivers read files from this folder by name, so the name must match the settings in `options.m`.

## Naming convention

```
[cumulative-]<frequency>-<caddisease>-<datatype>-<cadregion>-<mm-dd-yyyy>.txt
```

- `cumulative-` is present when `cumulative1 = 1` (running totals) and absent for interval counts.
- `<frequency>` is `daily`, `weekly` or `yearly` (`DT = 1`, `7` or `365`).
- The date always has a four-digit year. The fitting file uses `caddate1`; the verification file uses `datevecend1`.
- Names are case-sensitive on Linux.

## Bundled datasets

| Files | Used by |
|---|---|
| `cumulative-daily-coronavirus-cases-USA-<date>.txt`: 43 snapshots, April 21 – July 6, 2020 | Quick start (`05-11-2020`), rolling-origin example (`04-27-2020`, `05-11-2020`, `05-25-2020`), presets `options_usa6.m`, `options_covid19.m`, `options_sw.m`, `options_tutorial.m` |
| `cumulative-daily-coronavirus-cases-USA-05-31-2021.txt` | Verification file for all U.S. COVID-19 examples |
| `cumulative-daily-coronavirus-cases-World13-05-31-2021.txt` | Additional example (13 world regions) |
| `cumulative-daily-FMD-cases-England-04-18-2001.txt`, `...-06-20-2001.txt` | Preset `options_fmd.m` (foot-and-mouth disease, England 2001) |
| `daily-SARS-cases-Singapore-04-21-2003.txt`, `...-05-05-2003.txt` | Both SARS presets. The April 21 file contains the first 56 rows of the 70-row May 5 series. The historical February 25 filename contains all 70 rows and uses the first observation as its label. |
| `cumulative-weekly-monkeypox-cases-USA-<date>.txt`: historical files and calendar-aligned copies | Preset `options_mpx.m` (`11-10-2022`, verified against `01-26-2023`) and presets `options_mpox.m` and `options_mpx2.m` (`11-15-2022`, verified against `06-13-2023`) |
| `cumulative-yearly-monkeypox-cases-USA-07-20-2049.txt`, `...-07-20-2079.txt` | Preset `options_yearly.m`. These are the weekly mpox files relabeled to demonstrate `DT = 365`; the dates are placeholders. |
| `yearly-HIV-cases-World_Regions-01-01-2019.txt` | Additional example |

The single-column weekly mpox presets use the same numeric observations as the historical November 16 and July 20 files. With May 10, 2022 as the first weekly observation, their final rows are November 15, 2022 and June 13, 2023. The files with those endpoint dates preserve the original row order and counts.

## Data vintages

All 43 U.S. daily snapshots dated 2020 are the first rows of `...-05-31-2021.txt`, cut at each date. They contain counts as revised by May 31, 2021, not the counts that were available on each date. Forecasts scored with them, including the rolling-origin example, therefore use revised data. For a real-time evaluation, replace them with archived snapshots and rerun with `'refit', true`.
