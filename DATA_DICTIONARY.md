# Data Dictionary

**Dataset:** `combined_timeline_anonymised.csv`
**Rows:** 69,639 one-second samples · **Columns:** 29
**Coverage:** 20 drive-test recordings, 220 play cycles (232 session groupings, of which 12 contain no playback)
**Modelling subset:** 65,137 PLAYING/BUFFERING seconds at a 7.49% buffering rate

Radio KPI and YouTube player-state measurements sampled at **1 Hz** during YouTube
streaming on a 4G/LTE network. Each row is one second of one playback cycle. This
is the **concurrent-detection** dataset (Track 1); the hybrid forecasting dataset
is documented separately in `hybrid_forecasting/DATA_DICTIONARY.md`.

---

## Collection summary

| Item | Value |
|------|-------|
| Period | 28 October – 4 November 2026 (7 collection days; see `day_index`) |
| Location | Riyadh, Saudi Arabia (collected during vehicular mobility / drive test) |
| Network | A major Saudi 4G/LTE operator (**anonymised**); Band B3 predominant |
| Connectivity | Wi-Fi disabled throughout — throughput is **cellular-only** |
| Device | Samsung Galaxy S21 (SM-G991B), Android 12 |
| Tool | *Field Expert*, a purpose-built Android measurement application |
| Content | Two public YouTube videos (`aqz-KE-bpKQ`, `Mnag3pcT5fo`), fixed 1440p, ~5-minute cycles |
| Labels | YouTube IFrame Player API `onStateChange`; a mid-playback `BUFFERING` state (≥ 1 s, after first frame) is a stall. Start-up buffering is **excluded**. Labels are independent of the radio/throughput features (no circularity). |

**Prediction target:** the `State` column value `BUFFERING` (a mid-playback stall).
**Core radio KPIs used for modelling:** `RSRP (dBm)`, `RSRQ (dB)`, `SINR (dB)`, `CQI`, `DL (kbps)`, `UL (kbps)`.

---

## Columns

| # | Column | Type | Units / values | Description |
|---|--------|------|----------------|-------------|
| 1 | `seq` | integer | 1 … 69,639 | Chronological order index (ascending in original collection time). Lets the chronological train/test split be reproduced without exposing absolute timestamps. |
| 2 | `session_id` | integer | 1 … 232 | **Play-cycle** pseudonym (one per play cycle). Grouping unit for leakage-safe splits and per-session statistics. Numbered chronologically; no published key to the original recording name. |
| 3 | `recording_id` | integer | 1 … 20 | Drive-test recording pseudonym (one per source recording). Numbered chronologically by the recording's earliest sample. |
| 4 | `day_index` | integer | 1 … 7 | Collection day, **order preserved** (replaces calendar dates). |
| 5 | `Cycle` | integer | 1–16 | Playback-cycle index within a recording (one ~5-minute play = one cycle). |
| 6 | `video_id` | text | `aqz-KE-bpKQ`, `Mnag3pcT5fo`, `UNKNOWN` | Video for the row, propagated within a cycle; `UNKNOWN` where not resolved. |
| 7 | `State` | categorical | `PLAYING`, `BUFFERING`, `IDLE`, `LOADING` | Player state. **`BUFFERING` is the stall / prediction target.** |
| 8 | `Resolution` | text | e.g. `2560x1440` | Actual rendered video resolution. |
| 9 | `Quality label` | text | `hd1440`, `hd720`, `large`, `small` | YouTube quality tag. |
| 10 | `Codec` | text | e.g. `av01.0.08M.08` | Active video codec string. |
| 11 | `Buffer ahead (s)` | float | 0–28.3 s | Seconds of video buffered ahead of the playback position. |
| 12 | `Dropped frames` | integer | count (cumulative) | Dropped video frames reported by the player. |
| 13 | `Total frames` | integer | count (cumulative) | Total video frames reported by the player. |
| 14 | `FPS` | numeric | 30 or 60 | Nominal frames-per-second of the current stream. |
| 15 | `Optimal resolution` | text | e.g. `2560x1440` | Player's optimal resolution for the viewport. |
| 16 | `Viewport` | text | e.g. `360x203` | Player viewport size in pixels. |
| 17 | `YT connection speed (kbps)` | numeric | kbps | YouTube's own estimated connection speed. |
| 18 | `YT network activity (KB)` | numeric | KB | YouTube app network activity in the sampling interval. |
| 19 | `Tech` | categorical | `4G`, `3G`, `2G`, `—` | Radio access technology of the serving cell (`—` = unknown/none). |
| 20 | `Band` | categorical | e.g. `B3`, `B1`, `B20`, `B8`, `GSM-900` | Serving-cell frequency **band only** — no cell identifiers. |
| 21 | `RSRP (dBm)` | float | −121 … −47 dBm | Reference Signal Received Power. |
| 22 | `RSRQ (dB)` | float | −25 … −4 dB | Reference Signal Received Quality. |
| 23 | `SINR (dB)` | float | −17 … 30 dB | Signal-to-Interference-plus-Noise Ratio (modem RS-SNR). |
| 24 | `CQI` | integer | 1 … 15 | Channel Quality Indicator. |
| 25 | `DL (kbps)` | numeric | kbps | YouTube-app **downlink** throughput in the interval (app-UID byte delta; cellular only). |
| 26 | `UL (kbps)` | numeric | kbps | YouTube-app **uplink** throughput in the interval. |
| 27 | `Data state` | categorical | `CONNECTED`, `SUSPENDED` | Mobile-data connection state. |
| 28 | `Video id` | text (sparse) | `aqz-KE-bpKQ`, `Mnag3pcT5fo` | Raw player-reported video id where available. |
| 29 | `Events` | text (sparse) | free text | Event log: cycle start/end, first-frame/start-up time (playback-relative seconds), stall start/end, resolution changes, handovers. **Handover entries have had cell identifiers removed during anonymisation.** |

---

## Anonymisation

To protect privacy, the following were removed before release and are **not** present in this file:

- **Precise location** — GPS latitude and longitude (dropped entirely).
- **Cell identifiers** — Cell ID, PCI, EARFCN and ARFCN columns, **and** the EARFCN/PCI values that appeared inside handover strings in the `Events` column.
- **Exact timestamps** — the wall-clock `Time` and Unix `Epoch ms` columns were removed; chronology is preserved only through the order index `seq` and the ordinal `day_index` (1–7). No absolute date or time of day is recoverable.
- **Recording filenames** — the raw `source_zip` filename (which embedded collection dates/times) was replaced by the integer `recording_id`, and the text play-cycle name by the integer `session_id`.
- **Operator** — the network operator is not named; only the generic `Tech` and `Band` are retained.

No device identifiers (IMEI, IMSI, MSISDN) are present. All data describe the
researcher's own device on the researcher's own consumer mobile subscription. This
matches the anonymisation of the hybrid dataset in `hybrid_forecasting/`; `seq`,
`session_id` and `recording_id` are **independent per-file pseudonyms** and are not
a key across the two datasets.

The anonymisation of the raw export is performed by `src/anonymize.py` in the
accompanying pipeline; the timestamp/identifier pseudonymisation above is applied
to the released CSV so that no absolute time or filename is published.

**Licence:** this dataset is released under **CC-BY-4.0**.
