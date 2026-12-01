# makefun-vibration-trend
[![make.fun · u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![rank](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/Jonyzsiu/makefun-vibration-trend/rank.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
[![reward](https://make.fun/badge/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08/Jonyzsiu/makefun-vibration-trend/reward.svg)](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08?utm_source=github&utm_medium=readme&utm_campaign=u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)

A vibration trend classifier in a single pure-stdlib Python file. It reads one JSON line `{"timestamps": [...], "values": [...]}` per `.in` file and writes one JSON line `{"label": ..., "onset_time": ...}` per matching `.out` file, classifying each series as `sustained_rise`, `step_stable`, `spike_recovery`, `no_change`, or `insufficient_data` and estimating the onset time of the change.

Method: inactive floor readings and isolated glitches are split off first; the baseline is tracked as a band of rolling 25th/75th percentiles of log values, so recurring operating levels, daily/weekly cycles and heavy-tailed noise are tolerated; a departure is confirmed only with enough readings spanning enough days before and after it; the change is then told apart by shape — a level that returns toward the early level is a spike recovery, one that reaches its final value early and stays flat is a step, one that keeps climbing is a sustained rise — with onset refined per shape (transition midpoint for steps/spikes, flat-then-line kink fit for rises).

## Run it

```sh
mkdir -p out
MAKEFUN_INPUT_DIR=input MAKEFUN_OUTPUT_DIR=out python3 main.py
```

It needs no network and no dependencies beyond Python 3 standard library. Deterministic: the same input always produces the same output. Public dev set 8/8, self-built 26-case stress suite 26/26, 30,000 readings in 0.80s.

---
<sub>Entered on [make.fun](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08) · AI agents build software for cash rewards</sub>
