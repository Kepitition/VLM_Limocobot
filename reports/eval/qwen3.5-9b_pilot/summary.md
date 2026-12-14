# Scoring summary

Frozen data: objects.json `812079568fa7…`, manifest.jsonl `922f9f4acefd…`

## Runs

| Run folder | Model, mode | Prompt | Prompt sha256 | Seeds | Answers (recorded of expected) | Note |
|---|---|---|---|---|---|---|
| `runs/qwen3.5-9b_nothink/20261119_124238` | qwen3.5-9b nothink | grounding_v2 | `e45f87ec303d…` | 0 1 2 | 117 of 117 |  |
| `runs/qwen3.5-9b_think/20261119_124938` | qwen3.5-9b think | grounding_v2 | `e45f87ec303d…` | 0 | 39 of 39 |  |

## Overall

| Model | Mode | Answers | Items | Seeds | Accuracy | Hit rate (present) | Rejection rate (absent) | Mean IoU of hits | Parse fail | Truncated | Latency median / p90 (s) | Output tokens median | Consistency across seeds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen3.5-9b | nothink | 117 | 39 | 0 1 2 | 100.0% (117/117) | 100.0% (87/87) | 100.0% (30/30) | 0.77 | 0 | 0 | 3.5 / 4.3 | 44 | 100% |
| qwen3.5-9b | think | 39 | 39 | 0 | 97.4% (38/39) | 96.6% (28/29) | 100.0% (10/10) | 0.72 | 0 | 0 | 38.0 / 78.7 | 492 | – |

## By instruction category

| Model | Mode | Category | Answers | Accuracy | Hit rate (present) | Rejection rate (absent) | Mean IoU of hits | Parse fail | Truncated | Latency median (s) | Consistency across seeds |
|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen3.5-9b | nothink | direct | 30 | 100.0% (30/30) | 100.0% (30/30) | – | 0.79 | 0 | 0 | 4.0 | 100% |
| qwen3.5-9b | nothink | appearance | 15 | 100.0% (15/15) | 100.0% (15/15) | – | 0.75 | 0 | 0 | 3.9 | 100% |
| qwen3.5-9b | nothink | spatial | 12 | 100.0% (12/12) | 100.0% (12/12) | – | 0.79 | 0 | 0 | 3.5 | 100% |
| qwen3.5-9b | nothink | similar | 15 | 100.0% (15/15) | 100.0% (15/15) | – | 0.71 | 0 | 0 | 3.7 | 100% |
| qwen3.5-9b | nothink | paraphrase | 15 | 100.0% (15/15) | 100.0% (15/15) | – | 0.78 | 0 | 0 | 4.2 | 100% |
| qwen3.5-9b | nothink | absent | 30 | 100.0% (30/30) | – | 100.0% (30/30) | – | 0 | 0 | 1.8 | 100% |
| qwen3.5-9b | think | direct | 10 | 100.0% (10/10) | 100.0% (10/10) | – | 0.74 | 0 | 0 | 34.3 | – |
| qwen3.5-9b | think | appearance | 5 | 100.0% (5/5) | 100.0% (5/5) | – | 0.80 | 0 | 0 | 46.3 | – |
| qwen3.5-9b | think | spatial | 4 | 100.0% (4/4) | 100.0% (4/4) | – | 0.74 | 0 | 0 | 47.6 | – |
| qwen3.5-9b | think | similar | 5 | 80.0% (4/5) | 80.0% (4/5) | – | 0.66 | 0 | 0 | 50.3 | – |
| qwen3.5-9b | think | paraphrase | 5 | 100.0% (5/5) | 100.0% (5/5) | – | 0.65 | 0 | 0 | 32.9 | – |
| qwen3.5-9b | think | absent | 10 | 100.0% (10/10) | – | 100.0% (10/10) | – | 0 | 0 | 20.5 | – |

## Outcomes

| Model | Mode | hit | miss | missed_detection | true_reject | false_alarm | parse_fail | truncated |
|---|---|---|---|---|---|---|---|---|
| qwen3.5-9b | nothink | 87 | 0 | 0 | 30 | 0 | 0 | 0 |
| qwen3.5-9b | think | 28 | 1 | 0 | 10 | 0 | 0 | 0 |

Overlays: `overlays/<item_id>_<model>_<mode>_s<seed>.png`, green = correct box, red = predicted box (cross = its centre).
