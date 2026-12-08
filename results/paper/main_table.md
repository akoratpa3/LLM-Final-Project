| Group | Model | ID (op 2–10) | Edge (op 11–14) | Hard (op 15–20) | Δ edge vs base |
|---|---|---|---|---|---|
| AR-100M · released checkpoints | Base (no RL) | 97.4 [96.2, 98.3] | 25.0 [21.0, 29.5] | 10.7 [8.4, 13.4] | — |
| AR-100M · released checkpoints | RL op 7–10 | 97.7 [96.5, 98.5] | 25.5 [21.5, 30.0] | 12.8 [10.4, 15.7] | +0.5 |
| AR-100M · released checkpoints | RL op 9–12 | **98.4 [97.4, 99.1]** | 63.7 [58.9, 68.3] | 13.0 [10.5, 15.9] | +38.7 |
| AR-100M · released checkpoints | RL op 11–14 | 97.2 [95.9, 98.1] | **75.5 [71.1, 79.5]** | **22.0 [18.9, 25.5]** | +50.5 |
| AR-100M · released checkpoints | RL op 17–20 | 74.8 [71.8, 77.5] | 31.5 [27.1, 36.2] | 15.2 [12.5, 18.3] | +6.5 |
| Reference | Best constant guess (most common answer per op) | 24.9 | 6.5 | 13.0 | — |

Greedy pass@1 (%) on test_set_final.jsonl (100 problems per op; ID (op 2–10): 900, Edge (op 11–14): 400, Hard (op 15–20): 600). Brackets: 95% Wilson interval. Bold: best in column. Δ edge: change in edge accuracy vs. the same family's base model, in points. Best constant guess: always answering each op's most common answer (a floor to beat).
