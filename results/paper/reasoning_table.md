| Group | Model | Band | Answer | Process-perfect | Right answer, flawed steps | Steps right before 1st error | Most common 1st error |
|---|---|---|---|---|---|---|---|
| AR-100M · released checkpoints | Base (no RL) | ID (op 2–10) | 97.4 | 89.4 | 8.0 | 96.7 | wrong dependencies (7.8%) |
| AR-100M · released checkpoints | Base (no RL) | Edge (op 11–14) | 25.0 | 18.2 | 6.8 | 70.8 | wrong value (60.2%) |
| AR-100M · released checkpoints | Base (no RL) | Hard (op 15–20) | 10.7 | 0.0 | 10.7 | 38.7 | wrong value (86.3%) |
| AR-100M · released checkpoints | RL op 7–10 | ID (op 2–10) | 97.7 | 89.1 | 8.6 | 96.4 | wrong dependencies (8.3%) |
| AR-100M · released checkpoints | RL op 7–10 | Edge (op 11–14) | 25.5 | 18.0 | 7.5 | 71.1 | wrong value (58.2%) |
| AR-100M · released checkpoints | RL op 7–10 | Hard (op 15–20) | 12.8 | 0.0 | 12.8 | 39.4 | wrong value (86.3%) |
| AR-100M · released checkpoints | RL op 9–12 | ID (op 2–10) | 98.4 | 91.1 | 7.3 | 96.9 | wrong dependencies (6.8%) |
| AR-100M · released checkpoints | RL op 9–12 | Edge (op 11–14) | 63.7 | 56.5 | 7.2 | 86.3 | wrong value (30.5%) |
| AR-100M · released checkpoints | RL op 9–12 | Hard (op 15–20) | 13.0 | 0.0 | 13.0 | 47.9 | wrong value (82.2%) |
| AR-100M · released checkpoints | RL op 11–14 | ID (op 2–10) | 97.2 | 88.1 | 9.1 | 95.8 | wrong dependencies (8.3%) |
| AR-100M · released checkpoints | RL op 11–14 | Edge (op 11–14) | 75.5 | 69.5 | 6.0 | 90.0 | wrong value (21.5%) |
| AR-100M · released checkpoints | RL op 11–14 | Hard (op 15–20) | 22.0 | 1.8 | 20.2 | 54.1 | wrong value (76.5%) |
| AR-100M · released checkpoints | RL op 17–20 | ID (op 2–10) | 74.8 | 70.3 | 4.4 | 77.3 | wrong value (24.3%) |
| AR-100M · released checkpoints | RL op 17–20 | Edge (op 11–14) | 31.5 | 25.2 | 6.2 | 71.0 | wrong value (62.7%) |
| AR-100M · released checkpoints | RL op 17–20 | Hard (op 15–20) | 15.2 | 0.0 | 15.2 | 38.3 | wrong value (89.7%) |

All values in %. Process-perfect: every gold reasoning step present with the right value and dependencies and the right answer (the paper's graph-based definition). Steps right before 1st error: share of the gold solution's steps the model completed correctly before its first mistake.
