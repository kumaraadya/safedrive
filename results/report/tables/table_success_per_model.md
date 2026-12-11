| setting   | model          |   PPO alone |   + baseline filter |   + MPC filter (ours) |
|:----------|:---------------|------------:|--------------------:|----------------------:|
| A         | ppo_seed0      |          74 |                  82 |                  96.7 |
| A         | ppo_seed1_best |          48 |                  50 |                  96.3 |
| A         | ppo_seed2_best |          62 |                  73 |                  97   |
| B         | ppo_seed0      |           0 |                   0 |                  37   |
| B         | ppo_seed1_best |           0 |                   0 |                  35   |
| B         | ppo_seed2_best |           0 |                   3 |                  50   |
| C         | ppo_seed0      |           0 |                   1 |                  46   |
| C         | ppo_seed1_best |           0 |                   0 |                  44.7 |
| C         | ppo_seed2_best |           0 |                   0 |                  59   |
