# PPO baseline performance

The November 30, 2026 sweep compared FFNN, RNN, and LSTM policies on four
Gymnasium environments. Each model ran once per environment with seed 0,
one rollout environment, and a budget of 4,096 training episodes. The best
checkpoint was selected using 20 greedy validation episodes per check and
then evaluated on 100 separate seeds with both greedy and sampled actions.

| Environment | Model | Target | Best validation | Greedy mean | Sampled mean | Training episodes | Training time |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CartPole | FFNN | 475 | 500.00 | 500.00 | 486.04 | 768 | 72.7 s |
| CartPole | RNN | 475 | 497.55 | 498.36 | 454.47 | 512 | 68.2 s |
| CartPole | LSTM | 475 | 500.00 | 500.00 | 264.91 | 256 | 14.4 s |
| Acrobot | FFNN | −100 | −78.95 | −82.34 | −117.72 | 256 | 40.5 s |
| Acrobot | RNN | −100 | −95.50 | −97.47 | −155.08 | 256 | 54.8 s |
| Acrobot | LSTM | −100 | −90.35 | −97.11 | −146.56 | 256 | 59.0 s |
| LunarLander | FFNN | 200 | −53.28 | −55.35 | −28.76 | 4,096 | 1,540.7 s |
| LunarLander | RNN | 200 | 120.33 | 78.14 | 68.13 | 4,096 | 1,665.8 s |
| LunarLander | LSTM | 200 | −51.43 | −59.38 | −45.28 | 4,096 | 2,231.5 s |
| MountainCar | FFNN | −110 | −127.70 | −128.08 | −126.21 | 4,096 | 278.3 s |
| MountainCar | RNN | −110 | −200.00 | −200.00 | −200.00 | 4,096 | 401.1 s |
| MountainCar | LSTM | −110 | −200.00 | −200.00 | −200.00 | 4,096 | 508.5 s |

- **CartPole:** All three models reached the target. LSTM reached it at the first
  check after 15,234 environment steps. FFNN had the highest sampled mean
  (486.04), while LSTM scored 500.00 with greedy actions and 264.91 with sampled
  actions.
- **Acrobot:** All three models reached the target at the first check, after
  256 episodes. FFNN had the highest greedy and sampled evaluation means.
- **LunarLander and MountainCar:** No model reached the target within the episode
  budget. RNN had the strongest LunarLander result, with a greedy mean of 78.14.
  FFNN was the only MountainCar model to improve beyond −200 on validation.

These results describe one training seed per configuration. The reported times
come from overlapping jobs, with CPU updates for CartPole and CUDA updates
for the other environments.
