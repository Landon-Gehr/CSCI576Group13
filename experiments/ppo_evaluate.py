"""Evaluate an exported baseline policy or a Lightning checkpoint."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from models.model import ActorCritic

from .ppo_common import evaluate, make_env


def load_policy(run_dir, config, checkpoint=None):
    model = ActorCritic(
        obs_dim=len(config['indices']),
        actions=config['actions'],
        hidden=config['hidden'],
        kind=config['model'],
        separate_critic=config.get('separate_critic', False),
    )
    if checkpoint is None:
        weights = torch.load(run_dir / 'model.pt', map_location='cpu', weights_only=True)
    else:
        state = torch.load(checkpoint, map_location='cpu', weights_only=True)['state_dict']
        weights = {key.removeprefix('model.'): value for key, value in state.items() if key.startswith('model.')}
    model.load_state_dict(weights)
    return model.eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path, help='Run directory containing config.json.')
    parser.add_argument('--checkpoint', type=Path, help='Lightning .ckpt path. Defaults to model.pt in the run directory.')
    parser.add_argument('--episodes', type=int, default=100)
    parser.add_argument('--stochastic', action='store_true')
    parser.add_argument('--seed', type=int, default=1_000_000)
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error('--episodes must be positive.')
    if args.seed < 0:
        parser.error('--seed must be non-negative.')

    torch.set_num_threads(1)
    config = json.loads((args.run / 'config.json').read_text(encoding='utf-8'))
    policy = load_policy(args.run, config, args.checkpoint)
    env = make_env(config['env'], config.get('max_steps'))
    try:
        scores = evaluate(policy, env, config['indices'], args.episodes, args.seed, stochastic=args.stochastic)
    finally:
        env.close()

    print(json.dumps({
        'mean_reward': float(np.mean(scores)),
        'std_reward': float(np.std(scores)),
        'policy_parameters': policy.policy_parameters(),
        'rewards': scores,
    }, indent=2))


if __name__ == '__main__':
    main()
