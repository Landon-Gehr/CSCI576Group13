"""Train a PPO baseline with Lightning and export the best validation policy."""

import argparse
from contextlib import ExitStack
import csv
import json
import logging
import math
from pathlib import Path
import warnings

import gymnasium as gym
import numpy as np
import torch

from .ppo_common import evaluate, make_env, obs_indices


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    environment = parser.add_argument_group('environment and policy')
    environment.add_argument('--env', default='CartPole-v1')
    environment.add_argument('--model', choices=['ffnn', 'rnn', 'lstm'], default='ffnn')
    environment.add_argument('--hidden', type=int, default=16)
    environment.add_argument('--obs-indices', help='Comma-separated observation indices, e.g. 0,2 for CartPole.')
    environment.add_argument('--max-steps', type=int)

    training = parser.add_argument_group('PPO training')
    training.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='cpu',
                          help='Optimizer device. Rollouts and evaluation run on CPU.')
    training.add_argument('--episodes', type=int, default=512)
    training.add_argument('--batch-episodes', type=int, default=16)
    training.add_argument('--num-envs', type=int, default=1,
                          help='Rollout environments. Use more than one to batch policy inference (default: 1).')
    training.add_argument('--epochs', type=int, default=4, help='Number of PPO optimizer passes per rollout batch.')
    training.add_argument('--lr', type=float, default=0.003)
    training.add_argument('--reward-scale', type=float, default=0.1)
    training.add_argument('--entropy-coef', type=float, default=0.01)
    training.add_argument('--gamma', type=float, default=0.99)
    training.add_argument('--gae-lambda', type=float, default=0.95)
    training.add_argument('--clip', type=float, default=0.2)
    training.add_argument('--seed', type=int, default=0)

    validation = parser.add_argument_group('validation and early stopping')
    validation.add_argument('--check-every', type=int, default=16, metavar='BATCHES',
                            help='Rollout batches between validation checks (default: 16).')
    validation.add_argument('--val-episodes', '--stop-eval-episodes', dest='stop_eval_episodes',
                            type=int, default=20, metavar='N',
                            help='Episodes per validation check (default: 20). To enable early stopping, '
                                 'also set --target-reward or --patience.')
    validation.add_argument('--target-reward', metavar='REWARD|auto',
                            help='Stop when mean validation reward reaches a number or, with auto, '
                                 'the environment\'s registered reward threshold.')
    validation.add_argument('--patience', type=int, help='Stop after this many validation checks without improvement.')
    validation.add_argument('--min-delta', type=float, default=0.0,
                            help='Reward improvement must exceed this value to reset patience.')

    output = parser.add_argument_group('final evaluation and output')
    output.add_argument('--eval-episodes', type=int, default=100)
    output.add_argument('--eval-seed', type=int, default=1_000_000)
    output.add_argument('--out', type=Path, help='New or empty directory for this run.')
    output.add_argument('--no-progress', action='store_true', help='Disable the Rich progress bar.')
    output.add_argument('--verbose', action='store_true', help='Show routine Lightning startup messages and warnings.')

    args = parser.parse_args(argv)
    for name in ('hidden', 'max_steps', 'episodes', 'batch_episodes', 'num_envs', 'epochs', 'check_every',
                 'stop_eval_episodes', 'eval_episodes', 'patience'):
        value = getattr(args, name)
        if value is not None and value < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive.")
    for name in ('seed', 'eval_seed'):
        if not 0 <= getattr(args, name) < 2**32:
            parser.error(f"--{name.replace('_', '-')} must be between 0 and {2**32 - 1}.")
    if args.target_reward == 'auto':
        try:
            args.target_reward = gym.spec(args.env).reward_threshold
        except gym.error.Error as error:
            parser.error(str(error))
        if args.target_reward is None:
            parser.error(f'{args.env} has no registered reward threshold. '
                         'Use a numeric --target-reward or set --patience.')
    elif args.target_reward is not None:
        try:
            args.target_reward = float(args.target_reward)
        except ValueError:
            parser.error('--target-reward must be a number or auto.')
    for name in ('lr', 'reward_scale', 'entropy_coef', 'gamma', 'gae_lambda', 'clip', 'min_delta', 'target_reward'):
        value = getattr(args, name)
        if value is not None and not math.isfinite(value):
            parser.error(f"--{name.replace('_', '-')} must be finite.")
    if (
        args.reward_scale <= 0 or args.entropy_coef < 0 or args.lr <= 0
        or not 0 < args.clip < 1 or not 0 <= args.gamma <= 1 or not 0 <= args.gae_lambda <= 1
    ):
        parser.error('Invalid PPO hyperparameters.')
    if args.min_delta < 0:
        parser.error('--min-delta must be non-negative.')
    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is unavailable in this PyTorch installation.')

    args.out = args.out or Path('results') / f'{args.env}_{args.model}_{args.hidden}_seed{args.seed}'
    return args


def make_trainer(args, accelerator):
    import lightning.pytorch as pl
    from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint, RichProgressBar
    from lightning.pytorch.loggers import CSVLogger, TensorBoardLogger

    from .ppo import VALIDATION_REWARD

    batches = math.ceil(args.episodes / args.batch_episodes)
    max_epochs = math.ceil(batches / args.check_every)
    csv_logger = CSVLogger(str(args.out), name='lightning')
    tensorboard = TensorBoardLogger(str(args.out), name='tensorboard')
    checkpoint_dir = Path(csv_logger.log_dir) / 'checkpoints'
    best_checkpoint = ModelCheckpoint(
        dirpath=checkpoint_dir,
        filename='epoch{epoch:03d}-step{step:06d}',
        auto_insert_metric_name=False,
        monitor=VALIDATION_REWARD,
        mode='max',
        save_top_k=1,
        save_on_train_epoch_end=False,
    )
    # Save each validation interval even when its score does not improve.
    latest_checkpoint = ModelCheckpoint(
        dirpath=checkpoint_dir,
        filename='last',
        save_top_k=1,
        every_n_epochs=1,
        save_on_train_epoch_end=True,
        enable_version_counter=False,
    )

    callbacks = [best_checkpoint, latest_checkpoint]
    if args.patience is not None or args.target_reward is not None:
        # Lightning uses a strict comparison, but reaching the target should also stop.
        threshold = None if args.target_reward is None else math.nextafter(args.target_reward, -math.inf)
        callbacks.append(EarlyStopping(
            monitor=VALIDATION_REWARD,
            mode='max',
            patience=max_epochs if args.patience is None else args.patience,
            min_delta=args.min_delta,
            stopping_threshold=threshold,
            check_on_train_epoch_end=False,
            verbose=True,
        )) # type: ignore
    if not args.no_progress:
        callbacks.append(RichProgressBar())

    return pl.Trainer(
        accelerator=accelerator,
        devices=1,
        max_epochs=max_epochs,
        precision='32-true',
        logger=[csv_logger, tensorboard],
        callbacks=callbacks,
        log_every_n_steps=1,
        reload_dataloaders_every_n_epochs=1,
        enable_progress_bar=not args.no_progress,
        enable_model_summary=False,
        num_sanity_val_steps=0,
        default_root_dir=str(args.out),
    )


def evaluate_policy(model, indices, args):
    env = make_env(args.env, args.max_steps)
    try:
        scores = evaluate(model, env, indices, args.eval_episodes, args.eval_seed)
        sampled = evaluate(model, env, indices, args.eval_episodes, args.eval_seed, stochastic=True)
    finally:
        env.close()

    with (args.out / 'evaluation.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['seed', 'reward', 'sampled_reward'])
        writer.writerows(
            (args.eval_seed + offset, score, sampled_score)
            for offset, (score, sampled_score) in enumerate(zip(scores, sampled))
        )

    return {
        'mean_reward': float(np.mean(scores)),
        'std_reward': float(np.std(scores)),
        'sampled_mean_reward': float(np.mean(sampled)),
        'sampled_std_reward': float(np.std(sampled)),
    }


def run_training(args):
    import lightning.pytorch as pl

    from .ppo import PPOModule

    torch.set_num_threads(1)
    pl.seed_everything(args.seed, workers=True)
    use_cuda = args.device == 'cuda' or (args.device == 'auto' and torch.cuda.is_available())
    torch.set_float32_matmul_precision('medium')
    env = make_env(args.env, args.max_steps)
    try:
        indices = obs_indices(env, args.obs_indices)
        actions = int(env.action_space.n)
    finally:
        env.close()

    options = {**vars(args), 'out': str(args.out)}
    module = PPOModule(options, indices, actions)
    config = {
        **options,
        'indices': indices,
        'actions': actions,
        'training_device': 'cuda' if use_cuda else 'cpu',
        'rollout_device': 'cpu',
        'separate_critic': True,
        'framework': 'lightning',
        'lightning_version': pl.__version__,
        'policy_parameters': module.model.policy_parameters(),
        'training_parameters': sum(parameter.numel() for parameter in module.model.parameters()),
    }
    try:
        args.out.mkdir(parents=True, exist_ok=True)
        if any(args.out.iterdir()):
            raise FileExistsError(args.out)
        with (args.out / 'config.json').open('x', encoding='utf-8') as stream:
            json.dump(config, stream, indent=2)
    except FileExistsError as error:
        raise SystemExit(
            f'Output path already in use: {args.out}. Set --out to a new or empty directory.'
        ) from error

    trainer = make_trainer(args, accelerator='gpu' if use_cuda else 'cpu')
    try:
        trainer.fit(module)
        trainer.save_checkpoint(args.out / 'lightning.ckpt', weights_only=False)
    finally:
        module.close()

    best_checkpoint, latest_checkpoint = trainer.checkpoint_callbacks
    best = torch.load(best_checkpoint.best_model_path, map_location='cpu', weights_only=True)
    module.cpu().load_state_dict(best['state_dict'])
    model = module.model.eval()
    torch.save(model.state_dict(), args.out / 'model.pt')

    run_dir = args.out.resolve()
    summary = {
        **evaluate_policy(model, indices, args),
        'best_validation_reward': best_checkpoint.best_model_score.item(),
        'best_checkpoint': str(Path(best_checkpoint.best_model_path).resolve().relative_to(run_dir)),
        'last_checkpoint': str(Path(latest_checkpoint.best_model_path).resolve().relative_to(run_dir)),
        'tensorboard_log_dir': str(Path(trainer.loggers[1].log_dir).resolve().relative_to(run_dir)),
        'training_seconds': module.training_seconds,
        'training_device': config['training_device'],
        'rollout_device': config['rollout_device'],
        'environment_steps': module.environment_steps,
        'episodes': module.episodes,
        'stopped_early': module.episodes < args.episodes,
        'policy_parameters': config['policy_parameters'],
        'training_parameters': config['training_parameters'],
    }
    report = json.dumps(summary, indent=2)
    (args.out / 'summary.json').write_text(report, encoding='utf-8')
    print(report)


def show_console_record(record):
    if record.levelno != logging.INFO:
        return True
    message = record.getMessage()
    return (
        not message.startswith(('GPU available:', 'TPU available:'))
        and 'Seed set to ' not in message
        and 'try installing [litlogger]' not in message
    )


def main():
    args = parse_args()
    with ExitStack() as stack:
        if not args.verbose:
            stack.enter_context(warnings.catch_warnings())
            warnings.filterwarnings(
                'ignore', message='pkg_resources is deprecated as an API',
                module=r'torchmetrics\.utilities\.imports$',
            )
            warnings.filterwarnings(
                'ignore', message='GPU available but not used',
                module=r'lightning\.pytorch\.trainer\.setup$',
            )
            # The loaders only signal when to collect episodes. Workers cannot speed up rollouts.
            warnings.filterwarnings(
                'ignore', message=r"The '(train|val)_dataloader' does not have many workers",
                module=r'lightning\.pytorch\.trainer\.connectors\.data_connector$',
            )
            for name in (
                'lightning.fabric.utilities.seed',
                'lightning.fabric.utilities.rank_zero',
                'lightning.pytorch.utilities.rank_zero',
            ):
                logger = logging.getLogger(name)
                logger.addFilter(show_console_record)
                stack.callback(logger.removeFilter, show_console_record)
        run_training(args)


if __name__ == '__main__':
    main()
