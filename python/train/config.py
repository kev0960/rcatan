"""Read an experiment JSON file and review the resolved run before launch."""

import argparse
import json
import math
from pathlib import Path


# Names match the trainer's argparse destinations. Keep the same names in the
# run record, even when grouped under sections in an experiment file.
SECTIONS = {
    "run": ("iterations", "resume", "init_from", "compile", "seed"),
    "model": (
        "network", "actor_layers", "hidden_size", "actor_head", "global_features",
        "critic_network", "critic_hidden_size", "critic_privileged", "direct_offers",
    ),
    "ppo": (
        "batch_size", "num_steps", "mini_batch_size", "micro_batch_size",
        "actor_passes", "critic_passes", "advantage", "gae_lambda", "discount_factor",
        "clip_epsilon", "entropy_coef", "trade_proposal_entropy_coef",
        "belief_loss_coef", "winner_loss_coef", "max_grad_norm", "vp_reward_fade",
    ),
    "optimizer": (
        "actor_lr", "actor_lr_min", "lr_decay", "lr_decay_to", "critic_lr_scale",
        "actor_weight_decay", "critic_weight_decay",
    ),
    "trading": ("staged_trading", "learn_trading", "joint"),
    "validation": (
        "validate_every", "validate_matches_random", "validate_matches_checkpoint",
        "snapshot_every", "baseline_checkpoint",
    ),
}

# These are file-only knobs. The other settings use the existing CLI types.
EXTRA_TYPES = {
    "seed": int,
    "num_steps": int,
    "discount_factor": float,
    "clip_epsilon": float,
    "entropy_coef": float,
    "belief_loss_coef": float,
    "winner_loss_coef": float,
    "critic_weight_decay": float,
    "validate_every": int,
    "validate_matches_random": int,
    "validate_matches_checkpoint": int,
    "snapshot_every": int,
    "baseline_checkpoint": str,
}


def _unique(pairs):
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError(f"duplicate key {name!r}")
        result[name] = value
    return result


def _settings(data):
    if not isinstance(data, dict):
        raise ValueError("expected a JSON object")
    flat = {}
    allowed = {key for names in SECTIONS.values() for key in names}
    for section, value in data.items():
        if section in SECTIONS:
            if not isinstance(value, dict):
                raise ValueError(f"{section} must be an object")
            for key in value:
                if key not in SECTIONS[section]:
                    raise ValueError(f"unknown setting {section}.{key}")
            items = value
        elif section in allowed or section == "mixed_play":
            items = {section: value}
        else:
            raise ValueError(f"unknown setting {section!r}")
        for key, item in items.items():
            if key in flat:
                raise ValueError(f"duplicate setting {key!r}")
            flat[key] = item
    return flat


def _validate(name, value, action):
    if name == "mixed_play":
        if type(value) not in (bool, dict):
            raise ValueError("mixed_play must be a boolean or an object")
        return value
    if name == "vp_reward_fade" and isinstance(value, list):
        if len(value) != 2 or any(type(v) is not int for v in value):
            raise ValueError("vp_reward_fade expects [start, end]")
        return f"{value[0]}:{value[1]}"
    if name in ("learn_trading", "joint"):
        if not isinstance(value, list) or not value or type(value[0]) is not int:
            raise ValueError(f"{name} expects [iterations, ...rates]")
        return list(map(str, value))
    if name == "baseline_checkpoint" and value is None:
        return None
    if action is None:
        kind = EXTRA_TYPES[name]
    elif action.nargs == 0:
        kind = bool
    else:
        kind = action.type or str
    if kind is float and type(value) in (int, float):
        value = float(value)
    if type(value) is not kind or (kind is str and not value.strip()):
        raise ValueError(f"{name} expects {kind.__name__}")
    if kind is float and not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if action is not None and action.choices and value not in action.choices:
        raise ValueError(f"{name} must be one of {list(action.choices)}")
    return value


def parse_experiment(parser: argparse.ArgumentParser):
    """Apply file values as defaults, so explicit CLI options always win."""
    probe = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    probe.add_argument("--config", type=Path)
    probe.add_argument("--resume")
    launch = probe.parse_known_args()[0]
    source = launch.config
    parser.set_defaults(mix_sections=None)
    if source is not None:
        try:
            data = json.loads(source.read_text(encoding="utf-8"), object_pairs_hook=_unique)
            actions = {a.dest: a for a in parser._actions}
            settings = {
                k: _validate(k, v, actions.get(k)) for k, v in _settings(data).items()
            }
            if isinstance(settings.get("mixed_play"), dict):
                settings["mix_sections"] = settings.pop("mixed_play")
            if launch.resume:
                settings.pop("init_from", None)
            if launch.resume or settings.get("resume"):
                # The initial rate in a reusable file only applies to new runs.
                # An explicitly supplied --actor-lr on resume still fails.
                settings.pop("actor_lr", None)
            parser.set_defaults(**settings)
        except (ValueError, OSError, OverflowError) as error:
            parser.error(f"{source}: {error}")
    return parser.parse_args()


def confirm_run(args, config, directory, start, resume, train_log, counts):
    """Confirmation is a launch decision and never comes from a file."""
    print("\nTraining plan")
    if args.config:
        print(f"  Experiment    {args.config}")
    if resume:
        print(f"  Resume        {resume.path}")
        print("  Existing run  Later checkpoints may be overwritten.")
    elif args.init_from:
        print(f"  Initialize    {config['init_from']}")
    print(f"  Output        {directory}")
    print(f"  Training log  {train_log}")
    print(f"  Iterations    {start + 1:,} through {config['iterations']:,} "
          f"({args.iterations:,} iterations)")
    print(f"  Rollout       {args.batch_size} games × {args.num_steps:,} steps")
    print(f"  Actor         {args.network}     Critic  {args.critic_network}")
    print(f"  Validation    every {args.validate_every} iterations")
    print(f"  Snapshots     every {args.snapshot_every} iterations")
    print()
    groups = {
        "Run": ("compile", "seed", "float32_matmul_precision"),
        "Model": tuple(k for k in SECTIONS["model"] if k not in ("network", "critic_network")),
        "PPO": SECTIONS["ppo"][2:],
        "Optimizer": ("actor_lr_start", "lr_decay_from", "actor_lr_end")
        + SECTIONS["optimizer"][1:],
        "Validation": ("validate_matches_random", "validate_matches_checkpoint",
                       "baseline_checkpoint"),
    }
    for label, keys in groups.items():
        line = f"  {label:<13}"
        for key in keys:
            if key not in config:
                continue
            item = f"{key}={json.dumps(config[key])}"
            if len(line) + len(item) > 94 and line.strip() != label:
                print(line.rstrip())
                line = " " * 15
            line += item + "  "
        print(line.rstrip())
    for name, stage in config.get("trade_stages", {}).items():
        print(f"  {name:<13}{json.dumps(stage)}")
    if not config.get("mixed_play"):
        print("  Opponents    pure self-play")
    else:
        print("\nMixed games   Target share of learner decisions")
        for name, pool in config["mixed_play"].items():
            fs = pool.get("frozen_seats", 1)
            seating = f" ({4 - fs}v{fs})" if fs > 1 else ""
            print(f"  {name:<13}{pool['fraction']:.1%} from iteration "
                  f"{pool['after'] + 1:,}, {counts[name]} tables{seating}, "
                  f"rotate every {pool['interval']} iterations")
            if "progress" in pool:
                print(f"               progress {pool['progress']}, "
                      f"refresh every {pool['refresh_every']} iterations")
            if "weights" in pool:
                print(f"               weights {pool['weights']}")
            for path in pool.get("opponents", ()):
                print(f"               {path}")
    if args.yes:
        return True
    try:
        answer = input("\nStart training? [y/N] ")
    except EOFError:
        raise SystemExit("No confirmation received. Use --yes for unattended runs.") from None
    except KeyboardInterrupt:
        print()
        return False
    return answer.strip().lower() in ("y", "yes")
