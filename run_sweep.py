import argparse
import yaml
import wandb

from train import train_model


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        type=str,
        default="sweep.yaml"
    )

    parser.add_argument(
        "--count",
        type=int,
        default=20
    )

    args = parser.parse_args()

    with open(args.config) as f:
        sweep_config = yaml.safe_load(f)

    sweep_id = wandb.sweep(
        sweep_config,
        project="right-whale-detection"
    )

    wandb.agent(
        sweep_id,
        function=train_model,
        count=args.count
    )