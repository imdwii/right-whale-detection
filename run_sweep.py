import yaml
import wandb
from train import train_model  # Import your training function

with open("sweep.yaml") as f:
    sweep_config = yaml.safe_load(f)

sweep_id = wandb.sweep(sweep_config, project="right-whale-detection")
wandb.agent(sweep_id, function=train_model, count=20)