from typing import Union

import git
import wandb
from omegaconf import DictConfig, OmegaConf

from .model import SMTNet
from .utils import flatten_json


class Logger:
    def __init__(self, cfg: DictConfig, model: SMTNet):
        self.project_name = cfg.logger.get("project_name", "smtornado")

        repo = git.Repo(search_parent_directories=True)
        sha = repo.head.commit.hexsha
        conf = flatten_json(OmegaConf.to_container(cfg, resolve=True))
        conf["commit_id"] = repo.git.rev_parse(sha, short=7)
        wandb.init(
            project=self.project_name,
            anonymous="allow",
            config=conf,
            job_type="training",
        )

        if model.model_type != "video":
            # Not nice, but results in warning otherwise
            from wandb.integration.ultralytics import add_wandb_callback

            add_wandb_callback(model.yolo)
        else:
            wandb.watch(model)

    def update(
        self,
        metric: Union[str, dict[str, str]] = None,
        value: float = 0.0,
    ):
        if type(metric) is str:
            metric = {metric: value}

        wandb.log(metric)

    def finalize(self):
        wandb.finish()
