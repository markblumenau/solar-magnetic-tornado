import os
from pathlib import Path
from typing import Union

import numpy as np
import torch
from torch import nn
from torch.amp import GradScaler
from torch.optim import Optimizer
from torch.utils.data import DataLoader
from tqdm import tqdm

from smtornado.nn import Logger, SMTDataset, SMTNet


class Trainer:
    def __init__(
        self,
        model: SMTNet = None,
        optimizer: Optimizer = None,
        train_dataset: SMTDataset = None,
        valid_dataset: SMTDataset = None,
        yolo_dataset: str = None,
        logger: Union[bool, Logger] = True,
        epochs: int = 10,
        batch_size: Union[str, int] = "auto",
        save_name: Union[Path, str] = None,
        device: str = "cpu",
        allow_all_cores: bool = True,
        num_workers: int = 4,
        autocast: bool = False,
        anomaly_check: bool = False,
        save_every_epoch: bool = True,
    ):
        if model is None:
            raise ValueError("You must provide a model to train.")

        self.model = model
        self.device = device
        self.autocast = autocast

        torch.autograd.set_detect_anomaly(anomaly_check)

        if self.autocast:
            self.scaler = GradScaler("cuda")

        if batch_size == "auto":
            if self.model.model_type == "video":
                # Pass for now
                self.batch_size = 1
            else:
                self.batch_size = -1
        else:
            self.batch_size = batch_size

        if (self.device == "cpu") and allow_all_cores:
            torch.set_num_threads(os.cpu_count())

        if self.model.model_type == "video":
            self.optimizer = optimizer
            if not (train_dataset is None):
                self.train_dataloader = DataLoader(
                    train_dataset,
                    batch_size=self.batch_size,
                    shuffle=True,
                    num_workers=num_workers,
                    pin_memory=True,
                )
            else:
                self.train_dataloader = None
            if not (valid_dataset is None):
                self.valid_dataloader = DataLoader(
                    valid_dataset,
                    batch_size=self.batch_size,
                    shuffle=False,
                    num_workers=num_workers,
                    pin_memory=True,
                )
            else:
                self.valid_dataloader = None
            self.logger = logger
            self.loss = nn.CrossEntropyLoss()
        else:
            if yolo_dataset is None:
                raise ValueError(
                    "You must provide yolo dataset path for the YOLOv8 model."
                )
            self.yolo_dataset = yolo_dataset

        self.device = device
        self.epochs = epochs
        self.save_name = save_name
        self.save_every_epoch = save_every_epoch

        self.model.to(self.device)

    def train_epoch_video(self):
        self.model.train()
        for batch in tqdm(self.train_dataloader, desc="Training"):
            images = batch["images"].to(self.device, non_blocking=True)
            target = batch["target"].to(self.device, non_blocking=True)

            if self.autocast:
                with torch.autocast(device_type="cuda"):
                    predicted = self.model(images, device=self.device)
                loss_batch = self.loss(predicted, target)
                self.scaler.scale(loss_batch).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad()
            else:
                predicted = self.model(images, device=self.device)
                loss_batch = self.loss(predicted, target)
                loss_batch.backward()
                self.optimizer.step()
                self.optimizer.zero_grad()

            accuracy = torch.sum(
                target.cpu().to(torch.long)
                == torch.argmax(predicted.cpu(), dim=1).to(torch.long)
            ) / len(target)
            self.logger.update(
                {
                    "train_loss_batch": loss_batch.detach().item(),
                    "train_accuracy_batch": float(accuracy),
                },
            )

    def validate_epoch_video(self, return_probs_cls=False):
        self.model.eval()
        loss_total_valid = 0
        total_len = 0
        target_cls = []
        predicted_cls = []
        if return_probs_cls:
            probs = []
        with torch.no_grad():
            for batch in tqdm(self.valid_dataloader, desc="Validation"):
                images = batch["images"].to(self.device)
                target = batch["target"].to(self.device)
                if self.autocast:
                    with torch.autocast(device_type="cuda"):
                        predicted = self.model(images, device=self.device)
                else:
                    predicted = self.model(images, device=self.device)
                loss_total_valid += self.loss(predicted, target).detach().item() * len(
                    target
                )
                total_len += len(target)
                target_cls.extend(target.cpu().to(torch.long).numpy())
                predicted_cls.extend(
                    torch.argmax(predicted, dim=1).cpu().to(torch.long).numpy()
                )
                if return_probs_cls:
                    probs.extend(nn.functional.softmax(predicted, dim=1).cpu().numpy())
            if not return_probs_cls:
                self.logger.update(
                    {
                        "validation_loss": loss_total_valid / total_len,
                        "validation_accuracy": float(
                            np.mean(np.array(target_cls) == np.array(predicted_cls))
                        ),
                    },
                )
            else:
                return {
                    "validation_loss": loss_total_valid / total_len,
                    "validation_accuracy": float(
                        np.mean(np.array(target_cls) == np.array(predicted_cls))
                    ),
                    "target": np.array(target_cls),
                    "predicted": np.array(predicted_cls),
                    "probabilities": np.array(probs),
                }

    def fit(self):
        if self.model.model_type == "video":
            if self.train_dataloader is None or self.valid_dataloader is None:
                raise ValueError(
                    "You must provide training and validation datasets for the video model."
                )
            if self.optimizer is None:
                raise ValueError("You must provide an optimizer for the video model.")

            for epoch in range(self.epochs):
                print(f"Epoch {epoch}")
                self.train_epoch_video()
                self.validate_epoch_video()
                if self.save_every_epoch:
                    save_name_epoch = (
                        str(self.save_name)[:-4]
                        + f"_epoch{epoch}"
                        + str(self.save_name)[-4:]
                    )
                    self.model.save(save_name_epoch)

        else:
            self.model.yolo.train(
                data=self.yolo_dataset,
                epochs=self.epochs,
                batch=self.batch_size,
                device=self.device,
                imgsz=self.model.imgsz,
            )

        if self.save_name:
            self.model.save(self.save_name)

        if self.model.model_type == "video":
            self.logger.finalize()
