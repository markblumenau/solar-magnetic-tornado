import os
import warnings
from pathlib import Path
from typing import Union

import cv2
import torch
import torchvision
from torch import nn
from torchvision import transforms
from torchvision.models import efficientnet_b0, efficientnet_v2_s, mobilenet_v3_small
from torchvision.transforms import v2
from tqdm import tqdm
from ultralytics import YOLO

from ..tools import Result
from ..tools.constants import IMGSZ_CRNN, SEQUENCE_LENGTH
from .utils import form_batches

# ultralytics requires modifications to properly works on 1 ch imgs
# See: https://github.com/ultralytics/ultralytics/issues/948
# This would require to change the files of the library after install


class SMTNet(nn.Module):
    def __init__(
        self,
        model_type: str = "video",
        hidden_size: int = 256,
        rnn_out: int = 50,
        rnn_layers: int = 3,
        arch: str = "mobilenet_v3",
        rnn: Union[str, nn.Module] = nn.GRU,
        yaml_path: Union[str, Path] = "yolov8n.yaml",
        pretained_init: bool = True,
        pretrained_freeze: bool = True,
        imgsz: int = 768,
    ):
        super().__init__()
        self.model_type = model_type
        self.version = "undefined"
        self.transforms = v2.Compose(
            [
                transforms.ToTensor(),
                v2.Normalize(mean=[0.1], std=[0.15]),
            ]
        )
        if self.model_type == "video":
            self.arch = arch
            self.hidden_size = hidden_size
            self.rnn_out = rnn_out
            self.rnn_layers = rnn_layers
            self.rnn_type = str(rnn)
            self.pretrained_init = pretained_init
            self.pretrained_freeze = pretrained_freeze

            rnn = self._rnn_from_string(rnn)

            self.make_arch(rnn=rnn)

        elif self.model_type == "yolo":
            self.imgsz = imgsz
            self.yaml_path = yaml_path
            self.yolo = YOLO(yaml_path)

    def make_arch(self, rnn: nn.Module = nn.GRU):
        weights = None
        if self.arch == "mobilenet_v3":
            if self.pretrained_init:
                weights = torchvision.models.MobileNet_V3_Small_Weights.DEFAULT
            self.feature_extractor = mobilenet_v3_small(weights=weights)
            if self.pretrained_freeze:
                self.feature_extractor.requires_grad = False
            self.feature_extractor.features[0][0] = nn.Conv2d(
                1, 16, kernel_size=(3, 3), stride=(2, 2), padding=(1, 1), bias=False
            )
            self.feature_extractor.classifier[3] = nn.Linear(1024, self.hidden_size)

        elif self.arch == "efficientnet_v2":
            if self.pretrained_init:
                weights = torchvision.models.EfficientNet_V2_S_Weights.DEFAULT
            self.feature_extractor = efficientnet_v2_s(weights=weights)
            if self.pretrained_freeze:
                self.feature_extractor.requires_grad = False
            self.feature_extractor.features[0][0] = nn.Conv2d(
                1, 24, kernel_size=(3, 3), stride=(2, 2), padding=(1, 1), bias=False
            )
            self.feature_extractor.classifier[1] = nn.Linear(1280, self.hidden_size)

        else:
            if self.pretrained_init:
                weights = torchvision.models.EfficientNet_B0_Weights.DEFAULT
            self.feature_extractor = efficientnet_b0(weights=weights)
            if self.pretrained_freeze:
                self.feature_extractor.requires_grad = False
            self.feature_extractor.features[0][0] = nn.Conv2d(
                1, 32, kernel_size=(3, 3), stride=(2, 2), padding=(1, 1), bias=False
            )
            self.feature_extractor.classifier[1] = nn.Linear(1280, self.hidden_size)

        self.rnn = rnn(
            self.hidden_size, self.rnn_out, num_layers=self.rnn_layers, batch_first=True
        )

        self.fc = nn.Linear(self.rnn_out, 2)

    def forward(self, images, device=None):
        if self.model_type == "video":
            x = torch.empty(
                images.size(0), images.size(1), self.hidden_size, device=images.device
            )
            for i in range(images.size(1)):
                x[:, i, :] = self.feature_extractor(images[:, i, :, :, :])
            return self._classify_video_features(x)
        else:
            return None

    def _classify_video_features(self, features):
        x, _ = self.rnn(features)
        x = self.fc(x[:, -1, :])
        if len(features) != 1:
            x.squeeze_()
        return x

    def _predict_video_windows(self, sequences, device, cache_features):
        previous = {}
        if cache_features:
            # Same input shape/strides as one time slice of [1, T, 1, H, W].
            # In particular, do not batch encoder calls: changing the batch
            # shape can change floating-point results near the cutoff.
            pixels = IMGSZ_CRNN**2
            frame_input = torch.empty_strided(
                (1, 1, IMGSZ_CRNN, IMGSZ_CRNN),
                (SEQUENCE_LENGTH * pixels, pixels, IMGSZ_CRNN, 1),
                device=device,
            )
        for sequence in tqdm(sequences):
            if cache_features:
                window = torch.empty(
                    1, SEQUENCE_LENGTH, self.hidden_size, device=device
                )
            else:
                window = torch.empty(
                    1, SEQUENCE_LENGTH, 1, IMGSZ_CRNN, IMGSZ_CRNN, device=device
                )
            current = {}
            for index, image_path in enumerate(sequence):
                entry = previous.get(image_path)
                if entry is None:
                    entry = current.get(image_path)
                if entry is None:
                    entry = self.transforms(cv2.imread(image_path, 0))
                    if cache_features:
                        with torch.no_grad():
                            frame_input.copy_(entry)
                            entry = self.feature_extractor(frame_input)
                current[image_path] = entry
                window[:, index] = entry
            previous = current
            with torch.no_grad():
                logits = (
                    self._classify_video_features(window)
                    if cache_features
                    else self.forward(window)
                )
                result = logits.cpu().softmax(dim=-1)[0]
            yield sequence, result

    def predict_yolo(
        self,
        images,
        device=None,
        verbose=True,
        save=False,
    ):
        for image in images:
            yield self.yolo(
                image,
                imgsz=self.imgsz,
                device=device,
                verbose=verbose,
                save=save,
                batch=1,
            )

    def predict(
        self,
        descriptions,
        images,
        device=None,
        verbose=True,
        save=False,
        database=None,
        *,
        cache_video_features=None,
    ):
        """Predict on image paths without treating overlapping frames as new.

        Eval CNN features from the previous window are reused by default on
        CPU. To enable this on another device, pass cache_video_features=True
        after verifying it on that device. False uses the frame-only cache.
        Images and the model must remain unchanged during the call.
        """
        if self.model_type == "video":
            self.feature_extractor.to(device).eval()
            self.rnn.to(device).eval()
            self.fc.to(device).eval()
            results = []
            sequences = form_batches(
                images, L=SEQUENCE_LENGTH, T_minutes=6, OVERLAP=5, epsilon=2
            )
            if sequences is None:
                return results
            target_device = (
                torch.device(device)
                if device is not None
                else torch.get_default_device()
            )
            if cache_video_features is None:
                cache_video_features = target_device.type == "cpu"
            # Do not bypass an application-defined forward method.
            cache_video_features = (
                cache_video_features
                and getattr(self.forward, "__func__", None) is SMTNet.forward
            )
            for sequence, result in self._predict_video_windows(
                sequences, device, cache_video_features
            ):
                if result[1] >= 0.5:
                    for image_path in sequence:
                        results.append(
                            Result(
                                descriptions[image_path],
                                [
                                    result[1],
                                    0.5,
                                    0.5,
                                    1.0,
                                    1.0,
                                ],
                                variant="video",
                            )
                        )
                        if not (database is None):
                            database.add(
                                results[-1].to_database(),
                                descriptions[image_path]["initial_image"],
                            )

        else:
            results = []
            model_output = self.predict_yolo(
                images,
                device=device,
                verbose=verbose,
                save=save,
            )
            for image in tqdm(images):
                boxes = next(model_output)[0].boxes
                if not len(boxes):
                    continue
                confidences = boxes.conf.detach().cpu().tolist()
                coordinates = boxes.xywhn.detach().cpu().tolist()
                for confidence, xywhn in zip(confidences, coordinates, strict=True):
                    results.append(
                        Result(
                            descriptions[image],
                            [confidence, *xywhn],
                            variant="yolo",
                        )
                    )
                    if not (database is None):
                        database.add(
                            results[-1].to_database(),
                            descriptions[image]["initial_image"],
                        )
        return results

    def save(self, save_path: Union[Path, str] = "./models/model.ptv"):
        save_path = Path(save_path)
        save_path.parents[0].mkdir(parents=True, exist_ok=True)
        if self.model_type == "video":
            data = {
                "arch": self.arch,
                "hidden_size": self.hidden_size,
                "rnn_out": self.rnn_out,
                "rnn_layers": self.rnn_layers,
                "rnn_type": self.rnn_type,
                "model_state_dict": self.state_dict(),
            }
            # safetensors has problems with GRU as of now
            # https://github.com/huggingface/accelerate/issues/3101
            torch.save(data, save_path)
        else:
            self.yolo.export()
            if "8" in self.yaml_path:
                os.replace("yolov8n.pt", save_path)
            else:
                os.replace("yolo11n.pt", save_path)

    def load(self, load_path: Union[Path, str] = "./models/model.ptv"):
        checkpoint = None
        load_path = Path(load_path)
        if not os.path.isfile(load_path):
            warnings.warn(
                "You tried to load model with a nonexistent weight file, skipping.",
                stacklevel=2,
            )
            return

        if load_path.suffix == ".pt":
            self.model_type = "yolo"

        elif load_path.suffix == ".ptv":
            self.model_type = "video"
            try:
                checkpoint = torch.load(load_path, map_location="cpu")
                self.arch = checkpoint["arch"]
                self.hidden_size = checkpoint["hidden_size"]
                self.rnn_out = checkpoint["rnn_out"]
                self.rnn_layers = checkpoint["rnn_layers"]
                self.rnn_type = checkpoint["rnn_type"]
            except BaseException as error:
                warnings.warn(
                    "Autoloading failed, skipping. Please build the arch yourself and use _load instead. Re-raising the error.",
                    stacklevel=2,
                )
                raise error

            rnn = self._rnn_from_string(self.rnn_type)

            self.make_arch(rnn=rnn)

        else:
            warnings.warn(
                "You tried to autoload model with a nontypical weight file, skipping. Build the arch yourself and use _load instead.",
                stacklevel=2,
            )
            return

        self._load(load_path=load_path, checkpoint=checkpoint)

    def _load(self, load_path: Path, checkpoint: dict = None):
        self.version = int(str(load_path).split("_")[-2])
        if self.model_type == "video":
            self.load_state_dict(checkpoint["model_state_dict"])

        else:
            self.yolo = YOLO(load_path)
            try:
                # Always takes the last before suffix -- seems fine
                self.imgsz = int(str(load_path).split("_")[-1].split(".")[0])
            except BaseException as error:
                warnings.warn(
                    "Failed to load imgsz from filename, you need to set it manually or use the default. Re-raising the error.",
                    stacklevel=2,
                )
                raise error
        return self

    @staticmethod
    def _rnn_from_string(rnn: Union[str, nn.Module]):
        if type(rnn) is str:
            if rnn == "<class 'torch.nn.modules.rnn.GRU'>":
                return nn.GRU
            elif rnn == "<class 'torch.nn.modules.rnn.LSTM'>":
                return nn.LSTM
            else:
                return nn.RNN

        return rnn
