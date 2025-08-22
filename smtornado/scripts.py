import glob
import json
import shutil
from pathlib import Path

import torch
from omegaconf import DictConfig
from sklearn import metrics
from tqdm import tqdm

from smtornado import nn

from .tools.basic import NumpyEncoder
from .tools.visual import plot_confusion_matrix, plot_curves


def train(cfg: DictConfig):
    torch.backends.cuda.matmul.allow_tf32 = True
    model = nn.model.SMTNet(
        model_type=cfg.model.get("model_type", "video"),
        hidden_size=cfg.model.get("hidden_size", 256),
        rnn_out=cfg.model.get("rnn_out", 50),
        rnn_layers=cfg.model.get("rnn_layers", 3),
        arch=cfg.model.get("arch", "mobilenet_v3"),
        rnn=cfg.model.get("rnn", "<class 'torch.nn.modules.rnn.GRU'>"),
        yaml_path=cfg.model.get("yaml_path", "yolov8n.pt"),
        pretained_init=cfg.model.get("pretrained_init", True),
        pretrained_freeze=cfg.model.get("pretrained_freeze", True),
        imgsz=cfg.model.get("imgsz", 768),
    )
    if model.model_type == "video":
        train_dataset, valid_dataset = nn.dataset.make_datasets(
            cfg.dataset.get("train_path", None),
            cfg.dataset.get("valid_path", None),
            cfg.dataset.get("seq_len", 10),
            cfg.dataset.get("frame_size", 384),
        )
        yolo_dataset = None
        optimizer = nn.utils.get_optimizer(
            filter(lambda p: p.requires_grad, model.parameters()), cfg
        )
    else:
        train_dataset, valid_dataset = None, None
        yolo_dataset = cfg.dataset.get("yolo_train_path", None)
        optimizer = None

    logger = nn.Logger(cfg, model)
    save_name = nn.utils.get_save_name(model, cfg=cfg)
    trainer = nn.Trainer(
        model,
        optimizer,
        train_dataset,
        valid_dataset,
        yolo_dataset,
        logger,
        epochs=cfg.trainer.get("epochs", 10),
        batch_size=cfg.trainer.get("batch_size", "auto"),
        save_name=save_name,
        device=cfg.trainer.get("device", "cpu"),
        allow_all_cores=cfg.trainer.get("allow_all_cores", False),
        num_workers=cfg.trainer.get("num_workers", 0),
        autocast=cfg.trainer.get("autocast", False),
        anomaly_check=cfg.trainer.get("anomaly_check", False),
        save_every_epoch=cfg.trainer.get("save_every_epoch", True),
    )

    trainer.fit()


def predict(cfg: DictConfig):
    torch.backends.cuda.matmul.allow_tf32 = True
    if cfg.model.get("weights_path", None) is None:
        raise ValueError(
            "You have to provide a valid path to pretrained weights as of now."
        )
    if cfg.files.get("path_to_files", None) is None:
        raise ValueError(
            "You have to provide a valid path to a folder containing images/videos to predict on."
        )
    if cfg.get("database", None) is None:
        raise ValueError(
            "You have to provide a valid database method to store the predictions."
        )
    path_to_files = Path(cfg.files.get("path_to_files"))
    model = nn.model.SMTNet()
    model.load(cfg.model.weights_path)
    if model.model_type == "video":
        filenames = list(path_to_files.glob("*.mp4"))
    else:
        filenames = list(path_to_files.glob("*.png")) + list(
            path_to_files.glob("*.jpg")
        )
    if len(filenames) == 0:
        raise ValueError(
            f"No files for model type {model.model_type} were found. Please check the provided path."
        )

    if model.model_type == "yolo":
        for name in tqdm(filenames):
            res = model(name, device=cfg.model.get("device", None), verbose=False)[0]
            if res.boxes.shape[0]:
                if cfg.database:
                    res.save()


def evaluate(cfg: DictConfig):
    torch.backends.cuda.matmul.allow_tf32 = True
    assert (
        cfg.model.get("weights_path", None) is not None
    ), "You have to provide a valid path to pretrained weights as of now."
    assert (
        cfg.dataset.get("valid_path", None) is not None
    ), "You have to provide a valid path to a folder containing images/videos to evaluate on."

    model = nn.model.SMTNet()
    model.load(cfg.model.weights_path)

    results = {}
    curves = []

    if model.model_type == "yolo":

        path_to_results = Path(
            cfg.get(
                "path_to_save",
                f"./evaluation/{cfg.model.weights_path.split("/")[-1][:-3]}/",
            )
        )
        path_to_results.mkdir(parents=True, exist_ok=True)

        # plots=False result in prec_values loss for some reason?
        # See https://github.com/ultralytics/ultralytics/issues/16883
        # annoyingly, it also ignores save_dir parameter, so we cannot use tempfile here
        results_from_yolo = model.yolo.val(data=cfg.dataset.valid_path)
        shutil.rmtree(results_from_yolo.save_dir)

        assert (
            results_from_yolo.curves_results[0][2] == "Recall"
        ), "Probably the order of curves changed. Please change indices below."
        assert (
            results_from_yolo.curves_results[0][3] == "Precision"
        ), "Probably the order of curves changed. Please change indices below."

        results["recall_curve"] = results_from_yolo.curves_results[0][0]
        results["precision_curve"] = results_from_yolo.curves_results[0][1][0]
        results["pr_auc"] = metrics.auc(
            results["recall_curve"], results["precision_curve"]
        )
        results["confusion_matrix"] = results_from_yolo.confusion_matrix.matrix.astype(
            int
        )
        with open(path_to_results / "results.json", "w") as file:
            json.dump(results, file, cls=NumpyEncoder, indent=4)

        curves.append(
            {
                "x": results["recall_curve"],
                "y": results["precision_curve"],
                "label": "",
                "meta": "AUC=" + str(round(results["pr_auc"], 3)),
                "xlabel": "Recall",
                "ylabel": "Precision",
                "title": "PR curve",
                "savename": "pr_curve.pdf",
            }
        )

        plot_curves(curves, cfg.get("path_to_save", path_to_results))
        plot_confusion_matrix(
            matrix=results["confusion_matrix"],
            savename=path_to_results,
            display_labels=["tornado", "background"],
            rotate_yticks=True,
        )

    else:
        path_to_results = Path(
            cfg.get(
                "path_to_save",
                f"./evaluation/{cfg.model.weights_path.split("/")[-1][:-4]}/",
            )
        )
        path_to_results.mkdir(parents=True, exist_ok=True)
        train_dataset, valid_dataset = nn.dataset.make_datasets(
            None,
            cfg.dataset.valid_path,
            cfg.dataset.get("seq_len", 20),
            cfg.dataset.get("frame_size", 384),
        )
        if len(valid_dataset) == 0:
            raise ValueError(
                f"No files for model type {model.model_type} were found. Please check the provided path."
            )
        trainer = nn.Trainer(
            model,
            None,
            train_dataset,
            valid_dataset,
            None,
            None,  # We do not need a logger here
            epochs=0,
            batch_size=cfg.trainer.get("batch_size", "auto"),
            save_name="",
            device=cfg.trainer.get("device", "cpu"),
            allow_all_cores=cfg.trainer.get("allow_all_cores", False),
            num_workers=cfg.trainer.get("num_workers", 0),
            autocast=cfg.trainer.get("autocast", False),
            anomaly_check=False,
            save_every_epoch=False,
        )

        results = trainer.validate_epoch_video(return_probs_cls=True)
        results["model_type"] = "video"
        results["recall"] = metrics.recall_score(
            results["target"], results["predicted"]
        )
        results["precision"] = metrics.precision_score(
            results["target"], results["predicted"]
        )
        results["fpr"], results["tpr"], results["roc_thresholds"] = metrics.roc_curve(
            results["target"], results["probabilities"][:, 1]
        )
        (
            results["precision_curve"],
            results["recall_curve"],
            results["pr_thresholds"],
        ) = metrics.precision_recall_curve(
            results["target"], results["probabilities"][:, 1]
        )
        results["roc_auc"] = metrics.auc(results["fpr"], results["tpr"])
        results["pr_auc"] = metrics.auc(
            results["recall_curve"], results["precision_curve"]
        )

        with open(path_to_results / "results.json", "w") as file:
            json.dump(results, file, cls=NumpyEncoder, indent=4)

        curves = []
        curves.append(
            {
                "x": results["recall_curve"],
                "y": results["precision_curve"],
                "label": "",
                "meta": "AUC=" + str(round(results["pr_auc"], 3)),
                "xlabel": "Recall",
                "ylabel": "Precision",
                "title": "PR curve",
                "savename": "pr_curve.pdf",
            }
        )
        curves.append(
            {
                "x": results["fpr"],
                "y": results["tpr"],
                "label": "",
                "meta": "AUC=" + str(round(results["roc_auc"], 3)),
                "xlabel": "False Positive Rate",
                "ylabel": "True Positive Rate",
                "title": "ROC curve",
                "savename": "roc_curve.pdf",
            }
        )

        plot_curves(curves, cfg.get("path_to_save", path_to_results))
        plot_confusion_matrix(
            results["target"], results["predicted"], savename=path_to_results
        )


def compare(cfg: DictConfig):
    if cfg.get("glob", False):
        if cfg.get("path", None) is None:
            raise ValueError("Please provide a path to glob.")
        paths = glob.glob(cfg.path + "/*/*.json")
    else:
        if cfg.get("paths", None) is None:
            raise ValueError("Please provide at least one path.")
        paths = cfg.paths

    if cfg.get("model_type", None) is None:
        raise ValueError("Please provide the type of models to compare.")

    if cfg.get("labels", None) is None:
        labels = [str(index) for index in range(len(paths))]
    else:
        labels = cfg.labels

    if len(labels) != len(paths):
        raise ValueError("Labels and paths must have equal lengths.")

    curves = []
    curves_per_image = 1

    if cfg.model_type == "video":
        curves_per_image = 2
        for index, path in enumerate(paths):
            with open(path, "r") as file:
                results = json.load(file)
            curves.append(
                {
                    "x": results["recall_curve"],
                    "y": results["precision_curve"],
                    "label": labels[index],
                    "meta": "AUC=" + str(round(results["pr_auc"], 3)),
                    "xlabel": "Recall",
                    "ylabel": "Precision",
                    "title": "PR curve",
                    "savename": "pr_curve.pdf",
                }
            )
            curves.append(
                {
                    "x": results["fpr"],
                    "y": results["tpr"],
                    "label": labels[index],
                    "meta": "AUC=" + str(round(results["roc_auc"], 3)),
                    "xlabel": "False Positive Rate",
                    "ylabel": "True Positive Rate",
                    "title": "ROC curve",
                    "savename": "roc_curve.pdf",
                }
            )
    plot_curves(
        curves, cfg.get("path_to_save", f"./comparison/{labels[0]}/"), curves_per_image
    )
