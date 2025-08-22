import csv
import glob
import io
import os
import shutil
from pathlib import Path

import boto3
import numpy as np
import psycopg
from botocore.client import Config
from PIL import Image


class Database:
    def __init__(self, backend: str, csv_name, image_folder, cfg=None):

        self.backend = backend
        if self.backend == "csv+folder":
            self._init_csvfolder(csv_name, image_folder)
        elif self.backend == "sql+s3":
            self._init_sqls3(cfg)
        else:
            raise ValueError(
                "Unknown backend for database, please choose between 'csv+folder' and 'sql+s3'."
            )

    def add(self, entry, image):
        if image is np.ndarray:
            image = Image.fromarray(image)
        if self.backend == "csv+folder":
            self._add_csvfolder(entry, image)
        else:
            self._add_sqls3(entry, image)

    def _init_csvfolder(self, csv_name, image_folder):
        write_header = False
        if not os.path.isfile(csv_name):
            write_header = True
        self.csvfile = open(csv_name, "a")
        fieldnames = [
            "detection_id",
            "timestamp",
            "artifact_s3",
            "angle",
            "y_center",
            "width",
            "height",
            "x_absolute",
            "y_absolute",
            "width_absolute",
            "height_absolute",
            "yolo_confidence",
            "crnn_confidence",
            "verified_detection",
            "tornado_id",
            "verified_tornado",
            "yolo_version",
            "crnn_version",
            "yolo_image_index",
            "crnn_image_index",
            "algoritm_version",
            "created",
            "updated",
            "metadata",
        ]
        self.writer = csv.DictWriter(self.csvfile, fieldnames=fieldnames)
        if write_header:
            self.writer.writeheader()
        self.folder = Path(image_folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        written = glob.glob(f"{self.folder}/*.png")
        self.written = []
        for filename in written:
            self.written.append(filename.split("/")[-1])

    def _init_sqls3(self, cfg):
        if cfg.database.get("connection_uri", None):
            self.connection_uri = cfg.database.connection_uri

        else:
            if not (
                cfg.database.get("user", None)
                and cfg.database.get("password", None)
                and cfg.database.get("host", None)
                and cfg.database.get("port", None)
                and cfg.database.get("db", None)
            ):
                raise ValueError(
                    "Please provide connection parameters for the SQL database."
                )
            self.connection_uri = f"postgresql://{cfg.database.user}:{cfg.database.password}@{cfg.database.host}:{cfg.database.port}/{cfg.database.db}?connect_timeout=3&application_name=smtornado_predictor"

        self.sql_connection = psycopg.connect(self.connection_uri)

        if not (
            cfg.database.get("s3_endpoint_url", None)
            and cfg.database.get("s3_access_key", None)
            and cfg.database.get("s3_secret_key", None)
        ):
            raise ValueError(
                "Please provide connection parameters for the S3 resource."
            )

        self.s3_connection = boto3.resource(
            "s3",
            endpoint_url=cfg.database.get.s3_endpoint_url,
            aws_access_key_id=cfg.database.get.s3_access_key,
            aws_secret_access_key=cfg.database.get.s3_secret_key,
            config=Config(signature_version="s3v4"),
        )
        bucket_list = [bucket.name for bucket in self.s3_connection.buckets.all()]

        name = cfg.database.get("s3_bucket_name", None)
        if name:
            if name not in bucket_list:
                raise ValueError(f"There is no bucket with the name {name}.")

        else:
            if len(bucket_list) == 0:
                self.s3_connection.create_bucket(Bucket="images")
                self.s3_bucket = self.s3_connection.Bucket("images")
            else:
                self.s3_bucket = self.s3_connection.Bucket("images")

    def _add_csvfolder(
        self,
        entry: dict,
        image,
    ):
        name = entry["timestamp"].strftime("%Y-%m-%dT%H%M%SZ") + ".png"
        if not (name in self.written):
            if image is Image:
                image.save(self.folder / name)
            else:
                shutil.copy(image, self.folder / name)
        entry["artifact_s3"] = name
        self.writer.writerow(entry)

    def _add_sqls3(
        self,
        entry: dict,
        image,
    ):
        name = entry["timestamp"].strftime("%Y-%m-%dT%H%M%SZ") + ".png"
        if image is Image:
            image_bytes = io.BytesIO()
            image.save(image_bytes, format="PNG")
            image_bytes.seek(0)
            self.s3_bucket.upload_fileobj(image_bytes, name)
        else:
            self.s3_bucket.upload_file(image, name)
