import warnings
from glob import glob

import cv2
import torch
from torchvision import transforms
from torchvision.transforms import v2


def make_datasets(
    train_path: str, valid_path: str, seq_len: int = 20, frame_size: int = 384
):
    if train_path is None:
        train_dataset = None
    else:
        train_folders = glob(train_path + "/*")
        train_dataset = SMTDataset(train_folders, seq_len, frame_size)

    if valid_path is None:
        valid_dataset = None
    else:
        valid_folders = glob(valid_path + "/*")
        valid_dataset = SMTDataset(valid_folders, seq_len, frame_size)

    return train_dataset, valid_dataset


class SMTDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        folders,
        seq_len,
        frame_size,
    ):
        self.folders = folders
        self.transforms = v2.Compose(
            [
                transforms.ToTensor(),
                v2.Normalize(mean=[0.1], std=[0.15]),
            ]
        )
        self.seq_len = seq_len
        self.frame_size = frame_size
        self.data_quality_check()

    def data_quality_check(self):
        folders = []
        for folder in self.folders:
            if self.seq_len == len(glob(folder + "/*")):
                folders.append(folder)
            else:
                warnings.warn(
                    f"Folder {folder} contains less images than specified in seq_len ({self.seq_len}). Skipping it.",
                    stacklevel=3,
                )
        self.folders = folders
        if len(self.folders) == 0:
            raise ValueError(
                "SMTDataset appears to be empty, provide a correct path or see warnings above."
            )

    def __len__(self):
        return len(self.folders)

    def __getitem__(self, index):
        folder = self.folders[index]

        images = torch.empty([self.seq_len, 1, self.frame_size, self.frame_size])

        idx = 0
        for image in sorted(
            glob(folder + "/*"), key=lambda item: int(item.split("/")[-1].split("_")[0])
        ):
            images[idx] = self.transforms(cv2.imread(image, 0))
            idx += 1

        # Frame temporaries are not retained by the dataset. Leave cycle
        # collection to the interpreter instead of forcing a full scan here.
        return {
            "folder": folder,
            "images": images,
            "target": torch.tensor(
                int(folder.split("/")[-1].split("_")[1]), dtype=torch.long
            ),
        }
