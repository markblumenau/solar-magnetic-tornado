from glob import glob
from pathlib import Path
from typing import Union

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from .basic import Bbox
from .coordinates import Coordinates
from .sorter import TornadoSorter


def get_bbox_count(path_to_dataset_folder: str):
    filenames_train = glob(path_to_dataset_folder + "/train/labels/*.txt")
    filenames_valid = glob(path_to_dataset_folder + "/valid/labels/*.txt")
    bboxes_train = 0
    bboxes_valid = 0
    for filename in tqdm(filenames_train):
        with open(filename, "rb") as file:
            bboxes_train += sum(1 for line in file)
    for filename in tqdm(filenames_valid):
        with open(filename, "rb") as file:
            bboxes_valid += sum(1 for line in file)
    return bboxes_train, bboxes_valid, bboxes_train + bboxes_valid


def get_images_count(path_to_dataset_folder: str):
    filenames_train = len(glob(path_to_dataset_folder + "/train/images/*.png"))
    filenames_valid = len(glob(path_to_dataset_folder + "/valid/images/*.png"))
    return filenames_train, filenames_valid, filenames_train + filenames_valid


# Because the initial dataset was sliced into frames a bit differently
# To be extra sure about the position the calculation is done by comparison of pixels of the slice
# with the pixels of the initial image
def get_exact_position(path_to_slice: str, path_to_original: str):
    slice_im = np.array(Image.open(path_to_slice).convert("L"))
    initial_im = np.array(Image.open(path_to_original).convert("L"))
    location = np.where((initial_im == slice_im[:, 0][:, None]).all(axis=0))[0]
    if len(location) > 0:
        return [location[0], initial_im.shape[1]]
    else:
        return [None, None]


def get_original_fnames(
    path_to_slices: Union[str, list], path_to_originals: Union[str, list]
):
    if isinstance(path_to_slices, list):
        slices = []
        for path in path_to_slices:
            slices.extend(glob(str(Path(path) / "*.png")))
    else:
        slices = glob(str(Path(path_to_slices) / "*.png"))
    if isinstance(path_to_originals, list):
        originals = []
        for path in path_to_originals:
            originals.extend(glob(str(Path(path) / "*.png")))
    else:
        originals = glob(str(Path(path_to_originals) / "*.png"))
    results = []
    for slice_name in tqdm(slices):
        timestamp = Path(slice_name).stem.split("_")[0]
        match = None
        for original_name in originals:
            if timestamp in original_name:
                match = original_name
                break
        results.append([slice_name, match, timestamp, Path(slice_name).stem])
    return results


def get_dataset_positions(
    path_to_slices: Union[str, list], path_to_originals: Union[str, list]
):
    fnames_mapping = get_original_fnames(path_to_slices, path_to_originals)
    for index in tqdm(range(len(fnames_mapping))):
        if not fnames_mapping[index][1] is None:
            fnames_mapping[index].extend(
                get_exact_position(fnames_mapping[index][0], fnames_mapping[index][1])
            )
        else:
            print(
                f"Cannot get position for image {fnames_mapping[index][0]} because no original was found."
            )
            fnames_mapping[index].extend([None, None])
    return fnames_mapping


def get_bboxes_list(path_to_dataset_folder: str, path_to_originals: Union[str, list]):
    bboxes = []
    filenames = glob(path_to_dataset_folder + "/train/labels/*.txt")
    filenames += glob(path_to_dataset_folder + "/valid/labels/*.txt")
    mapping = get_dataset_positions(
        [
            path_to_dataset_folder + "/train/images",
            path_to_dataset_folder + "/valid/images",
        ],
        path_to_originals,
    )
    for filename in tqdm(filenames):
        query = filename.replace("labels", "images").replace("txt", "png")
        for candidate in mapping:
            if query == candidate[0]:
                query_result = candidate
                break
        timestamp = pd.to_datetime(query_result[2]).to_datetime64()
        with open(filename, "r") as file:
            line = file.readline().strip().split(" ")[1:]
            coordinates = Coordinates(
                x=float(line[0]),
                y=float(line[1]),
                w=float(line[2]),
                h=float(line[3]),
                boundary_image_size=query_result[5],
                variant="yolo",
                custom_segment_start=query_result[4],
                custom_segment_overlap=False,
            )
            bboxes.append(Bbox(timestamp, coordinates))
    return bboxes


def count_tornadoes(
    path_to_dataset_folder: str,
    path_to_originals: Union[str, list],
    dump_folder: str,
    max_dist: float = 1.0,
):
    bboxes = get_bboxes_list(path_to_dataset_folder, path_to_originals)
    sorter = TornadoSorter(dump_folder, max_dist=max_dist)
    sorter.sort(bboxes)
    sorter.finalize()
