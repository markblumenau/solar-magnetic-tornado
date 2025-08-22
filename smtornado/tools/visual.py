from pathlib import Path
from typing import Union

import matplotlib.pyplot as plt
import numpy as np
import sunpy.visualization.colormaps.color_tables
from astropy import units
from astropy.io import fits
from PIL import Image, ImageDraw, ImageFont, ImageOps
from sklearn import metrics

from .constants import BIG_SIZE, CM_FIGSIZE, DPI, FIGSIZE, MEDIUM_SIZE, SMALL_SIZE


def set_fonts_dpi():
    plt.rcParams["figure.dpi"] = DPI

    # See https://stackoverflow.com/questions/3899980/how-to-change-the-font-size-on-a-matplotlib-plot
    plt.rc("font", size=SMALL_SIZE)  # controls default text sizes
    plt.rc("axes", titlesize=SMALL_SIZE)  # fontsize of the axes title
    plt.rc("axes", labelsize=MEDIUM_SIZE)  # fontsize of the x and y labels
    plt.rc("xtick", labelsize=SMALL_SIZE)  # fontsize of the tick labels
    plt.rc("ytick", labelsize=SMALL_SIZE)  # fontsize of the tick labels
    plt.rc("legend", fontsize=SMALL_SIZE)  # legend fontsize
    plt.rc("figure", titlesize=BIG_SIZE)  # fontsize of the figure title


def plot_curves(
    curves,
    path_to_results: Union[Path, str],
    curves_per_image: int = 1,
    with_title: bool = False,
):
    set_fonts_dpi()

    path_to_results = Path(path_to_results)
    path_to_results.mkdir(parents=True, exist_ok=True)

    for jndex in range(curves_per_image):
        fig, ax = plt.subplots(figsize=FIGSIZE)
        for index in range(len(curves) // curves_per_image):
            ax.plot(
                curves[index * curves_per_image + jndex]["x"],
                curves[index * curves_per_image + jndex]["y"],
                label=curves[index * curves_per_image + jndex]["label"]
                + " "
                + curves[index * curves_per_image + jndex]["meta"],
            )

            ax.set_xlabel(curves[index * curves_per_image + jndex]["xlabel"])
            ax.set_ylabel(curves[index * curves_per_image + jndex]["ylabel"])
            if with_title:
                ax.set_title(curves[index * curves_per_image + jndex]["title"])
        ax.legend()
        fig.tight_layout()
        fig.savefig(
            path_to_results / curves[index * curves_per_image + jndex]["savename"]
        )
        plt.cla()
        plt.close()


def plot_confusion_matrix(
    target=None,
    predicted=None,
    savename: Path = None,
    matrix=None,
    display_labels=None,
    rotate_yticks: bool = False,
    with_title: bool = False,
):
    savename.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=CM_FIGSIZE)
    if with_title:
        ax.set_title("Confusion matrix")
    if matrix is None:
        metrics.ConfusionMatrixDisplay.from_predictions(
            target, predicted, ax=ax, display_labels=display_labels
        )
    else:
        conf_matrix_display = metrics.ConfusionMatrixDisplay(
            matrix, display_labels=display_labels
        )
        conf_matrix_display.plot(ax=ax)
        if rotate_yticks:
            plt.yticks(rotation=90, ha="right", va="center")
    fig.tight_layout()
    fig.savefig(savename / "confusion_matrix.pdf")


def draw_bboxes(
    image,
    bboxes,
    font_path="/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    color=False,
    info=None,
    cut=None,
    font_size=20,
):
    # TODO: allow to render only a part of image if cut is provided
    # If image is a file path, open it
    if isinstance(image, str):
        try:
            if color:
                image = Image.open(image).convert("L")
            else:
                image = Image.open(image).convert("RGB")
        except Exception as e:
            raise ValueError("Image not found or invalid image path.") from e

    if not isinstance(image, Image.Image):
        raise ValueError("Image must be a PIL Image or a valid file path.")

    try:
        font = ImageFont.truetype(font_path, font_size)
    except IOError:
        font = ImageFont.load_default()

    if color:
        image = Image.fromarray(
            (
                sunpy.visualization.colormaps.color_tables.aia_color_table(
                    171 * units.AA
                )(np.array(image))[:, :, :-1]
                * 255
            ).astype(np.uint8)
        )

    draw = ImageDraw.Draw(image)
    draw.fontmode = "L"

    width, height = image.size

    for bbox in bboxes:
        if len(bbox) != 5:
            raise ValueError("Each bbox must be (x, y, w, h, probability).")
        x, y, w, h, prob = bbox

        # (x, y) is the center; compute box edges
        x_min = int((x - w / 2) * width)
        y_min = int((y - h / 2) * height)
        x_max = int(x_min + w * width)
        y_max = int(y_min + h * height)

        # Draw the bounding box (outline rectangle in red)
        draw.rectangle([(x_min, y_min), (x_max, y_max)], outline=(255, 0, 0), width=2)

        # Prepare the probability text
        text = f"{prob:.2f}"
        # Choose a font size relative to the box height (adjust factor as needed)

        # Use font.getbbox() to get text dimensions
        bbox_text = font.getbbox(text)  # returns (x0, y0, x1, y1)
        text_width = bbox_text[2] - bbox_text[0]
        text_height = bbox_text[3] - bbox_text[1]

        # Determine position for the text background rectangle
        if y_min - text_height - 4 < 0:
            text_top_left = (x_min, y_min)
        else:
            text_top_left = (x_min, y_min - text_height - 4)
        bg_bottom_right = (x_min + text_width, text_top_left[1] + text_height + 4)

        # Draw filled rectangle as background (red)
        draw.rectangle([text_top_left, bg_bottom_right], fill=(255, 0, 0))
        # Draw the text in white (with a slight vertical offset)
        text_pos = (x_min, text_top_left[1])
        draw.text(text_pos, text, font=font, fill=(255, 255, 255))

    if cut:
        image = image.copy().crop((cut[0], 0, cut[1], height))
        draw = ImageDraw.Draw(image)
        draw.fontmode = "L"

    if info:
        draw.text((5, 5), info, font=font, fill=(255, 255, 255))

    return image


def visualize_as_helioviewer(
    fitsfile,
    crop,
    font_path="/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    font_size=30,
    threshold=(0.01, 0.9965),
):
    hdu = fits.open(fitsfile)

    header = hdu[1].header
    image = hdu[1].data

    image_crop = image[crop[0][0] : crop[0][1], crop[1][0] : crop[1][1]]

    # This is different from the code in conveerter
    # But for visualization this works better
    image_crop[image_crop <= threshold[0]] = threshold[0]
    image_crop[image_crop >= threshold[1]] = threshold[1]
    image_crop = image_crop.astype("float16")
    image_crop -= image_crop.min()
    image_crop /= image_crop.max()

    image_crop = sunpy.visualization.colormaps.color_tables.aia_color_table(
        171 * units.AA
    )(image_crop, bytes=True)[:, :, :-1]

    imagePIL = Image.fromarray(image_crop)
    imagePIL = ImageOps.flip(imagePIL)
    draw = ImageDraw.Draw(imagePIL)

    date_text = header["DATE-OBS"][:-4]
    date_text = date_text[:10] + " " + date_text[11:]

    try:
        font = ImageFont.truetype(font_path, font_size)
    except IOError:
        font = ImageFont.load_default()

    bbox_text = font.getbbox("AIA 171")
    text_height = bbox_text[3] - bbox_text[1]

    draw.text(
        (10, imagePIL.size[1] - 20 - 2 * text_height),
        "AIA 171",
        (255, 255, 255),
        font=font,
    )
    draw.text(
        (10, imagePIL.size[1] - 10 - text_height), date_text, (255, 255, 255), font=font
    )

    image_crop = np.array(imagePIL)[::-1]
    gamma = np.radians(header["CROTA2"])

    i = np.arange(0, header["NAXIS1"]) - header["CRPIX1"]
    j = np.arange(0, header["NAXIS2"]) - header["CRPIX2"]

    x = (
        header["CRVAL1"]
        + header["CDELT1"] * np.cos(gamma) * i
        - header["CDELT2"] * np.sin(gamma) * j
    )
    y = (
        header["CRVAL2"]
        + header["CDELT1"] * np.sin(gamma) * i
        + header["CDELT2"] * np.cos(gamma) * j
    )

    return image_crop, (x, y, crop)


def imshow_as_helioviewer(image, coords, save=None):
    x, y, crop = coords
    plt.imshow(
        image,
        origin="lower",
        extent=[y[crop[1][0]], y[crop[1][1]], x[crop[0][0]], x[crop[0][1]]],
    )
    plt.xlabel("X, arcsec")
    plt.ylabel("Y, arcsec")
    plt.tight_layout()
    if save:
        plt.savefig(save, bbox_inches="tight")
