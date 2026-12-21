import os
import cv2
import sys
import PIL
import glob
import torch
import argparse
import numpy as np
from tqdm import tqdm
from pathlib import Path
from dehaze.model import MicroDehazeNet
import torchvision.transforms as transforms


def undistort_image(img, intrinsic, new_intrinsic, dist):
    """
    Undistort the image
    """
    h, w = img.shape[:2]
    return cv2.undistort(img, intrinsic, dist, None, new_intrinsic)


def equalize_image(img):
    """
    Histogram equalization
    """
    b, g, r = img[:, :, 0], img[:, :, 1], img[:, :, 2]
    b, g, r = cv2.equalizeHist(b), cv2.equalizeHist(g), cv2.equalizeHist(r)
    img = np.stack((b, g, r), -1)
    return img


def main(images_dir: Path, outdir: Path, intrinsics, dist, shape):
    # storing the matrices in the right format
    fx, fy, cx, cy = intrinsics
    intrinsics = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
    dist = np.array(dist)

    # check if the outdir exists
    if not os.path.isdir(outdir):
        os.mkdir(outdir)

    # get the params
    w, h = shape
    new_intrinsics = cv2.getOptimalNewCameraMatrix(
        intrinsics, dist, (w, h), 1, (w, h)
    )

    image_paths = glob.glob(f"{images_dir}/*.jpeg")
    bar = enumerate(tqdm(image_paths))
    for i, filepath in bar:
        img = cv2.imread(filepath)
        img = undistort_image(img, intrinsics, new_intrinsics[0], dist)
        img = equalize_image(img)
        filename = filepath.split("/")[-1]
        outpath = os.path.join(outdir, filename)
        cv2.imwrite(outpath, img)
    else:
        print(f"New intrinsic matrix: {new_intrinsics}")

    return


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Calculating distance between 2 stop signs"
    )
    parser.add_argument("--indir", type=Path, default="./images/images_30fps")
    parser.add_argument("--outdir", type=Path, default="./images/preprocessed")
    parser.add_argument(
        "--intrinsics",
        dest="intrinsics",
        type=float,
        nargs=4,
        help="Specify the instrinc matrix in the format: [fx, fy, cx, cy]",
    )
    parser.add_argument(
        "--distortion",
        dest="dist",
        type=float,
        nargs=4,
        help="Specify the distortion parameters in the format: [k1, k2, p1, p2]",
    )
    parser.add_argument(
        "--shape",
        dest="shape",
        type=int,
        nargs=2,
        help="Specify the input dimensions of the image",
    )
    args = parser.parse_args()

    main(args.indir, args.outdir, args.intrinsics, args.dist, args.shape)
