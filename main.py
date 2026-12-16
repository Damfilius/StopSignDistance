import os
import cv2
import sys
import PIL
import glob
import torch
import argparse
from pathlib import Path
import torchvision.transforms as transforms
from dehaze.model import MicroDehazeNet


def dehaze_images(images: list[Path], model_path: Path, dehaze_out: Path):
    """
    Dehaze a list of images specified by image paths using the MicroDehazer network
    """
    
    # define and initialize the model
    model = MicroDehazeNet(base_channels=24, num_blocks=2)
    state_dict = torch.load(model_path, map_location='cpu') # change this to the device
    model.load_state_dict(state_dict)
    model.eval()

    # set up image transforms
    tensorify = transforms.ToTensor()

    # dehaze all images    
    for image_path in images:
        img = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
        img = tensorify(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).unsqueeze(0)
        with torch.no_grad():
            dehazed = model(img).clamp(0, 1)
        out_path = os.path.join(dehaze_out, image_path.stem + ".jpeg")
        cv2.imwrite(out_path, dehazed)

    return


def keyframe_selection(dehazed_images: list[Path]):
    pass


def main(images_dir: Path, dehazer: Path, dehaze_out: Path):
    images = glob.glob(f"{images_dir}/*.jpeg")
    dehaze_images(images, dehazer, dehaze_out)



if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Calculating distance between 2 stop signs"
    )
    parser.add_argument("--images", type=Path)
    parser.add_argument("--dehazer", type=Path, default=None)
    parser.add_argument("--dehaze-out", type=Path, default="./dehazed_images_30fps")
    args = parser.parse_args()

    main(args.images, args.dehazer, args.dehaze_out)
