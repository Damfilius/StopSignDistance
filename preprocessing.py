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



def keyframe_selection(images: list[Path]) -> list[Path]:
    pass


def dehaze_images(images: list[Path], model_path: Path, dehaze_out: Path, sf: int):
    """
    Dehaze a list of images specified by image paths using the MicroDehazer network
    """
    
    # define and initialize the model
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    model = MicroDehazeNet(base_channels=24, num_blocks=2).to(device)
    state_dict = torch.load(model_path, map_location=device) # change this to the device
    model.load_state_dict(state_dict)
    model.eval()

    # set up image transforms
    tensorify = transforms.ToTensor()

    # dehaze all images    
    bar = enumerate(tqdm(images[0::sf]))
    for i, image_path in bar:
        img = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
        b,g,r = img[:,:,0], img[:,:,1], img[:,:,2]
        # img = tensorify(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).unsqueeze(0).to(device)
        # with torch.no_grad():
        #     dehazed = model(img).clamp(0, 1)
        # dehazed = dehazed.cpu().squeeze().numpy() * 255
        # dehazed = cv2.cvtColor(np.moveaxis(dehazed, 0, -1), cv2.COLOR_RGB2BGR)
        b,g,r = cv2.equalizeHist(b), cv2.equalizeHist(g), cv2.equalizeHist(r)
        img = np.stack((b,g,r), -1)
        filename = image_path.split('/')[-1]
        out_path = os.path.join(dehaze_out, filename)
        cv2.imwrite(out_path, img)

    return


def main(images_dir: Path, dehazer: Path, dehaze_out: Path, sf: int):
    image_paths = np.sort(np.array(glob.glob(f"{images_dir}/*.jpeg")), 0)
    dehaze_images(image_paths, dehazer, dehaze_out, sf)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Calculating distance between 2 stop signs"
    )
    parser.add_argument("--images", type=Path)
    parser.add_argument("--dehazer", type=Path, default=None)
    parser.add_argument("--dehaze-out", type=Path, default="./dehazed_images_30fps")
    parser.add_argument("--sf", type=int, default=25)
    args = parser.parse_args()

    main(Path(args.images), Path(args.dehazer), Path(args.dehaze_out), args.sf)
