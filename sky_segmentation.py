from transformers import pipeline
from PIL import Image, ImageOps
import cv2
import numpy as np
import os


segmentation_pipeline = pipeline("image-segmentation", model="nvidia/segformer-b1-finetuned-cityscapes-1024-1024")

def remove_sky(image_path: str, masks_dir: str) -> str:
    image = Image.open(image_path)
    results = segmentation_pipeline(image)

    sky_mask = None
    for result in results:
        if result['label'] == 'sky':
            sky_mask = result['mask']
            break

    image_name = os.path.basename(image_path)
    if "image_00" in image_path:
        direction = "left"
    else:
        direction = "right"

    mask_path = os.path.join(masks_dir, f"{direction}_{image_name}_mask.png")
    if sky_mask:
        sky_mask = ImageOps.invert(sky_mask)
        sky_mask.save(mask_path)
    else:
        raise RuntimeError("Sky not detected in the image.")

    # return mask_path

    sky_mask_cv = cv2.cvtColor(np.array(sky_mask), cv2.COLOR_GRAY2BGR)
    input_image_cv = cv2.cvtColor(np.array(image), cv2.COLOR_BGR2RGB)
    modified_img = cv2.bitwise_and(input_image_cv, sky_mask_cv)

    modified_image_path = os.path.join(masks_dir, f"{direction}_{image_name}_modified.png")
    cv2.imwrite(modified_image_path, modified_img)

    return mask_path, modified_image_path

    

if __name__ == "__main__":
    remove_sky("/mnt/scratch/3dcv/kitti-360/2013_05_28_drive_0009_sync/image_00/data_rect/0000002854.png", "/mnt/scratch/tools/masks")


