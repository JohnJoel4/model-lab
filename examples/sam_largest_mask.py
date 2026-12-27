"""From the article https://www.johnmota.com/blogs/sam-best-mask-is-often-the-wrong-one"""
from PIL import Image
from skimage import data

photo = Image.fromarray(data.astronaut())

import numpy as np
from transformers import SamModel, SamProcessor

name = "facebook/sam-vit-base"
processor, model = SamProcessor.from_pretrained(name), SamModel.from_pretrained(name)

inputs = processor(images=photo, input_points=[[[220, 130]]], return_tensors="pt")
out = model(**inputs)
masks = processor.image_processor.post_process_masks(
    out.pred_masks, inputs["original_sizes"], inputs["reshaped_input_sizes"]
)[0][0].numpy()  # three masks for one click

top_rated = masks[out.iou_scores[0, 0].argmax().item()]  # what most code uses
largest = masks[np.argmax([m.sum() for m in masks])]     # better for whole people

print("top-rated mask covers", round(float(top_rated.mean()), 3), "of the photo")
print("largest mask covers  ", round(float(largest.mean()), 3), "of the photo")
