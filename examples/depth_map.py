"""From the article https://www.johnmota.com/blogs/midas-vs-depth-anything-v2-tested"""
from PIL import Image
from skimage import data

Image.fromarray(data.coffee()).save("garage.jpg")  # or use your own photo

from transformers import pipeline

depth = pipeline("depth-estimation", model="depth-anything/Depth-Anything-V2-Small-hf")
depth("garage.jpg")["depth"].save("depth.png")  # bright is near
