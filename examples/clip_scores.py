"""From the article https://www.johnmota.com/blogs/clip-vs-blip-explained-with-tests"""
from PIL import Image
from skimage import data

photo = Image.fromarray(data.astronaut())

from transformers import CLIPModel, CLIPProcessor

name = "openai/clip-vit-base-patch32"
processor, model = CLIPProcessor.from_pretrained(name), CLIPModel.from_pretrained(name)

options = ["an astronaut in a spacesuit", "a firefighter in uniform", "an empty room"]
inputs = processor(text=options, images=photo, return_tensors="pt", padding=True)
logits = model(**inputs).logits_per_image[0]

print(logits)             # how well each option fits, on its own
print(logits.softmax(0))  # forced to add up to 100%, whatever the options are
