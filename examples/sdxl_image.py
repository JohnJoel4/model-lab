"""From the article https://www.johnmota.com/blogs/stable-diffusion-vs-sdxl-same-prompt"""
import torch
from diffusers import StableDiffusionXLPipeline

pipe = StableDiffusionXLPipeline.from_pretrained(
    "stabilityai/stable-diffusion-xl-base-1.0", torch_dtype=torch.float16, variant="fp16"
).to("cuda")

seed = torch.Generator("cpu").manual_seed(42)  # same seed, same settings: a repeatable picture
pipe("A miniature green lighthouse, two sailboats, watercolor",
     num_inference_steps=20, guidance_scale=7.0, generator=seed).images[0].save("lighthouse.png")
