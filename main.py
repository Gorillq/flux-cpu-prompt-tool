#!/usr/bin/env python
import torch
from diffusers import FluxPipeline
import os

def get_unique(directory, base_name, extension):
    counter = 1
    while True:
        filename = f"{base_name}{counter}.{extension}"
        filepath = os.path.join(directory, filename)
        if not os.path.exists(filepath):
            return filepath
        counter += 1

LOCAL_MODEL_PATH = "./FLUX.1-schnell"
PROMPT = input("type prompt, pronto!\n>> ")
OUTPUT_DIR = "outputs"
output_path = get_unique(OUTPUT_DIR, "output", "png")

os.makedirs("outputs", exist_ok=True)

print("Loading FLUX.1-schnell from local directory...")
pipe = FluxPipeline.from_pretrained(LOCAL_MODEL_PATH, torch_dtype=torch.float32).to("cpu")

print("Generating image...")
image = pipe(
    prompt=PROMPT,
    height=512,
    width=512,
    num_inference_steps=3,
    guidance_scale=0.0,
    max_sequence_length=256,
    generator=torch.Generator("cpu").manual_seed(42)
).images[0]

image.save(output_path)
print(f"Image saved to {output_path}")   
