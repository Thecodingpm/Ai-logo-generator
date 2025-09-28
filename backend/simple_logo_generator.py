#!/usr/bin/env python3
import torch
from diffusers import StableDiffusionPipeline
from PIL import Image
import os
import uuid
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(levelname)s:%(name)s:%(message)s')
logger = logging.getLogger(__name__)

class SimpleLogoGenerator:
    def __init__(self):
        self.pipeline = None
        self.device = "cpu"
        self.model_id = "runwayml/stable-diffusion-v1-5"
        self.initialize_pipeline()

    def initialize_pipeline(self):
        logger.info(f"Initializing Simple Stable Diffusion pipeline on device: {self.device}")
        try:
            # Check for Apple Silicon (MPS)
            if torch.backends.mps.is_available():
                self.device = "mps"
                logger.info("MPS (Apple Silicon) detected and will be used.")
            elif torch.cuda.is_available():
                self.device = "cuda"
                logger.info("CUDA (NVIDIA GPU) detected and will be used.")
            else:
                self.device = "cpu"
                logger.warning("No GPU detected, falling back to CPU. Generation will be slower.")

            self.pipeline = StableDiffusionPipeline.from_pretrained(
                self.model_id, 
                torch_dtype=torch.float16 if self.device != "cpu" else torch.float32
            )
            self.pipeline.to(self.device)
            
            # Enable memory optimizations
            self.pipeline.enable_attention_slicing()
            if self.device != "cpu":
                self.pipeline.enable_vae_slicing()

            logger.info("Simple pipeline initialized successfully")

        except Exception as e:
            logger.error(f"Failed to initialize pipeline: {e}")
            self.pipeline = None
            raise

    async def generate_logo(self, user_prompt: str, style: str = "modern") -> str:
        if self.pipeline is None:
            raise RuntimeError("AI pipeline not initialized. Please check server logs for errors.")

        # Create a simple, focused prompt
        prompt = f"logo design, {user_prompt}, {style}, professional, clean, minimalist, colorful, not black"
        
        # Simple negative prompt
        negative_prompt = "text, words, letters, black, dark, grayscale, monochrome, amateur, low quality, blurry"
        
        logger.info(f"Generating logo with prompt: {prompt}")
        
        try:
            # Generate image
            image = self.pipeline(
                prompt=prompt,
                negative_prompt=negative_prompt,
                num_inference_steps=20,
                guidance_scale=7.5,
                width=512,
                height=512,
                num_images_per_prompt=1
            ).images[0]

            # Save image
            output_dir = "outputs"
            os.makedirs(output_dir, exist_ok=True)
            filename = f"{uuid.uuid4()}.png"
            filepath = os.path.join(output_dir, filename)
            image.save(filepath)
            
            logger.info(f"Logo generated successfully: {filename}")
            return filename
            
        except Exception as e:
            logger.error(f"Error generating logo: {e}")
            raise Exception(f"Failed to generate logo: {str(e)}")

    def get_model_info(self):
        return {
            "model_id": self.model_id,
            "device": self.device,
            "pipeline_loaded": self.pipeline is not None
        }

# Global instance
simple_logo_generator = SimpleLogoGenerator()
