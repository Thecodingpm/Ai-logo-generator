#!/usr/bin/env python3
"""
Simple fallback logo generator with basic parameters
"""
import torch
from diffusers import StableDiffusionPipeline
from PIL import Image, ImageDraw, ImageFont
import uuid
import os
import logging

logger = logging.getLogger(__name__)

class SimpleFallbackGenerator:
    def __init__(self):
        self.pipeline = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self._initialize_pipeline()
    
    def _initialize_pipeline(self):
        """Initialize with minimal settings"""
        try:
            logger.info(f"Initializing simple pipeline on {self.device}")
            
            self.pipeline = StableDiffusionPipeline.from_pretrained(
                "runwayml/stable-diffusion-v1-5",
                torch_dtype=torch.float32,  # Use float32 for stability
                safety_checker=None,
                requires_safety_checker=False
            )
            
            self.pipeline = self.pipeline.to(self.device)
            logger.info("Simple pipeline initialized successfully")
            
        except Exception as e:
            logger.error(f"Error initializing simple pipeline: {e}")
            self.pipeline = None
    
    async def generate_logo(self, prompt: str) -> str:
        """Generate logo with simple parameters"""
        if not self.pipeline:
            raise Exception("Pipeline not initialized")
        
        try:
            # Simple, clear prompt
            positive_prompt = f"logo design, {prompt}, colorful, professional, clean, simple, vector art"
            negative_prompt = "text, words, letters, blurry, low quality, dark, black, monochrome"
            
            logger.info(f"Generating with: {positive_prompt}")
            
            with torch.no_grad():
                result = self.pipeline(
                    prompt=positive_prompt,
                    negative_prompt=negative_prompt,
                    num_inference_steps=20,  # Fewer steps
                    guidance_scale=7.0,     # Standard guidance
                    width=512,
                    height=512,
                    num_images_per_prompt=1
                )
                
                image = result.images[0]
                
                # Save the image
                filename = f"{uuid.uuid4()}.png"
                filepath = os.path.join("outputs", filename)
                os.makedirs("outputs", exist_ok=True)
                image.save(filepath, "PNG")
                
                logger.info(f"Simple logo generated: {filename}")
                return filename
                
        except Exception as e:
            logger.error(f"Error in simple generation: {e}")
            raise Exception(f"Failed to generate logo: {str(e)}")

# Global instance
simple_fallback_generator = SimpleFallbackGenerator()
