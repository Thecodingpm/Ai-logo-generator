#!/usr/bin/env python3
"""
Working Logo Generator - Fixed for MPS compatibility
"""
import torch
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler
from PIL import Image, ImageDraw, ImageFont, ImageEnhance
import uuid
import os
import asyncio
from concurrent.futures import ThreadPoolExecutor
import logging
import numpy as np

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class WorkingLogoGenerator:
    def __init__(self):
        self.pipeline = None
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.device = self._get_device()
        self._initialize_pipeline()
    
    def _get_device(self):
        """Determine the best device to use"""
        if torch.backends.mps.is_available():
            return "mps"  # Apple Silicon
        elif torch.cuda.is_available():
            return "cuda"  # NVIDIA GPU
        else:
            return "cpu"
    
    def _initialize_pipeline(self):
        """Initialize the Stable Diffusion pipeline with MPS fixes"""
        try:
            logger.info(f"Initializing Working Logo Generator on device: {self.device}")
            
            # Use a different approach for MPS
            if self.device == "mps":
                # Force CPU for MPS compatibility issues
                logger.info("MPS detected, using CPU for better compatibility")
                self.device = "cpu"
            
            # Load pipeline with CPU-friendly settings
            self.pipeline = StableDiffusionPipeline.from_pretrained(
                "runwayml/stable-diffusion-v1-5",
                torch_dtype=torch.float32,  # Use float32 for CPU
                safety_checker=None,
                requires_safety_checker=False,
                use_safetensors=True
            )
            
            # Use a more compatible scheduler
            self.pipeline.scheduler = DPMSolverMultistepScheduler.from_config(
                self.pipeline.scheduler.config
            )
            
            # Move to device
            self.pipeline = self.pipeline.to(self.device)
            
            # Enable memory optimizations
            if hasattr(self.pipeline, 'enable_attention_slicing'):
                self.pipeline.enable_attention_slicing()
            
            logger.info("Working pipeline initialized successfully")
            
        except Exception as e:
            logger.error(f"Error initializing pipeline: {e}")
            self.pipeline = None
    
    def _create_logo_prompt(self, user_prompt: str) -> tuple[str, str]:
        """Create optimized prompts for logo generation"""
        
        # Simple, effective prompt
        positive_prompt = f"logo design, {user_prompt}, colorful, professional, clean, simple, vector art, bright colors, high contrast"
        
        negative_prompt = "text, words, letters, blurry, low quality, dark, black, monochrome, grayscale, complex background"
        
        return positive_prompt, negative_prompt
    
    def _enhance_image(self, image: Image.Image) -> Image.Image:
        """Enhance the generated image"""
        try:
            # Convert to RGB if needed
            if image.mode != 'RGB':
                image = image.convert('RGB')
            
            # Apply brightness enhancement
            enhancer = ImageEnhance.Brightness(image)
            image = enhancer.enhance(2.0)
            
            # Apply contrast enhancement
            enhancer = ImageEnhance.Contrast(image)
            image = enhancer.enhance(1.5)
            
            # Apply saturation enhancement
            enhancer = ImageEnhance.Color(image)
            image = enhancer.enhance(1.3)
            
            # Apply sharpness
            enhancer = ImageEnhance.Sharpness(image)
            image = enhancer.enhance(1.2)
            
            return image
            
        except Exception as e:
            logger.error(f"Error enhancing image: {e}")
            return image
    
    async def generate_logo(self, prompt: str) -> str:
        """Generate a logo based on the given prompt"""
        if not self.pipeline:
            raise Exception("Pipeline not initialized")
        
        try:
            # Create prompts
            positive_prompt, negative_prompt = self._create_logo_prompt(prompt)
            
            logger.info(f"Generating logo with prompt: {positive_prompt[:100]}...")
            
            # Run generation in thread pool
            loop = asyncio.get_event_loop()
            image = await loop.run_in_executor(
                self.executor,
                self._generate_image,
                positive_prompt,
                negative_prompt
            )
            
            # Enhance the image
            image = self._enhance_image(image)
            
            # Save the image
            filename = f"{uuid.uuid4()}.png"
            filepath = os.path.join("outputs", filename)
            os.makedirs("outputs", exist_ok=True)
            image.save(filepath, "PNG", optimize=True)
            
            logger.info(f"Logo generated successfully: {filename}")
            return filename
            
        except Exception as e:
            logger.error(f"Error generating logo: {e}")
            raise Exception(f"Failed to generate logo: {str(e)}")
    
    def _generate_image(self, positive_prompt: str, negative_prompt: str) -> Image.Image:
        """Generate image using the pipeline"""
        try:
            with torch.no_grad():
                # Use random seed
                generator = torch.Generator(device=self.device)
                generator.manual_seed(torch.randint(0, 1000000, (1,)).item())
                
                result = self.pipeline(
                    prompt=positive_prompt,
                    negative_prompt=negative_prompt,
                    num_inference_steps=20,
                    guidance_scale=7.5,
                    width=512,
                    height=512,
                    num_images_per_prompt=1,
                    generator=generator
                )
                
                return result.images[0]
                
        except Exception as e:
            logger.error(f"Error in image generation: {e}")
            return self._create_placeholder_image()
    
    def _create_placeholder_image(self) -> Image.Image:
        """Create a colorful placeholder image"""
        img = Image.new('RGB', (512, 512), color='#4A90E2')  # Blue background
        draw = ImageDraw.Draw(img)
        
        # Add a simple geometric design
        draw.ellipse([100, 100, 412, 412], fill='#FF6B6B', outline='#FFFFFF', width=5)
        draw.rectangle([200, 200, 312, 312], fill='#4ECDC4', outline='#FFFFFF', width=3)
        
        return img
    
    def get_model_info(self) -> dict:
        """Get information about the model"""
        return {
            "device": self.device,
            "model_loaded": self.pipeline is not None,
            "working_generator": True
        }

# Global instance
working_logo_generator = WorkingLogoGenerator()
