#!/usr/bin/env python3
import torch
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler
from PIL import Image, ImageEnhance, ImageFilter
import uuid
import os
import asyncio
from concurrent.futures import ThreadPoolExecutor
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class AILogoGenerator:
    def __init__(self):
        self.pipeline = None
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.device = self._get_device()
        self._initialize_pipeline()
    
    def _get_device(self):
        """Determine the best device to use"""
        if torch.backends.mps.is_available():
            # MPS has issues with Stable Diffusion, use CPU instead
            logger.info("MPS detected but using CPU for better compatibility")
            return "cpu"
        elif torch.cuda.is_available():
            return "cuda"  # NVIDIA GPU
        else:
            return "cpu"
    
    def _initialize_pipeline(self):
        """Initialize the Stable Diffusion pipeline with optimizations"""
        try:
            logger.info(f"Initializing Stable Diffusion pipeline on device: {self.device}")
            
            # Use a more efficient model for logos
            model_id = "runwayml/stable-diffusion-v1-5"
            
            # Load pipeline with optimizations
            self.pipeline = StableDiffusionPipeline.from_pretrained(
                model_id,
                torch_dtype=torch.float32,  # Use float32 for better compatibility
                safety_checker=None,
                requires_safety_checker=False,
                use_safetensors=True
            )
            
            # Use a faster scheduler
            self.pipeline.scheduler = DPMSolverMultistepScheduler.from_config(
                self.pipeline.scheduler.config
            )
            
            # Move to device
            self.pipeline = self.pipeline.to(self.device)
            
            # Enable memory efficient attention if available
            if hasattr(self.pipeline, 'enable_attention_slicing'):
                self.pipeline.enable_attention_slicing()
            
            if hasattr(self.pipeline, 'enable_memory_efficient_attention'):
                self.pipeline.enable_memory_efficient_attention()
            
            logger.info("Pipeline initialized successfully")
            
        except Exception as e:
            logger.error(f"Error initializing pipeline: {e}")
            self.pipeline = None
    
    def _create_logo_prompt(self, user_prompt: str) -> tuple[str, str]:
        """Create optimized prompts for logo generation"""
        
        prompt_lower = user_prompt.lower()
        
        # Check if user wants text in logo
        has_text_request = any(word in prompt_lower for word in [
            'text', 'name', 'word', 'letter', 'typography', 'font', 'writing', 'label', 'title'
        ])
        
        # Check for specific color requests
        color_keywords = ['red', 'blue', 'green', 'yellow', 'purple', 'orange', 'pink', 'black', 'white', 'gray', 'grey']
        has_color_request = any(color in prompt_lower for color in color_keywords)
        
        # Base positive prompt for logos
        if has_text_request:
            base_positive = (
                "logo design with text, {prompt}, minimalist, clean, professional, "
                "vector style, simple, modern, high quality, detailed, "
                "commercial use, brand identity, corporate, sleek, "
                "geometric, symmetrical, balanced composition, "
                "typography, readable text, company name, colorful, vibrant colors, bright"
            )
        else:
            base_positive = (
                "logo design, {prompt}, minimalist, clean, professional, "
                "vector style, simple, modern, high quality, detailed, "
                "commercial use, brand identity, corporate, sleek, "
                "geometric, symmetrical, balanced composition, "
                "colorful, vibrant colors, bright"
            )
        
        # Enhanced positive prompt based on keywords
        if any(word in prompt_lower for word in ['tech', 'technology', 'digital', 'software']):
            if not has_color_request:
                base_positive += ", tech company, digital, innovation, futuristic, blue gradient"
            else:
                base_positive += ", tech company, digital, innovation, futuristic"
        elif any(word in prompt_lower for word in ['food', 'restaurant', 'cafe', 'cooking']):
            if not has_color_request:
                base_positive += ", food industry, warm colors, appetizing, organic, fresh"
            else:
                base_positive += ", food industry, appetizing, organic, fresh"
        elif any(word in prompt_lower for word in ['health', 'medical', 'fitness', 'wellness']):
            if not has_color_request:
                base_positive += ", healthcare, medical, green, clean, trustworthy, professional"
            else:
                base_positive += ", healthcare, medical, clean, trustworthy, professional"
        elif any(word in prompt_lower for word in ['creative', 'design', 'art', 'creative']):
            base_positive += ", creative agency, artistic, colorful, innovative, unique"
        elif any(word in prompt_lower for word in ['finance', 'bank', 'money', 'investment']):
            if not has_color_request:
                base_positive += ", financial services, trustworthy, gold, professional, secure"
            else:
                base_positive += ", financial services, trustworthy, professional, secure"
        elif any(word in prompt_lower for word in ['education', 'school', 'learning', 'academy']):
            if not has_color_request:
                base_positive += ", educational, knowledge, growth, blue, academic, inspiring"
            else:
                base_positive += ", educational, knowledge, growth, academic, inspiring"
        
        positive_prompt = base_positive.format(prompt=user_prompt)
        
        # Negative prompt to avoid unwanted elements
        if has_text_request:
            negative_prompt = (
                "complex background, realistic, photograph, "
                "3d render, blurry, low quality, distorted, asymmetrical, "
                "cluttered, busy, scary, aggressive, "
                "cartoon, anime, illustration, drawing, sketch, "
                "watermark, signature, date, time, copyright, "
                "monochrome, grayscale, all black, dark, gloomy"
            )
        else:
            negative_prompt = (
                "text, words, letters, complex background, realistic, photograph, "
                "3d render, blurry, low quality, distorted, asymmetrical, "
                "cluttered, busy, scary, aggressive, "
                "cartoon, anime, illustration, drawing, sketch, "
                "watermark, signature, date, time, copyright, "
                "monochrome, grayscale, all black, dark, gloomy"
            )
        
        return positive_prompt, negative_prompt
    
    def _post_process_image(self, image: Image.Image) -> Image.Image:
        """Post-process the generated image for better logo quality"""
        try:
            # Convert to RGB if needed
            if image.mode != 'RGB':
                image = image.convert('RGB')
            
            # Enhance contrast slightly
            enhancer = ImageEnhance.Contrast(image)
            image = enhancer.enhance(1.1)
            
            # Enhance sharpness
            enhancer = ImageEnhance.Sharpness(image)
            image = enhancer.enhance(1.2)
            
            # Enhance saturation slightly
            enhancer = ImageEnhance.Color(image)
            image = enhancer.enhance(1.1)
            
            # Apply a subtle unsharp mask
            image = image.filter(ImageFilter.UnsharpMask(radius=1, percent=150, threshold=3))
            
            return image
            
        except Exception as e:
            logger.error(f"Error in post-processing: {e}")
            return image
    
    async def generate_logo(self, prompt: str) -> str:
        """Generate a logo based on the given prompt"""
        if not self.pipeline:
            raise Exception("Pipeline not initialized")
        
        try:
            # Create optimized prompts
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
            
            # Post-process the image
            image = self._post_process_image(image)
            
            # Save the image
            filename = f"{uuid.uuid4()}.png"
            filepath = os.path.join("outputs", filename)
            image.save(filepath, "PNG", optimize=True)
            
            logger.info(f"Logo generated successfully: {filename}")
            return filename
            
        except Exception as e:
            logger.error(f"Error generating logo: {e}")
            raise Exception(f"Failed to generate logo: {str(e)}")
    
    def _generate_image(self, positive_prompt: str, negative_prompt: str) -> Image.Image:
        """Generate image using the pipeline (runs in thread pool)"""
        try:
            with torch.no_grad():
                # Use random seed for variety
                generator = torch.Generator(device=self.device)
                generator.manual_seed(torch.randint(0, 1000000, (1,)).item())
                
                result = self.pipeline(
                    prompt=positive_prompt,
                    negative_prompt=negative_prompt,
                    num_inference_steps=20,  # Fewer steps for MPS
                    guidance_scale=9.0,     # Higher guidance for better results
                    width=512,
                    height=512,
                    num_images_per_prompt=1,
                    generator=generator,
                    output_type="pil"  # Ensure PIL output
                )
                
                return result.images[0]
                
        except Exception as e:
            logger.error(f"Error in image generation: {e}")
            # Return a placeholder if generation fails
            return self._create_placeholder_image()
    
    def _create_placeholder_image(self) -> Image.Image:
        """Create a placeholder image when generation fails"""
        # Create a simple gradient placeholder
        img = Image.new('RGB', (512, 512), color='lightgray')
        return img
    
    def get_model_info(self) -> dict:
        """Get information about the loaded model"""
        return {
            "device": self.device,
            "model_loaded": self.pipeline is not None,
            "memory_efficient": hasattr(self.pipeline, 'enable_memory_efficient_attention') if self.pipeline else False
        }

# Global instance
logo_generator = AILogoGenerator()
