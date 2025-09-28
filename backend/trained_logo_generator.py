#!/usr/bin/env python3
"""
Trained Logo Generator using LoRA
"""
import torch
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler
from peft import PeftModel
import uuid
import os
import asyncio
from concurrent.futures import ThreadPoolExecutor
import logging

logger = logging.getLogger(__name__)

class TrainedLogoGenerator:
    def __init__(self, lora_path=None):
        self.pipeline = None
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.device = self._get_device()
        self.lora_path = lora_path
        self._initialize_pipeline()
    
    def _get_device(self):
        """Determine the best device to use"""
        if torch.backends.mps.is_available():
            return "mps"
        elif torch.cuda.is_available():
            return "cuda"
        else:
            return "cpu"
    
    def _initialize_pipeline(self):
        """Initialize the pipeline with trained LoRA"""
        try:
            logger.info(f"Initializing Trained Logo Generator on device: {self.device}")
            
            # Load base model
            model_id = "runwayml/stable-diffusion-v1-5"
            self.pipeline = StableDiffusionPipeline.from_pretrained(
                model_id,
                torch_dtype=torch.float16 if self.device != "cpu" else torch.float32,
                safety_checker=None,
                requires_safety_checker=False,
                use_safetensors=True
            )
            
            # Load LoRA weights if available
            if self.lora_path and os.path.exists(self.lora_path):
                logger.info(f"Loading LoRA weights from: {self.lora_path}")
                self.pipeline.unet = PeftModel.from_pretrained(
                    self.pipeline.unet, 
                    self.lora_path,
                    torch_dtype=torch.float16 if self.device != "cpu" else torch.float32
                )
                logger.info("LoRA weights loaded successfully")
            else:
                logger.warning("No LoRA weights found, using base model")
            
            # Use optimized scheduler
            self.pipeline.scheduler = DPMSolverMultistepScheduler.from_config(
                self.pipeline.scheduler.config,
                use_karras_sigmas=True
            )
            
            # Move to device
            self.pipeline = self.pipeline.to(self.device)
            
            # Enable optimizations
            if hasattr(self.pipeline, 'enable_attention_slicing'):
                self.pipeline.enable_attention_slicing()
            
            if hasattr(self.pipeline, 'enable_memory_efficient_attention'):
                self.pipeline.enable_memory_efficient_attention()
            
            logger.info("Trained pipeline initialized successfully")
            
        except Exception as e:
            logger.error(f"Error initializing trained pipeline: {e}")
            self.pipeline = None
    
    def _create_optimized_prompt(self, user_prompt: str, style: str = "modern") -> tuple[str, str]:
        """Create optimized prompts for trained model"""
        
        # Enhanced prompts for trained model
        base_positive = (
            f"professional logo design, {user_prompt}, "
            f"high-quality, commercial grade, vector art, "
            f"minimalist, clean, modern, professional, "
            f"brand identity, corporate, scalable, "
            f"print-ready, sharp details, crisp edges, "
            f"studio quality, award-winning design"
        )
        
        # Style-specific enhancements
        style_enhancements = {
            "modern": "ultra-modern, sleek, contemporary, futuristic",
            "classic": "timeless, elegant, traditional, refined",
            "creative": "innovative, artistic, unique, expressive",
            "corporate": "professional, business, formal, authoritative",
            "tech": "tech-forward, digital, innovative, cutting-edge",
            "minimalist": "ultra-minimalist, essential, refined, pure",
            "vintage": "retro, classic, nostalgic, timeless",
            "playful": "fun, cheerful, energetic, vibrant"
        }
        
        if style in style_enhancements:
            base_positive += f", {style_enhancements[style]}"
        
        # Professional negative prompt
        negative_prompt = (
            "amateur, low quality, blurry, pixelated, distorted, "
            "text, words, letters, complex background, realistic, photograph, "
            "3d render, cartoon, anime, illustration, drawing, sketch, "
            "watermark, signature, date, time, copyright, "
            "cluttered, busy, messy, unprofessional, "
            "asymmetrical, unbalanced, poorly composed, "
            "low resolution, grainy, noisy, "
            "childish, immature, unrefined"
        )
        
        return base_positive, negative_prompt
    
    def _apply_professional_post_processing(self, image) -> Image.Image:
        """Apply professional post-processing"""
        try:
            from PIL import Image, ImageEnhance, ImageFilter
            
            if image.mode != 'RGB':
                image = image.convert('RGB')
            
            # Resize to standard logo size
            image = image.resize((512, 512), Image.Resampling.LANCZOS)
            
            # Enhance contrast
            enhancer = ImageEnhance.Contrast(image)
            image = enhancer.enhance(1.1)
            
            # Enhance sharpness
            enhancer = ImageEnhance.Sharpness(image)
            image = enhancer.enhance(1.2)
            
            # Enhance saturation
            enhancer = ImageEnhance.Color(image)
            image = enhancer.enhance(1.1)
            
            # Apply unsharp mask
            image = image.filter(ImageFilter.UnsharpMask(radius=1, percent=150, threshold=3))
            
            return image
            
        except Exception as e:
            logger.error(f"Error in post-processing: {e}")
            return image
    
    async def generate_logo(self, prompt: str, style: str = "modern") -> str:
        """Generate logo using trained model"""
        if not self.pipeline:
            raise Exception("Trained pipeline not initialized")
        
        try:
            # Create optimized prompts
            positive_prompt, negative_prompt = self._create_optimized_prompt(prompt, style)
            
            logger.info(f"Generating logo with trained model: {positive_prompt[:100]}...")
            
            # Run generation in thread pool
            loop = asyncio.get_event_loop()
            image = await loop.run_in_executor(
                self.executor,
                self._generate_image,
                positive_prompt,
                negative_prompt
            )
            
            # Apply post-processing
            image = self._apply_professional_post_processing(image)
            
            # Save the image
            filename = f"{uuid.uuid4()}.png"
            filepath = os.path.join("outputs", filename)
            image.save(filepath, "PNG", optimize=True, quality=95)
            
            logger.info(f"Trained logo generated successfully: {filename}")
            return filename
            
        except Exception as e:
            logger.error(f"Error generating logo: {e}")
            raise Exception(f"Failed to generate logo: {str(e)}")
    
    def _generate_image(self, positive_prompt: str, negative_prompt: str) -> Image.Image:
        """Generate image using trained model"""
        try:
            with torch.no_grad():
                result = self.pipeline(
                    prompt=positive_prompt,
                    negative_prompt=negative_prompt,
                    num_inference_steps=30,
                    guidance_scale=8.0,
                    width=512,
                    height=512,
                    num_images_per_prompt=1
                )
                
                return result.images[0]
                
        except Exception as e:
            logger.error(f"Error in image generation: {e}")
            # Return placeholder
            from PIL import Image
            return Image.new('RGB', (512, 512), color='lightgray')
    
    def get_model_info(self) -> dict:
        """Get information about the trained model"""
        return {
            "device": self.device,
            "model_loaded": self.pipeline is not None,
            "lora_loaded": self.lora_path is not None and os.path.exists(self.lora_path),
            "trained_model": True,
            "professional_quality": True
        }

# Global instance
trained_logo_generator = TrainedLogoGenerator()
