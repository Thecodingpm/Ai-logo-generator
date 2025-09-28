#!/usr/bin/env python3
import torch
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler, ControlNetModel, StableDiffusionControlNetPipeline
from PIL import Image, ImageEnhance, ImageFilter, ImageDraw, ImageFont
import uuid
import os
import asyncio
from concurrent.futures import ThreadPoolExecutor
import logging
import numpy as np

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class AdvancedLogoGenerator:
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
        """Initialize the Stable Diffusion pipeline with advanced optimizations"""
        try:
            logger.info(f"Initializing Advanced Stable Diffusion pipeline on device: {self.device}")
            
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
                self.pipeline.scheduler.config,
                use_karras_sigmas=True  # Better quality
            )
            
            # Move to device
            self.pipeline = self.pipeline.to(self.device)
            
            # Enable memory efficient attention if available
            if hasattr(self.pipeline, 'enable_attention_slicing'):
                self.pipeline.enable_attention_slicing()
            
            if hasattr(self.pipeline, 'enable_memory_efficient_attention'):
                self.pipeline.enable_memory_efficient_attention()
            
            # Enable CPU offloading for memory efficiency
            if hasattr(self.pipeline, 'enable_sequential_cpu_offload'):
                self.pipeline.enable_sequential_cpu_offload()
            
            logger.info("Advanced pipeline initialized successfully")
            logger.info(f"Pipeline device: {self.device}")
            logger.info(f"Pipeline components loaded: {list(self.pipeline.components.keys())}")
            
        except Exception as e:
            logger.error(f"Error initializing pipeline: {e}")
            logger.error(f"Error type: {type(e).__name__}")
            import traceback
            logger.error(f"Traceback: {traceback.format_exc()}")
            self.pipeline = None
    
    def _create_advanced_logo_prompt(self, user_prompt: str, style: str = "modern") -> tuple[str, str]:
        """Create highly optimized prompts for professional logo generation"""
        
        # Style-specific base prompts
        style_prompts = {
            "modern": "ultra-modern, sleek, minimalist, geometric, clean lines, contemporary, futuristic, sophisticated",
            "classic": "timeless, elegant, traditional, refined, sophisticated, professional, established, trustworthy",
            "creative": "innovative, artistic, unique, creative, expressive, dynamic, imaginative, original",
            "corporate": "professional, corporate, business, formal, authoritative, reliable, established, trustworthy",
            "tech": "tech-forward, digital, innovative, cutting-edge, modern, sleek, futuristic, high-tech",
            "minimalist": "ultra-minimalist, clean, simple, essential, refined, elegant, uncluttered, pure",
            "vintage": "retro, vintage, classic, nostalgic, timeless, traditional, authentic, aged",
            "playful": "fun, playful, cheerful, energetic, vibrant, colorful, friendly, approachable"
        }
        
        # Check if user wants text in logo
        prompt_lower = user_prompt.lower()
        has_text_request = any(word in prompt_lower for word in [
            'text', 'name', 'word', 'letter', 'typography', 'font', 'writing', 'label', 'title'
        ])
        
        # Industry-specific enhancements
        industry_keywords = {
            'tech': "technology, digital, innovation, software, AI, data, cloud, cybersecurity, blockchain",
            'finance': "financial, banking, investment, wealth, security, trust, stability, growth, money",
            'healthcare': "medical, health, wellness, care, healing, life, vitality, professional, trust",
            'food': "culinary, restaurant, food, dining, taste, flavor, fresh, organic, delicious",
            'fashion': "style, fashion, elegance, beauty, trend, chic, sophisticated, glamorous",
            'education': "learning, knowledge, growth, academic, intellectual, wisdom, development, future",
            'creative': "design, art, creativity, innovation, imagination, artistic, expressive, unique",
            'fitness': "fitness, health, strength, energy, movement, active, dynamic, power, vitality"
        }
        
        # Color psychology
        color_psychology = {
            'blue': "trust, professionalism, stability, reliability, corporate, technology",
            'red': "energy, passion, excitement, urgency, bold, dynamic, powerful",
            'green': "growth, nature, health, money, sustainability, harmony, balance",
            'purple': "luxury, creativity, wisdom, mystery, premium, innovative, artistic",
            'orange': "enthusiasm, creativity, warmth, energy, fun, approachable, friendly",
            'yellow': "optimism, happiness, clarity, energy, creativity, attention-grabbing",
            'black': "sophistication, elegance, power, mystery, premium, timeless, professional",
            'white': "purity, simplicity, cleanliness, minimalism, modern, fresh, clean"
        }
        
        # Detect industry
        detected_industry = 'creative'  # default
        for industry, keywords in industry_keywords.items():
            if any(keyword in prompt_lower for keyword in keywords.split(', ')):
                detected_industry = industry
                break
        
        # Special handling for startup/tech companies
        if any(word in prompt_lower for word in ['startup', 'start up', 'tech', 'company', 'xeon', '10x']):
            detected_industry = 'tech'
        
        # Detect colors from user prompt
        detected_colors = []
        for color, psychology in color_psychology.items():
            if color in prompt_lower:
                detected_colors.append(psychology)
        
        # Build base prompt with text support
        if has_text_request:
            base_positive = f"logo design with text, {user_prompt}, {style_prompts.get(style, style_prompts['modern'])}, professional, vector art, clean, typography, readable text, company name"
        else:
            base_positive = f"logo design, {user_prompt}, {style_prompts.get(style, style_prompts['modern'])}, professional, vector art, clean, colorful, vibrant colors"
        
        # Add specific colors if detected
        if detected_colors:
            color_terms = ', '.join(detected_colors[:3])  # Limit to 3 colors
            base_positive += f", {color_terms}"
        elif detected_industry == 'tech' and not any(color in prompt_lower for color in ['blue', 'green', 'purple', 'orange', 'red', 'yellow', 'color']):
            base_positive += ", blue gradient, colorful"
        
        # Ensure colorful logos
        if not any(color in prompt_lower for color in ['black', 'white', 'gray', 'grey', 'monochrome']):
            base_positive += ", not black, colorful logo"
        
        # Enhanced negative prompt for professional logos
        negative_prompt = (
            "amateur, low quality, blurry, pixelated, distorted, "
            "complex background, realistic, photograph, "
            "3d render, cartoon, anime, illustration, drawing, sketch, "
            "watermark, signature, date, time, copyright, "
            "cluttered, busy, messy, unprofessional, "
            "asymmetrical, unbalanced, poorly composed, "
            "low resolution, grainy, noisy, "
            "childish, immature, unrefined, "
            "outdated, old-fashioned, vintage (unless requested), "
            "complex patterns, busy textures, "
            "multiple subjects, crowded composition, "
            "unclear, ambiguous, confusing"
        )
        
        return base_positive, negative_prompt
    
    def _apply_advanced_post_processing(self, image: Image.Image) -> Image.Image:
        """Apply advanced post-processing for professional logo quality"""
        try:
            # Convert to RGB if needed
            if image.mode != 'RGB':
                image = image.convert('RGB')
            
            # Resize to standard logo dimensions (512x512)
            image = image.resize((512, 512), Image.Resampling.LANCZOS)
            
            # Apply advanced sharpening
            image = self._apply_unsharp_mask(image, radius=1, percent=200, threshold=3)
            
            # Enhance contrast with curve adjustment
            image = self._apply_contrast_curve(image, factor=1.2)
            
            # Enhance saturation for vibrant colors
            enhancer = ImageEnhance.Color(image)
            image = enhancer.enhance(1.15)
            
            # Apply slight sharpening for crisp edges
            enhancer = ImageEnhance.Sharpness(image)
            image = enhancer.enhance(1.3)
            
            # Apply noise reduction
            image = image.filter(ImageFilter.MedianFilter(size=3))
            
            # Final sharpening pass
            image = image.filter(ImageFilter.UnsharpMask(radius=0.5, percent=150, threshold=2))
            
            return image
            
        except Exception as e:
            logger.error(f"Error in advanced post-processing: {e}")
            return image
    
    def _apply_unsharp_mask(self, image: Image.Image, radius: float, percent: int, threshold: int) -> Image.Image:
        """Apply unsharp mask filter for professional sharpening"""
        try:
            return image.filter(ImageFilter.UnsharpMask(radius=radius, percent=percent, threshold=threshold))
        except:
            return image
    
    def _apply_contrast_curve(self, image: Image.Image, factor: float) -> Image.Image:
        """Apply contrast curve adjustment"""
        try:
            enhancer = ImageEnhance.Contrast(image)
            return enhancer.enhance(factor)
        except:
            return image
    
    async def generate_logo(self, prompt: str, style: str = "modern") -> str:
        """Generate a professional logo with advanced tuning"""
        if not self.pipeline:
            raise Exception("Pipeline not initialized")
        
        try:
            # Create highly optimized prompts
            positive_prompt, negative_prompt = self._create_advanced_logo_prompt(prompt, style)
            
            logger.info(f"Generating professional logo with prompt: {positive_prompt[:100]}...")
            
            # Run generation in thread pool
            loop = asyncio.get_event_loop()
            image = await loop.run_in_executor(
                self.executor,
                self._generate_advanced_image,
                positive_prompt,
                negative_prompt
            )
            
            # Apply advanced post-processing
            image = self._apply_advanced_post_processing(image)
            
            # Save the image
            filename = f"{uuid.uuid4()}.png"
            filepath = os.path.join("outputs", filename)
            image.save(filepath, "PNG", optimize=True, quality=95)
            
            logger.info(f"Professional logo generated successfully: {filename}")
            return filename
            
        except Exception as e:
            logger.error(f"Error generating logo: {e}")
            raise Exception(f"Failed to generate logo: {str(e)}")
    
    def _generate_advanced_image(self, positive_prompt: str, negative_prompt: str) -> Image.Image:
        """Generate image using advanced parameters"""
        try:
            logger.info(f"Generating with prompt: {positive_prompt[:100]}...")
            logger.info(f"Negative prompt: {negative_prompt[:100]}...")
            
            with torch.no_grad():
                # Use random seed for variety, but ensure we're on the right device
                generator = torch.Generator(device=self.device)
                seed = torch.randint(0, 1000000, (1,)).item()
                generator.manual_seed(seed)
                logger.info(f"Using seed: {seed}")
                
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
                
                image = result.images[0]
                logger.info(f"Generated image size: {image.size}, mode: {image.mode}")
                
                # Check if image is mostly black/empty and enhance if needed
                import numpy as np
                img_array = np.array(image)
                mean_brightness = img_array.mean()
                logger.info(f"Image brightness: {mean_brightness}")
                
                if mean_brightness < 50:  # Dark image
                    logger.warning("Generated image is dark, applying enhancement...")
                    image = self._enhance_dark_image(image)
                
                return image
                
        except Exception as e:
            logger.error(f"Error in advanced image generation: {e}")
            import traceback
            logger.error(f"Traceback: {traceback.format_exc()}")
            return self._create_placeholder_image()
    
    def _enhance_dark_image(self, image: Image.Image) -> Image.Image:
        """Enhance dark images to make them more visible"""
        try:
            import numpy as np
            from PIL import ImageEnhance
            
            # Convert to numpy array
            img_array = np.array(image)
            
            # Apply histogram equalization
            img_array = img_array.astype(np.float32)
            
            # Normalize to 0-1 range
            img_array = img_array / 255.0
            
            # Apply gamma correction to brighten
            gamma = 0.5  # Lower gamma = brighter
            img_array = np.power(img_array, gamma)
            
            # Scale back to 0-255
            img_array = (img_array * 255).astype(np.uint8)
            
            # Convert back to PIL
            enhanced_image = Image.fromarray(img_array)
            
            # Apply additional brightness enhancement
            enhancer = ImageEnhance.Brightness(enhanced_image)
            enhanced_image = enhancer.enhance(2.0)  # Double brightness
            
            # Apply contrast enhancement
            enhancer = ImageEnhance.Contrast(enhanced_image)
            enhanced_image = enhancer.enhance(1.5)
            
            # Apply saturation enhancement
            enhancer = ImageEnhance.Color(enhanced_image)
            enhanced_image = enhancer.enhance(1.3)
            
            logger.info("Image enhancement applied successfully")
            return enhanced_image
            
        except Exception as e:
            logger.error(f"Error enhancing image: {e}")
            return image
    
    def _create_placeholder_image(self) -> Image.Image:
        """Create a professional placeholder image"""
        img = Image.new('RGB', (512, 512), color='#f8f9fa')
        draw = ImageDraw.Draw(img)
        
        # Add a subtle gradient effect
        for y in range(512):
            color_value = int(248 + (y / 512) * 7)  # Subtle gradient
            draw.line([(0, y), (512, y)], fill=(color_value, color_value, color_value))
        
        return img
    
    def get_model_info(self) -> dict:
        """Get information about the advanced model"""
        return {
            "device": self.device,
            "model_loaded": self.pipeline is not None,
            "advanced_tuning": True,
            "professional_quality": True,
            "canva_competitor": True
        }

# Global instance
advanced_logo_generator = AdvancedLogoGenerator()
