import torch
from diffusers import StableDiffusionPipeline
import uuid
from PIL import Image
import os
import asyncio
from concurrent.futures import ThreadPoolExecutor

class LogoGenerator:
    def __init__(self):
        self.pipeline = None
        self.executor = ThreadPoolExecutor(max_workers=1)
        self._initialize_pipeline()
    
    def _initialize_pipeline(self):
        """Initialize the Stable Diffusion pipeline"""
        try:
            # Use MPS for Mac M1/M2, fallback to CPU if not available
            if torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
            
            print(f"Initializing Stable Diffusion pipeline on device: {device}")
            
            # Load the pipeline
            self.pipeline = StableDiffusionPipeline.from_pretrained(
                "stabilityai/stable-diffusion-2-1",
                torch_dtype=torch.float16 if device != "cpu" else torch.float32,
                safety_checker=None,
                requires_safety_checker=False
            )
            
            self.pipeline = self.pipeline.to(device)
            print("Pipeline initialized successfully")
            
        except Exception as e:
            print(f"Error initializing pipeline: {e}")
            # Fallback to a simpler setup
            self.pipeline = None
    
    async def generate_logo(self, prompt: str) -> str:
        """Generate a logo based on the given prompt"""
        if not self.pipeline:
            raise Exception("Pipeline not initialized")
        
        # Enhance prompt for better logo generation
        enhanced_prompt = f"logo design, {prompt}, minimalist, clean, professional, vector style, simple, modern"
        negative_prompt = "text, words, letters, complex, detailed background, realistic, photograph"
        
        # Run the generation in a thread pool to avoid blocking
        loop = asyncio.get_event_loop()
        image = await loop.run_in_executor(
            self.executor,
            self._generate_image,
            enhanced_prompt,
            negative_prompt
        )
        
        # Save the image
        filename = f"{uuid.uuid4()}.png"
        filepath = os.path.join("outputs", filename)
        image.save(filepath, "PNG")
        
        return filename
    
    def _generate_image(self, prompt: str, negative_prompt: str) -> Image.Image:
        """Generate image using the pipeline (runs in thread pool)"""
        try:
            with torch.no_grad():
                result = self.pipeline(
                    prompt=prompt,
                    negative_prompt=negative_prompt,
                    num_inference_steps=20,  # Reduced for faster generation
                    guidance_scale=7.5,
                    width=512,
                    height=512
                )
                
                return result.images[0]
                
        except Exception as e:
            print(f"Error generating image: {e}")
            # Return a placeholder image if generation fails
            return self._create_placeholder_image()
    
    def _create_placeholder_image(self) -> Image.Image:
        """Create a placeholder image when generation fails"""
        # Create a simple placeholder image
        img = Image.new('RGB', (512, 512), color='lightgray')
        return img
