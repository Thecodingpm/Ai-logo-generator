#!/usr/bin/env python3
"""
Cloud-based AI Logo Generator using external APIs
"""
import requests
import json
import uuid
import os
from datetime import datetime
import logging

logger = logging.getLogger(__name__)

class CloudAILogoGenerator:
    def __init__(self, service="replicate"):
        self.service = service
        self.api_key = os.getenv("REPLICATE_API_TOKEN")  # Set your API key
        
    async def generate_logo(self, prompt: str) -> str:
        """Generate logo using cloud service"""
        try:
            if self.service == "replicate":
                return await self._generate_with_replicate(prompt)
            elif self.service == "openai":
                return await self._generate_with_openai(prompt)
            elif self.service == "huggingface":
                return await self._generate_with_huggingface(prompt)
            else:
                raise Exception(f"Unsupported service: {self.service}")
        except Exception as e:
            logger.error(f"Error generating logo: {e}")
            raise Exception(f"Failed to generate logo: {str(e)}")
    
    async def _generate_with_replicate(self, prompt: str) -> str:
        """Generate using Replicate API (Stable Diffusion)"""
        url = "https://api.replicate.com/v1/predictions"
        
        headers = {
            "Authorization": f"Token {self.api_key}",
            "Content-Type": "application/json"
        }
        
        # Check if user wants text in logo
        prompt_lower = prompt.lower()
        has_text_request = any(word in prompt_lower for word in [
            'text', 'name', 'word', 'letter', 'typography', 'font', 'writing', 'label', 'title'
        ])
        
        # Enhanced prompt for logos
        if has_text_request:
            enhanced_prompt = f"logo design with text, {prompt}, minimalist, clean, professional, vector style, simple, modern, high quality, detailed, commercial use, brand identity, corporate, sleek, geometric, symmetrical, balanced composition, typography, readable text, company name, colorful, vibrant colors, bright"
            negative_prompt = "complex background, realistic, photograph, 3d render, blurry, low quality, distorted, asymmetrical, cluttered, busy, scary, aggressive, cartoon, anime, illustration, drawing, sketch, watermark, signature, date, time, copyright, monochrome, grayscale, all black, dark, gloomy"
        else:
            enhanced_prompt = f"logo design, {prompt}, minimalist, clean, professional, vector style, simple, modern, high quality, detailed, commercial use, brand identity, corporate, sleek, geometric, symmetrical, balanced composition, colorful, vibrant colors, bright"
            negative_prompt = "text, words, letters, complex background, realistic, photograph, 3d render, blurry, low quality, distorted, asymmetrical, cluttered, busy, scary, aggressive, cartoon, anime, illustration, drawing, sketch, watermark, signature, date, time, copyright, monochrome, grayscale, all black, dark, gloomy"
        
        data = {
            "version": "ac732df83cea7fff18b8472768c88ad041fa750ff7682a21affe81863cbe77e4",  # SD 1.5
            "input": {
                "prompt": enhanced_prompt,
                "negative_prompt": negative_prompt,
                "width": 512,
                "height": 512,
                "num_inference_steps": 25,
                "guidance_scale": 7.5,
                "num_outputs": 1
            }
        }
        
        # Start generation
        response = requests.post(url, headers=headers, json=data)
        response.raise_for_status()
        
        prediction = response.json()
        prediction_id = prediction["id"]
        
        # Poll for completion
        while True:
            status_response = requests.get(
                f"https://api.replicate.com/v1/predictions/{prediction_id}",
                headers=headers
            )
            status_response.raise_for_status()
            
            status_data = status_response.json()
            
            if status_data["status"] == "succeeded":
                image_url = status_data["output"][0]
                return await self._download_and_save_image(image_url)
            elif status_data["status"] == "failed":
                raise Exception("Generation failed")
            
            # Wait before polling again
            import asyncio
            await asyncio.sleep(2)
    
    async def _generate_with_openai(self, prompt: str) -> str:
        """Generate using OpenAI DALL-E API"""
        url = "https://api.openai.com/v1/images/generations"
        
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        # Check if user wants text in logo
        prompt_lower = prompt.lower()
        has_text_request = any(word in prompt_lower for word in [
            'text', 'name', 'word', 'letter', 'typography', 'font', 'writing', 'label', 'title'
        ])
        
        if has_text_request:
            enhanced_prompt = f"logo design with text, {prompt}, minimalist, clean, professional, vector style, simple, modern, high quality, detailed, commercial use, brand identity, corporate, sleek, geometric, symmetrical, balanced composition, typography, readable text, company name, colorful, vibrant colors, bright"
        else:
            enhanced_prompt = f"logo design, {prompt}, minimalist, clean, professional, vector style, simple, modern, high quality, detailed, commercial use, brand identity, corporate, sleek, geometric, symmetrical, balanced composition, colorful, vibrant colors, bright"
        
        data = {
            "model": "dall-e-3",
            "prompt": enhanced_prompt,
            "n": 1,
            "size": "1024x1024",
            "quality": "standard"
        }
        
        response = requests.post(url, headers=headers, json=data)
        response.raise_for_status()
        
        result = response.json()
        image_url = result["data"][0]["url"]
        
        return await self._download_and_save_image(image_url)
    
    async def _generate_with_huggingface(self, prompt: str) -> str:
        """Generate using Hugging Face Inference API"""
        url = "https://api-inference.huggingface.co/models/runwayml/stable-diffusion-v1-5"
        
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        # Check if user wants text in logo
        prompt_lower = prompt.lower()
        has_text_request = any(word in prompt_lower for word in [
            'text', 'name', 'word', 'letter', 'typography', 'font', 'writing', 'label', 'title'
        ])
        
        if has_text_request:
            enhanced_prompt = f"logo design with text, {prompt}, minimalist, clean, professional, vector style, simple, modern, high quality, detailed, commercial use, brand identity, corporate, sleek, geometric, symmetrical, balanced composition, typography, readable text, company name, colorful, vibrant colors, bright"
            negative_prompt = "complex background, realistic, photograph, 3d render, blurry, low quality, distorted, asymmetrical, cluttered, busy, scary, aggressive, cartoon, anime, illustration, drawing, sketch, watermark, signature, date, time, copyright, monochrome, grayscale, all black, dark, gloomy"
        else:
            enhanced_prompt = f"logo design, {prompt}, minimalist, clean, professional, vector style, simple, modern, high quality, detailed, commercial use, brand identity, corporate, sleek, geometric, symmetrical, balanced composition, colorful, vibrant colors, bright"
            negative_prompt = "text, words, letters, complex background, realistic, photograph, 3d render, blurry, low quality, distorted, asymmetrical, cluttered, busy, scary, aggressive, cartoon, anime, illustration, drawing, sketch, watermark, signature, date, time, copyright, monochrome, grayscale, all black, dark, gloomy"
        
        data = {
            "inputs": enhanced_prompt,
            "parameters": {
                "negative_prompt": negative_prompt,
                "width": 512,
                "height": 512,
                "num_inference_steps": 25,
                "guidance_scale": 7.5
            }
        }
        
        response = requests.post(url, headers=headers, json=data)
        response.raise_for_status()
        
        # Save the image directly
        filename = f"{uuid.uuid4()}.png"
        filepath = os.path.join("outputs", filename)
        
        with open(filepath, "wb") as f:
            f.write(response.content)
        
        return filename
    
    async def _download_and_save_image(self, image_url: str) -> str:
        """Download image from URL and save locally"""
        response = requests.get(image_url)
        response.raise_for_status()
        
        filename = f"{uuid.uuid4()}.png"
        filepath = os.path.join("outputs", filename)
        
        with open(filepath, "wb") as f:
            f.write(response.content)
        
        return filename
    
    def get_model_info(self) -> dict:
        """Get information about the cloud service"""
        return {
            "service": self.service,
            "api_configured": bool(self.api_key),
            "local_processing": False
        }

# Example usage
if __name__ == "__main__":
    # Set your API key
    os.environ["REPLICATE_API_TOKEN"] = "your_api_key_here"
    
    generator = CloudAILogoGenerator("replicate")
    print(generator.get_model_info())
