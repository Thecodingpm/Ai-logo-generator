#!/usr/bin/env python3
"""
Test the working logo generator
"""
import asyncio
import logging
from working_logo_generator import working_logo_generator

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

async def test_working_generator():
    """Test the working logo generator"""
    
    print("🔧 Testing Working Logo Generator")
    print("=" * 50)
    
    # Check if pipeline is loaded
    model_info = working_logo_generator.get_model_info()
    print(f"Model loaded: {model_info['model_loaded']}")
    print(f"Device: {model_info['device']}")
    
    if not model_info['model_loaded']:
        print("❌ Model not loaded! Check the logs above for errors.")
        return
    
    # Test prompts
    test_prompts = [
        "tech startup logo with blue gradient",
        "restaurant logo with red and yellow colors",
        "modern minimalist logo with green"
    ]
    
    for i, prompt in enumerate(test_prompts, 1):
        print(f"\n🎨 Test {i}: {prompt}")
        print("-" * 30)
        
        try:
            filename = await working_logo_generator.generate_logo(prompt)
            print(f"✅ Generated: {filename}")
        except Exception as e:
            print(f"❌ Error: {e}")

if __name__ == "__main__":
    asyncio.run(test_working_generator())
