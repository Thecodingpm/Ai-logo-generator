#!/usr/bin/env python3
"""
Test script to debug logo generation issues
"""
import asyncio
import logging
from advanced_logo_generator import advanced_logo_generator

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

async def test_logo_generation():
    """Test logo generation with various prompts"""
    
    print("🔍 Testing Logo Generation")
    print("=" * 50)
    
    # Check if pipeline is loaded
    model_info = advanced_logo_generator.get_model_info()
    print(f"Model loaded: {model_info['model_loaded']}")
    print(f"Device: {model_info['device']}")
    
    if not model_info['model_loaded']:
        print("❌ Model not loaded! Check the logs above for errors.")
        return
    
    # Test prompts
    test_prompts = [
        "tech startup logo with blue gradient",
        "restaurant logo with red and yellow colors",
        "modern minimalist logo with green",
        "creative agency logo with purple",
        "simple geometric logo with orange"
    ]
    
    for i, prompt in enumerate(test_prompts, 1):
        print(f"\n🎨 Test {i}: {prompt}")
        print("-" * 30)
        
        try:
            filename = await advanced_logo_generator.generate_logo(prompt, "modern")
            print(f"✅ Generated: {filename}")
        except Exception as e:
            print(f"❌ Error: {e}")
            import traceback
            print(f"Traceback: {traceback.format_exc()}")

if __name__ == "__main__":
    asyncio.run(test_logo_generation())
