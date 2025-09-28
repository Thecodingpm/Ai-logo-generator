#!/usr/bin/env python3
"""
Test script to generate various types of logos using the AI Logo Maker
"""
import requests
import json
import time

# Test prompts for different logo types
test_prompts = [
    "A modern tech company logo with blue gradient",
    "Minimalist food restaurant logo with warm colors",
    "Professional healthcare logo with green elements",
    "Creative design agency logo with artistic flair",
    "Financial services logo with gold and blue",
    "Educational institution logo with academic feel",
    "Fitness and wellness logo with energetic design",
    "Eco-friendly company logo with nature elements"
]

def test_logo_generation():
    """Test logo generation with various prompts"""
    base_url = "http://localhost:8000"
    
    print("🤖 Testing AI Logo Maker with various prompts...")
    print("=" * 60)
    
    for i, prompt in enumerate(test_prompts, 1):
        print(f"\n{i}. Testing: '{prompt}'")
        
        try:
            # Generate logo
            response = requests.post(
                f"{base_url}/generate",
                json={"prompt": prompt},
                timeout=60  # 60 second timeout for generation
            )
            
            if response.status_code == 200:
                data = response.json()
                if data.get("success"):
                    print(f"   ✅ Success! Generated: {data['filename']}")
                    print(f"   🔗 URL: {data['image_url']}")
                else:
                    print(f"   ❌ Failed: {data.get('error', 'Unknown error')}")
            else:
                print(f"   ❌ HTTP Error: {response.status_code}")
                
        except requests.exceptions.Timeout:
            print("   ⏰ Timeout - generation took too long")
        except requests.exceptions.RequestException as e:
            print(f"   ❌ Request Error: {e}")
        
        # Small delay between requests
        time.sleep(2)
    
    print("\n" + "=" * 60)
    print("🎉 Logo generation test completed!")

if __name__ == "__main__":
    test_logo_generation()
