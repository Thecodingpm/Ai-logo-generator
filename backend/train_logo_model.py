#!/usr/bin/env python3
"""
Easy Logo Model Training Script
"""
import os
import json
from logo_trainer import LogoLoRATrainer, create_sample_dataset

def main():
    print("🎯 Logo Model Training Setup")
    print("=" * 50)
    
    # Step 1: Create sample dataset
    print("\n1. Creating sample dataset...")
    create_sample_dataset()
    
    # Step 2: Check if user has their own data
    print("\n2. Dataset Setup:")
    print("   📁 Sample dataset created in 'training_data/' directory")
    print("   📝 Edit 'training_data/metadata.json' to add your logo descriptions")
    print("   🖼️  Add your logo images to 'training_data/' directory")
    print("   📋 Format: PNG/JPG images with matching descriptions in metadata.json")
    
    # Ask user if they want to proceed
    response = input("\n   Do you want to start training with sample data? (y/n): ").lower()
    
    if response == 'y':
        print("\n3. Starting LoRA training...")
        print("   ⏱️  This will take 2-4 hours on your Mac")
        print("   💾 Training will save checkpoints every epoch")
        print("   📊 Loss will be logged during training")
        
        # Initialize trainer
        trainer = LogoLoRATrainer(device="mps")
        
        # Setup model and LoRA
        print("\n   🔧 Setting up model...")
        trainer.setup_model()
        trainer.setup_lora(rank=16, alpha=32)
        
        # Start training
        print("\n   🚀 Starting training...")
        final_path = trainer.train(
            data_dir="training_data",
            output_dir="logo_lora_models",
            num_epochs=5,
            batch_size=1,
            learning_rate=1e-4
        )
        
        print(f"\n✅ Training complete!")
        print(f"📁 Trained model saved to: {final_path}")
        print(f"🔧 To use trained model, update your server to use 'trained_logo_generator.py'")
        
    else:
        print("\n📝 To train with your own data:")
        print("   1. Add your logo images to 'training_data/' directory")
        print("   2. Update 'training_data/metadata.json' with descriptions")
        print("   3. Run this script again")
        print("\n💡 Example metadata.json format:")
        print(json.dumps([
            {
                "file_name": "my_logo_1.png",
                "text": "logo design, modern tech company, blue gradient, geometric shapes, minimalist, clean, professional, vector style"
            }
        ], indent=2))

if __name__ == "__main__":
    main()
