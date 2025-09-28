#!/usr/bin/env python3
"""
LoRA Training Script for Logo Generation
"""
import torch
import torch.nn.functional as F
from diffusers import StableDiffusionPipeline, DDPMScheduler
from peft import LoraConfig, get_peft_model, TaskType
import os
import json
from PIL import Image
import numpy as np
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class LogoDataset(Dataset):
    def __init__(self, data_dir, tokenizer, size=512):
        self.data_dir = data_dir
        self.tokenizer = tokenizer
        self.size = size
        self.samples = self._load_samples()
    
    def _load_samples(self):
        """Load training samples from directory"""
        samples = []
        
        # Look for metadata.json file
        metadata_path = os.path.join(self.data_dir, "metadata.json")
        if os.path.exists(metadata_path):
            with open(metadata_path, 'r') as f:
                data = json.load(f)
                for item in data:
                    if 'file_name' in item and 'text' in item:
                        samples.append({
                            'image_path': os.path.join(self.data_dir, item['file_name']),
                            'caption': item['text']
                        })
        else:
            # Auto-generate from directory structure
            for filename in os.listdir(self.data_dir):
                if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                    # Generate caption from filename
                    caption = self._generate_caption_from_filename(filename)
                    samples.append({
                        'image_path': os.path.join(self.data_dir, filename),
                        'caption': caption
                    })
        
        logger.info(f"Loaded {len(samples)} training samples")
        return samples
    
    def _generate_caption_from_filename(self, filename):
        """Generate caption from filename"""
        # Remove extension and convert to readable format
        name = os.path.splitext(filename)[0]
        # Convert underscores to spaces and capitalize
        caption = name.replace('_', ' ').replace('-', ' ').title()
        return f"logo design, {caption}, minimalist, clean, professional, vector style"
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        sample = self.samples[idx]
        
        # Load and preprocess image
        image = Image.open(sample['image_path']).convert('RGB')
        image = image.resize((self.size, self.size), Image.Resampling.LANCZOS)
        image = np.array(image).astype(np.float32) / 255.0
        image = (image - 0.5) / 0.5  # Normalize to [-1, 1]
        image = torch.from_numpy(image).permute(2, 0, 1)
        
        # Tokenize caption
        caption = sample['caption']
        text_inputs = self.tokenizer(
            caption,
            padding="max_length",
            max_length=77,
            truncation=True,
            return_tensors="pt"
        )
        
        return {
            'pixel_values': image,
            'input_ids': text_inputs.input_ids.squeeze(),
            'attention_mask': text_inputs.attention_mask.squeeze()
        }

class LogoLoRATrainer:
    def __init__(self, model_id="runwayml/stable-diffusion-v1-5", device="mps"):
        self.device = device
        self.model_id = model_id
        self.pipeline = None
        self.unet = None
        self.text_encoder = None
        self.vae = None
        self.tokenizer = None
        self.scheduler = None
        
    def setup_model(self):
        """Setup the model for training"""
        logger.info("Setting up model for LoRA training...")
        
        # Load pipeline
        self.pipeline = StableDiffusionPipeline.from_pretrained(
            self.model_id,
            torch_dtype=torch.float16 if self.device != "cpu" else torch.float32,
            safety_checker=None,
            requires_safety_checker=False
        )
        
        # Extract components
        self.unet = self.pipeline.unet
        self.text_encoder = self.pipeline.text_encoder
        self.vae = self.pipeline.vae
        self.tokenizer = self.pipeline.tokenizer
        self.scheduler = DDPMScheduler.from_pretrained(self.model_id, subfolder="scheduler")
        
        # Move to device
        self.unet = self.unet.to(self.device)
        self.text_encoder = self.text_encoder.to(self.device)
        self.vae = self.vae.to(self.device)
        
        # Freeze base model
        self.unet.requires_grad_(False)
        self.text_encoder.requires_grad_(False)
        self.vae.requires_grad_(False)
        
        logger.info("Model setup complete")
    
    def setup_lora(self, rank=16, alpha=32, target_modules=["to_k", "to_q", "to_v", "to_out.0"]):
        """Setup LoRA configuration"""
        logger.info("Setting up LoRA configuration...")
        
        lora_config = LoraConfig(
            r=rank,
            lora_alpha=alpha,
            target_modules=target_modules,
            lora_dropout=0.1,
            bias="none",
            task_type=TaskType.DIFFUSION
        )
        
        # Apply LoRA to UNet
        self.unet = get_peft_model(self.unet, lora_config)
        self.unet.print_trainable_parameters()
        
        logger.info("LoRA setup complete")
    
    def train(self, data_dir, output_dir, num_epochs=10, batch_size=1, learning_rate=1e-4):
        """Train the LoRA model"""
        logger.info("Starting LoRA training...")
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Setup dataset
        dataset = LogoDataset(data_dir, self.tokenizer)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        
        # Setup optimizer
        optimizer = torch.optim.AdamW(self.unet.parameters(), lr=learning_rate)
        
        # Training loop
        self.unet.train()
        global_step = 0
        
        for epoch in range(num_epochs):
            logger.info(f"Starting epoch {epoch + 1}/{num_epochs}")
            
            for batch in tqdm(dataloader, desc=f"Epoch {epoch + 1}"):
                # Move batch to device
                pixel_values = batch['pixel_values'].to(self.device)
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                
                # Encode text
                with torch.no_grad():
                    text_embeddings = self.text_encoder(input_ids, attention_mask)[0]
                
                # Encode images to latents
                with torch.no_grad():
                    latents = self.vae.encode(pixel_values).latent_dist.sample()
                    latents = latents * 0.18215
                
                # Sample noise
                noise = torch.randn_like(latents)
                timesteps = torch.randint(0, self.scheduler.config.num_train_timesteps, (latents.shape[0],), device=self.device)
                
                # Add noise to latents
                noisy_latents = self.scheduler.add_noise(latents, noise, timesteps)
                
                # Predict noise
                noise_pred = self.unet(noisy_latents, timesteps, text_embeddings).sample
                
                # Calculate loss
                loss = F.mse_loss(noise_pred, noise)
                
                # Backward pass
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                global_step += 1
                
                if global_step % 10 == 0:
                    logger.info(f"Step {global_step}, Loss: {loss.item():.4f}")
            
            # Save checkpoint
            checkpoint_path = os.path.join(output_dir, f"checkpoint-epoch-{epoch + 1}")
            self.unet.save_pretrained(checkpoint_path)
            logger.info(f"Saved checkpoint: {checkpoint_path}")
        
        # Save final model
        final_path = os.path.join(output_dir, "logo-lora-final")
        self.unet.save_pretrained(final_path)
        logger.info(f"Training complete! Final model saved to: {final_path}")
        
        return final_path

def create_sample_dataset():
    """Create a sample dataset for training"""
    logger.info("Creating sample dataset...")
    
    # Create directories
    os.makedirs("training_data", exist_ok=True)
    
    # Create metadata.json with sample data
    sample_data = [
        {
            "file_name": "tech_logo_1.png",
            "text": "logo design, modern tech company, blue gradient, geometric shapes, minimalist, clean, professional, vector style"
        },
        {
            "file_name": "restaurant_logo_1.png", 
            "text": "logo design, food restaurant, warm colors, culinary, dining, fresh, organic, minimalist, clean, professional, vector style"
        },
        {
            "file_name": "healthcare_logo_1.png",
            "text": "logo design, healthcare medical, green colors, wellness, professional, trustworthy, clean, minimalist, vector style"
        }
    ]
    
    with open("training_data/metadata.json", "w") as f:
        json.dump(sample_data, f, indent=2)
    
    logger.info("Sample dataset created in training_data/ directory")
    logger.info("Add your logo images to training_data/ and update metadata.json")

if __name__ == "__main__":
    # Create sample dataset
    create_sample_dataset()
    
    # Initialize trainer
    trainer = LogoLoRATrainer(device="mps")
    
    # Setup model and LoRA
    trainer.setup_model()
    trainer.setup_lora(rank=16, alpha=32)
    
    # Start training
    trainer.train(
        data_dir="training_data",
        output_dir="logo_lora_models",
        num_epochs=5,
        batch_size=1,
        learning_rate=1e-4
    )
