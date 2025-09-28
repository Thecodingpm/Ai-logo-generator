# Cloud AI Setup Guide

## Option 1: Replicate (Recommended)

1. **Sign up**: https://replicate.com
2. **Get API key**: https://replicate.com/account/api-tokens
3. **Set environment variable**:
   ```bash
   export REPLICATE_API_TOKEN="your_token_here"
   ```

## Option 2: OpenAI DALL-E

1. **Sign up**: https://platform.openai.com
2. **Get API key**: https://platform.openai.com/api-keys
3. **Set environment variable**:
   ```bash
   export OPENAI_API_KEY="your_key_here"
   ```

## Option 3: Hugging Face

1. **Sign up**: https://huggingface.co
2. **Get API key**: https://huggingface.co/settings/tokens
3. **Set environment variable**:
   ```bash
   export HUGGINGFACE_API_KEY="your_key_here"
   ```

## Usage

```python
# In your server code
from cloud_ai_generator import CloudAILogoGenerator

# Use Replicate
generator = CloudAILogoGenerator("replicate")

# Use OpenAI
generator = CloudAILogoGenerator("openai")

# Use Hugging Face
generator = CloudAILogoGenerator("huggingface")
```

## Benefits of Cloud Services

✅ **No local GPU required**
✅ **Faster generation** (10-30 seconds)
✅ **Always up-to-date models**
✅ **Scalable** (handle many users)
✅ **No maintenance** required
✅ **Professional quality** results

## Cost Comparison

| Service | Cost per Logo | Speed | Quality |
|---------|---------------|-------|---------|
| Replicate | $0.01-0.05 | 10-30s | High |
| OpenAI | $0.08-0.12 | 10-20s | Very High |
| Hugging Face | Free-$0.01 | 30-60s | High |
| Local (Your Mac) | Free | 60-120s | High |
