from fastapi import FastAPI, Depends, HTTPException, status
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import os
import jwt
from datetime import datetime, timedelta
from pydantic import BaseModel
from typing import Optional
import uvicorn

from auth import AuthHandler
from models import User, Logo, get_db
from logo_generator import LogoGenerator

# Initialize FastAPI app
app = FastAPI(title="AI Logo Maker API", version="1.0.0")

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],  # Frontend URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files for serving generated logos
os.makedirs("outputs", exist_ok=True)
app.mount("/outputs", StaticFiles(directory="outputs"), name="outputs")

# Security
security = HTTPBearer()
auth_handler = AuthHandler()
logo_generator = LogoGenerator()

# Pydantic models
class UserSignup(BaseModel):
    email: str
    password: str

class UserLogin(BaseModel):
    email: str
    password: str

class LogoGenerate(BaseModel):
    prompt: str

class TokenResponse(BaseModel):
    access_token: str
    token_type: str

# Health check endpoint
@app.get("/health")
async def health_check():
    return {"status": "ok"}

# Authentication endpoints
@app.post("/auth/signup", response_model=TokenResponse)
async def signup(user_data: UserSignup, db=Depends(get_db)):
    # Check if user already exists
    existing_user = db.query(User).filter(User.email == user_data.email).first()
    if existing_user:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Email already registered"
        )
    
    # Create new user
    hashed_password = auth_handler.get_password_hash(user_data.password)
    new_user = User(
        email=user_data.email,
        password_hash=hashed_password
    )
    
    db.add(new_user)
    db.commit()
    db.refresh(new_user)
    
    # Generate JWT token
    access_token = auth_handler.create_access_token(data={"sub": new_user.email})
    
    return TokenResponse(access_token=access_token, token_type="bearer")

@app.post("/auth/login", response_model=TokenResponse)
async def login(user_data: UserLogin, db=Depends(get_db)):
    # Verify user credentials
    user = db.query(User).filter(User.email == user_data.email).first()
    if not user or not auth_handler.verify_password(user_data.password, user.password_hash):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect email or password"
        )
    
    # Generate JWT token
    access_token = auth_handler.create_access_token(data={"sub": user.email})
    
    return TokenResponse(access_token=access_token, token_type="bearer")

# Protected route to get current user
@app.get("/auth/me")
async def get_current_user(credentials: HTTPAuthorizationCredentials = Depends(security), db=Depends(get_db)):
    token = credentials.credentials
    email = auth_handler.decode_access_token(token)
    user = db.query(User).filter(User.email == email).first()
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid token"
        )
    return {"id": user.id, "email": user.email, "created_at": user.created_at}

# Logo generation endpoint
@app.post("/generate")
async def generate_logo(
    logo_data: LogoGenerate,
    credentials: HTTPAuthorizationCredentials = Depends(security),
    db=Depends(get_db)
):
    # Verify user
    token = credentials.credentials
    email = auth_handler.decode_access_token(token)
    user = db.query(User).filter(User.email == email).first()
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid token"
        )
    
    try:
        # Generate logo
        image_filename = await logo_generator.generate_logo(logo_data.prompt)
        image_url = f"http://localhost:8000/outputs/{image_filename}"
        
        # Save to database
        logo_entry = Logo(
            user_id=user.id,
            prompt=logo_data.prompt,
            image_url=image_url
        )
        
        db.add(logo_entry)
        db.commit()
        db.refresh(logo_entry)
        
        return {"image_url": image_url, "id": logo_entry.id}
        
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to generate logo: {str(e)}"
        )

# Get user's logo history
@app.get("/logos")
async def get_user_logos(
    credentials: HTTPAuthorizationCredentials = Depends(security),
    db=Depends(get_db)
):
    # Verify user
    token = credentials.credentials
    email = auth_handler.decode_access_token(token)
    user = db.query(User).filter(User.email == email).first()
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid token"
        )
    
    # Get user's logos
    logos = db.query(Logo).filter(Logo.user_id == user.id).order_by(Logo.created_at.desc()).all()
    
    return [
        {
            "id": logo.id,
            "prompt": logo.prompt,
            "image_url": logo.image_url,
            "created_at": logo.created_at
        }
        for logo in logos
    ]

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
