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
import sqlite3
import hashlib
import json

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
SECRET_KEY = "your-secret-key-change-in-production"
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 30

# Initialize SQLite database
def init_db():
    conn = sqlite3.connect('logo_maker.db')
    cursor = conn.cursor()
    
    # Create users table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            email TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    
    # Create logos table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS logos (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            prompt TEXT NOT NULL,
            image_url TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users (id)
        )
    ''')
    
    conn.commit()
    conn.close()

# Initialize database on startup
init_db()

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

# Helper functions
def get_password_hash(password: str) -> str:
    return hashlib.sha256(password.encode()).hexdigest()

def verify_password(plain_password: str, hashed_password: str) -> bool:
    return get_password_hash(plain_password) == hashed_password

def create_access_token(data: dict, expires_delta: Optional[timedelta] = None):
    to_encode = data.copy()
    if expires_delta:
        expire = datetime.utcnow() + expires_delta
    else:
        expire = datetime.utcnow() + timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    
    to_encode.update({"exp": expire})
    encoded_jwt = jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)
    return encoded_jwt

def decode_access_token(token: str) -> str:
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        email: str = payload.get("sub")
        if email is None:
            raise ValueError("Invalid token")
        return email
    except jwt.PyJWTError:
        raise ValueError("Invalid token")

def get_db():
    conn = sqlite3.connect('logo_maker.db')
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()

# Health check endpoint
@app.get("/health")
async def health_check():
    return {"status": "ok"}

# Authentication endpoints
@app.post("/auth/signup", response_model=TokenResponse)
async def signup(user_data: UserSignup, db=Depends(get_db)):
    # Check if user already exists
    cursor = db.cursor()
    cursor.execute("SELECT id FROM users WHERE email = ?", (user_data.email,))
    existing_user = cursor.fetchone()
    
    if existing_user:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Email already registered"
        )
    
    # Create new user
    hashed_password = get_password_hash(user_data.password)
    cursor.execute(
        "INSERT INTO users (email, password_hash) VALUES (?, ?)",
        (user_data.email, hashed_password)
    )
    db.commit()
    
    # Get user ID
    user_id = cursor.lastrowid
    
    # Generate JWT token
    access_token = create_access_token(data={"sub": user_data.email})
    
    return TokenResponse(access_token=access_token, token_type="bearer")

@app.post("/auth/login", response_model=TokenResponse)
async def login(user_data: UserLogin, db=Depends(get_db)):
    # Verify user credentials
    cursor = db.cursor()
    cursor.execute("SELECT id, password_hash FROM users WHERE email = ?", (user_data.email,))
    user = cursor.fetchone()
    
    if not user or not verify_password(user_data.password, user[1]):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect email or password"
        )
    
    # Generate JWT token
    access_token = create_access_token(data={"sub": user_data.email})
    
    return TokenResponse(access_token=access_token, token_type="bearer")

# Protected route to get current user
@app.get("/auth/me")
async def get_current_user(credentials: HTTPAuthorizationCredentials = Depends(security), db=Depends(get_db)):
    token = credentials.credentials
    email = decode_access_token(token)
    cursor = db.cursor()
    cursor.execute("SELECT id, email, created_at FROM users WHERE email = ?", (email,))
    user = cursor.fetchone()
    
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid token"
        )
    
    return {"id": user[0], "email": user[1], "created_at": user[2]}

# Logo generation endpoint (simplified - returns placeholder)
@app.post("/generate")
async def generate_logo(
    logo_data: LogoGenerate,
    credentials: HTTPAuthorizationCredentials = Depends(security),
    db=Depends(get_db)
):
    # Verify user
    token = credentials.credentials
    email = decode_access_token(token)
    cursor = db.cursor()
    cursor.execute("SELECT id FROM users WHERE email = ?", (email,))
    user = cursor.fetchone()
    
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid token"
        )
    
    try:
        # For now, create a placeholder image URL
        # In a real implementation, this would generate an actual logo
        import uuid
        image_filename = f"{uuid.uuid4()}.png"
        image_url = f"http://localhost:8000/outputs/{image_filename}"
        
        # Create a simple placeholder image
        from PIL import Image
        img = Image.new('RGB', (512, 512), color='lightblue')
        img.save(f"outputs/{image_filename}")
        
        # Save to database
        cursor.execute(
            "INSERT INTO logos (user_id, prompt, image_url) VALUES (?, ?, ?)",
            (user[0], logo_data.prompt, image_url)
        )
        db.commit()
        
        logo_id = cursor.lastrowid
        
        return {"image_url": image_url, "id": logo_id}
        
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
    email = decode_access_token(token)
    cursor = db.cursor()
    cursor.execute("SELECT id FROM users WHERE email = ?", (email,))
    user = cursor.fetchone()
    
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid token"
        )
    
    # Get user's logos
    cursor.execute(
        "SELECT id, prompt, image_url, created_at FROM logos WHERE user_id = ? ORDER BY created_at DESC",
        (user[0],)
    )
    logos = cursor.fetchall()
    
    return [
        {
            "id": logo[0],
            "prompt": logo[1],
            "image_url": logo[2],
            "created_at": logo[3]
        }
        for logo in logos
    ]

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
