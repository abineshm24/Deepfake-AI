"""
Auth Routes - JWT-based signup and login with MongoDB (async via motor).
"""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from jose import jwt
from datetime import datetime, timedelta
import hashlib
import secrets

router = APIRouter(prefix="/api/auth", tags=["auth"])

# ── MongoDB connection (motor async driver) ──────────────────────────────────
from motor.motor_asyncio import AsyncIOMotorClient

MONGO_URI = "mongodb://localhost:27017"
DB_NAME = "deepfake_ai"

_client = None
_db = None


def get_db():
    """Get or create the database connection."""
    global _client, _db
    if _client is None:
        _client = AsyncIOMotorClient(MONGO_URI)
        _db = _client[DB_NAME]
    return _db


# ── JWT config ───────────────────────────────────────────────────────────────
SECRET_KEY = "deepfake-ai-secret-key-change-in-production"
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_HOURS = 24


# ── Helpers ──────────────────────────────────────────────────────────────────
def hash_password(password: str) -> str:
    """SHA-256 hash with random salt."""
    salt = secrets.token_hex(16)
    hashed = hashlib.sha256((salt + password).encode()).hexdigest()
    return f"{salt}:{hashed}"


def verify_password(password: str, stored: str) -> bool:
    """Verify password against stored hash."""
    salt, hashed = stored.split(":")
    return hashlib.sha256((salt + password).encode()).hexdigest() == hashed


def create_token(data: dict) -> str:
    to_encode = data.copy()
    expire = datetime.utcnow() + timedelta(hours=ACCESS_TOKEN_EXPIRE_HOURS)
    to_encode.update({"exp": expire})
    return jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)


# ── Request models ───────────────────────────────────────────────────────────
class SignUpRequest(BaseModel):
    name: str
    email: str
    password: str


class LoginRequest(BaseModel):
    email: str
    password: str


# ── Endpoints ────────────────────────────────────────────────────────────────
@router.post("/signup")
async def signup(req: SignUpRequest):
    db = get_db()
    users = db["users"]

    # Check if email already exists
    existing = await users.find_one({"email": req.email})
    if existing:
        raise HTTPException(status_code=400, detail="Email already registered")

    hashed = hash_password(req.password)
    user_doc = {
        "name": req.name,
        "email": req.email,
        "password": hashed,
        "created_at": datetime.utcnow().isoformat(),
    }
    await users.insert_one(user_doc)

    token = create_token({"sub": req.email, "name": req.name})

    return {
        "token": token,
        "user": {"name": req.name, "email": req.email},
    }


@router.post("/login")
async def login(req: LoginRequest):
    db = get_db()
    users = db["users"]

    user = await users.find_one({"email": req.email})
    if not user:
        raise HTTPException(status_code=401, detail="Invalid email or password")

    if not verify_password(req.password, user["password"]):
        raise HTTPException(status_code=401, detail="Invalid email or password")

    token = create_token({"sub": req.email, "name": user["name"]})

    return {
        "token": token,
        "user": {"name": user["name"], "email": user["email"]},
    }
