"""
DeepFake.ai Backend - FastAPI Application
"""

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from routes.auth import router as auth_router
from routes.analysis import router as analysis_router
import traceback

app = FastAPI(
    title="DeepFake.ai API",
    description="AI-powered deepfake detection service using multiple ML analysis methods",
    version="1.0.0"
)

# CORS configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["*"],
)


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Catch unhandled errors so the response still includes CORS headers."""
    traceback.print_exc()
    return JSONResponse(
        status_code=500,
        content={"detail": f"Internal server error: {str(exc)}"},
    )

# Register routes
app.include_router(auth_router)
app.include_router(analysis_router)


@app.get("/")
async def root():
    return {
        "name": "DeepFake.ai API",
        "version": "1.0.0",
        "status": "running",
        "endpoints": {
            "auth": {
                "signup": "POST /api/auth/signup",
                "login": "POST /api/auth/login",
            },
            "analysis": {
                "upload": "POST /api/analyze/upload",
                "url": "POST /api/analyze/url",
            }
        }
    }


@app.get("/health")
async def health():
    return {"status": "healthy"}
