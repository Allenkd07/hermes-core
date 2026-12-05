import os
from datetime import datetime
from fastapi import APIRouter

router = APIRouter()


@router.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "model": os.getenv("LLM_MODEL", "llama-3.3-70b-versatile"),
        "framework": "agno",
    }
