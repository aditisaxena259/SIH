from fastapi import FastAPI
from jump import router as jump_router
from situp import router as situp_router
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="Sports Analyzer API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # in production, restrict to your frontend domain
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
# Mount routers with prefixes
app.include_router(jump_router, prefix="/jumps", tags=["Jumps"])
app.include_router(situp_router, prefix="/situps", tags=["Sit-ups"])
