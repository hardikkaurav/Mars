from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(
    title="Mars Terrain Understanding API",
    description="API for semantic segmentation of Mars terrain images using the AI4MARS dataset.",
    version="0.1.0"
)

# Configure CORS for frontend access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Adjust this in production!
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def read_root():
    return {"message": "Welcome to the Mars Terrain Understanding API"}

@app.get("/health")
def health_check():
    return {"status": "ok"}
