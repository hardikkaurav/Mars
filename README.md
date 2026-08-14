# Mars Terrain Understanding

A production-quality machine learning project for semantic segmentation of Martian surface imagery, utilizing the NASA AI4MARS dataset.

## Architecture

This project is separated into three distinct modules to ensure scalability and maintainability:

1. **`ml/` (Machine Learning - PyTorch)**
   Contains the core deep learning code. This folder is dedicated to data loading, model definition (e.g., DeepLab, UNet), training loops, and evaluation metrics. It is completely independent of the web application.

2. **`backend/` (API Server - FastAPI)**
   A modular Python web service responsible for handling API requests and serving the trained PyTorch model for inference. It loads the compiled/exported model artifacts from the `ml/models` directory.

3. **`frontend/` (Web UI - React + Vite)**
   A modern React application that allows users to upload images and visualize the resulting semantic segmentation masks side-by-side with the original Martian terrain.

## Prerequisites

- Docker and Docker Compose
- Node.js 20+ (for local frontend development)
- Python 3.11+ (for local backend/ML development)

## Getting Started

### 1. Environment Setup

Copy the example environment file:
```bash
cp .env.example .env
```
Update `.env` with your actual dataset paths and configurations.

### 2. Running with Docker Compose

To start the entire application stack (backend API + frontend UI):

```bash
docker-compose up --build
```

- **Frontend UI**: http://localhost:80
- **Backend API Docs (Swagger)**: http://localhost:8000/docs

### 3. Local Development

#### Frontend
```bash
cd frontend
npm install
npm run dev
```

#### Backend
```bash
cd backend
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

#### Machine Learning (Training)
```bash
cd ml
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
# (Training scripts will go here)
```

## Dataset Configuration

This project is designed to use the **AI4MARS version 0.1** dataset. The dataset contains 1024x1024 grayscale images from the Curiosity rover, along with masks for the rover body, distance ranges, and multiclass semantic labels.
