"""
main.py — Unified entry point for Blood Report Analyzer

Supports:
- Command-line usage: python main.py sample.pdf --gender male --age 30
- API usage: uvicorn main:app --reload
"""

import os
import json
import tempfile
import traceback
import argparse
from fastapi import FastAPI, UploadFile, Form
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
# --- ADD THIS IMPORT ---
from fastapi.staticfiles import StaticFiles
from .analyzer import analyze_pdf

# ------------------------------------------------------------------------------
# ✅ FastAPI setup
# ------------------------------------------------------------------------------
app = FastAPI(
    title="Blood Report Analyzer API",
    description="Advanced AI-powered analyzer for blood/lab reports (India-ready).",
    version="2.0.0"
)

# Enable CORS for all origins
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ------------------------------------------------------------------------------
# 🩸 API Endpoint — Upload a PDF and get structured analysis
# ------------------------------------------------------------------------------
@app.post("/analyze")
async def analyze_report_api(
    file: UploadFile,
    gender: str = Form(None),
    age: int = Form(None)
):
    """
    Upload a PDF blood report and return detailed structured analysis.
    """
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(await file.read())
            tmp_path = tmp.name

        patient_hints = {}
        if gender:
            patient_hints["gender"] = gender.lower()
        if age:
            patient_hints["age"] = age

        result = analyze_pdf(tmp_path, patient_info_hints=patient_hints)
        os.remove(tmp_path)
        return JSONResponse(content=result, status_code=200)

    except Exception as e:
        traceback.print_exc()
        return JSONResponse(
            content={"error": str(e), "traceback": traceback.format_exc()},
            status_code=500
        )

# --- ADD THIS LINE TO SERVE THE FRONTEND ---
# This mounts the 'static' directory, making index.html available at the root URL
app.mount("/", StaticFiles(directory="static", html=True), name="static")

# Note: The old @app.get("/") function has been removed as StaticFiles now handles the root path.