# AI Blood Report Analyzer

This is a web application that analyzes PDF blood reports, extracts lab results using advanced NLP, and displays an interactive dashboard with insights.

## Features

- **Web Interface:** Upload PDF reports directly in the browser.
- **Robust Extraction:** Uses table-based parsing instead of brittle regex.
- **Advanced NLP:** Employs semantic search to accurately match test names.
- **Interactive Dashboard:** Visualizes results with charts and filterable cards.
- **API-driven:** Built with FastAPI for a scalable backend.
- **Deploy Ready:** Includes a `Dockerfile` for easy containerization and deployment.

## Setup & Installation

1.  **Clone/Create Project:** Create the project files as described in the structure.
2.  **Create a Virtual Environment:**
    ```bash
    python -m venv .venv
    source .venv/bin/activate  # On Windows, use `.venv\Scripts\activate`
    ```
3.  **Install Dependencies:**
    ```bash
    pip install -r requirements.txt
    ```
    *(Note: The first time you run the app, it will download a ~90MB NLP model).*

## How to Run

1.  **Start the Server:**
    From the main `blood_report_analyzer_pro` directory, run the following command:
    ```bash
    uvicorn app.main:app --reload
    ```
2.  **Open the Application:**
    Open your web browser and go to **http://127.0.0.1:8000**

You will see the upload interface. Upload your `sample_report.pdf` (or any other report) to see the analysis.