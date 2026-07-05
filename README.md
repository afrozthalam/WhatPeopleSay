# x.CHAT - Local Development Setup

This guide provides instructions on how to set up and run the x.CHAT project on your local machine without using Docker.

## Project Overview

The project consists of three main components:
- **Backend**: A Python server using FastAPI that handles search, data retrieval, and AI-powered summarization.
- **Frontend**: A React application built with Vite that provides the user interface.
- **Data Pipeline**: A script that processes JSON data, builds a SQLite database, and creates search indexes.

## 1. Prerequisites

Before you begin, ensure you have the following installed:

- **Python 3.10**: It is **strongly recommended** to use this specific version to avoid dependency issues. You can use a Python version manager like `pyenv` (for macOS/Linux) or `pyenv-win` (for Windows) to install and manage different Python versions.
- **Node.js**: Version 20.x or later.
- **Git**: For version control.

## 2. Initial Setup

### Step 2.1: Clone the Repository
Clone this repository to your local machine.

### Step 2.2: Set Up the Python Backend

1.  **Navigate to the project's root directory** in your terminal.

2.  **Set up and activate a Python 3.10 virtual environment**. This will isolate the project's dependencies.
    ```bash
    # Make sure you are using Python 3.10
    python -m venv .venv
    ```
    To activate the virtual environment:
    - **On Windows**:
      ```bash
      .venv\Scripts\activate
      ```
    - **On macOS/Linux**:
      ```bash
      source .venv/bin/activate
      ```
    You should see `(.venv)` at the beginning of your terminal prompt.

3.  **Install the required Python packages**:
    ```bash
    pip install -r backend/requirements.txt
    ```
    *Note: If you encounter compilation errors on Windows, you may need to install the [Microsoft C++ Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/).*

### Step 2.3: Set Up the JavaScript Frontend

1.  **Navigate to the `frontend` directory**:
    ```bash
    cd frontend
    ```

2.  **Install the required Node.js packages**:
    ```bash
    npm install
    ```

3.  **Return to the project's root directory**:
    ```bash
    cd ..
    ```

### Step 2.4: Configure Environment Variables

1.  This project requires an API key from **Groq** to power the summarization feature.
2.  In the project's root directory, there is a `.env` file. Open it and **replace the placeholder `GROQ_API_KEY` with your actual key**.
    ```
    GROQ_API_KEY=gsk_YourActualGroqApiKeyHere
    ```
    If you don't have a key, you can get one for free from the [Groq Console](https://console.groq.com/keys).

## 3. Data Processing

This step is only required once to prepare the search data.

1.  Make sure your Python virtual environment is still active.
2.  From the project's root directory, run the `db_loader.py` script:
    ```bash
    python scripts/db_loader.py --data-dir data --out data/confessions.db --emb-out data/embeddings.npy --faiss-out data/faiss.index
    ```
    This script will read the JSON files from the `data` directory, process them, and create the following files:
    - `data/confessions.db` (SQLite database)
    - `data/embeddings.npy` (Embeddings for vector search)
    - `data/faiss.index` (FAISS index for similarity search)

## 4. Running the Application

To run the application, you need to start the backend and frontend servers in **two separate terminals**.

### Terminal 1: Start the Backend Server

1.  Make sure you are in the project's root directory and your Python virtual environment is active.
2.  Start the FastAPI server:
    ```bash
    uvicorn backend.app:app --host 127.0.0.1 --port 8000 --reload
    ```
    The backend is now running at `http://127.0.0.1:8000`.

### Terminal 2: Start the Frontend Server

1.  Navigate to the `frontend` directory.
2.  Start the Vite development server:
    ```bash
    npm run dev
    ```
    The frontend is now running at `http://localhost:5173`.

## 5. Accessing the Application

Open your web browser and go to `http://localhost:5173`. The application should be fully functional. The frontend will automatically connect to the backend via the proxy configured in Vite.

---

## Quick Commands Reference

This section provides a quick overview of common commands you'll use.

### Activating Python Virtual Environment

*   **On Windows**:
    ```bash
    .venv\Scripts\activate
    ```
*   **On macOS/Linux**:
    ```bash
    source .venv/bin/activate
    ```

### Installing Dependencies

*   **Python (Backend)**: Run this from the project root after activating your virtual environment. Only needed on first setup or if `backend/requirements.txt` changes.
    ```bash
    pip install -r backend/requirements.txt
    ```
*   **Node.js (Frontend)**: Run this from the `frontend` directory. Only needed on first setup or if `frontend/package.json` changes.
    ```bash
    cd frontend
    npm install
    cd ..
    ```

### Running Data Loader

Run this from the project root after activating your virtual environment. Needed once for initial setup, or if you update/add JSON files in the `data/` directory.
```bash
python scripts/db_loader.py --data-dir data --out data/confessions.db --emb-out data/embeddings.npy --faiss-out data/faiss.index
```

### Starting Servers

You will need two separate terminal windows for these. Ensure your Python virtual environment is active in the backend terminal.

*   **Terminal 1: Start Backend Server** (from project root)
    ```bash
    uvicorn backend.app:app --host 127.0.0.1 --port 8000 --reload

    OR (if above doesnt work for some reason)

    python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000 --reload
    ```
*   **Terminal 2: Start Frontend Server** (from `frontend` directory)
    ```bash
    cd frontend
    npm run dev
    ```
