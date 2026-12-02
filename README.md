# GreenGuard AI – AI-Powered Revenue-Aware Renewable Energy Maintenance Orchestration

GreenGuard AI is a modular full-stack platform designed to monitor solar inverter telemetry, detect equipment anomalies with machine learning, diagnose root causes with Google Gemini, estimate financial revenue impact, and orchestrate maintenance workflows via ServiceNow.

> **Status:** Initial project skeleton (structure, entry points, dependency manifests, and documentation placeholders only).

## Technology Stack

- **Frontend:** React.js, Vite, Tailwind CSS, React Router, Axios, Lucide React
- **Backend:** Python, FastAPI, SQLAlchemy, Pydantic, PostgreSQL
- **AI:** Google Gemini API (`google-genai`)
- **ML:** Scikit-learn, Pandas, NumPy
- **Telemetry:** Simulated solar inverter sensor readings
- **ITSM Integration:** ServiceNow REST API
- **Containerization:** Docker & Docker Compose

## Project Structure

```text
.
├── frontend/               # React + Vite + Tailwind CSS client
│   └── src/
│       ├── components/     # Reusable UI components
│       ├── context/        # React context providers
│       ├── hooks/          # Custom React hooks
│       ├── layouts/        # Application shell layouts
│       ├── pages/          # Route-level page views
│       ├── services/       # Backend HTTP API clients
│       └── utils/          # Shared frontend utilities
├── backend/                # FastAPI application & modular services
│   ├── app/
│   │   ├── api/routes/     # REST API endpoints
│   │   ├── core/           # App settings and configuration
│   │   ├── database/       # SQLAlchemy engine and session management
│   │   ├── models/         # ORM database models
│   │   ├── repositories/   # Data access layer
│   │   ├── schemas/        # Pydantic request/response schemas
│   │   └── services/       # Domain services (sensor, ML, Gemini, finance, maintenance, ServiceNow)
│   └── tests/              # Backend test suite
├── ml/                     # Scikit-learn anomaly detection workspace
│   ├── datasets/           # Training and evaluation datasets
│   ├── preprocessing/      # Feature engineering pipelines
│   ├── models/             # Model definitions and serialized artifacts
│   ├── training/           # Training entry points
│   └── evaluation/         # Model evaluation scripts
├── scripts/                # Standalone seeding and sensor simulation scripts
├── docker/                 # Dockerfiles for frontend, backend, and ML
├── docs/                   # Architecture, DB schema, API docs, and workflows
├── .env.example            # Root environment variable template
├── docker-compose.yml      # Local multi-service container orchestration
└── README.md
```

## Prerequisites

- **Node.js** 20+ and **npm** 10+
- **Python** 3.11+ and **pip**
- **PostgreSQL** 15+ (local installation or Docker)

## Local Setup

### 1. Environment Variables

Copy the example environment files and fill in your local credentials (never commit `.env` files):

```bash
cp .env.example .env
cp backend/.env.example backend/.env
cp frontend/.env.example frontend/.env
```

### 2. Backend Setup

```bash
cd backend
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

### 3. Frontend Setup

```bash
cd frontend
npm install
npm run dev
```

### 4. ML Workspace Setup

```bash
cd ml
python -m venv .venv
pip install -r requirements.txt
```

### 5. Docker Compose (Optional)

```bash
docker compose up --build
```

## Documentation

- [System Architecture](docs/architecture.md)
- [Database Schema](docs/database-schema.md)
- [API Documentation](docs/api-documentation.md)
- [Operational Workflows](docs/workflows.md)
