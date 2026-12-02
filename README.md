# GreenGuard AI – AI-Powered Revenue-Aware Renewable Energy Maintenance Orchestration

GreenGuard AI is a modular full-stack platform designed to monitor solar inverter telemetry, detect equipment anomalies with machine learning, diagnose root causes with Google Gemini, estimate financial revenue impact, and orchestrate maintenance workflows via ServiceNow.

> **Current Stage:** Backend foundation and PostgreSQL SQLAlchemy database layer implemented (core models, schemas, `/api/v1/health` and `/api/v1/assets` endpoints, database initialization, seed script, and Pytest suite).

## Technology Stack

- **Frontend:** React.js, Vite, Tailwind CSS, React Router, Axios, Lucide React
- **Backend:** Python, FastAPI, SQLAlchemy, Pydantic, PostgreSQL
- **AI:** Google Gemini API (`google-genai`) *(planned)*
- **ML:** Scikit-learn, Pandas, NumPy *(planned)*
- **Telemetry:** Simulated solar inverter sensor readings *(planned)*
- **ITSM Integration:** ServiceNow REST API *(planned)*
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
│   │   ├── database/       # SQLAlchemy engine, session management, and init_db
│   │   ├── models/         # ORM database models (SolarPlant, Asset, SensorReading, AnomalyEvent)
│   │   ├── repositories/   # Data access layer
│   │   ├── schemas/        # Pydantic request/response schemas
│   │   └── services/       # Domain services (placeholders for upcoming milestones)
│   └── tests/              # Pytest backend test suite
├── ml/                     # Scikit-learn anomaly detection workspace
├── scripts/                # Database seeding and sensor simulation scripts
├── docker/                 # Dockerfiles for frontend, backend, and ML
├── docs/                   # Architecture, DB schema, API docs, and workflows
├── .env.example            # Root environment variable template
├── docker-compose.yml      # Local multi-service container orchestration
└── README.md
```

## Prerequisites

- **Python** 3.11+ and **pip**
- **PostgreSQL** 15+ (local installation or Docker)
- **Node.js** 20+ and **npm** 10+ (for frontend setup)

## Database Setup (PostgreSQL)

### Option A: Local PostgreSQL

1. Create the PostgreSQL user and database:

```sql
CREATE USER greenguard_user WITH PASSWORD 'your_postgres_password_here';
CREATE DATABASE greenguard_db OWNER greenguard_user;
```

2. Configure environment variables (never commit `.env` files):

```bash
cp backend/.env.example backend/.env
```

Edit `backend/.env` and set your PostgreSQL credentials (`POSTGRES_HOST`, `POSTGRES_PORT`, `POSTGRES_DB`, `POSTGRES_USER`, `POSTGRES_PASSWORD`, and/or `DATABASE_URL`).

### Option B: PostgreSQL via Docker

```bash
docker compose up -d postgres
```

## Backend Setup & Run

1. Create and activate a virtual environment inside `backend/`:

```bash
cd backend
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
source .venv/bin/activate
```

2. Install Python dependencies:

```bash
pip install -r requirements.txt
```

3. Initialize the database tables:

```bash
python -m app.database.init_db
```

4. Seed the initial solar plant and three sample inverters (`INV-001`, `INV-002`, `INV-003`) from the repository root:

```bash
cd ..
python scripts/seed_db.py
```

5. Start the FastAPI server from `backend/`:

```bash
cd backend
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Interactive API documentation will be available at:
- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`

## Implemented Backend Endpoints

- `GET /api/v1/health` — Backend service and PostgreSQL database connectivity check
- `GET /api/v1/assets` — List solar assets (supports `skip`, `limit`, `plant_id`, `status`)
- `POST /api/v1/assets` — Create a solar asset
- `GET /api/v1/assets/{asset_id}` — Get asset details with parent solar plant metadata
- `GET /api/v1/assets/{asset_id}/readings` — Get sensor readings for an asset (supports `skip`, `limit`)

## Running Backend Tests

From `backend/` (with the virtual environment activated):

```bash
pytest -v
```

## Kaggle Solar Data Ingestion & Preprocessing Pipeline

Place the four Kaggle Solar Power Generation CSV files (`Plant_1_Generation_Data.csv`, `Plant_1_Weather_Sensor_Data.csv`, `Plant_2_Generation_Data.csv`, `Plant_2_Weather_Sensor_Data.csv`) into `ml/datasets/raw/kaggle_solar/`.

Run the full pipeline (inspection, cleaning, 5-minute nearest-timestamp weather integration, CSV/JSON export, chronological ML split + scaler fitting, and idempotent PostgreSQL storage):

```bash
backend/.venv/Scripts/python.exe scripts/ingest_kaggle_solar.py
```

Optional flags:
- `--skip-db`: Run inspection, preprocessing, export, and ML split preparation without writing to PostgreSQL.
- `--tolerance-minutes 5.0`: Configure nearest-timestamp weather matching tolerance.
- `--batch-size 2000`: Configure SQLAlchemy batch insertion size.

## Frontend Setup (Skeleton)

```bash
cd frontend
cp .env.example .env
npm install
npm run dev
```

## Documentation

- [System Architecture](docs/architecture.md)
- [Database Schema](docs/database-schema.md)
- [API Documentation](docs/api-documentation.md)
- [Operational Workflows](docs/workflows.md)
