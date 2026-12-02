# System Architecture

> Placeholder documentation for **GreenGuard AI**.

## Overview

GreenGuard AI separates concerns across four independent layers:

1. **Frontend (`frontend/`)**: React + Vite + Tailwind CSS dashboard communicating with the backend over REST.
2. **Backend (`backend/`)**: FastAPI service exposing modular domain services:
   - Sensor simulation
   - Failure detection (integrating with ML models)
   - Gemini AI diagnosis
   - Financial impact calculation
   - Maintenance management
   - ServiceNow REST integration
3. **Machine Learning (`ml/`)**: Scikit-learn preprocessing, anomaly detection model training, and evaluation pipelines.
4. **Data Store**: PostgreSQL accessed via SQLAlchemy ORM and repository abstractions.
