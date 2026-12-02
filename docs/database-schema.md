# Database Schema

> Placeholder documentation for **GreenGuard AI** PostgreSQL schema.

## Planned Core Entities

- `assets`: Solar inverters and plant equipment metadata.
- `sensor_readings`: Time-series inverter telemetry (DC/AC voltage, current, power output, temperature, irradiance).
- `failure_events`: Detected anomalies and failure classifications.
- `ai_diagnoses`: Gemini root-cause analysis and recommended corrective actions.
- `financial_impacts`: Revenue-at-risk and downtime cost calculations.
- `maintenance_tickets`: Internal maintenance records linked to ServiceNow incidents.
