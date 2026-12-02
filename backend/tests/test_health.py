from fastapi.testclient import TestClient

from app.api.routes import health as health_route
from app.database.session import get_db
from app.main import create_application


def test_health_check_connected(client: TestClient) -> None:
    """Verify the health-check endpoint reports ok when the database is reachable."""
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "service": "greenguard-ai-backend",
        "database": "connected",
    }


def test_health_check_disconnected(monkeypatch) -> None:
    """Verify the health-check endpoint returns 503 when the database check fails."""
    app = create_application(init_database_on_startup=False)

    def override_get_db():
        yield object()

    app.dependency_overrides[get_db] = override_get_db
    monkeypatch.setattr(health_route, "check_database_connection", lambda _db: False)

    with TestClient(app) as test_client:
        response = test_client.get("/api/v1/health")

    assert response.status_code == 503
    assert response.json() == {
        "status": "degraded",
        "service": "greenguard-ai-backend",
        "database": "disconnected",
    }
