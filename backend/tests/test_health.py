from fastapi.testclient import TestClient

from app.main import app


def test_health_check() -> None:
    """Verify the health-check endpoint returns HTTP 200."""
    client = TestClient(app)
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
