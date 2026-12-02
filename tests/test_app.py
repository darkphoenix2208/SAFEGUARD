# -*- coding: utf-8 -*-
"""
tests/test_app.py

Integration and unit tests for the Safeguard Flask application (app.py).
Tests all REST endpoints, parameter updates, alert triggering, and dashboard views.
"""

import json
import pytest
from app import app


@pytest.fixture
def client():
    app.config['TESTING'] = True
    with app.test_client() as client:
        yield client


def test_index_route(client):
    """Test that the main surveillance interface loads successfully."""
    response = client.get('/')
    assert response.status_code == 200
    assert b"Safeguard: AI-Augmented Surveillance System" in response.data


def test_health_check_endpoint(client):
    """Test the health check endpoint returns valid system status."""
    response = client.get('/health_check')
    assert response.status_code == 200
    data = json.loads(response.data)
    assert data['status'] == 'stopped'
    assert data['processing_fps'] is None
    assert 'timestamp' in data
    assert 'detector_running' in data


def test_analytics_dashboard_route(client):
    """Test that the analytics dashboard loads with status and controls."""
    response = client.get('/analytics_dashboard')
    assert response.status_code == 200
    assert b"Safeguard Analytics Dashboard" in response.data


def test_update_parameters_endpoint(client):
    """Test parameter updates via POST."""
    payload = {
        'crowd_threshold': 8,
        'inactivity_threshold': 180,
        'blur_faces': True,
        'show_poses': False
    }
    response = client.post(
        '/update_parameters',
        data=json.dumps(payload),
        content_type='application/json'
    )
    # If detector is not yet initialized, returns 400 or 200 once initialized
    assert response.status_code in (200, 400)


def test_trigger_alert_endpoint(client):
    """Test manual alert trigger endpoint."""
    response = client.post('/trigger_alert')
    assert response.status_code in (200, 400)


def test_reset_stats_endpoint(client):
    """Test reset stats endpoint."""
    response = client.post('/reset_stats')
    assert response.status_code in (200, 400)


def test_export_analytics_endpoint(client):
    """Test export analytics returns JSON or proper response."""
    response = client.get('/export_analytics')
    assert response.status_code in (200, 400)


def test_download_logs_endpoint(client):
    """Test download logs endpoint."""
    response = client.get('/download_logs')
    assert response.status_code in (200, 404)

def test_restart_after_emergency_stop(client, monkeypatch):
    import app as server

    class Camera:
        running = True
        last_frame_at = None

        def stop_detection(self):
            self.running = False

        def start_detection(self):
            self.running = True

    camera = Camera()
    monkeypatch.setattr(server, "detector", camera)
    monkeypatch.setattr(server, "camera_initialized", True)
    assert client.post("/emergency_stop").status_code == 200
    assert not camera.running
    assert client.post("/start_camera").status_code == 200
    assert camera.running


def test_viewer_cannot_stop_camera(client, monkeypatch):
    monkeypatch.setenv("SAFEGUARD_VIEWER_PASSWORD", "viewer-test")
    assert client.get("/health_check").status_code == 401
    auth = ("viewer", "viewer-test")
    assert client.get("/health_check", auth=auth).status_code == 200
    assert client.post("/emergency_stop", auth=auth).status_code == 403

def test_incident_workspace_saves_zone_and_reviews(client, monkeypatch, tmp_path):
    import numpy as np
    import app as server

    monkeypatch.setenv("SAFEGUARD_DATA_DIR", str(tmp_path))
    assert client.get("/incidents").status_code == 200
    points = [[0, 0], [1, 0], [1, 1], [0, 1]]
    zone = client.put("/api/zone", json={"name": "Loading bay", "dwell_threshold_sec": 2,
                                        "danger_zone_norm": points})
    assert zone.status_code == 200
    assert client.get("/api/zone").json["name"] == "Loading bay"
    store = server.incident_store()
    store.append(1, np.zeros((720, 1280, 3), dtype=np.uint8), points, {},
                 [{"person_id": "9", "zone": zone.json}])
    key = client.get("/api/incidents").json[0]["id"]
    route = "/api/incidents/" + key
    assert client.get(route).json["frames"][0]["offset"] == 0
    assert client.patch(route, json={"verdict": "confirmed"}).status_code == 200
    assert client.get("/api/incidents").json[0]["verdict"] == "confirmed"
    assert client.delete(route).status_code == 200
    assert client.get(route).status_code == 404


def test_monitoring_readiness_tracks_frame_freshness(client, monkeypatch):
    from types import SimpleNamespace
    import app as server

    assert client.get("/readyz").status_code == 503
    camera = SimpleNamespace(running=True, last_frame_at=None, reconnecting=False)
    monkeypatch.setattr(server, "detector", camera)
    assert client.get("/readyz").json["status"] == "starting"
    camera.last_frame_at = server.time.monotonic()
    camera.get_processing_fps = lambda: 2.4
    ready = client.get("/readyz")
    assert ready.status_code == 200
    assert ready.json["processing_fps"] == 2.4
    camera.last_frame_at -= 11
    assert client.get("/readyz").status_code == 503
    camera.reconnecting = True
    assert client.get("/readyz").json["status"] == "reconnecting"
    camera.reconnecting = False
    camera.last_frame_at = None
    camera.processing_failed = True
    failed = client.get("/readyz")
    assert failed.status_code == 503
    assert failed.json["status"] == "processing_error"


def test_stream_admission_releases_capacity_on_disconnect(client, monkeypatch):
    import threading
    import app as server

    monkeypatch.setattr(server, "stream_slots", threading.BoundedSemaphore(1))
    stream = client.get("/video_feed", buffered=False)
    try:
        assert stream.status_code == 200
        assert client.get("/video_feed").status_code == 503
        assert client.get("/health_check").status_code == 200
    finally:
        stream.close()
    reopened = client.get("/video_feed", buffered=False)
    assert reopened.status_code == 200
    reopened.close()
