from fastapi.testclient import TestClient


def test_login_rejects_shared_password_when_test_compatibility_is_disabled(monkeypatch):
    from app import auth, main

    monkeypatch.delenv("SECURE_RAG_TEST_AUTH_COMPAT", raising=False)
    monkeypatch.setattr(main, "_write_login_audit", lambda *args: True)
    monkeypatch.setattr(main, "record_failed_login", lambda username: None)
    auth._failed_logins.clear()
    try:
        with TestClient(main.app) as client:
            response = client.post(
                "/login",
                json={
                    "username": "alex.emp",
                    "password": "pass" + "word",
                },
            )
        assert response.status_code == 401
        assert response.json()["detail"] == "Invalid username or password"
    finally:
        auth._failed_logins.clear()
