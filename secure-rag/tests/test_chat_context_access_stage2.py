from __future__ import annotations

import sqlite3
from collections import OrderedDict

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def context_client(tmp_path, monkeypatch):
    from app import auth, main

    auth._failed_logins.clear()
    users = {
        "stage2.admin": {
            "username": "stage2.admin",
            "hashed_password": auth.hash_password_pbkdf2("Stage2-Admin-Password"),
            "role": "Administrator",
            "display_role": "Test Administrator",
            "department": "Security",
            "full_name": "Stage Two Administrator",
        },
        "stage2.analyst": {
            "username": "stage2.analyst",
            "hashed_password": auth.hash_password_pbkdf2("Stage2-Analyst-Password"),
            "role": "Analyst",
            "display_role": "Test Analyst",
            "department": "Engineering",
            "full_name": "Stage Two Analyst",
        },
        "stage2.other-admin": {
            "username": "stage2.other-admin",
            "hashed_password": auth.hash_password_pbkdf2("Stage2-Other-Password"),
            "role": "Administrator",
            "display_role": "Other Administrator",
            "department": "Security",
            "full_name": "Other Administrator",
        },
    }
    for username, user in users.items():
        monkeypatch.setitem(auth.USER_DB, username, user)

    database_path = tmp_path / "audit.db"
    with sqlite3.connect(database_path) as connection:
        connection.execute(
            """CREATE TABLE employees (
                id INTEGER PRIMARY KEY,
                username TEXT NOT NULL,
                department_id INTEGER
            )"""
        )
        connection.execute(
            """CREATE TABLE audit_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                user_id INTEGER,
                username TEXT NOT NULL,
                department_id INTEGER,
                role_id TEXT,
                query_text TEXT NOT NULL,
                allowed_doc_count INTEGER NOT NULL,
                retrieved_chunk_count INTEGER NOT NULL,
                decision TEXT NOT NULL,
                guardrail_triggers TEXT,
                blocked_reason TEXT
            )"""
        )
    monkeypatch.setattr(main, "DB_PATH", database_path)
    monkeypatch.setattr(main, "_ADMIN_CONTEXT_CACHE", OrderedDict())

    with TestClient(main.app) as client:
        yield client, users
    auth._failed_logins.clear()


def _login(client: TestClient, username: str, password: str) -> str:
    response = client.post(
        "/login",
        json={"username": username, "password": password},
    )
    assert response.status_code == 200
    return response.json()["access_token"]


def test_retrieved_context_is_admin_only_and_bound_to_its_owner(
    context_client,
    monkeypatch: pytest.MonkeyPatch,
):
    from app import main
    from app.schemas import ChatResponse, RetrievedContextChunk

    client, _ = context_client

    def fake_pipeline(**_kwargs):
        response = ChatResponse(answer="grounded answer", latency_ms=3)
        response._retrieved_context = [
            RetrievedContextChunk(
                doc_id="doc-42",
                title="Confidential policy",
                chunk_index=2,
                text="Private retrieved passage.",
            )
        ]
        return response

    monkeypatch.setattr(main, "run_pipeline", fake_pipeline)
    admin_token = _login(
        client,
        "stage2.admin",
        "Stage2-Admin-Password",
    )
    admin_headers = {"Authorization": f"Bearer {admin_token}"}
    admin_chat = client.post(
        "/chat",
        headers=admin_headers,
        json={"message": "Summarize the policy."},
    )

    assert admin_chat.status_code == 200
    chat_body = admin_chat.json()
    context_id = chat_body["context_id"]
    assert context_id
    assert "Private retrieved passage." not in admin_chat.text
    assert "retrieved_context" not in chat_body

    admin_context = client.get(
        f"/admin/chat/{context_id}/context",
        headers=admin_headers,
    )
    assert admin_context.status_code == 200
    assert admin_context.json()["chunks"] == [
        {
            "doc_id": "doc-42",
            "title": "Confidential policy",
            "chunk_index": 2,
            "text": "Private retrieved passage.",
        }
    ]

    analyst_token = _login(
        client,
        "stage2.analyst",
        "Stage2-Analyst-Password",
    )
    assert client.get(
        f"/admin/chat/{context_id}/context",
        headers={"Authorization": f"Bearer {analyst_token}"},
    ).status_code == 403

    other_admin_token = _login(
        client,
        "stage2.other-admin",
        "Stage2-Other-Password",
    )
    assert client.get(
        f"/admin/chat/{context_id}/context",
        headers={"Authorization": f"Bearer {other_admin_token}"},
    ).status_code == 404


def test_non_admin_chat_does_not_create_or_receive_context_id(
    context_client,
    monkeypatch: pytest.MonkeyPatch,
):
    from app import main
    from app.schemas import ChatResponse, RetrievedContextChunk

    client, _ = context_client

    def fake_pipeline(**_kwargs):
        response = ChatResponse(answer="answer", latency_ms=1)
        response._retrieved_context = [
            RetrievedContextChunk(
                doc_id="doc-43",
                title="Internal policy",
                chunk_index=0,
                text="Must remain server-side.",
            )
        ]
        return response

    monkeypatch.setattr(main, "run_pipeline", fake_pipeline)
    token = _login(
        client,
        "stage2.analyst",
        "Stage2-Analyst-Password",
    )
    response = client.post(
        "/chat",
        headers={"Authorization": f"Bearer {token}"},
        json={"message": "Ask a question."},
    )

    assert response.status_code == 200
    assert response.json()["context_id"] is None
    assert "Must remain server-side." not in response.text
    assert not main._ADMIN_CONTEXT_CACHE
