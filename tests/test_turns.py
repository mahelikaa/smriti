import asyncio

import asyncpg
import pytest

from smriti import main
from smriti.main import app


def make_payload(**overrides):
    payload = {
        "external_id": "msg1",
        "role": "user",
        "text": "Hello",
        "sent_at": "2026-10-14T10:00:00Z",
    }
    payload.update(overrides)
    return payload


async def get_extraction_jobs():
    async with app.state.pool.acquire() as conn:
        return await conn.fetch("SELECT * FROM extraction_jobs ORDER BY id")


async def test_create_turn(client):
    response = await client.post("/v1/users/alice/turns", json=make_payload())

    assert response.status_code == 201
    assert isinstance(response.json()["id"], int)
    assert response.json()["text"] == "Hello"

    jobs = await get_extraction_jobs()

    assert len(jobs) == 1
    assert jobs[0]["turn_id"] == response.json()["id"]
    assert jobs[0]["status"] == "pending"
    assert jobs[0]["attempts"] == 0


async def test_identical_replay(client):
    first = await client.post("/v1/users/alice/turns", json=make_payload())
    second = await client.post("/v1/users/alice/turns", json=make_payload())

    assert first.status_code == 201
    assert second.status_code == 200

    assert first.json()["id"] == second.json()["id"]

    result = await client.get("/v1/users/alice/turns")

    assert result.status_code == 200
    assert len(result.json()["items"]) == 1

    jobs = await get_extraction_jobs()
    assert len(jobs) == 1


@pytest.mark.asyncio
async def test_conflicting_replay(client):
    first = await client.post("/v1/users/alice/turns", json=make_payload())
    second = await client.post(
        "/v1/users/alice/turns", json=make_payload(text="Goodbye")
    )

    assert first.status_code == 201
    assert second.status_code == 409

    result = await client.get("/v1/users/alice/turns")
    assert len(result.json()["items"]) == 1
    assert result.json()["items"][0]["text"] == "Hello"

    jobs = await get_extraction_jobs()
    assert len(jobs) == 1


async def test_same_external_id_different_user(client):
    first = await client.post("/v1/users/alice/turns", json=make_payload())
    second = await client.post("/v1/users/bob/turns", json=make_payload())

    assert first.status_code == 201
    assert second.status_code == 201
    assert first.json()["id"] != second.json()["id"]

    alice_turns = await client.get("/v1/users/alice/turns")
    bob_turns = await client.get("/v1/users/bob/turns")
    assert alice_turns.status_code == 200
    assert bob_turns.status_code == 200
    assert len(alice_turns.json()["items"]) == 1
    assert len(bob_turns.json()["items"]) == 1


async def test_naive_sent_at_returns_422(client):
    response = await client.post(
        "/v1/users/alice/turns", json=make_payload(sent_at="2026-10-14T10:00:00")
    )
    assert response.status_code == 422


async def test_get_returns_turns_sorted_by_timestamp(client):
    first = await client.post("/v1/users/alice/turns", json=make_payload())
    second = await client.post(
        "/v1/users/alice/turns",
        json=make_payload(sent_at="2026-10-14T10:05:56Z", external_id="msg2"),
    )
    third = await client.post(
        "/v1/users/alice/turns",
        json=make_payload(sent_at="2026-10-14T10:02:05Z", external_id="msg3"),
    )
    assert [r.status_code for r in (first, second, third)] == [201, 201, 201]

    response = await client.get("/v1/users/alice/turns")
    assert response.status_code == 200
    turns = response.json()["items"]

    assert turns[0]["external_id"] == "msg2"
    assert turns[1]["external_id"] == "msg3"
    assert turns[2]["external_id"] == "msg1"
    assert len(turns) == 3


async def test_two_msgs_with_identical_timestamps(client):
    first = await client.post("/v1/users/alice/turns", json=make_payload())
    second = await client.post(
        "/v1/users/alice/turns", json=make_payload(external_id="msg3")
    )
    third = await client.post(
        "/v1/users/alice/turns", json=make_payload(external_id="msg2")
    )

    assert first.status_code == 201
    assert second.status_code == 201
    assert third.status_code == 201

    response = await client.get("/v1/users/alice/turns")
    assert response.status_code == 200
    turns = response.json()["items"]

    assert len(turns) == 3

    assert turns[0]["external_id"] == "msg2"
    assert turns[1]["external_id"] == "msg3"
    assert turns[2]["external_id"] == "msg1"

    ids = [turn["id"] for turn in turns]
    assert ids == sorted(ids, reverse=True)


async def test_pagination_walk_returns_every_turn_once(client):
    timestamps = [
        "2026-10-14T10:01:00Z",
        "2026-10-14T10:02:00Z",
        "2026-10-14T10:03:00Z",
        "2026-10-14T10:03:00Z",
        "2026-10-14T10:05:00Z",
    ]

    for i, timestamp in enumerate(timestamps, start=1):
        response = await client.post(
            "/v1/users/alice/turns",
            json=make_payload(
                external_id=f"msg{i}",
                sent_at=timestamp,
            ),
        )
        assert response.status_code == 201

    cursor = {}
    collected_ids = []
    request_count = 0

    while True:
        assert request_count < 10, (
            "pagination did not terminate"
        )  # can use 3 too since 5/2=3.
        response = await client.get(
            "/v1/users/alice/turns",
            params={"limit": 2, **cursor},
        )
        assert response.status_code == 200

        data = response.json()
        request_count += 1

        collected_ids.extend(item["external_id"] for item in data["items"])

        cursor = data["next_cursor"]

        if cursor is None:
            break

    assert collected_ids == ["msg5", "msg4", "msg3", "msg2", "msg1"]
    assert len(collected_ids) == len(set(collected_ids))
    assert request_count == 3


async def test_exact_limit_returns_no_cursor(client):
    for i in range(1, 3):
        response = await client.post(
            "/v1/users/alice/turns",
            json=make_payload(external_id=f"msg{i}"),
        )
        assert response.status_code == 201

    response = await client.get(
        "/v1/users/alice/turns",
        params={"limit": 2},
    )

    assert response.status_code == 200

    data = response.json()

    assert len(data["items"]) == 2
    assert data["next_cursor"] is None


async def test_single_cursor_param_returns_422(client):
    response = await client.get(
        "/v1/users/alice/turns",
        params={"before_id": 5},
    )
    assert response.status_code == 422


@pytest.mark.parametrize("limit", [0, 101])
async def test_limit_out_of_range_returns_422(client, limit):
    response = await client.get(
        "/v1/users/alice/turns",
        params={"limit": limit},
    )
    assert response.status_code == 422


async def test_readyz_returns_200_when_db_up(client):
    response = await client.get("/readyz")
    assert response.status_code == 200
    assert response.json() == {"status": "ready"}


async def test_concurrent_identical_posts_create_one_row(client):
    responses = await asyncio.gather(
        *[
            client.post(
                "/v1/users/alice/turns",
                json=make_payload(),
            )
            for _ in range(50)
        ]
    )
    status_codes = sorted(r.status_code for r in responses)
    assert status_codes == [200] * 49 + [201]
    ids = {r.json()["id"] for r in responses}
    assert len(ids) == 1
    response = await client.get("/v1/users/alice/turns")
    assert response.status_code == 200
    assert len(response.json()["items"]) == 1

    assert len(await get_extraction_jobs()) == 1


async def test_user_id_too_long_returns_422(client):
    user_id = "a" * 129

    response = await client.post(
        f"/v1/users/{user_id}/turns",
        json=make_payload(),
    )

    assert response.status_code == 422


async def test_response_has_exactly_the_public_fields(client):
    response = await client.post(
        "/v1/users/alice/turns",
        json=make_payload(),
    )

    assert response.status_code == 201

    assert set(response.json().keys()) == {
        "id",
        "user_id",
        "external_id",
        "role",
        "text",
        "sent_at",
    }


@pytest.mark.parametrize("role", ["user", "assistant"])
async def test_both_roles(client, role):
    response = await client.post(
        "/v1/users/alice/turns",
        json=make_payload(role=role),
    )

    assert response.status_code == 201

    result = await client.get("/v1/users/alice/turns")

    assert result.status_code == 200
    assert len(result.json()["items"]) == 1
    assert result.json()["items"][0]["role"] == role


async def test_only_user_turns_are_queued_for_extraction(client):
    user = await client.post("/v1/users/alice/turns", json=make_payload())
    assistant = await client.post(
        "/v1/users/alice/turns",
        json=make_payload(
            external_id="msg2", role="assistant", text="Tum Pune mein rehti ho na?"
        ),
    )

    assert user.status_code == 201
    assert assistant.status_code == 201

    jobs = await get_extraction_jobs()
    assert [job["turn_id"] for job in jobs] == [user.json()["id"]]


async def test_failed_enqueue_rolls_back_turn(client, monkeypatch):
    monkeypatch.setattr(
        main,
        "ENQUEUE_EXTRACTION_JOB",
        "INSERT INTO extraction_jobs (turn_id) VALUES ($1 + 1000000)",
    )

    with pytest.raises(asyncpg.ForeignKeyViolationError):
        await client.post(
            "/v1/users/alice/turns",
            json=make_payload(),
        )

    response = await client.get("/v1/users/alice/turns")
    assert response.status_code == 200
    assert len(response.json()["items"]) == 0

    jobs = await get_extraction_jobs()
    assert len(jobs) == 0


class DownPool:
    def acquire(self, timeout=None):
        raise ConnectionRefusedError("db down")


async def test_db_down_returns_503_on_post(client, monkeypatch):
    monkeypatch.setattr(app.state, "pool", DownPool())

    response = await client.post("/v1/users/alice/turns", json=make_payload())

    assert response.status_code == 503
    assert response.json() == {"detail": "database unavailable"}
    assert response.headers["Retry-After"] == "1"


async def test_db_down_returns_503_on_get(client, monkeypatch):
    monkeypatch.setattr(app.state, "pool", DownPool())

    response = await client.get("/v1/users/alice/turns")

    assert response.status_code == 503
    assert response.headers["Retry-After"] == "1"


def test_only_database_unavailable_maps_to_503():
    handlers = app.exception_handlers
    assert main.DatabaseUnavailable in handlers
    assert OSError not in handlers
    assert TimeoutError not in handlers
