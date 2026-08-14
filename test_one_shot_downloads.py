import json
from pathlib import Path

from flask import Flask

from one_shot_downloads import (
    DELETE_AFTER_DOWNLOAD,
    MANUAL_CONFIRMATION,
    OneShotDownloadStore,
    register_one_shot_download_routes,
)


def provision(store: OneShotDownloadStore, source: Path, retention_policy: str) -> str:
    token = "a" * 43 if retention_policy == DELETE_AFTER_DOWNLOAD else "b" * 43
    store.provision(
        token=token,
        source=source,
        filename="release.tar.gz",
        recipient_id=750696841435283506,
        recipient_label="Recipient",
        initial_message="The private download is ready.",
        completion_message="The private download was retired.",
        retention_policy=retention_policy,
    )
    return token


def client_for(store: OneShotDownloadStore):
    app = Flask(__name__)
    register_one_shot_download_routes(app, store)
    return app.test_client()


def test_default_download_deletes_payload(tmp_path):
    source = tmp_path / "source.tar.gz"
    source.write_bytes(b"release payload")
    store = OneShotDownloadStore(tmp_path / "state")
    token = provision(store, source, DELETE_AFTER_DOWNLOAD)
    client = client_for(store)

    response = client.get(f"/downloads/once/{token}/release.tar.gz")

    assert response.status_code == 200
    assert response.data == b"release payload"
    assert store.inspect(token, "release.tar.gz") is None
    record = json.loads(store._record_path(token).read_text(encoding="utf-8"))
    assert record["state"] == "consumed"
    assert record["completed_downloads"] == 1
    assert not Path(record["payload_path"]).exists()


def test_manual_download_survives_until_retired(tmp_path):
    source = tmp_path / "source.tar.gz"
    source.write_bytes(b"release payload")
    store = OneShotDownloadStore(tmp_path / "state")
    token = provision(store, source, MANUAL_CONFIRMATION)
    client = client_for(store)

    first = client.get(f"/downloads/once/{token}/release.tar.gz")
    first_data = first.data
    second = client.get(f"/downloads/once/{token}/release.tar.gz")
    second_data = second.data

    assert first.status_code == 200
    assert second.status_code == 200
    assert first_data == second_data == b"release payload"
    record = json.loads(store._record_path(token).read_text(encoding="utf-8"))
    assert record["state"] == "ready"
    assert record["completed_downloads"] == 2
    assert Path(record["payload_path"]).is_file()

    store.retire(token)

    record = json.loads(store._record_path(token).read_text(encoding="utf-8"))
    assert record["state"] == "consumed"
    assert record["completion_notice"]["status"] == "pending"
    assert not Path(record["payload_path"]).exists()
    assert client.head(f"/downloads/once/{token}/release.tar.gz").status_code == 404
