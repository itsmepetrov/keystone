"""Native UniFi Protect Face Recognition (AI Key supportFaceRecognition + AI Port "face")."""

from __future__ import annotations

import asyncio
import io
import json
import os
import ssl
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import aiohttp
import numpy as np
import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from PIL import Image

from keystone.aiport import AiPortService, PairedCameraState, person_face_regions
from keystone.aiport_detector import Detection, SmartDetectTracker, SnapshotRingBuffer
from keystone.aiport_flv import MotionVideoBuffer, build_flv_tag
from keystone.config import Config, FacesConfig, load_config
from keystone.control import ControlService, DeviceStateStore
from keystone.face import (
    ARCFACE_TEMPLATE,
    DetectedFace,
    FaceDetection,
    FaceEventResult,
    FaceRecognizer,
    crop_square_face_jpeg,
    estimate_face_pose,
)
from keystone.native_face import (
    FACE_TRACKER_ID_BASE,
    build_face_inference_payload,
    build_face_track_attributes,
    deduplicate_event_faces,
    link_person_tracker,
)
from keystone.worker import WorkerService, _QueuedJob

FRAME_W, FRAME_H = 640, 480


def _jpeg(w: int = FRAME_W, h: int = FRAME_H, colour: tuple[int, int, int] = (90, 120, 150)) -> bytes:
    img = Image.new("RGB", (w, h), colour)
    for x in range(0, w, 16):  # some texture so JPEG/crops are non-trivial
        img.paste((x % 255, 40, 200), (x, 0, x + 4, h))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def _unit(seed: int, base: np.ndarray | None = None, noise: float = 0.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    v = rng.normal(size=512)
    if base is not None:
        v = base + noise * v / np.linalg.norm(v)
    return (v / np.linalg.norm(v)).astype(np.float32)


def _face(
    bbox: tuple[float, float, float, float],
    embedding: np.ndarray,
    *,
    ts: int | None = 1_000,
    image: bytes | None = None,
    score: float = 0.9,
    sharpness: float = 150.0,
) -> DetectedFace:
    x1, y1, x2, y2 = bbox
    side = x2 - x1
    kps = ARCFACE_TEMPLATE / 112.0 * side + np.array([x1, y1])
    det = FaceDetection(
        bbox=bbox,
        score=score,
        landmarks=kps,
        image_size=(FRAME_W, FRAME_H),
        embedding=embedding,
        sharpness=sharpness,
        yaw=0.0,
        quality_ok=True,
    )
    return DetectedFace(det, image if image is not None else _jpeg(), ts)


# ------------------------------------------------------------------------------ schema


def _assert_int(v: Any) -> None:
    assert isinstance(v, int) and not isinstance(v, bool), v


def _assert_face_embed(vec: Any) -> None:
    assert isinstance(vec, list) and len(vec) == 512
    assert all(isinstance(x, float) for x in vec)
    assert abs(float(np.linalg.norm(np.asarray(vec))) - 1.0) < 1e-4


def validate_face_inference_schema(p: dict[str, Any]) -> None:
    """Strict mirror of Protect 7.4.112 ``faceInferenceSchema`` + ``saveFaceRecognition`` needs."""
    required = {
        "cameraId", "eventId", "eventTracks", "faceAttrs", "faceSnapshots",
        "inferMs", "preProcessMs", "status", "timeElapsedMs",
    }
    assert required <= set(p)
    assert isinstance(p["cameraId"], str) and p["cameraId"]
    assert isinstance(p["eventId"], str) and p["eventId"]
    assert p["status"] == "ok"
    for k in ("inferMs", "preProcessMs", "timeElapsedMs"):
        _assert_int(p[k])
    assert isinstance(p["eventTracks"], list) and p["eventTracks"]
    for track in p["eventTracks"]:
        _assert_int(track["timestamp"])
        for d in track["descriptors"]:
            assert d["objectType"] == "face"
            assert d["attributes"]["faceMask"]["val"] == "face"
            _assert_int(d["attributes"]["faceMask"]["confidence"])
            assert d["boxColor"] == "#ffffff"
            _assert_int(d["confidenceLevel"])
            assert len(d["coord"]) == 4 and all(isinstance(c, int) and 0 <= c <= 1000 for c in d["coord"])
            assert d["coord3d"] == [0, 0, 0]
            assert d["lines"] == [] and isinstance(d["zones"], list)
            assert d["name"] == "" and d["tag"] == "" and d["stationary"] is False
            _assert_int(d["trackerID"])
            assert str(d["trackerID"]) in p["faceAttrs"]
    assert isinstance(p["faceAttrs"], dict) and p["faceAttrs"]
    for tid, a in p["faceAttrs"].items():
        assert int(tid) >= FACE_TRACKER_ID_BASE
        _assert_face_embed(a["faceEmbed"])
        assert a["faceMask"]["val"] == "face"
        _assert_int(a["faceMask"]["confidence"])
        assert isinstance(a["matchedName"], str)
        assert a["namesTopK"] == [] and a["topKCandidate"] == []
        assert a["objectType"] == "face"
        if "linkedPersonTrackerID" in a:
            _assert_int(a["linkedPersonTrackerID"])
        assert isinstance(a["blurness"], float) and a["blurness"] > 0
        assert set(a["facePose"]) == {"yaw", "pitch", "roll"}
        _assert_int(a["qualityScore"])
        assert 0 <= a["qualityScore"] <= 100
    for snap in p["faceSnapshots"]:
        _assert_int(snap["trackerID"])
        assert snap["smartDetectSnapshotType"] == "face"
        assert snap["smartDetectSnapshot"] == f"{snap['trackerID']}.jpg"
        _assert_int(snap["clockBestWall"])
        _assert_int(snap["clockBestMonotonic"])
        assert snap["smartDetectHeatmap"] == "" and snap["smartDetectSnapshotName"] == ""
        assert str(snap["trackerID"]) in p["faceAttrs"]


def test_face_inference_payload_matches_protect_schema():
    alice = _unit(1)
    img = _jpeg()
    faces = [
        _face((300, 100, 360, 160), alice, ts=1_000, image=img),
        _face((100, 120, 150, 170), _unit(2), ts=1_000, image=img),
    ]
    person_boxes = [(1_000, 7, [450, 180, 150, 700])]  # contains face 1 (x 469..562)
    tracks = deduplicate_event_faces(faces, person_boxes=person_boxes)
    payload, images = build_face_inference_payload("cam1", "evt1", tracks, infer_ms=120, pre_process_ms=15)
    validate_face_inference_schema(payload)
    assert payload["cameraId"] == "cam1" and payload["eventId"] == "evt1"
    assert payload["timeElapsedMs"] == 135
    tids = sorted(int(t) for t in payload["faceAttrs"])
    assert tids == [FACE_TRACKER_ID_BASE + 1, FACE_TRACKER_ID_BASE + 2]
    linked = {a.get("linkedPersonTrackerID") for a in payload["faceAttrs"].values()}
    assert linked == {7, None}
    # One JPEG per face, multipart field name == str(trackerID); square, <= 320 px.
    assert sorted(n for n, _ in images) == [str(t) for t in tids]
    for _name, jpeg in images:
        with Image.open(io.BytesIO(jpeg)) as im:
            assert im.format == "JPEG" and im.size[0] == im.size[1] <= 320
    json.dumps(payload)  # JSON-serializable


def test_face_track_attributes_match_attribute_schema():
    face = _face((300, 100, 360, 160), _unit(3), score=0.88)
    a = build_face_track_attributes(1005, face, linked_person_tracker_id=1001, zones=[1])
    assert a["trackerId"] == 1005 and a["objectType"] == "face" and a["confidence"] == 88
    assert a["faceMask"] == {"confidence": 88, "val": "face"}
    _assert_face_embed(a["faceEmbed"])
    assert a["linkedPersonTrackerID"] == 1001 and a["zone"] == [1]
    assert isinstance(a["blurness"], float) and set(a["facePose"]) == {"yaw", "pitch", "roll"}
    assert 0 <= a["qualityScore"] <= 100
    assert "linkedPersonTrackerID" not in build_face_track_attributes(1005, face)


# ------------------------------------------------------------------------------ helpers


def test_pose_and_square_crop():
    kps = ARCFACE_TEMPLATE * 2.0 + np.array([100.0, 50.0])
    pose = estimate_face_pose(kps)
    assert abs(pose["yaw"]) < 3 and abs(pose["pitch"]) < 3 and abs(pose["roll"]) < 1
    turned = kps.copy()
    turned[2, 0] += 40  # nose shifted toward the image right
    assert estimate_face_pose(turned)["yaw"] > 20
    tilted = kps.copy()
    tilted[1, 1] += 30  # right eye lower -> positive roll
    assert estimate_face_pose(tilted)["roll"] > 10

    jpeg = crop_square_face_jpeg(_jpeg(), (600, 440, 640, 480), padding=1.7)  # at the corner
    with Image.open(io.BytesIO(jpeg)) as im:
        assert im.size[0] == im.size[1] == 68  # clamped inside the frame, not squashed
    big = crop_square_face_jpeg(_jpeg(1920, 1080), (800, 300, 1100, 600), padding=1.7)
    with Image.open(io.BytesIO(big)) as im:
        assert im.size == (320, 320)


def test_link_person_tracker_containment_and_ambiguity():
    face = (480, 220, 60, 60)
    boxes = [
        (1_000, 1, [450, 180, 150, 700]),  # contains face
        (1_000, 2, [0, 0, 200, 500]),  # elsewhere
        (5_000, 3, [450, 180, 150, 700]),  # too far in time
    ]
    assert link_person_tracker(face, 1_100, boxes) == 1
    assert link_person_tracker(face, 1_100, boxes[1:2]) is None
    # Two identical overlapping person boxes -> ambiguous -> omitted
    assert link_person_tracker(face, 1_000, [(1_000, 1, [450, 180, 150, 700]), (1_000, 4, [450, 180, 150, 700])]) is None
    # Nearest timestamp per tracker wins
    moving = [(900, 5, [0, 0, 100, 100]), (1_050, 5, [450, 180, 150, 700])]
    assert link_person_tracker(face, 1_000, moving) == 5


def test_dedup_collapses_same_person_keeps_sharpest():
    alice = _unit(10)
    frames = [_jpeg(colour=(i * 40, 50, 50)) for i in range(3)]
    faces = [
        _face((300, 100, 360, 160), _unit(11, alice, 0.6), ts=1_000, image=frames[0], sharpness=30),
        _face((310, 105, 370, 165), _unit(12, alice, 0.6), ts=1_500, image=frames[1], sharpness=200),
        _face((320, 110, 380, 170), _unit(13, alice, 0.6), ts=2_000, image=frames[2], sharpness=60),
        _face((100, 100, 150, 150), _unit(99), ts=1_500, image=frames[1]),  # a different person
    ]
    person_boxes = [(1_500, 42, [470, 150, 150, 700]), (1_500, 43, [140, 180, 120, 700])]
    tracks = deduplicate_event_faces(faces, person_boxes=person_boxes)
    assert len(tracks) == 2
    a = next(t for t in tracks if len(t.observations) == 3)
    assert a.best.frame_ts == 1_500 and a.best.detection.sharpness == 200
    assert a.linked_person_tracker_id == 42
    other = next(t for t in tracks if t is not a)
    assert other.linked_person_tracker_id == 43
    assert {t.tracker_id for t in tracks} == {FACE_TRACKER_ID_BASE + 1, FACE_TRACKER_ID_BASE + 2}
    payload, images = build_face_inference_payload("c", "e", tracks)
    assert len(images) == 2 and len(payload["faceSnapshots"]) == 2
    assert [t["timestamp"] for t in payload["eventTracks"]] == [1_000, 1_500, 2_000]
    np.testing.assert_allclose(
        payload["faceAttrs"][str(a.tracker_id)]["faceEmbed"], a.best.embedding, atol=1e-5
    )


# ------------------------------------------------------------------------------ recognizer


class _FakeAnalyzer:
    model_id = "fake"

    def __init__(self, embedding: np.ndarray) -> None:
        self.embedding = embedding
        self.prepared = 0
        self.regions: list[Any] = []

    @property
    def ready(self) -> bool:
        return self.prepared > 0

    def prepare_sync(self) -> None:
        self.prepared += 1

    def detect(self, img, *, regions=None, full_frame=True):
        self.regions.append(list(regions or []))
        kps = ARCFACE_TEMPLATE + np.array([200.0, 100.0])
        return [
            FaceDetection((200, 100, 312, 212), 0.92, kps, img.size, yaw=0.0),
            FaceDetection((10, 10, 30, 30), 0.92, kps / 6, img.size, yaw=0.0),  # tiny -> rejected
        ]

    def embed_detections(self, img, dets, *, quality_only=True):
        for d in dets:
            d.sharpness = 120.0
            d.quality_ok = d.face_px >= 40
            d.reject_reason = "" if d.quality_ok else "small"
            if d.quality_ok:
                d.embedding = self.embedding


def _recognizer(tmp_path: Path) -> tuple[FaceRecognizer, _FakeAnalyzer]:
    cfg = FacesConfig(enabled=True, gallery_dir=str(tmp_path / "faces-missing"), model_dir=str(tmp_path / "m"))
    rec = FaceRecognizer(cfg)
    fake = _FakeAnalyzer(_unit(5))
    rec.analyzer = fake  # type: ignore[assignment]
    rec.gallery.analyzer = fake  # type: ignore[assignment]
    return rec, fake


async def test_recognizer_works_with_empty_gallery(tmp_path):
    rec, fake = _recognizer(tmp_path)
    assert not Path(rec.config.gallery_dir).exists()
    await rec.prepare()
    assert rec.ready and fake.prepared == 1 and rec.gallery.people == {}
    img = _jpeg()
    faces = rec.detect_faces_in_frame(img, [(0.1, 0.1, 0.6, 0.9)])
    assert len(faces) == 1 and faces[0].match is None and faces[0].embedding is not None
    assert faces[0].image is img and fake.regions[-1] == [(0.1, 0.1, 0.6, 0.9)]
    assert rec.detect_and_embed_frame == rec.detect_faces_in_frame
    result = rec.analyze_frames_sync([(1_000, img, []), (1_500, img, [])])
    assert result.quality_faces == 2 and result.unknown_quality_faces == 2 and not result.matches
    assert [f.frame_ts for f in result.faces] == [1_000, 1_500]
    assert result.rejected_reasons == {"small": 2}


# ------------------------------------------------------------------------------ AI Key


def _control(tmp_path: Path, *, enabled: bool, native: bool) -> ControlService:
    cfg = Config(state_dir=tmp_path)
    cfg.faces.enabled = enabled
    cfg.faces.native_protect = native
    cfg.resolve_defaults()

    async def handler(envelope):
        return {}

    return ControlService(
        cfg,
        DeviceStateStore(cfg.state_dir),
        client_ssl_context=ssl.create_default_context(),
        expected_fingerprint="00",
        job_handler=handler,
        queue_status=dict,
    )


@pytest.mark.parametrize(
    ("enabled", "native", "expected"),
    [(True, True, True), (True, False, False), (False, True, False), (False, False, False)],
)
def test_get_info_support_face_recognition(tmp_path, enabled, native, expected):
    info = _control(tmp_path, enabled=enabled, native=native).get_info()
    assert info["featureFlags"]["supportFaceRecognition"] == {"enabled": expected, "version": "v1"}


def test_native_protect_config_env(monkeypatch):
    assert FacesConfig().native_protect is True
    monkeypatch.setenv("KEYSTONE_FACES_NATIVE_PROTECT", "false")
    assert load_config().faces.native_protect is False


class _ScriptedRecognizer:
    """Returns pre-built faces bound to the actual frame bytes the worker scanned."""

    def __init__(self, cfg: FacesConfig) -> None:
        self.config = cfg
        self.ready = True
        self.last_error = None
        self.gallery = type("G", (), {"redact_names": staticmethod(lambda t: t)})()
        self.calls = 0

    async def analyze_frames(self, frames):
        self.calls += 1
        result = FaceEventResult(frames_scanned=len(frames))
        alice = _unit(21)
        for i, (ts, data, _regions) in enumerate(frames[:2]):
            face = _face((300, 100, 360, 160), _unit(30 + i, alice, 0.5), ts=ts, image=data, sharpness=100 + 50 * i)
            result.faces.append(face)
            result.quality_faces += 1
            result.unknown_quality_faces += 1
        return result


class _NoVision:
    enabled = False


class _Vocab:
    def map_event_tags(self, **_: Any) -> list[dict]:
        return []


class _Notifier:
    async def notify(self, **_: Any) -> None:
        return None


class _Embedder:
    async def embed_image_crops(self, image_bytes, regions):
        return [[1.0] + [0.0] * 767 for _ in regions]

    async def embed_text(self, text):
        return [1.0] + [0.0] * 767


class _Store:
    mac = "02AABBCCDDEE"


def _roi(tracker: int, ts: int, coord: list[float], kind: str) -> dict:
    """Protect personMeta / thumbnailMeta item shape."""
    return {"ts": ts, "roi": {"trackerId": tracker, "coord": coord, "objectType": kind, "confidence": 90}}


async def _run_keyframes(tmp_path: Path, body_extra: dict[str, Any], *, native: bool = True):
    received: list[Any] = []

    async def handler(request: web.Request) -> web.Response:
        form = await request.post()
        parts = {}
        for name, value in form.items():
            parts[name] = value.file.read() if hasattr(value, "file") else value
        received.append((dict(request.headers), parts))
        return web.json_response({})

    app = web.Application(client_max_size=32 * 1024 * 1024)
    app.router.add_post("/internal/aiprocessors/recognize-anything", handler)
    server = TestServer(app)
    await server.start_server()

    config = Config(state_dir=tmp_path / "state")
    config.faces.enabled = True
    config.faces.native_protect = native
    config.embeddings.enabled = True
    config.embeddings.backend = "clip"
    config.cameras = {}
    config.resolve_defaults()
    recognizer = _ScriptedRecognizer(config.faces)
    worker = WorkerService(
        config, _Store(), _NoVision(), _Embedder(), _Vocab(), _Notifier(),  # type: ignore[arg-type]
        client_ssl_context=None, media_fingerprint="", faces=recognizer,  # type: ignore[arg-type]
    )

    async def fake_fetch(url):
        return b"mp4"

    async def fake_extract(mp4, offset):
        return _jpeg(colour=(int(offset * 50) % 255, 80, 80))

    worker._fetch_bytes = fake_fetch  # type: ignore[method-assign]
    worker._extract_frame = fake_extract  # type: ignore[method-assign]
    worker._session = aiohttp.ClientSession()
    start = 1_796_230_000_000
    body = {
        "camera": "cam-g4",
        "event": "evt-42",
        "start": start,
        "end": start + 3000,
        "keyMoments": [start + 500],
        "reqUrl": "/internal/aiprocessors/video/export?camera=x&start=1&end=2&format=ubv",
        "personMeta": [_roi(12345, start + 500, [450, 180, 150, 700], "person")],
        **body_extra,
    }
    try:
        job = _QueuedJob(2, 0, "recognizeKeyFrames", body, str(server.make_url("/internal/aiprocessors/recognize-anything")), 0.0, 1e12)
        await worker._run_recognize_keyframes(job)
    finally:
        await worker._session.close()
        await server.close()
    return received


async def test_recognize_keyframes_uploads_ram_face_and_jpegs_together(tmp_path):
    received = await _run_keyframes(tmp_path, {"ramType": "videoWithRecognition"})
    assert len(received) == 1
    _headers, parts = received[0]
    ram = json.loads(parts["ram"])
    face = json.loads(parts["face"])
    validate_face_inference_schema(face)
    assert ram["eventId"] == face["eventId"] == "evt-42"
    assert face["cameraId"] == "cam-g4"
    # Same person across two frames -> one face track, linked to Protect's person tracker.
    assert list(face["faceAttrs"]) == [str(FACE_TRACKER_ID_BASE + 1)]
    attrs = face["faceAttrs"][str(FACE_TRACKER_ID_BASE + 1)]
    assert attrs["linkedPersonTrackerID"] == 12345
    # ram searchSnapshots tracker IDs never collide with face tracker IDs
    ram_tids = {
        s["trackerID"] for km in ram["keyMomentsTags"] for s in km.get("searchSnapshots", [])
    }
    assert ram_tids == {12345}
    assert not ram_tids & {int(t) for t in face["faceAttrs"]}
    face_jpeg = parts[str(FACE_TRACKER_ID_BASE + 1)]
    with Image.open(io.BytesIO(face_jpeg)) as im:
        assert im.format == "JPEG" and im.size[0] == im.size[1]
    assert "12345" in parts  # the regular person snapshot is still uploaded


async def test_recognize_keyframes_without_native_faces_keeps_legacy_upload(tmp_path):
    received = await _run_keyframes(tmp_path, {}, native=False)
    _headers, parts = received[0]
    assert "face" not in parts and str(FACE_TRACKER_ID_BASE + 1) not in parts
    assert "ram" in parts


# ------------------------------------------------------------------------------ AI Port


class _FakeDetector:
    async def detect(self, frame):
        return []


class _FakeFaceRecognizer:
    def __init__(self, faces: list[DetectedFace] | None = None) -> None:
        self.ready = True
        self.faces = faces or []
        self.calls: list[Any] = []

    def detect_faces_in_frame(self, frame, regions):
        self.calls.append((frame, list(regions)))
        return list(self.faces)


def _aiport(tmp_path: Path, *, recognizer: Any = None, native: bool = True) -> AiPortService:
    cfg = Config(state_dir=tmp_path / "state")
    cfg.aiport.enabled = True
    cfg.faces.enabled = True
    cfg.faces.native_protect = native
    cfg.resolve_defaults()
    return AiPortService(
        cfg, expected_fingerprint="0" * 64, detector=_FakeDetector(), face_recognizer=recognizer,  # type: ignore[arg-type]
    )


def _assert_live_face(payload, snapshots, expected: DetectedFace) -> str:
    person, face = payload["descriptors"]
    person_tid, face_tid = person["trackerID"], face["trackerID"]
    attrs = payload["trackerIDAttrMap"]
    assert attrs is not None
    assert set(attrs) == {str(person_tid), str(face_tid)}
    assert attrs[str(person_tid)] == {
        "objectType": "person",
        "confidence": person["confidenceLevel"],
        "zone": person["zones"],
        "trackerId": person_tid,
        "associatedFaceTrackerID": face_tid,
    }
    face_attr = attrs[str(face_tid)]
    assert face_attr["objectType"] == "face" and face_attr["trackerId"] == face_tid
    assert face_attr["linkedPersonTrackerID"] == person_tid
    _assert_face_embed(face_attr["faceEmbed"])
    np.testing.assert_allclose(face_attr["faceEmbed"], expected.embedding, atol=1e-5)

    (snapshot,) = payload["smartDetectSnapshots"]
    filename = snapshot["smartDetectSnapshot"]
    assert filename == f"smartdetectsnap_face_{payload['deviceID']}_{face_tid}_{face['firstShownTimeMs']}.jpg"
    assert snapshot["trackerID"] == face_tid and snapshot["smartDetectSnapshotType"] == "face"
    assert snapshot["clockBestWall"] == payload["clockWall"]
    assert snapshot["clockBestMonotonic"] == payload["clockStream"]
    assert snapshot["boundingBox"] == list(expected.box_1000())
    assert snapshot["smartDetectHeatmap"] == ""
    crop = snapshots.get(filename)
    assert crop is not None
    with Image.open(io.BytesIO(crop)) as im:
        assert im.format == "JPEG" and im.width == im.height
        assert im.size == (snapshot["smartDetectSnapshotWidth"], snapshot["smartDetectSnapshotHeight"])
    assert crop == expected.crop_jpeg()
    return filename


def test_aiport_features_advertise_face_only_when_enabled(tmp_path):
    assert "face" in _aiport(tmp_path / "a", recognizer=_FakeFaceRecognizer())._features_payload()["smartDetect"]
    assert "face" not in _aiport(tmp_path / "b", recognizer=None)._features_payload()["smartDetect"]
    assert "face" not in _aiport(tmp_path / "c", recognizer=_FakeFaceRecognizer(), native=False)._features_payload()["smartDetect"]


async def test_aiport_face_db_request_and_smart_detect_settings(tmp_path, caplog):
    svc = _aiport(tmp_path, recognizer=_FakeFaceRecognizer())
    caplog.set_level("DEBUG", logger="keystone.aiport")
    assert await svc._dispatch_rpc("UpdateFaceDBRequest", {"faces": []}) == {"status": "ok"}
    assert "unhandled" not in caplog.text

    cam = PairedCameraState(device_id="CAM1", stream_url="rtsp://127.0.0.1/s1")
    assert cam.enabled_types == {"person", "vehicle", "animal"}
    svc._cameras["CAM1"] = cam
    svc._ensure_analyzer = lambda c: None  # type: ignore[method-assign]
    await svc._dispatch_rpc("ChangeSmartDetectSettings", {"deviceID": "CAM1", "objectTypes": ["person", "face", "bogus"]})
    assert cam.enabled_types == {"person", "face"}

    off = _aiport(tmp_path / "off", recognizer=None)
    cam2 = PairedCameraState(device_id="CAM2", stream_url="rtsp://127.0.0.1/s2")
    off._cameras["CAM2"] = cam2
    off._handle_smart_detect_settings({"deviceID": "CAM2", "objectTypes": ["person", "face"]})
    assert cam2.enabled_types == {"person"}


def test_aiport_publishes_moved_face_with_unchanged_person_box():
    frame = _jpeg()
    person = Detection("person", 0.9, (450, 180, 150, 700), (0.45, 0.18, 0.60, 0.88))
    first = _face((300, 100, 350, 150), _unit(50), ts=None, image=frame)
    moved = _face((305, 100, 355, 150), _unit(50), ts=None, image=frame)
    tracker = SmartDetectTracker(device_id="CAM", snapshots=SnapshotRingBuffer())

    (enter,) = tracker.update([person], frame, wall_ms=1000, stream_ms=0, faces=[first])
    (moving,) = tracker.update([person], frame, wall_ms=1167, stream_ms=167, faces=[moved])
    assert moving["edgeType"] == "moving"
    _, face = moving["descriptors"]
    assert face["trackerID"] == enter["descriptors"][1]["trackerID"]
    assert face["coord"] == list(moved.box_1000())
    assert tracker.update([person], frame, wall_ms=1333, stream_ms=333) == []


async def test_aiport_publishes_first_face_during_moving(tmp_path, monkeypatch, caplog):
    svc = _aiport(tmp_path)
    cam = PairedCameraState(device_id="CAM1", stream_url="rtsp://x", enabled_types={"person", "face"})
    tracker = SmartDetectTracker(device_id=cam.device_id, snapshots=svc.snapshots, allowed_types=cam.enabled_types)
    frame = _jpeg()
    person = Detection("person", 0.95, (450, 180, 150, 700), (0.45, 0.18, 0.60, 0.88))
    moved = Detection("person", 0.88, (460, 180, 150, 700), (0.46, 0.18, 0.61, 0.88))
    face = _face((305, 100, 355, 150), _unit(50), ts=1600, image=frame)
    sent = []

    async def send(message_type, payload):
        sent.append((message_type, payload))
        return True

    monkeypatch.setattr(svc, "_send_msg", send)
    caplog.set_level("INFO", logger="keystone.aiport")
    (enter,) = tracker.update([person], frame, wall_ms=1000, stream_ms=0)
    assert enter["edgeType"] == "enter"
    assert enter["trackerIDAttrMap"] is None and enter["smartDetectSnapshots"] is None
    await svc._emit_smart_event(cam, enter)
    activity = list(svc.recent_activity)
    assert len(activity) == 1

    (moving,) = tracker.update([moved], frame, wall_ms=1600, stream_ms=600, faces=[face])
    assert moving["edgeType"] == "moving"
    _assert_live_face(moving, tracker.snapshots, face)
    assert moving["smartDetectSnapshotFullFoV"] == ""
    assert "smartDetectSnapshotFullFoVWidth" not in moving and "smartDetectSnapshotFullFoVHeight" not in moving
    await svc._emit_smart_event(cam, moving)

    (later,) = tracker.update([moved], frame, wall_ms=2200, stream_ms=1200)
    assert later["edgeType"] == "moving"
    assert later["trackerIDAttrMap"] is None and later["smartDetectSnapshots"] is None
    await svc._emit_smart_event(cam, later)
    assert sent == [("EventSmartDetect", payload) for payload in (enter, moving, later)]
    assert caplog.text.count("AI Port EventSmartDetect moving") == 1
    assert "AI Port EventSmartDetect moving cam=CAM1 objects=['face', 'person'] snaps=1" in caplog.text
    assert list(svc.recent_activity) == activity


@pytest.mark.parametrize(
    ("source_size", "source_box", "source_calls", "face_count"),
    [
        ((768, 576), (180, 120, 221, 161), 1, 2),
        ((768, 576), (180, 120, 219, 159), 1, 1),  # native box still too small
        ((768, 576), (260, 120, 302, 162), 1, 1),  # different face in the same head region
        ((640, 480), None, 0, 1),
        ((672, 504), None, 0, 1),  # even the enclosing source pixels cannot reach 40
        ((768, 400), None, 0, 1),  # different field of view
        (None, None, 0, 1),  # unreadable optional snapshot
    ],
)
async def test_aiport_retries_a_borderline_face_on_its_paired_snapshot(
    tmp_path, monkeypatch, source_size, source_box, source_calls, face_count
):
    rec, analyzer = _recognizer(tmp_path)
    await rec.prepare()
    svc = _aiport(tmp_path, recognizer=rec)
    cam = PairedCameraState(device_id="CAM1", stream_url="rtsp://x", enabled_types={"person", "face"})
    cam.tracker = SmartDetectTracker(cam.device_id, svc.snapshots)
    frame = _jpeg()
    snapshot = _jpeg(*source_size, colour=(30, 170, 55)) if source_size else b"broken JPEG"
    left = Detection("person", 0.9, (100, 100, 350, 800), (0.1, 0.1, 0.45, 0.9))
    right = Detection("person", 0.9, (550, 100, 350, 800), (0.55, 0.1, 0.9, 0.9))
    retried = []

    def detect(image, *, regions, full_frame):
        if full_frame:
            return [
                FaceDetection((400, 100, 450, 150), 0.94, ARCFACE_TEMPLATE, image.size),
                FaceDetection((405, 102, 438, 135), 0.97, ARCFACE_TEMPLATE, image.size),
                FaceDetection((150.25, 100, 183.19, 132.94), 0.88, ARCFACE_TEMPLATE, image.size),
            ]
        retried.append((image.size, regions))
        assert source_box is not None
        return [FaceDetection(source_box, 0.89, ARCFACE_TEMPLATE, image.size)]

    monkeypatch.setattr(analyzer, "detect", detect)
    faces = await svc._maybe_scan_faces(cam, [left, right], frame, 100, snapshot_frame=snapshot)
    assert retried == [(source_size, person_face_regions([left]))] * source_calls
    assert len(faces) == face_count and faces[0].image is frame
    if face_count == 2:
        assert faces[1].image is snapshot
        (enter,) = cam.tracker.update([left, right], snapshot, wall_ms=1000, stream_ms=0, faces=faces)
        (leave,) = cam.tracker.update([], b"", wall_ms=6000, stream_ms=5000)
        assert enter["edgeType"] == "enter" and len(enter["smartDetectSnapshots"]) == 2
        expected_by_box = {tuple(face.box_1000()): face for face in faces}
        names_by_edge = []
        for payload in (enter, leave):
            attrs = payload["trackerIDAttrMap"]
            face_snaps = [s for s in payload["smartDetectSnapshots"] if s["smartDetectSnapshotType"] == "face"]
            owners = set()
            names = {}
            for snap in face_snaps:
                face_id = snap["trackerID"]
                entry = attrs[str(face_id)]
                expected = expected_by_box[tuple(snap["boundingBox"])]
                owners.add(entry["linkedPersonTrackerID"])
                assert attrs[str(entry["linkedPersonTrackerID"])]["associatedFaceTrackerID"] == face_id
                _assert_face_embed(entry["faceEmbed"])
                np.testing.assert_allclose(entry["faceEmbed"], expected.embedding, atol=1e-5)
                assert snap["clockBestWall"] == 1000
                assert svc.snapshots.get(snap["smartDetectSnapshot"]) == expected.crop_jpeg()
                names[face_id] = snap["smartDetectSnapshot"]
            assert len(owners) == 2
            names_by_edge.append(names)
        assert names_by_edge[0] == names_by_edge[1]


async def test_source_retry_publishes_live_face_event_during_moving(tmp_path, monkeypatch, caplog):
    rec, analyzer = _recognizer(tmp_path)
    await rec.prepare()
    svc = _aiport(tmp_path, recognizer=rec)
    cam = PairedCameraState(device_id="CAM1", stream_url="rtsp://x", enabled_types={"person", "face"})
    cam.tracker = SmartDetectTracker(cam.device_id, svc.snapshots, allowed_types=cam.enabled_types)
    frame = _jpeg()
    snapshot = _jpeg(768, 576, colour=(30, 170, 55))
    person = Detection("person", 0.95, (100, 100, 350, 800), (0.1, 0.1, 0.45, 0.9))
    sent = []

    async def send(message_type, payload):
        sent.append((message_type, payload))
        return True

    def detect(image, *, regions, full_frame):
        box = (150.25, 100, 183.19, 132.94) if full_frame else (180, 120, 221, 161)
        return [FaceDetection(box, 0.89, ARCFACE_TEMPLATE, image.size)]

    monkeypatch.setattr(svc, "_send_msg", send)
    monkeypatch.setattr(analyzer, "detect", detect)
    caplog.set_level("INFO", logger="keystone.aiport")

    (enter,) = cam.tracker.update([person], snapshot, wall_ms=1000, stream_ms=0)
    assert enter["edgeType"] == "enter"
    assert enter["trackerIDAttrMap"] is None and enter["smartDetectSnapshots"] is None
    await svc._emit_smart_event(cam, enter)

    faces = await svc._maybe_scan_faces(cam, [person], frame, 100.0, snapshot_frame=snapshot)
    assert len(faces) == 1 and faces[0].image is snapshot
    activity = list(svc.recent_activity)
    assert [entry["kind"] for entry in activity] == ["face", "detection"]
    (moving,) = cam.tracker.update([person], snapshot, wall_ms=1600, stream_ms=600, faces=faces)
    assert moving["edgeType"] == "moving"
    live_filename = _assert_live_face(moving, svc.snapshots, faces[0])
    assert faces[0].crop_jpeg() != crop_square_face_jpeg(frame, (150, 100, 183, 133))
    await svc._emit_smart_event(cam, moving)

    (later,) = cam.tracker.update([person], snapshot, wall_ms=2200, stream_ms=1200)
    assert later["edgeType"] == "moving"
    assert later["trackerIDAttrMap"] is None and later["smartDetectSnapshots"] is None
    await svc._emit_smart_event(cam, later)

    (leave,) = cam.tracker.update([], b"", wall_ms=7200, stream_ms=6200)
    (face_snap,) = [s for s in leave["smartDetectSnapshots"] if s["smartDetectSnapshotType"] == "face"]
    assert face_snap["smartDetectSnapshot"] == live_filename
    assert svc.snapshots.get(live_filename) == faces[0].crop_jpeg()
    assert sent == [("EventSmartDetect", payload) for payload in (enter, moving, later)]
    assert caplog.text.count("AI Port EventSmartDetect moving") == 1
    assert "AI Port EventSmartDetect moving cam=CAM1 objects=['face', 'person'] snaps=1" in caplog.text
    assert list(svc.recent_activity) == activity


@pytest.mark.parametrize(("active_left", "retry_calls"), [(0.24, 0), (0.2625, 1)])
async def test_source_retry_cannot_attach_a_stationary_persons_face_to_a_neighbour(
    tmp_path, monkeypatch, active_left, retry_calls
):
    rec, analyzer = _recognizer(tmp_path)
    await rec.prepare()
    svc = _aiport(tmp_path, recognizer=rec)
    cam = PairedCameraState(device_id="CAM1", stream_url="rtsp://x", enabled_types={"person", "face"})
    cam.tracker = SmartDetectTracker(cam.device_id, svc.snapshots)
    stationary = Detection("person", 0.95, (90, 100, 500, 700), (0.09, 0.1, 0.59, 0.8))
    moving = Detection("person", 0.95, (round(active_left * 1000), 100, 500, 700),
                       (active_left, 0.1, active_left + 0.5, 0.8))
    cam.tracker.seed_baseline([stationary], wall_ms=1000)
    calls = []

    def detect(image, *, regions, full_frame):
        calls.append(full_frame)
        box = (144, 100, 176.94, 132.94) if full_frame else (182, 120, 224, 162)
        return [FaceDetection(box, 0.90, ARCFACE_TEMPLATE, image.size)]

    monkeypatch.setattr(analyzer, "detect", detect)
    frame = _jpeg()
    people = [stationary, moving]
    faces = await svc._maybe_scan_faces(cam, people, frame, 100, snapshot_frame=_jpeg(768, 576))
    cam.tracker.update(people, frame, faces=faces, wall_ms=2000, stream_ms=1000)
    (leave,) = cam.tracker.update([], b"", wall_ms=7000, stream_ms=6000)
    assert [s["smartDetectSnapshotType"] for s in leave["smartDetectSnapshots"]] == ["person"]
    assert faces == [] and calls == [True] + [False] * retry_calls


async def test_onvif_motion_replay_retries_borderline_face_on_paired_snapshot(tmp_path, monkeypatch):
    rec, analyzer = _recognizer(tmp_path)
    await rec.prepare()
    svc = _aiport(tmp_path, recognizer=rec)
    svc.config.aiport.detect_fps = 1
    svc.config.aiport.analyze_max_width = FRAME_W
    svc.config.aiport.snapshot_max_width = 768
    svc.config.acceleration.ffmpeg_hwaccel = "none"
    cam = PairedCameraState(device_id="CAM1", stream_url="rtsp://x", enabled_types={"person", "face"})
    cam.tracker = SmartDetectTracker(cam.device_id, svc.snapshots, allowed_types=cam.enabled_types)
    svc._cameras[cam.device_id] = cam

    video = cam.motion_video = MotionVideoBuffer()
    cam.camera_motion_selected = cam.motion_uses_relay_clock = True
    cam.motion_subscription = "subscribed"
    base_mono = int(time.monotonic() * 1000) - 5000
    base_wall = int(time.time() * 1000) - 5000

    def current_clocks():
        elapsed = int(time.monotonic() * 1000) - base_mono
        return base_wall + elapsed, elapsed

    cam.relay = SimpleNamespace(running=True, restarts=0, current_clocks=current_clocks)
    avcc = b"\x17\x00\x00\x00\x00\x01\x42\x00\x1e\xff\xe1\x00\x01\x67\x01\x00\x01\x68"
    for ts in (0, 1000, 2000):
        body = (b"\x17" if ts == 0 else b"\x27") + b"\x01\x00\x00\x00\x00\x00\x00\x01" + (b"\x65" if ts == 0 else b"\x41")
        video.append(avcc, build_flv_tag(9, body, ts), ts == 0, ts, base_mono + ts)
    cam.motion_edges.append((False, base_mono + 200))

    waits = 0

    async def wait_motion():
        nonlocal waits
        waits += 1
        assert cam.waiting_for_motion and cam.snapshot_frames is None
        if waits == 1:
            cam.motion_edges.extend([(True, base_mono + 800), (False, base_mono + 1800)])
        else:
            svc._cameras.clear()

    monkeypatch.setattr(video.motion_changed, "wait", wait_motion)

    empty_small = _jpeg(colour=(10, 10, 10))
    active_buf = io.BytesIO()
    with Image.open(io.BytesIO(empty_small)) as person_img:
        person_img.paste((220, 80, 60), (64, 48, 288, 432))
        person_img.save(active_buf, format="JPEG", quality=85)
    small = [empty_small, active_buf.getvalue(), empty_small]
    big = [
        _jpeg(768, 576, colour=(10, 10, 10)),
        _jpeg(768, 576, colour=(30, 170, 55)),
        _jpeg(768, 576, colour=(200, 30, 30)),
    ]
    frames = iter(zip(small, big, strict=True))
    person = Detection("person", 0.95, (100, 100, 350, 800), (0.1, 0.1, 0.45, 0.9))
    sent = []
    retried = []
    spawned = 0
    writers = []

    async def send(message_type, payload):
        sent.append((message_type, payload))
        return True

    async def detect_objects(frame):
        assert frame == small[1]
        return [person]

    def detect_faces(image, *, regions, full_frame):
        if full_frame:
            return [FaceDetection((150.25, 100, 183.19, 132.94), 0.89, ARCFACE_TEMPLATE, image.size)]
        retried.append((image.size, regions))
        return [FaceDetection((180, 120, 221, 161), 0.89, ARCFACE_TEMPLATE, image.size)]

    async def fake_exec(*args, **kwargs):
        nonlocal spawned
        spawned += 1
        (fd,) = kwargs["pass_fds"]
        assert "pipe:0" in args and f"pipe:{fd}" in args
        writer = os.dup(fd)
        writers.append(writer)

        async def next_frame(_size):
            item = next(frames, None)
            if item is None:
                return b""
            await asyncio.to_thread(os.write, writer, item[1])
            return item[0]

        return SimpleNamespace(
            stdin=SimpleNamespace(write=lambda _b: None, drain=AsyncMock(), close=lambda: None),
            stdout=SimpleNamespace(read=next_frame),
            stderr=None,
            returncode=0,
            wait=AsyncMock(return_value=0),
        )

    monkeypatch.setattr(svc, "_send_msg", send)
    monkeypatch.setattr(svc.detector, "detect", detect_objects)
    monkeypatch.setattr(analyzer, "detect", detect_faces)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    try:
        await asyncio.wait_for(svc._analyze_camera_loop(cam), timeout=5)
    finally:
        for fd in writers:
            os.close(fd)

    assert spawned == 1 and waits == 2 and cam.snapshot_frames is None
    assert retried == [((768, 576), person_face_regions([person]))]
    assert [fn for fn, _ in sent] == ["EventSmartDetect", "EventSmartDetect"]
    (_, enter), (_, leave) = sent
    assert (enter["edgeType"], enter["clockStream"]) == ("enter", 800)
    assert (leave["edgeType"], leave["clockStream"]) == ("leave", 1800)
    person_desc, face_desc = enter["descriptors"]
    assert enter["trackerIDAttrMap"][str(face_desc["trackerID"])]["linkedPersonTrackerID"] == person_desc["trackerID"]
    (live_snap,) = enter["smartDetectSnapshots"]
    assert live_snap["smartDetectSnapshotType"] == "face"
    assert live_snap["trackerID"] == face_desc["trackerID"]
    assert live_snap["clockBestMonotonic"] == 1000
    assert live_snap["clockBestWall"] - enter["clockWall"] == 200
    live_name = live_snap["smartDetectSnapshot"]
    expected_crop = crop_square_face_jpeg(big[1], (180, 120, 221, 161))
    assert svc.snapshots.get(live_name) == expected_crop
    assert expected_crop != crop_square_face_jpeg(big[0], (180, 120, 221, 161))
    assert expected_crop != crop_square_face_jpeg(small[1], (150, 100, 183, 133))
    (leave_face,) = [s for s in leave["smartDetectSnapshots"] if s["smartDetectSnapshotType"] == "face"]
    assert leave_face["smartDetectSnapshot"] == live_name
    assert svc.snapshots.get(leave_face["smartDetectSnapshot"]) == expected_crop


async def test_aiport_emits_face_track_with_embedding_and_crop(tmp_path):
    frame = _jpeg()
    person = Detection("person", 0.9, (450, 180, 150, 700), (0.45, 0.18, 0.60, 0.88))
    # Face box inside the person's head area (pixels in a 640x480 frame)
    upgraded_frame = _jpeg(colour=(30, 170, 55))
    good = _face((300, 100, 350, 150), _unit(50), ts=None, image=upgraded_frame, score=0.9, sharpness=150)
    weak = _face((300, 100, 350, 150), _unit(51, _unit(50), 0.3), ts=None, image=frame, score=0.7, sharpness=30)
    rec = _FakeFaceRecognizer([weak])
    svc = _aiport(tmp_path, recognizer=rec)
    cam = PairedCameraState(device_id="CAM1", stream_url="rtsp://x", enabled_types={"person", "face"})
    cam.tracker = SmartDetectTracker(device_id="CAM1", snapshots=svc.snapshots, allowed_types=set(cam.enabled_types))
    svc.snapshots = cam.tracker.snapshots
    tracker = cam.tracker

    # No person -> no scan; person -> scan with head-and-shoulders region
    assert await svc._maybe_scan_faces(cam, [], frame, 100.0) is None
    faces = await svc._maybe_scan_faces(cam, [person], frame, 100.0)
    assert faces == [weak] and len(rec.calls) == 1
    (x1, y1, x2, y2), = rec.calls[0][1]
    assert x1 < 0.45 and x2 > 0.60 and y1 < 0.18 and y2 < 0.88
    # Rate limited within 1.5 s
    assert await svc._maybe_scan_faces(cam, [person], frame, 101.0) is None

    ev = tracker.update([person], frame, wall_ms=1_000, stream_ms=10, faces=faces)
    assert [e["edgeType"] for e in ev] == ["enter"]
    enter_types = [d["objectType"] for d in ev[0]["descriptors"]]
    assert enter_types == ["person", "face"]
    person_tid = ev[0]["descriptors"][0]["trackerID"]
    face_desc = ev[0]["descriptors"][1]
    face_tid = face_desc["trackerID"]
    assert face_tid != person_tid
    assert face_desc["attributes"]["faceMask"]["val"] == "face"
    assert face_desc["coord"] == list(good.box_1000())
    live_filename = _assert_live_face(ev[0], svc.snapshots, weak)
    live_crop = svc.snapshots.get(live_filename)

    # A sharper frame of the same face upgrades the track (same face tracker ID)
    rec.faces = [good]
    faces2 = await svc._maybe_scan_faces(cam, [person], upgraded_frame, 102.0)
    (moving,) = tracker.update([person], upgraded_frame, wall_ms=1_600, stream_ms=610, faces=faces2)
    assert moving["edgeType"] == "moving"
    assert moving["smartDetectSnapshots"] is None and moving["trackerIDAttrMap"] is None
    assert svc.snapshots.get(live_filename) == live_crop
    assert tracker._tracks[person_tid].face is good
    assert tracker._tracks[person_tid].face_tracker_id == face_tid
    # Sharp frontal face captured -> stop re-scanning this person
    assert good.quality_score >= tracker.face_good_quality
    assert await svc._maybe_scan_faces(cam, [person], frame, 110.0) is None

    leave = tracker.update([], frame, wall_ms=6_000, stream_ms=5_000)
    assert [e["edgeType"] for e in leave] == ["leave"]
    payload = leave[0]
    snaps = {s["trackerID"]: s for s in payload["smartDetectSnapshots"]}
    face_snap = snaps[face_tid]
    assert face_snap["smartDetectSnapshotType"] == "face"
    assert face_snap["clockBestWall"] == 1_600
    assert face_snap["boundingBox"] == list(good.box_1000())
    assert face_snap["smartDetectSnapshot"] == live_filename
    crop = svc.snapshots.get(face_snap["smartDetectSnapshot"])
    assert crop is not None
    assert crop == good.crop_jpeg() and crop != live_crop
    with Image.open(io.BytesIO(crop)) as im:
        assert im.size[0] == im.size[1]
    attrs = payload["trackerIDAttrMap"]
    face_attr = attrs[str(face_tid)]
    assert face_attr["objectType"] == "face" and face_attr["trackerId"] == face_tid
    _assert_face_embed(face_attr["faceEmbed"])
    np.testing.assert_allclose(face_attr["faceEmbed"], good.embedding, atol=1e-5)
    assert face_attr["linkedPersonTrackerID"] == person_tid
    assert face_attr["faceMask"] == {"confidence": 90, "val": "face"}
    assert attrs[str(person_tid)]["associatedFaceTrackerID"] == face_tid
    assert {d["objectType"] for d in payload["descriptors"]} == {"person", "face"}


def test_aiport_face_support_preserves_person_only_event():
    frame = _jpeg()
    person = Detection("person", 0.9, (450, 180, 150, 700), (0.45, 0.18, 0.60, 0.88))
    normal = SmartDetectTracker(device_id="CAM", snapshots=SnapshotRingBuffer(), allowed_types={"person"})
    face_enabled = SmartDetectTracker(
        device_id="CAM", snapshots=SnapshotRingBuffer(), allowed_types={"person", "face"},
    )
    for detections, wall_ms, edge in [([person], 1000, "enter"), ([person], 1600, "moving"), ([], 6000, "leave")]:
        (actual,) = face_enabled.update(detections, frame, wall_ms=wall_ms, stream_ms=wall_ms - 1000, faces=[])
        assert [actual] == normal.update(detections, frame, wall_ms=wall_ms, stream_ms=wall_ms - 1000)
        assert actual["edgeType"] == edge
        if edge != "leave":
            assert actual["trackerIDAttrMap"] is None and actual["smartDetectSnapshots"] is None


def test_aiport_face_snapshots_from_cameras_sharing_a_cache_do_not_collide():
    shared = SnapshotRingBuffer()
    person = Detection("person", 0.9, (450, 180, 150, 700), (0.45, 0.18, 0.60, 0.88))
    published = {}
    for device_id, colour in (("CAM1", (90, 120, 150)), ("CAM2", (30, 170, 55))):
        frame = _jpeg(colour=colour)
        face = _face((300, 100, 350, 150), _unit(50), ts=1000, image=frame)
        tracker = SmartDetectTracker(device_id=device_id, snapshots=shared, allowed_types={"person", "face"})
        (enter,) = tracker.update([person], frame, wall_ms=1000, stream_ms=0, faces=[face])
        (snapshot,) = enter["smartDetectSnapshots"]
        published[device_id] = (snapshot["trackerID"], snapshot["smartDetectSnapshot"], face.crop_jpeg())

    (tid1, name1, crop1), (tid2, name2, crop2) = published.values()
    assert tid1 == tid2 and name1 != name2  # both cameras number tracks from the same start
    assert shared.get(name1) == crop1 and shared.get(name2) == crop2 and crop1 != crop2


async def test_aiport_face_scan_requires_face_type_enabled(tmp_path):
    rec = _FakeFaceRecognizer()
    svc = _aiport(tmp_path, recognizer=rec)
    cam = PairedCameraState(device_id="CAM1", stream_url="rtsp://x")  # default: no "face"
    cam.tracker = SmartDetectTracker(device_id="CAM1", snapshots=SnapshotRingBuffer())
    person = Detection("person", 0.9, (450, 180, 150, 700), (0.45, 0.18, 0.60, 0.88))
    assert await svc._maybe_scan_faces(cam, [person], _jpeg(), 100.0) is None
    assert rec.calls == []
    # Person events without faces are unchanged
    ev = cam.tracker.update([person], _jpeg(), wall_ms=1_000, stream_ms=0)
    assert [d["objectType"] for d in ev[0]["descriptors"]] == ["person"]
