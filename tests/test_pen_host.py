"""Tests for pen_host's Neo V2 packet framing and dot decoding."""

import json
import struct

import pytest

import pen_host
from pen_host import PK_DLE, PK_ETX, PK_STX, PenProtocol, _build, _escape, _unescape


def _dot_payload(pressure: int, xi: int, yi: int, xf: int = 0, yf: int = 0) -> bytes:
    """Build an ONLINE_NEW_PEN_DOT_EVENT payload (count, tdelta, p, x, y, xf, yf)."""
    return bytes([1, 0]) + struct.pack("<HHH", pressure, xi, yi) + bytes([xf, yf])


@pytest.fixture
def proto(tmp_path, monkeypatch):
    monkeypatch.setattr(pen_host, "STROKE_FILE", tmp_path / "strokes.jsonl")
    return PenProtocol()


def _written(tmp_path):
    path = tmp_path / "strokes.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines()]


# ── Framing ──────────────────────────────────────────────────────────────────


class TestFraming:
    def test_escape_roundtrip_with_reserved_bytes(self):
        data = bytes([0x01, PK_STX, PK_ETX, PK_DLE, 0xFF])
        escaped = _escape(data)
        assert PK_STX not in escaped and PK_ETX not in escaped
        assert _unescape(escaped) == data

    def test_plain_bytes_unchanged(self):
        assert _escape(b"\x01\x02\x03") == b"\x01\x02\x03"

    def test_build_wraps_cmd_length_payload(self):
        packet = _build(0x11, b"\x05")
        assert packet[0] == PK_STX and packet[-1] == PK_ETX
        assert _unescape(packet[1:-1]) == bytes([0x11]) + struct.pack("<H", 1) + b"\x05"


# ── Dot decoding ─────────────────────────────────────────────────────────────


class TestHandleDot:
    def test_decodes_pressure_and_coordinates(self, proto, tmp_path):
        proto._handle_dot(_dot_payload(pressure=999, xi=12, yi=34, xf=50, yf=25))
        (dot,) = _written(tmp_path)
        assert dot["pressure"] == 999
        assert dot["x"] == pytest.approx(12.50)
        assert dot["y"] == pytest.approx(34.25)
        assert dot["type"] == "dot"
        assert isinstance(dot["ts"], float)

    def test_max_values(self, proto, tmp_path):
        proto._handle_dot(_dot_payload(0xFFFF, 0xFFFF, 0xFFFF, 99, 99))
        (dot,) = _written(tmp_path)
        assert dot["pressure"] == 0xFFFF
        assert dot["x"] == pytest.approx(0xFFFF + 0.99)

    def test_short_payload_ignored(self, proto, tmp_path):
        proto._handle_dot(bytes(9))
        assert _written(tmp_path) == []


# ── Notification stream → dispatch ───────────────────────────────────────────


class TestNotifyStream:
    def test_dot_event_split_across_notifications(self, proto, tmp_path):
        packet = _build(pen_host.EVT_NEW_DOT, _dot_payload(500, 1, 2))
        proto.on_notify(None, bytearray(packet[:4]))
        assert _written(tmp_path) == []  # incomplete — waits for ETX
        proto.on_notify(None, bytearray(packet[4:]))
        assert len(_written(tmp_path)) == 1

    def test_garbage_before_stx_is_skipped(self, proto, tmp_path):
        packet = _build(pen_host.EVT_DOT, _dot_payload(1, 2, 3))
        proto.on_notify(None, bytearray(b"\x00\x42" + packet))
        assert len(_written(tmp_path)) == 1

    def test_version_response_queues_settings_request(self, proto):
        proto.on_notify(None, bytearray(_build(pen_host.RSP_VERSION)))
        assert proto._writes.get_nowait() == _build(pen_host.CMD_SETTING_INFO_REQUEST)
