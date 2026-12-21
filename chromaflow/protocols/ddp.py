"""DDP (Distributed Display Protocol) encoder, per the 3waylabs specification.

Header layout (10 bytes):
  byte 0   flags: VV x T S R Q P  (VV=01 version 1; P = Push)
  byte 1   sequence number 1..15 in the low nibble (0 = unused)
  byte 2   data type (C R TTT SSS): RGB 8-bit = 0x0B, RGBW 8-bit = 0x1B
  byte 3   destination ID (1 = default output device)
  byte 4-7 data offset in bytes, 32-bit big endian
  byte 8-9 data length in bytes, 16-bit big endian
  data     payload

Payload is fragmented into packets of up to 1440 bytes (480 RGB pixels); the
last packet carries the Push flag when push is enabled.
"""

from __future__ import annotations

DDP_PORT = 4048
DDP_HEADER_LEN = 10
DDP_MAX_PAYLOAD = 1440  # bytes per packet
DDP_MAX_PAYLOAD_PIXELS = 480

FLAG_VERSION1 = 0x40
FLAG_PUSH = 0x01
FLAG_QUERY = 0x02
FLAG_REPLY = 0x04

DDP_DATA_TYPE_RGB = 0x0B  # TTT=001 RGB, SSS=011 8-bit/channel
DDP_DATA_TYPE_RGBW = 0x1B  # TTT=011 RGBW, SSS=011 8-bit/channel
DDP_DATA_TYPE_MAP = {3: DDP_DATA_TYPE_RGB, 4: DDP_DATA_TYPE_RGBW}


def build_ddp_packet(data: bytes, *, offset: int = 0, sequence: int = 1,
                     data_type: int = DDP_DATA_TYPE_RGB, destination_id: int = 1,
                     push: bool = False, query: bool = False) -> bytes:
    """Build one DDP packet. Validates all field ranges."""
    if not isinstance(data, (bytes, bytearray)):
        raise ValueError("DDP data must be bytes")
    if len(data) > DDP_MAX_PAYLOAD:
        raise ValueError(f"DDP payload {len(data)} exceeds {DDP_MAX_PAYLOAD} bytes")
    if offset < 0 or offset > 0xFFFFFFFF:
        raise ValueError("DDP offset must fit in 32 bits")
    if offset + len(data) > 0xFFFFFFFF:
        raise ValueError("DDP offset + length exceeds 32-bit range")
    if not 0 <= sequence <= 15:
        raise ValueError("DDP sequence must be 0..15")
    if not 1 <= destination_id <= 255:
        raise ValueError("DDP destination id must be 1..255")
    if data_type not in (DDP_DATA_TYPE_RGB, DDP_DATA_TYPE_RGBW):
        raise ValueError("unsupported DDP data type")
    flags = FLAG_VERSION1
    if push:
        flags |= FLAG_PUSH
    if query:
        flags |= FLAG_QUERY
    header = bytes([
        flags,
        sequence & 0x0F,
        data_type,
        destination_id,
    ]) + offset.to_bytes(4, "big") + len(data).to_bytes(2, "big")
    return header + bytes(data)


def decode_ddp_packet(packet: bytes) -> dict:
    """Decode a DDP packet (used by tests and simulated receivers)."""
    if len(packet) < DDP_HEADER_LEN:
        raise ValueError("DDP packet shorter than 10-byte header")
    flags = packet[0]
    version = (flags >> 6) & 0x03
    if version != 1:
        raise ValueError(f"unsupported DDP version {version}")
    data_type = packet[2]
    offset = int.from_bytes(packet[4:8], "big")
    length = int.from_bytes(packet[8:10], "big")
    if len(packet) != DDP_HEADER_LEN + length:
        raise ValueError("DDP header length does not match payload")
    return {
        "flags": flags,
        "version": version,
        "push": bool(flags & FLAG_PUSH),
        "query": bool(flags & FLAG_QUERY),
        "reply": bool(flags & FLAG_REPLY),
        "sequence": packet[1] & 0x0F,
        "data_type": data_type,
        "destination_id": packet[3],
        "offset": offset,
        "length": length,
        "data": bytes(packet[DDP_HEADER_LEN:]),
    }


class DDPFrameEncoder:
    """Stateful DDP frame encoder: fragments a full device buffer and tracks sequence."""

    def __init__(self, *, channels: int = 3, payload_pixels: int = 480, base_offset_pixels: int = 0,
                 destination_id: int = 1, push: bool = True):
        if channels not in (3, 4):
            raise ValueError("DDP channels must be 3 (RGB) or 4 (RGBW)")
        if not 1 <= payload_pixels <= DDP_MAX_PAYLOAD_PIXELS:
            raise ValueError(f"payload_pixels must be 1..{DDP_MAX_PAYLOAD_PIXELS}")
        if payload_pixels * channels > DDP_MAX_PAYLOAD:
            raise ValueError("payload_pixels * channels exceeds DDP payload limit")
        self.channels = channels
        self.payload_pixels = payload_pixels
        self.base_offset_bytes = base_offset_pixels * channels
        self.destination_id = destination_id
        self.push = push
        self.data_type = DDP_DATA_TYPE_MAP[channels]
        self.sequence = 1

    def next_sequence(self) -> int:
        seq = self.sequence
        self.sequence = 1 if seq >= 15 else seq + 1
        return seq

    def encode(self, pixel_bytes: bytes) -> list[bytes]:
        """Encode a whole frame; returns ordered UDP packets."""
        if len(pixel_bytes) % self.channels != 0:
            raise ValueError("frame length is not a multiple of channel count")
        chunk_bytes = self.payload_pixels * self.channels
        packets: list[bytes] = []
        pos = 0
        total = len(pixel_bytes)
        if total == 0:
            return packets
        while pos < total:
            chunk = pixel_bytes[pos : pos + chunk_bytes]
            is_last = pos + len(chunk) >= total
            seq = self.next_sequence()
            packets.append(build_ddp_packet(
                chunk,
                offset=self.base_offset_bytes + pos,
                sequence=seq,
                data_type=self.data_type,
                destination_id=self.destination_id,
                push=bool(self.push and is_last),
            ))
            pos += len(chunk)
        return packets


def encode_ddp_frame(pixel_bytes: bytes, **kwargs) -> list[bytes]:
    return DDPFrameEncoder(**kwargs).encode(pixel_bytes)
