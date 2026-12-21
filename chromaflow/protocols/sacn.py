"""ANSI E1.31 (sACN) data packet encoder and channel layout helpers.

Packet layout follows ANSI E1.31-2018:
  Root Layer (offset 0):  preamble 0x0010, post-amble 0x0000,
      12-byte ACN identifier, flags/length, vector, CID
  Framing Layer (offset 38): flags/length, vector, 64-byte source name,
      priority, sync address, sequence, options, universe
  DMP Layer (offset 115): flags/length, vector, address/data type 0xa1,
      first property address 0, address increment 1, property value count,
      start code, then up to 512 DMX slots.

Stream termination: send three data packets with the Stream_Terminated
option bit (0x40) set (E1.31 6.2.6 / 12.2).
"""

from __future__ import annotations

import hashlib
import uuid

SACN_PORT = 5568
ACN_PACKET_IDENTIFIER = bytes(
    [0x41, 0x53, 0x43, 0x2D, 0x45, 0x31, 0x2E, 0x31, 0x37, 0x00, 0x00, 0x00]
)
VECTOR_ROOT_E131_DATA = 0x00000004
VECTOR_E131_DATA_PACKET = 0x00000002
VECTOR_DMP_SET_PROPERTY = 0x00000002
VECTOR_ROOT_E131_EXTENDED = 0x00000008

SACN_OPT_PREVIEW = 0x80
SACN_OPT_STREAM_TERMINATED = 0x40
SACN_OPT_FORCE_SYNC = 0x20

SACN_MIN_UNIVERSE = 1
SACN_MAX_UNIVERSE = 63999
SACN_HEADER_LEN = 126  # bytes before the first DMX slot (125 + start code)

_CID_NAMESPACE = uuid.UUID("0f9a3a0a-3c5f-5b6d-9d0e-1a2b3c4d5e6f")


def make_cid(identity: str) -> bytes:
    """Deterministic 16-byte CID (component identifier) for a source identity."""
    return uuid.uuid5(_CID_NAMESPACE, f"chromaflow-source:{identity}").bytes


def multicast_group(universe: int) -> str:
    """Per-universe sACN multicast group 239.255.(u>>8).(u&255)."""
    if not SACN_MIN_UNIVERSE <= universe <= SACN_MAX_UNIVERSE:
        raise ValueError(f"sACN universe must be {SACN_MIN_UNIVERSE}..{SACN_MAX_UNIVERSE}")
    return f"239.255.{(universe >> 8) & 0xFF}.{universe & 0xFF}"


def _flags_length(total_bytes: int, start_offset: int) -> bytes:
    pdu_len = total_bytes - start_offset
    if not 0 < pdu_len <= 0x0FFF:
        raise ValueError("E1.31 PDU length exceeds 12-bit field")
    return (0x7000 | pdu_len).to_bytes(2, "big")


def build_sacn_packet(*, cid: bytes, source_name: str, universe: int, dmx: bytes,
                      sequence: int = 0, priority: int = 100, options: int = 0,
                      sync_address: int = 0, start_code: int = 0) -> bytes:
    """Build one E1.31 data packet. `dmx` holds up to 512 slot values (no start code)."""
    if len(cid) != 16:
        raise ValueError("CID must be 16 bytes")
    if not SACN_MIN_UNIVERSE <= universe <= SACN_MAX_UNIVERSE:
        raise ValueError(f"sACN universe must be 1..63999, got {universe}")
    if not 0 <= priority <= 200:
        raise ValueError("sACN priority must be 0..200")
    if not 0 <= sequence <= 255:
        raise ValueError("sACN sequence must be 0..255")
    if not 0 <= options <= 255:
        raise ValueError("sACN options must be a byte")
    if not 0 <= sync_address <= 63999:
        raise ValueError("sACN sync address must be 0..63999")
    if not isinstance(dmx, (bytes, bytearray)) or len(dmx) > 512:
        raise ValueError("sACN DMX payload must be at most 512 slots")
    if not 0 <= start_code <= 255:
        raise ValueError("sACN start code must be a byte")
    if not isinstance(source_name, str) or not source_name:
        raise ValueError("source name must be a non-empty string")
    name_bytes = source_name.encode("utf-8")
    if len(name_bytes) > 63:
        raise ValueError("source name must be at most 63 UTF-8 bytes")
    if any(b < 32 for b in name_bytes):
        raise ValueError("source name must not contain control characters")

    total = SACN_HEADER_LEN + len(dmx)
    buf = bytearray(total)
    # Root layer
    buf[0:2] = (0x0010).to_bytes(2, "big")
    buf[2:4] = (0x0000).to_bytes(2, "big")
    buf[4:16] = ACN_PACKET_IDENTIFIER
    buf[16:18] = _flags_length(total, 16)
    buf[18:22] = VECTOR_ROOT_E131_DATA.to_bytes(4, "big")
    buf[22:38] = cid
    # Framing layer
    buf[38:40] = _flags_length(total, 38)
    buf[40:44] = VECTOR_E131_DATA_PACKET.to_bytes(4, "big")
    buf[44 : 44 + len(name_bytes)] = name_bytes  # remainder stays NUL-padded to 64 bytes
    buf[108] = priority
    buf[109:111] = sync_address.to_bytes(2, "big")
    buf[111] = sequence
    buf[112] = options
    buf[113:115] = universe.to_bytes(2, "big")
    # DMP layer
    buf[115:117] = _flags_length(total, 115)
    buf[117] = VECTOR_DMP_SET_PROPERTY
    buf[118] = 0xA1
    buf[119:121] = (0x0000).to_bytes(2, "big")
    buf[121:123] = (0x0001).to_bytes(2, "big")
    buf[123:125] = (len(dmx) + 1).to_bytes(2, "big")
    buf[125] = start_code
    buf[126:] = dmx
    return bytes(buf)


def decode_sacn_packet(packet: bytes) -> dict:
    """Decode an E1.31 data packet (used by tests and simulated receivers)."""
    if len(packet) < SACN_HEADER_LEN:
        raise ValueError("sACN packet shorter than header")
    if bytes(packet[4:16]) != ACN_PACKET_IDENTIFIER:
        raise ValueError("not an ACN packet (bad identifier)")
    if int.from_bytes(packet[18:22], "big") != VECTOR_ROOT_E131_DATA:
        raise ValueError("not an E1.31 data packet")
    if int.from_bytes(packet[40:44], "big") != VECTOR_E131_DATA_PACKET:
        raise ValueError("unsupported E1.31 framing vector")
    if packet[118] != 0xA1:
        raise ValueError("unsupported DMP address/data type")
    root_len = int.from_bytes(packet[16:18], "big") & 0x0FFF
    if root_len != len(packet) - 16:
        raise ValueError("root layer length mismatch")
    framing_len = int.from_bytes(packet[38:40], "big") & 0x0FFF
    if framing_len != len(packet) - 38:
        raise ValueError("framing layer length mismatch")
    dmp_len = int.from_bytes(packet[115:117], "big") & 0x0FFF
    if dmp_len != len(packet) - 115:
        raise ValueError("DMP layer length mismatch")
    source_raw = bytes(packet[44:108])
    source_name = source_raw.split(b"\x00", 1)[0].decode("utf-8", errors="replace")
    count = int.from_bytes(packet[123:125], "big")
    if count != len(packet) - 125:
        raise ValueError("DMP property value count mismatch")
    return {
        "cid": bytes(packet[22:38]),
        "source_name": source_name,
        "priority": packet[108],
        "sync_address": int.from_bytes(packet[109:111], "big"),
        "sequence": packet[111],
        "options": packet[112],
        "universe": int.from_bytes(packet[113:115], "big"),
        "start_code": packet[125],
        "dmx": bytes(packet[126:]),
    }


def sacn_channel_layout(total_channels: int, start_universe: int, universe_size: int,
                        channel_offset: int = 0) -> list[dict]:
    """Map a linear channel stream onto consecutive DMX universes.

    The first universe starts at `channel_offset` and holds at most
    `universe_size - channel_offset` channels; each following universe holds up
    to `universe_size` channels starting at slot 0. Channels never cross a
    universe boundary within this layout (each universe is zero-padded).
    """
    if total_channels <= 0:
        raise ValueError("total_channels must be > 0")
    if not SACN_MIN_UNIVERSE <= start_universe <= SACN_MAX_UNIVERSE:
        raise ValueError("start universe out of range 1..63999")
    if not 1 <= universe_size <= 512:
        raise ValueError("universe_size must be 1..512")
    if not 0 <= channel_offset <= 511:
        raise ValueError("channel_offset must be 0..511")
    if channel_offset + universe_size > 512:
        raise ValueError("channel_offset + universe_size must not exceed 512 DMX slots")
    out: list[dict] = []
    remaining = total_channels
    stream_index = 0
    universe = start_universe
    first = True
    while remaining > 0:
        if universe > SACN_MAX_UNIVERSE:
            raise ValueError("sACN layout exceeds maximum universe 63999")
        room = (universe_size - channel_offset) if first else universe_size
        if room <= 0:
            raise ValueError("first universe has no room after channel_offset")
        take = min(room, remaining)
        out.append({
            "universe": universe,
            "stream_index": stream_index,
            "slot": channel_offset if first else 0,
            "count": take,
        })
        remaining -= take
        stream_index += take
        universe += 1
        first = False
    return out


class SACNFrameEncoder:
    """Stateful sACN encoder for one device endpoint."""

    def __init__(self, *, source_name: str, start_universe: int, universe_size: int = 510,
                 channel_offset: int = 0, priority: int = 100, cid: bytes | None = None,
                 max_fps: float | None = None):
        self.source_name = source_name
        self.start_universe = start_universe
        self.universe_size = universe_size
        self.channel_offset = channel_offset
        self.priority = priority
        self.cid = cid if cid is not None else make_cid(source_name)
        self.sequences: dict[int, int] = {}

    def next_sequence(self, universe: int) -> int:
        seq = self.sequences.get(universe, 0)
        self.sequences[universe] = (seq + 1) & 0xFF
        return seq

    def encode(self, channel_bytes: bytes, *, options: int = 0) -> list[tuple[int, bytes]]:
        """Encode a linear channel stream into (universe, packet) tuples.

        Each universe carries 512 zero-padded slots (DMX full-frame), with the
        stream placed according to sacn_channel_layout.
        """
        if len(channel_bytes) == 0:
            return []
        layout = sacn_channel_layout(
            len(channel_bytes), self.start_universe, self.universe_size, self.channel_offset
        )
        packets: list[tuple[int, bytes]] = []
        for entry in layout:
            slots = bytearray(512)
            chunk = channel_bytes[entry["stream_index"] : entry["stream_index"] + entry["count"]]
            slots[entry["slot"] : entry["slot"] + entry["count"]] = chunk
            packets.append((
                entry["universe"],
                build_sacn_packet(
                    cid=self.cid,
                    source_name=self.source_name,
                    universe=entry["universe"],
                    dmx=bytes(slots),
                    sequence=self.next_sequence(entry["universe"]),
                    priority=self.priority,
                    options=options,
                ),
            ))
        return packets

    def termination_packets(self) -> list[tuple[int, bytes]]:
        """Three Stream_Terminated packets per universe (E1.31 12.2)."""
        out: list[tuple[int, bytes]] = []
        universes = self.sequences.keys() or [self.start_universe]
        for _ in range(3):
            for universe in universes:
                packet = build_sacn_packet(
                    cid=self.cid,
                    source_name=self.source_name,
                    universe=universe,
                    dmx=bytes(512),
                    sequence=self.next_sequence(universe),
                    priority=self.priority,
                    options=SACN_OPT_STREAM_TERMINATED,
                )
                out.append((universe, packet))
        return out
