from __future__ import annotations

import pytest

from chromaflow.protocols import ddp, sacn


def test_ddp_golden_packet_bytes():
    pkt = ddp.build_ddp_packet(b"\x01\x02\x03\x04\x05\x06", offset=0x1234, sequence=3,
                               data_type=ddp.DDP_DATA_TYPE_RGB, destination_id=1, push=True)
    assert pkt == bytes([
        0x41,  # version 1 | PUSH
        0x03,  # sequence
        0x0B,  # RGB 8-bit
        0x01,  # default display id
        0x00, 0x00, 0x12, 0x34,  # offset 0x1234 big endian
        0x00, 0x06,  # length 6
        0x01, 0x02, 0x03, 0x04, 0x05, 0x06,
    ])
    dec = ddp.decode_ddp_packet(pkt)
    assert dec["push"] is True
    assert dec["sequence"] == 3
    assert dec["offset"] == 0x1234
    assert dec["length"] == 6
    assert dec["data"] == b"\x01\x02\x03\x04\x05\x06"
    assert dec["data_type"] == ddp.DDP_DATA_TYPE_RGB
    assert dec["destination_id"] == 1


def test_ddp_rgbw_type_and_no_push():
    pkt = ddp.build_ddp_packet(b"\x01\x02\x03\x04", data_type=ddp.DDP_DATA_TYPE_RGBW,
                               sequence=15, push=False, destination_id=254)
    dec = ddp.decode_ddp_packet(pkt)
    assert dec["data_type"] == 0x1B
    assert dec["push"] is False
    assert dec["sequence"] == 15
    assert dec["destination_id"] == 254


def test_ddp_fragmentation_offsets_sequence_and_push():
    pixels = bytes(range(256)) * 12  # 3072 bytes = 1024 RGB pixels
    enc = ddp.DDPFrameEncoder(channels=3, payload_pixels=480, base_offset_pixels=10,
                              destination_id=1, push=True)
    frame = pixels[:3000]
    packets = enc.encode(frame)
    assert len(packets) == 3
    decoded = [ddp.decode_ddp_packet(p) for p in packets]
    assert [d["offset"] for d in decoded] == [30, 30 + 1440, 30 + 2880]
    assert [d["length"] for d in decoded] == [1440, 1440, 120]
    assert [d["sequence"] for d in decoded] == [1, 2, 3]
    assert [d["push"] for d in decoded] == [False, False, True]
    assert all(d["offset"] + d["length"] <= 1440 * (i + 1) + 30 for i, d in enumerate(decoded))
    assert b"".join(d["data"] for d in decoded) == frame
    # every fragment fits the DDP payload limit
    assert all(d["length"] <= 1440 for d in decoded)


def test_ddp_sequence_wraps_15_to_1():
    enc = ddp.DDPFrameEncoder(channels=3, payload_pixels=1)
    seqs = [enc.next_sequence() for _ in range(17)]
    assert seqs == [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 1, 2]


def test_ddp_push_disabled_sends_no_push():
    enc = ddp.DDPFrameEncoder(channels=3, payload_pixels=480, push=False)
    packets = enc.encode(b"\x00" * 60)
    assert len(packets) == 1
    assert ddp.decode_ddp_packet(packets[0])["push"] is False


def test_ddp_invalid_inputs():
    with pytest.raises(ValueError):
        ddp.build_ddp_packet(b"x" * 1441)
    with pytest.raises(ValueError):
        ddp.build_ddp_packet(b"x", sequence=16)
    with pytest.raises(ValueError):
        ddp.build_ddp_packet(b"x", offset=0xFFFFFFFF)
    with pytest.raises(ValueError):
        ddp.DDPFrameEncoder(channels=4, payload_pixels=480)  # > 1440 bytes
    with pytest.raises(ValueError):
        ddp.decode_ddp_packet(b"\x41\x01")


def test_sacn_golden_fields_and_roundtrip():
    cid = sacn.make_cid("source-a")
    assert len(cid) == 16
    assert cid == sacn.make_cid("source-a")
    assert cid != sacn.make_cid("source-b")
    dmx = bytes([0, 10, 20, 30, 40, 50])  # 6 slots
    pkt = sacn.build_sacn_packet(cid=cid, source_name="ChromaFlow Test", universe=0x1234,
                                 dmx=dmx, sequence=77, priority=150, options=0,
                                 sync_address=0)
    assert len(pkt) == 126 + 6  # header (125) + start code + slots
    assert pkt[0:2] == b"\x00\x10"
    assert pkt[2:4] == b"\x00\x00"
    assert pkt[4:16] == b"ASC-E1.17\x00\x00\x00"
    # Root flags & length: 0x7 | PDU length from octet 16 to end
    assert int.from_bytes(pkt[16:18], "big") == (0x7000 | (len(pkt) - 16))
    assert int.from_bytes(pkt[18:22], "big") == 4
    assert pkt[22:38] == cid
    assert int.from_bytes(pkt[38:40], "big") == (0x7000 | (len(pkt) - 38))
    assert int.from_bytes(pkt[40:44], "big") == 2
    assert pkt[44:44 + 15] == b"ChromaFlow Test"
    assert pkt[44 + 15:108] == b"\x00" * 49
    assert pkt[108] == 150
    assert int.from_bytes(pkt[109:111], "big") == 0
    assert pkt[111] == 77
    assert pkt[112] == 0
    assert int.from_bytes(pkt[113:115], "big") == 0x1234
    assert int.from_bytes(pkt[115:117], "big") == (0x7000 | (len(pkt) - 115))
    assert pkt[117] == 0x02
    assert pkt[118] == 0xA1
    assert pkt[119:121] == b"\x00\x00"
    assert pkt[121:123] == b"\x00\x01"
    assert int.from_bytes(pkt[123:125], "big") == 7  # 1 start code + 6 slots
    assert pkt[125] == 0
    assert pkt[126:] == dmx
    dec = sacn.decode_sacn_packet(pkt)
    assert dec["cid"] == cid
    assert dec["source_name"] == "ChromaFlow Test"
    assert dec["priority"] == 150
    assert dec["sequence"] == 77
    assert dec["universe"] == 0x1234
    assert dec["options"] == 0
    assert dec["dmx"] == dmx
    assert dec["start_code"] == 0


def test_sacn_full_512_slots_length_638():
    pkt = sacn.build_sacn_packet(cid=b"\x00" * 16, source_name="s", universe=1,
                                 dmx=bytes(512), sequence=0, priority=100)
    assert len(pkt) == 638
    assert int.from_bytes(pkt[115:117], "big") == (0x7000 | (638 - 115))
    dec = sacn.decode_sacn_packet(pkt)
    assert len(dec["dmx"]) == 512


def test_sacn_validation_and_multicast_group():
    assert sacn.multicast_group(1) == "239.255.0.1"
    assert sacn.multicast_group(256) == "239.255.1.0"
    assert sacn.multicast_group(63999) == "239.255.249.255"
    with pytest.raises(ValueError):
        sacn.multicast_group(64000)
    with pytest.raises(ValueError):
        sacn.build_sacn_packet(cid=b"\x00" * 16, source_name="s", universe=0, dmx=b"")
    with pytest.raises(ValueError):
        sacn.build_sacn_packet(cid=b"\x00" * 16, source_name="s", universe=1, dmx=b"",
                               priority=201)
    with pytest.raises(ValueError):
        sacn.build_sacn_packet(cid=b"\x00" * 16, source_name="s", universe=1, dmx=b"x" * 513)
    with pytest.raises(ValueError):
        sacn.build_sacn_packet(cid=b"\x00" * 16, source_name="x" * 64, universe=1, dmx=b"")
    with pytest.raises(ValueError):
        sacn.build_sacn_packet(cid=b"\x00" * 16, source_name="bad\nname", universe=1, dmx=b"")


def test_sacn_channel_layout_conventions():
    # 200 RGB pixels = 600 channels, 510-channel universes: 510 + 90, no pixel split.
    layout = sacn.sacn_channel_layout(600, 100, 510, 0)
    assert [(e["universe"], e["stream_index"], e["slot"], e["count"]) for e in layout] == [
        (100, 0, 0, 510), (101, 510, 0, 90)]
    # Full 512-slot universes: 512 + 88
    layout = sacn.sacn_channel_layout(600, 1, 512, 0)
    assert [(e["universe"], e["slot"], e["count"]) for e in layout] == [
        (1, 0, 512), (2, 0, 88)]
    # Channel offset on first universe: universe_size 506 + offset 6 = 512 slots.
    # First universe holds 500 channels at slot 6, next universe holds 506 at slot 0.
    layout = sacn.sacn_channel_layout(1100, 5, 506, 6)
    assert layout[0]["slot"] == 6 and layout[0]["count"] == 500
    assert layout[1]["slot"] == 0 and layout[1]["count"] == 506
    assert layout[2]["count"] == 94
    assert [e["stream_index"] for e in layout] == [0, 500, 1006]
    # total exactly fits
    layout = sacn.sacn_channel_layout(510, 1, 510, 0)
    assert len(layout) == 1


def test_sacn_layout_invalid_ranges():
    with pytest.raises(ValueError):
        sacn.sacn_channel_layout(0, 1, 510)
    with pytest.raises(ValueError):
        sacn.sacn_channel_layout(10, 1, 513)
    with pytest.raises(ValueError):
        sacn.sacn_channel_layout(10, 1, 510, 4)  # 4+510 > 512
    with pytest.raises(ValueError):
        sacn.sacn_channel_layout(600, 63999, 510)  # would exceed universe 63999
    with pytest.raises(ValueError):
        sacn.sacn_channel_layout(10, 0, 510)


def test_sacn_frame_encoder_multi_universe_and_termination():
    enc = sacn.SACNFrameEncoder(source_name="CF", start_universe=10, universe_size=510,
                                channel_offset=0, priority=120)
    channels = bytes([7] * 600)
    packets = enc.encode(channels)
    assert [u for u, _ in packets] == [10, 11]
    d0 = sacn.decode_sacn_packet(packets[0][1])
    d1 = sacn.decode_sacn_packet(packets[1][1])
    assert len(d0["dmx"]) == 512 and len(d1["dmx"]) == 512
    assert d0["dmx"][:510] == bytes([7] * 510)
    assert d0["dmx"][510:] == b"\x00\x00"
    assert d1["dmx"][:90] == bytes([7] * 90)
    assert d1["dmx"][90:] == b"\x00" * 422
    assert d0["priority"] == 120 and d1["priority"] == 120
    assert d0["sequence"] == 0 and d1["sequence"] == 0
    assert d0["source_name"] == "CF"
    # second frame increments per universe
    packets2 = enc.encode(channels)
    assert sacn.decode_sacn_packet(packets2[0][1])["sequence"] == 1
    assert sacn.decode_sacn_packet(packets2[1][1])["sequence"] == 1
    # termination: 3 packets per universe with option bit 6 (0x40)
    term = enc.termination_packets()
    assert len(term) == 6
    assert {u for u, _ in term} == {10, 11}
    for u, pkt in term:
        d = sacn.decode_sacn_packet(pkt)
        assert d["options"] & sacn.SACN_OPT_STREAM_TERMINATED
        assert d["universe"] == u
    assert sum(1 for u, _ in term if u == 10) == 3


def test_sacn_channel_offset_placement():
    enc = sacn.SACNFrameEncoder(source_name="CF", start_universe=1, universe_size=500,
                                channel_offset=12)
    channels = bytes(range(256)) * 2  # 512 channels
    packets = enc.encode(channels)
    d0 = sacn.decode_sacn_packet(packets[0][1])
    assert len(packets) == 2
    # first universe starts at slot 12 and holds 500-12=488 channels
    assert d0["dmx"][:12] == bytes(12)
    assert d0["dmx"][12:12 + 488] == channels[:488]
    assert d0["dmx"][12 + 488:] == bytes(512 - 12 - 488)
    d1 = sacn.decode_sacn_packet(packets[1][1])
    assert d1["dmx"][:24] == channels[488:]
    assert d1["dmx"][24:] == bytes(512 - 24)
