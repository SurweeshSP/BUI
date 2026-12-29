"""Pure-Python TFRecord and tf.train.Example parser (no TensorFlow dependency).

Supports both raw TFRecord files and GZIP-compressed TFRecord files.
"""

from __future__ import annotations

import gzip
import struct
from pathlib import Path
from typing import Iterator

from google.protobuf.internal.decoder import _DecodeVarint


def _is_gzip(path: Path) -> bool:
    with open(path, "rb") as f:
        return f.read(2) == b"\x1f\x8b"


def iter_tfrecord_raw(path: Path) -> Iterator[bytes]:
    """Yield raw serialized protobuf payloads from a TFRecord file."""
    opener = gzip.open if _is_gzip(path) else open
    with opener(path, "rb") as f:
        while True:
            header = f.read(8)
            if not header or len(header) < 8:
                break
            length = struct.unpack("<Q", header)[0]
            _crc_len = f.read(4)
            data = f.read(length)
            if len(data) < length:
                break
            _crc_data = f.read(4)
            yield data


def _read_varint(buf: bytes, pos: int) -> tuple[int, int]:
    return _DecodeVarint(buf, pos)


def _skip_field(buf: bytes, pos: int, wire_type: int) -> int:
    if wire_type == 0:
        _, pos = _read_varint(buf, pos)
        return pos
    if wire_type == 1:
        return pos + 8
    if wire_type == 2:
        length, pos = _read_varint(buf, pos)
        return pos + length
    if wire_type == 5:
        return pos + 4
    raise ValueError(f"Unsupported protobuf wire type: {wire_type}")


def _parse_packed_varints(buf: bytes) -> list[int]:
    vals: list[int] = []
    pos = 0
    end = len(buf)
    while pos < end:
        v, pos = _read_varint(buf, pos)
        # Convert unsigned 64-bit varint to signed int64
        if v >= (1 << 63):
            v -= 1 << 64
        vals.append(v)
    return vals


def _parse_packed_floats(buf: bytes) -> list[float]:
    count = len(buf) // 4
    return list(struct.unpack(f"<{count}f", buf[: count * 4]))


def _parse_feature(buf: bytes) -> tuple[str, list]:
    """Parse a tf.train.Feature message into (kind, values)."""
    pos = 0
    end = len(buf)
    while pos < end:
        tag, pos = _read_varint(buf, pos)
        field_num = tag >> 3
        wire_type = tag & 0x7
        if wire_type != 2:
            pos = _skip_field(buf, pos, wire_type)
            continue
        length, pos = _read_varint(buf, pos)
        sub = buf[pos : pos + length]
        pos += length

        if field_num == 1:  # bytes_list
            items: list[bytes] = []
            spos = 0
            send = len(sub)
            while spos < send:
                stag, spos = _read_varint(sub, spos)
                sfield = stag >> 3
                swire = stag & 0x7
                if sfield == 1 and swire == 2:
                    slen, spos = _read_varint(sub, spos)
                    items.append(sub[spos : spos + slen])
                    spos += slen
                else:
                    spos = _skip_field(sub, spos, swire)
            return "bytes", items

        if field_num == 2:  # float_list
            floats: list[float] = []
            spos = 0
            send = len(sub)
            while spos < send:
                stag, spos = _read_varint(sub, spos)
                sfield = stag >> 3
                swire = stag & 0x7
                if sfield == 1 and swire == 2:
                    slen, spos = _read_varint(sub, spos)
                    floats.extend(_parse_packed_floats(sub[spos : spos + slen]))
                    spos += slen
                elif sfield == 1 and swire == 5:
                    floats.append(struct.unpack("<f", sub[spos : spos + 4])[0])
                    spos += 4
                else:
                    spos = _skip_field(sub, spos, swire)
            return "float", floats

        if field_num == 3:  # int64_list
            ints: list[int] = []
            spos = 0
            send = len(sub)
            while spos < send:
                stag, spos = _read_varint(sub, spos)
                sfield = stag >> 3
                swire = stag & 0x7
                if sfield == 1 and swire == 2:
                    slen, spos = _read_varint(sub, spos)
                    ints.extend(_parse_packed_varints(sub[spos : spos + slen]))
                    spos += slen
                elif sfield == 1 and swire == 0:
                    v, spos = _read_varint(sub, spos)
                    if v >= (1 << 63):
                        v -= 1 << 64
                    ints.append(v)
                else:
                    spos = _skip_field(sub, spos, swire)
            return "int64", ints

    return "empty", []


def parse_tf_example(raw: bytes, skip_keys: set[str] | None = None) -> dict[str, tuple[str, list]]:
    """Parse a serialized tf.train.Example into {feature_name: (kind, values)}."""
    features: dict[str, tuple[str, list]] = {}
    pos = 0
    end = len(raw)
    while pos < end:
        tag, pos = _read_varint(raw, pos)
        field_num = tag >> 3
        wire_type = tag & 0x7
        if field_num == 1 and wire_type == 2:  # Features
            flen, pos = _read_varint(raw, pos)
            fbuf = raw[pos : pos + flen]
            pos += flen
            fpos = 0
            fend = len(fbuf)
            while fpos < fend:
                ftag, fpos = _read_varint(fbuf, fpos)
                ffield = ftag >> 3
                fwire = ftag & 0x7
                if ffield == 1 and fwire == 2:  # map<string, Feature> entry
                    elen, fpos = _read_varint(fbuf, fpos)
                    ebuf = fbuf[fpos : fpos + elen]
                    fpos += elen
                    epos = 0
                    eend = len(ebuf)
                    key = ""
                    val_buf = b""
                    while epos < eend:
                        etag, epos = _read_varint(ebuf, epos)
                        efield = etag >> 3
                        ewire = etag & 0x7
                        if efield == 1 and ewire == 2:
                            klen, epos = _read_varint(ebuf, epos)
                            key = ebuf[epos : epos + klen].decode("utf-8", errors="replace")
                            epos += klen
                        elif efield == 2 and ewire == 2:
                            vlen, epos = _read_varint(ebuf, epos)
                            if skip_keys and key in skip_keys:
                                epos += vlen
                            else:
                                val_buf = ebuf[epos : epos + vlen]
                                epos += vlen
                        else:
                            epos = _skip_field(ebuf, epos, ewire)
                    if key and not (skip_keys and key in skip_keys):
                        features[key] = _parse_feature(val_buf)
                else:
                    fpos = _skip_field(fbuf, fpos, fwire)
        else:
            pos = _skip_field(raw, pos, wire_type)
    return features
