#!/usr/bin/env python3
"""Zero-dependency pure-Python generator for multi-resolution Windows AppIcon.ico
matching Afdec Studio's architectural Sand paper squircle + Swiss Vermilion 'A' vector monogram."""

import math
import struct
import sys
import zlib


def dist_to_segment(px, py, ax, ay, bx, by):
    abx, aby = bx - ax, by - ay
    apx, apy = px - ax, py - ay
    denom = abx * abx + aby * aby
    if denom <= 1e-12:
        return math.hypot(apx, apy)
    t = max(0.0, min(1.0, (apx * abx + apy * aby) / denom))
    cx, cy = ax + abx * t, ay + aby * t
    return math.hypot(px - cx, py - cy)


def rounded_rect_sdf(x, y, cx, cy, hw, hh, r):
    qx = abs(x - cx) - (hw - r)
    qy = abs(y - cy) - (hh - r)
    out_d = math.hypot(max(qx, 0.0), max(qy, 0.0))
    in_d = min(max(qx, qy), 0.0)
    return out_d + in_d - r


def clamp8(v):
    if v <= 0.0:
        return 0
    if v >= 255.0:
        return 255
    return int(v + 0.5)


def render_png(size):
    ss = 2 if size >= 128 else 4
    inv_ss2 = 1.0 / (ss * ss)
    rows = bytearray()

    inset = 0.08
    half = 0.5 - inset
    radius = (1.0 - 2.0 * inset) * 0.225
    rim_w = max(0.016, 1.4 / size)

    # Geometry in top-down normalized coordinates (0..1)
    # Apex at (0.500, 0.255), legs to (0.285, 0.745) and (0.715, 0.745), crossbar at y=0.585
    leg_hw = 0.044
    bar_hw = 0.037
    node_half = 0.0575

    for py in range(size):
        rows.append(0)
        for px in range(size):
            r_acc = g_acc = b_acc = a_acc = 0.0
            for sy in range(ss):
                ny = (py + (sy + 0.5) / ss) / size
                for sx in range(ss):
                    nx = (px + (sx + 0.5) / ss) / size
                    d = rounded_rect_sdf(nx, ny, 0.5, 0.5, half, half, radius)
                    if d > 0.0:
                        continue

                    # Subtle top-to-bottom warm Sand paper gradient
                    t = max(0.0, min(1.0, (ny - inset) / (1.0 - 2.0 * inset)))
                    r = 253.0 * (1.0 - t) + 238.0 * t
                    g = 253.0 * (1.0 - t) + 237.0 * t
                    b = 252.0 * (1.0 - t) + 232.0 * t

                    # Hairline rim border
                    if d > -rim_w:
                        r, g, b = 207.0, 204.0, 196.0

                    # Subtle registration ticks at top-left & bottom-right
                    d_tick = min(
                        dist_to_segment(nx, ny, 0.19, 0.19, 0.255, 0.19),
                        dist_to_segment(nx, ny, 0.19, 0.19, 0.19, 0.255),
                        dist_to_segment(nx, ny, 0.745, 0.81, 0.81, 0.81),
                        dist_to_segment(nx, ny, 0.81, 0.745, 0.81, 0.81),
                    )
                    if d_tick < 0.009:
                        r, g, b = 199.0, 196.0, 189.0

                    # Vermilion 'A' legs & crossbar (#D13415 -> 209, 52, 21)
                    d_legs = min(
                        dist_to_segment(nx, ny, 0.285, 0.745, 0.500, 0.255),
                        dist_to_segment(nx, ny, 0.500, 0.255, 0.715, 0.745),
                    )
                    d_bar = dist_to_segment(nx, ny, 0.375, 0.585, 0.625, 0.585)
                    if d_legs <= leg_hw or d_bar <= bar_hw:
                        r, g, b = 209.0, 52.0, 21.0

                    # Charcoal vector anchor square at apex (#1C1B18 -> 28, 27, 24)
                    if abs(nx - 0.500) <= node_half and abs(ny - 0.255) <= node_half:
                        r, g, b = 28.0, 27.0, 24.0

                    r_acc += r
                    g_acc += g
                    b_acc += b
                    a_acc += 255.0

            a = a_acc * inv_ss2
            if a <= 0.0:
                rows.extend((0, 0, 0, 0))
            else:
                cov = a_acc / 255.0
                rows.append(clamp8(r_acc / cov))
                rows.append(clamp8(g_acc / cov))
                rows.append(clamp8(b_acc / cov))
                rows.append(clamp8(a))

    def chunk(tag, data):
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0)
    idat = zlib.compress(bytes(rows), 9)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")


def build_ico_frames():
    sizes = [16, 24, 32, 48, 64, 128, 256]
    return [(s, render_png(s)) for s in sizes]


def write_ico(out_path, pngs):
    header = struct.pack("<HHH", 0, 1, len(pngs))
    offset = 6 + 16 * len(pngs)
    entries = bytearray()
    payload = bytearray()
    for s, data in pngs:
        dim = 0 if s >= 256 else s
        entries.extend(struct.pack("<BBBBHHII", dim, dim, 0, 0, 1, 32, len(data), offset))
        payload.extend(data)
        offset += len(data)

    with open(out_path, "wb") as f:
        f.write(header)
        f.write(entries)
        f.write(payload)


def _pad4(b):
    rem = len(b) & 3
    return b + (b"\x00" * (4 - rem) if rem else b"")


def _res_record(type_id, name_id, data, lang_id=0x0409):
    hdr = struct.pack(
        "<IIHHHHIHHII",
        len(data),
        32,
        0xFFFF,
        type_id,
        0xFFFF,
        name_id,
        0,
        0x1030,
        lang_id,
        0,
        0,
    )
    return hdr + _pad4(data)


def _ver_node(key, value_bytes, is_text, children=b""):
    key_u16 = (key + "\x00").encode("utf-16-le")
    val_len = (len(value_bytes) // 2) if is_text else len(value_bytes)
    head = struct.pack("<HHH", 0, val_len, 1 if is_text else 0) + key_u16
    body = _pad4(head) + value_bytes
    if children:
        body = _pad4(body) + children
    total_len = len(body)
    return struct.pack("<H", total_len) + body[2:]


def _build_version_info():
    fixed = struct.pack(
        "<13I",
        0xFEEF04BD,
        0x00010000,
        0x00000001,
        0x00000000,
        0x00000001,
        0x00000000,
        0x0000003F,
        0x00000000,
        0x00040004,
        0x00000001,
        0x00000000,
        0x00000000,
        0x00000000,
    )
    kv = [
        ("CompanyName", "Afdec"),
        ("FileDescription", "Afdec Studio - AI-Native Flash/SWF Workbench"),
        ("FileVersion", "0.1.0.0"),
        ("InternalName", "AfdecStudio"),
        ("OriginalFilename", "Afdec Studio.exe"),
        ("ProductName", "Afdec Studio"),
        ("ProductVersion", "0.1.0"),
    ]
    strings_blob = b"".join(
        _pad4(_ver_node(k, (v + "\x00").encode("utf-16-le"), True)) for k, v in kv
    )
    str_table = _ver_node("040904b0", b"", True, strings_blob)
    sfi = _ver_node("StringFileInfo", b"", True, str_table)
    trans = _ver_node("Translation", struct.pack("<HH", 0x0409, 0x04B0), False)
    vfi = _ver_node("VarFileInfo", b"", True, trans)
    return _ver_node("VS_VERSION_INFO", fixed, False, _pad4(sfi) + vfi)


def write_res(res_path, pngs, manifest_path):
    out = bytearray(
        struct.pack("<IIHHHHIHHII", 0, 32, 0xFFFF, 0, 0xFFFF, 0, 0, 0, 0, 0, 0)
    )
    grp = bytearray(struct.pack("<HHH", 0, 1, len(pngs)))
    for idx, (s, data) in enumerate(pngs, start=1):
        out.extend(_res_record(3, idx, data))
        dim = 0 if s >= 256 else s
        grp.extend(struct.pack("<BBBBHHIH", dim, dim, 0, 0, 1, 32, len(data), idx))
    out.extend(_res_record(14, 1, bytes(grp)))
    out.extend(_res_record(16, 1, _build_version_info()))
    if manifest_path:
        with open(manifest_path, "rb") as mf:
            out.extend(_res_record(24, 1, mf.read()))
    with open(res_path, "wb") as f:
        f.write(out)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.stderr.write("usage: make_ico.py <out.ico> [out.res] [manifest.xml]\n")
        sys.exit(1)
    frames = build_ico_frames()
    write_ico(sys.argv[1], frames)
    if len(sys.argv) >= 3:
        manifest = sys.argv[3] if len(sys.argv) >= 4 else None
        write_res(sys.argv[2], frames, manifest)
