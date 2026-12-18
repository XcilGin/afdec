#!/usr/bin/env python3
"""Zero-dependency pure-Python generator for multi-resolution Windows AppIcon.ico
matching Afdec Studio's obsidian squircle + warm amber lightning emblem."""

import math
import struct
import sys
import zlib


def point_in_poly(x, y, poly):
    inside = False
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi):
            inside = not inside
        j = i
    return inside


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
    # Emblem polygon in normalized top-left coordinates (0..1)
    bolt = [
        (0.55, 0.20),
        (0.29, 0.53),
        (0.48, 0.53),
        (0.43, 0.80),
        (0.71, 0.46),
        (0.52, 0.46),
    ]
    ss = 2 if size >= 128 else 4
    inv_ss2 = 1.0 / (ss * ss)
    rows = bytearray()

    inset = 0.075
    half = 0.5 - inset
    radius = (1.0 - 2.0 * inset) * 0.225
    rim_w = max(0.014, 1.2 / size)

    for py in range(size):
        rows.append(0)  # PNG filter type 0 (None)
        for px in range(size):
            r_acc = g_acc = b_acc = a_acc = 0.0
            for sy in range(ss):
                ny = (py + (sy + 0.5) / ss) / size
                for sx in range(ss):
                    nx = (px + (sx + 0.5) / ss) / size
                    d = rounded_rect_sdf(nx, ny, 0.5, 0.5, half, half, radius)
                    if d > 0.0:
                        continue
                    # Obsidian diagonal gradient background
                    t = max(0.0, min(1.0, (nx + ny) * 0.5))
                    r = 28.0 * (1.0 - t) + 11.5 * t
                    g = 36.0 * (1.0 - t) + 14.0 * t
                    b = 54.0 * (1.0 - t) + 21.0 * t

                    # Warm amber radial glow behind bolt
                    dist = math.hypot(nx - 0.5, ny - 0.48)
                    if dist < 0.38:
                        gl = (1.0 - dist / 0.38) ** 1.6 * 0.28
                        r = r * (1.0 - gl) + 245.0 * gl
                        g = g * (1.0 - gl) + 158.0 * gl
                        b = b * (1.0 - gl) + 11.0 * gl

                    # Rim highlight
                    if d > -rim_w:
                        rim = 0.16
                        r = r * (1.0 - rim) + 255.0 * rim
                        g = g * (1.0 - rim) + 255.0 * rim
                        b = b * (1.0 - rim) + 255.0 * rim

                    # Bolt foreground
                    if point_in_poly(nx, ny, bolt):
                        bt = max(0.0, min(1.0, (ny - 0.20) / 0.60))
                        r = 253.0 * (1.0 - bt) + 237.0 * bt
                        g = 200.0 * (1.0 - bt) + 107.0 * bt
                        b = 56.0 * (1.0 - bt) + 15.0 * bt

                    r_acc += r
                    g_acc += g
                    b_acc += b
                    a_acc += 255.0

            a = a_acc * inv_ss2
            if a <= 0.0:
                rows.extend((0, 0, 0, 0))
            else:
                # Un-premultiply RGB by sample coverage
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
        0xFEEF04BD,  # dwSignature
        0x00010000,  # dwStrucVersion
        0x00000001,  # dwFileVersionMS (0.1)
        0x00000000,  # dwFileVersionLS (0.0)
        0x00000001,  # dwProductVersionMS (0.1)
        0x00000000,  # dwProductVersionLS (0.0)
        0x0000003F,  # dwFileFlagsMask
        0x00000000,  # dwFileFlags
        0x00040004,  # dwFileOS (VOS_NT_WINDOWS32)
        0x00000001,  # dwFileType (VFT_APP)
        0x00000000,  # dwFileSubtype
        0x00000000,  # dwFileDateMS
        0x00000000,  # dwFileDateLS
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
    # Mandatory 32-byte empty header record for 32-bit Windows .res format
    out = bytearray(
        struct.pack("<IIHHHHIHHII", 0, 32, 0xFFFF, 0, 0xFFFF, 0, 0, 0, 0, 0, 0)
    )
    # RT_ICON (3) entries: IDs 1..N
    grp = bytearray(struct.pack("<HHH", 0, 1, len(pngs)))
    for idx, (s, data) in enumerate(pngs, start=1):
        out.extend(_res_record(3, idx, data))
        dim = 0 if s >= 256 else s
        grp.extend(struct.pack("<BBBBHHIH", dim, dim, 0, 0, 1, 32, len(data), idx))
    # RT_GROUP_ICON (14): ID 1
    out.extend(_res_record(14, 1, bytes(grp)))
    # RT_VERSION (16): ID 1
    out.extend(_res_record(16, 1, _build_version_info()))
    # RT_MANIFEST (24): ID 1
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
