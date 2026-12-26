#!/usr/bin/env python3
"""Code-driven generator for Afdec README & documentation illustrations.

Grounded in our fetched external design templates (Radix Sand, shadcn/Basecoat Mira,
Zed Editor, Typst editorial specimen plates, and Lucide 1.5px stroke iconography).

Produces 7 cohesive 2x Retina PNG visuals inside `docs/assets/`:
  1. hero-banner.png           - Swiss architectural datasheet Hero Banner + real SWF overlay specimen
  2. studio-workbench.png      - Real live Afdec Studio UI (Studio Paper light theme + debug_overlay preview)
  3. studio-api-key.png        - Real live Connection Hub: BYOK API Key presets & connectivity check
  4. studio-cli-bridge.png     - Real live Connection Hub: Zero-form CLI Prompt Copy & Shared MCP
  5. render-and-diff.png       - Real `afdec` tiny-skia headless render, debug_overlay & visual.diff plate
  6. architecture-overview.png - Clean orthogonal vector block diagram of the 5-layer stack
  7. flashaimaster-card.png    - Restrained editorial callout card for FlashAIMaster
"""

import base64
import json
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ASSETS_DIR = ROOT / "docs" / "assets"
SCRIPT_DIR = Path(__file__).resolve().parent
AFDEC_BIN = ROOT / "target" / "release" / "afdec"


def api_call(base_url, token, method, path, payload=None):
    headers = {"X-Afdec-Token": token, "Accept": "application/json"}
    data = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(f"{base_url}{path}", data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def tool_call(base_url, token, tool, arguments):
    res = api_call(base_url, token, "POST", "/api/tool", {"tool": tool, "arguments": arguments})
    if not res.get("ok"):
        raise RuntimeError(f"tool {tool} failed: {res}")
    return res


def build_demo_swf_and_renders(base_url, token, tmp_dir):
    """Uses the real Afdec engine to author a rich RPG Inventory HUD SWF, mutate it across
    revisions (r1 -> r2), and capture real `tiny-skia` PNG renders + `visual.diff`."""
    ws = tool_call(
        base_url,
        token,
        "workspace_create",
        {
            "alias": "rpg_hud",
            "vm": "avm2",
            "swf_version": 18,
            "width_px": 560,
            "height_px": 340,
            "fps": 60,
            "bg_color": "#0F172AFF",
            "document_class": "game.HudMain",
        },
    )["result"]
    ws_id = ws["workspace_id"]

    # 1. Outer RPG HUD Panel background (SVG -> real DefineShape)
    panel_svg = """<svg xmlns="http://www.w3.org/2000/svg" width="520" height="300" viewBox="0 0 520 300">
      <rect x="20" y="20" width="520" height="300" rx="16" fill="#161D2E" stroke="#F59E0B" stroke-width="3"/>
      <rect x="20" y="20" width="520" height="50" rx="14" fill="#1E293B"/>
      <rect x="20" y="56" width="520" height="14" fill="#1E293B"/>
      <rect x="20" y="69" width="520" height="2" fill="#F59E0B"/>
    </svg>"""
    panel_sym = tool_call(
        base_url,
        token,
        "visual_write_vg",
        {"workspace_id": ws_id, "movie": "rpg_hud", "format": "svg", "spec_or_svg": panel_svg},
    )["result"]

    # 2. HP & MP status bars
    bars_svg = """<svg xmlns="http://www.w3.org/2000/svg" width="240" height="60" viewBox="0 0 240 60">
      <rect x="42" y="88" width="215" height="18" rx="9" fill="#0B1120" stroke="#334155" stroke-width="1.5"/>
      <rect x="44" y="90" width="176" height="14" rx="7" fill="#EF4444"/>
      <rect x="42" y="114" width="215" height="18" rx="9" fill="#0B1120" stroke="#334155" stroke-width="1.5"/>
      <rect x="44" y="116" width="142" height="14" rx="7" fill="#38BDF8"/>
    </svg>"""
    bars_sym = tool_call(
        base_url,
        token,
        "visual_write_vg",
        {"workspace_id": ws_id, "movie": "rpg_hud", "format": "svg", "spec_or_svg": bars_svg},
    )["result"]

    # 3. Inventory Slot Grid v1 (4x2 = 8 visible cells, capacity 30)
    slots_v1_parts = []
    for row in range(2):
        for col in range(4):
            x = 42 + col * 120
            y = 152 + row * 72
            fill = "#243047" if (row == 0 and col < 3) else "#111827"
            stroke = "#F59E0B" if (row == 0 and col == 0) else "#334155"
            slots_v1_parts.append(
                f'<rect x="{x}" y="{y}" width="106" height="58" rx="10" fill="{fill}" stroke="{stroke}" stroke-width="2"/>'
            )
            if row == 0 and col == 0:
                slots_v1_parts.append(f'<circle cx="{x+30}" cy="{y+29}" r="14" fill="#F59E0B"/>')
                slots_v1_parts.append(f'<rect x="{x+52}" y="{y+18}" width="40" height="8" rx="4" fill="#CBD5E1"/>')
                slots_v1_parts.append(f'<rect x="{x+52}" y="{y+32}" width="26" height="7" rx="3" fill="#64748B"/>')
            elif row == 0 and col == 1:
                slots_v1_parts.append(f'<rect x="{x+18}" y="{y+17}" width="24" height="24" rx="6" fill="#10B981"/>')
                slots_v1_parts.append(f'<rect x="{x+52}" y="{y+18}" width="40" height="8" rx="4" fill="#CBD5E1"/>')
                slots_v1_parts.append(f'<rect x="{x+52}" y="{y+32}" width="30" height="7" rx="3" fill="#64748B"/>')
            elif row == 0 and col == 2:
                slots_v1_parts.append(f'<polygon points="{x+30},{y+14} {x+44},{y+40} {x+16},{y+40}" fill="#38BDF8"/>')
                slots_v1_parts.append(f'<rect x="{x+52}" y="{y+18}" width="38" height="8" rx="4" fill="#CBD5E1"/>')
                slots_v1_parts.append(f'<rect x="{x+52}" y="{y+32}" width="22" height="7" rx="3" fill="#64748B"/>')
    slots_v1_svg = '<svg xmlns="http://www.w3.org/2000/svg" width="520" height="300" viewBox="0 0 520 300">' + "".join(slots_v1_parts) + "</svg>"
    slots_sym = tool_call(
        base_url,
        token,
        "visual_write_vg",
        {"workspace_id": ws_id, "movie": "rpg_hud", "format": "svg", "spec_or_svg": slots_v1_svg},
    )["result"]

    # 4. Dynamic EditText Header & Capacity Badge
    title_txt = tool_call(
        base_url,
        token,
        "visual_write_vg",
        {
            "workspace_id": ws_id,
            "movie": "rpg_hud",
            "format": "afdec_vg",
            "spec_or_svg": {
                "kind": "edit_text",
                "bounds_px": {"x": 40, "y": 31, "w": 260, "h": 30},
                "font_size_px": 20,
                "color": "#F8FAFCFF",
                "initial_text": "ADVENTURER BAG",
                "variable_name": "titleTxt",
            },
        },
    )["result"]

    cap_txt = tool_call(
        base_url,
        token,
        "visual_write_vg",
        {
            "workspace_id": ws_id,
            "movie": "rpg_hud",
            "format": "afdec_vg",
            "spec_or_svg": {
                "kind": "edit_text",
                "bounds_px": {"x": 310, "y": 33, "w": 215, "h": 28},
                "font_size_px": 17,
                "color": "#FBBF24FF",
                "initial_text": "CAPACITY: 30 / 30",
                "variable_name": "capTxt",
            },
        },
    )["result"]

    badge_svg = """<svg xmlns="http://www.w3.org/2000/svg" width="220" height="50" viewBox="0 0 220 50">
      <rect x="286" y="88" width="230" height="44" rx="10" fill="#1E293B" stroke="#F59E0B" stroke-width="2"/>
      <circle cx="310" cy="110" r="10" fill="#F59E0B"/>
    </svg>"""
    badge_sym = tool_call(
        base_url,
        token,
        "visual_write_vg",
        {"workspace_id": ws_id, "movie": "rpg_hud", "format": "svg", "spec_or_svg": badge_svg},
    )["result"]

    status_txt = tool_call(
        base_url,
        token,
        "visual_write_vg",
        {
            "workspace_id": ws_id,
            "movie": "rpg_hud",
            "format": "afdec_vg",
            "spec_or_svg": {
                "kind": "edit_text",
                "bounds_px": {"x": 328, "y": 98, "w": 180, "h": 26},
                "font_size_px": 15,
                "color": "#E2E8F0FF",
                "initial_text": "TIER I  MAX_SLOTS=30",
                "variable_name": "tierTxt",
            },
        },
    )["result"]

    # Place all symbols onto Stage -> produces clean baseline revision
    tool_call(
        base_url,
        token,
        "scene_mutate_symbol",
        {
            "workspace_id": ws_id,
            "movie": "rpg_hud",
            "action": "update",
            "uri": "swf://rpg_hud/stage",
            "spec": {
                "timeline_ops": [
                    {"op": "add_track", "depth": 1, "character_id": panel_sym["character_id"], "instance_name": "panel_bg", "start_frame": 1, "end_frame": 1},
                    {"op": "add_track", "depth": 2, "character_id": bars_sym["character_id"], "instance_name": "status_bars", "start_frame": 1, "end_frame": 1},
                    {"op": "add_track", "depth": 3, "character_id": badge_sym["character_id"], "instance_name": "tier_badge", "start_frame": 1, "end_frame": 1},
                    {"op": "add_track", "depth": 4, "character_id": slots_sym["character_id"], "instance_name": "slot_grid", "start_frame": 1, "end_frame": 1},
                    {"op": "add_track", "depth": 5, "character_id": title_txt["character_id"], "instance_name": "title_txt", "start_frame": 1, "end_frame": 1},
                    {"op": "add_track", "depth": 6, "character_id": cap_txt["character_id"], "instance_name": "cap_txt", "start_frame": 1, "end_frame": 1},
                    {"op": "add_track", "depth": 7, "character_id": status_txt["character_id"], "instance_name": "tier_txt", "start_frame": 1, "end_frame": 1},
                ]
            },
        },
    )

    # Add realistic AS3 class with MAX_SLOTS = 30
    hud_read = tool_call(
        base_url,
        token,
        "code_read",
        {"workspace_id": ws_id, "uri": "swf://rpg_hud/as3/game.HudMain"},
    )["result"]
    as3_v1 = """package game {
    import flash.display.MovieClip;

    public class HudMain extends MovieClip {
        public static const MAX_SLOTS:int = 30;
        public var usedSlots:int = 30;

        public function HudMain() {
            super();
        }

        public function canAddItem(count:int):Boolean {
            return (usedSlots + count) <= MAX_SLOTS;
        }
    }
}
"""
    w1 = tool_call(
        base_url,
        token,
        "code_write",
        {
            "workspace_id": ws_id,
            "uri": "swf://rpg_hud/as3/game.HudMain",
            "expected_hash": hud_read["content_hash"],
            "source": as3_v1,
        },
    )["result"]
    rev_before = w1["revision_id"]

    # Render BEFORE clean PNG
    render_before = tool_call(
        base_url,
        token,
        "visual_render",
        {
            "workspace_id": ws_id,
            "target": {"kind": "stage", "movie": "rpg_hud", "frame": 1},
            "scale": 1.5,
        },
    )

    # Perform surgical upgrade (r1 -> r2): expand MAX_SLOTS 30 -> 60, update UI & badge
    as3_v2 = as3_v1.replace("MAX_SLOTS:int = 30;", "MAX_SLOTS:int = 60;")
    tool_call(
        base_url,
        token,
        "code_write",
        {
            "workspace_id": ws_id,
            "uri": "swf://rpg_hud/as3/game.HudMain",
            "expected_hash": w1["new_hash"],
            "source": as3_v2,
        },
    )

    slots_v2_parts = []
    for row in range(2):
        for col in range(4):
            x = 42 + col * 120
            y = 152 + row * 72
            if row == 0 and col < 3:
                fill, stroke = "#243047", "#F59E0B" if col == 0 else "#334155"
            elif row == 1:
                fill, stroke = "#132E2B", "#10B981"
            else:
                fill, stroke = "#1B283E", "#38BDF8"
            slots_v2_parts.append(
                f'<rect x="{x}" y="{y}" width="106" height="58" rx="10" fill="{fill}" stroke="{stroke}" stroke-width="2"/>'
            )
            if row == 0 and col == 0:
                slots_v2_parts.append(f'<circle cx="{x+30}" cy="{y+29}" r="14" fill="#F59E0B"/>')
                slots_v2_parts.append(f'<rect x="{x+52}" y="{y+18}" width="40" height="8" rx="4" fill="#CBD5E1"/>')
                slots_v2_parts.append(f'<rect x="{x+52}" y="{y+32}" width="26" height="7" rx="3" fill="#64748B"/>')
            elif row == 0 and col == 1:
                slots_v2_parts.append(f'<rect x="{x+18}" y="{y+17}" width="24" height="24" rx="6" fill="#10B981"/>')
                slots_v2_parts.append(f'<rect x="{x+52}" y="{y+18}" width="40" height="8" rx="4" fill="#CBD5E1"/>')
                slots_v2_parts.append(f'<rect x="{x+52}" y="{y+32}" width="30" height="7" rx="3" fill="#64748B"/>')
            elif row == 0 and col == 2:
                slots_v2_parts.append(f'<polygon points="{x+30},{y+14} {x+44},{y+40} {x+16},{y+40}" fill="#38BDF8"/>')
                slots_v2_parts.append(f'<rect x="{x+52}" y="{y+18}" width="38" height="8" rx="4" fill="#CBD5E1"/>')
                slots_v2_parts.append(f'<rect x="{x+52}" y="{y+32}" width="22" height="7" rx="3" fill="#64748B"/>')
            elif row == 1:
                slots_v2_parts.append(f'<rect x="{x+47}" y="{y+20}" width="12" height="18" rx="2" fill="#10B981"/>')
                slots_v2_parts.append(f'<rect x="{x+44}" y="{y+26}" width="18" height="6" rx="2" fill="#10B981"/>')
    slots_v2_svg = '<svg xmlns="http://www.w3.org/2000/svg" width="520" height="300" viewBox="0 0 520 300">' + "".join(slots_v2_parts) + "</svg>"
    tool_call(
        base_url,
        token,
        "visual_write_vg",
        {
            "workspace_id": ws_id,
            "movie": "rpg_hud",
            "target_uri": slots_sym["uri"],
            "format": "svg",
            "spec_or_svg": slots_v2_svg,
        },
    )

    tool_call(
        base_url,
        token,
        "visual_write_vg",
        {
            "workspace_id": ws_id,
            "movie": "rpg_hud",
            "target_uri": cap_txt["uri"],
            "format": "afdec_vg",
            "spec_or_svg": {
                "kind": "edit_text",
                "bounds_px": {"x": 310, "y": 33, "w": 215, "h": 28},
                "font_size_px": 17,
                "color": "#34D399FF",
                "initial_text": "CAPACITY: 30 / 60",
                "variable_name": "capTxt",
            },
        },
    )

    badge_v2_svg = """<svg xmlns="http://www.w3.org/2000/svg" width="220" height="50" viewBox="0 0 220 50">
      <rect x="286" y="88" width="230" height="44" rx="10" fill="#132E2B" stroke="#10B981" stroke-width="2.5"/>
      <circle cx="310" cy="110" r="10" fill="#10B981"/>
    </svg>"""
    tool_call(
        base_url,
        token,
        "visual_write_vg",
        {
            "workspace_id": ws_id,
            "movie": "rpg_hud",
            "target_uri": badge_sym["uri"],
            "format": "svg",
            "spec_or_svg": badge_v2_svg,
        },
    )

    last_edit = tool_call(
        base_url,
        token,
        "visual_write_vg",
        {
            "workspace_id": ws_id,
            "movie": "rpg_hud",
            "target_uri": status_txt["uri"],
            "format": "afdec_vg",
            "spec_or_svg": {
                "kind": "edit_text",
                "bounds_px": {"x": 328, "y": 98, "w": 180, "h": 26},
                "font_size_px": 15,
                "color": "#6EE7B7FF",
                "initial_text": "TIER II MAX_SLOTS=60",
                "variable_name": "tierTxt",
            },
        },
    )["result"]
    rev_after = last_edit["revision_id"]

    verify_res = tool_call(
        base_url,
        token,
        "code_verify",
        {"workspace_id": ws_id, "target": "all_movies"},
    )["result"]
    assert verify_res.get("ok"), f"demo SWF failed verify: {verify_res}"

    render_overlay = tool_call(
        base_url,
        token,
        "visual_render",
        {
            "workspace_id": ws_id,
            "target": {"kind": "stage", "movie": "rpg_hud", "frame": 1},
            "scale": 1.5,
            "debug_overlay": {
                "show_bounds": True,
                "show_labels": True,
                "show_origin_crosshair": True,
            },
        },
    )

    vdiff = tool_call(
        base_url,
        token,
        "visual_diff",
        {
            "workspace_id": ws_id,
            "from_revision": rev_before,
            "to_revision": rev_after,
            "target": {"kind": "stage", "movie": "rpg_hud", "frame": 1},
            "scale": 1.5,
            "emit_diff_png": True,
        },
    )

    return {
        "ws_id": ws_id,
        "rev_before": rev_before,
        "rev_after": rev_after,
        "before_b64": render_before["image_png_base64"],
        "overlay_b64": render_overlay["image_png_base64"],
        "diff_b64": vdiff["image_png_base64"],
        "diff_json": vdiff["result"],
        "verify_json": verify_res,
    }


AFDEC_MARK_SVG = """<svg width="20" height="20" viewBox="0 0 24 24" fill="none">
  <path d="M5.5 19.5L12 4.5L18.5 19.5" stroke="#D13415" stroke-width="2.4" stroke-linecap="square" stroke-linejoin="miter"/>
  <path d="M8.4 14.5H15.6" stroke="#D13415" stroke-width="2.2" stroke-linecap="square"/>
  <rect x="10.25" y="2.75" width="3.5" height="3.5" fill="#1C1B18"/>
</svg>"""


def write_hero_html(path: Path, overlay_b64: str):
    """Swiss Technical Datasheet Hero Banner (inspired by Typst + Vercel Geist + Radix Sand).
    Flat architectural grid, zero neon glow, zero 3D skew, zero pill soup."""
    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head><meta charset="utf-8">
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: 1200px; height: 420px; overflow: hidden;
    background: #F8F7F4;
    color: #1C1B18;
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "Inter", "PingFang SC", sans-serif;
    -webkit-font-smoothing: antialiased;
  }}
  .sheet {{
    width: 1200px; height: 420px;
    border: 1px solid #DFDDD6;
    background: #F8F7F4;
    display: flex; flex-direction: column;
  }}
  .meta-bar {{
    height: 40px; flex-shrink: 0;
    border-bottom: 1px solid #E3E1DB;
    background: #FDFDFC;
    padding: 0 32px;
    display: flex; align-items: center; justify-content: space-between;
  }}
  .brand-lock {{
    display: flex; align-items: center; gap: 9px;
    font-family: "SF Mono", Menlo, monospace; font-size: 12px; font-weight: 600;
    letter-spacing: 0.04em; color: #1C1B18;
  }}
  .brand-lock .ver {{ color: #84827A; font-weight: 500; }}
  .spec-line {{
    font-family: "SF Mono", Menlo, monospace; font-size: 11px; color: #6E6C65;
    letter-spacing: 0.04em;
  }}
  .spec-line b {{ color: #1C1B18; font-weight: 600; }}

  .body {{
    height: 378px;
    overflow: hidden;
    display: grid; grid-template-columns: 1.12fr 0.88fr;
  }}
  .left {{
    height: 378px;
    padding: 30px 36px 26px 32px;
    border-right: 1px solid #E3E1DB;
    display: flex; flex-direction: column; justify-content: space-between;
    background: #FDFDFC;
  }}
  .kicker {{
    font-family: "SF Mono", Menlo, monospace; font-size: 11px; font-weight: 600;
    letter-spacing: 0.08em; text-transform: uppercase; color: #D13415;
    margin-bottom: 10px;
  }}
  h1 {{
    font-size: 44px; font-weight: 700; letter-spacing: -0.035em; line-height: 1.06;
    color: #1C1B18; margin-bottom: 14px;
  }}
  h1 span {{ color: #84827A; font-weight: 450; }}
  .sub {{
    font-size: 14.5px; color: #54534E; line-height: 1.62; max-width: 560px;
  }}
  .stats {{
    display: grid; grid-template-columns: repeat(3, 1fr); gap: 18px;
    border-top: 1px solid #E3E1DB; padding-top: 16px;
  }}
  .stat-val {{
    font-family: "SF Mono", Menlo, monospace; font-size: 18px; font-weight: 650;
    color: #1C1B18; letter-spacing: -0.02em;
  }}
  .stat-lbl {{
    font-size: 11.5px; color: #75736C; margin-top: 2px;
  }}

  .right {{
    height: 378px;
    overflow: hidden;
    background: #F1F0EC;
    padding: 16px 24px 14px;
    display: flex; flex-direction: column; gap: 8px;
  }}
  .spec-hdr {{
    display: flex; align-items: center; justify-content: space-between; flex-shrink: 0;
    font-family: "SF Mono", Menlo, monospace; font-size: 10.5px; color: #6E6C65;
  }}
  .spec-pass {{ color: #1D7A5F; font-weight: 600; }}

  .specimen {{
    flex: 1; min-height: 0; overflow: hidden;
    background: #FFFFFF;
    border: 1px solid #DAD8D0;
    border-radius: 7px;
    display: flex; flex-direction: column;
    box-shadow: 0 2px 10px rgba(28, 27, 24, 0.05);
  }}
  .diff-strip {{
    flex-shrink: 0;
    padding: 6px 10px;
    background: #F7F6F2;
    border-bottom: 1px solid #E3E1DB;
    font-family: "SF Mono", Menlo, monospace;
    font-size: 10.5px; line-height: 1.45;
  }}
  .diff-del {{ color: #A82814; background: #FDECE9; padding: 0 4px; display: block; }}
  .diff-add {{ color: #16654C; background: #E6F6ED; padding: 0 4px; display: block; margin-top: 1px; }}
  .render-well {{
    flex: 1; min-height: 0; overflow: hidden;
    background: #0F172A;
    padding: 8px 10px;
    display: flex; align-items: center; justify-content: center;
  }}
  .render-well img {{
    width: 100%; height: 100%; max-width: 100%; max-height: 100%;
    object-fit: contain; display: block;
  }}
  .spec-foot {{
    flex-shrink: 0;
    display: flex; justify-content: space-between;
    font-family: "SF Mono", Menlo, monospace; font-size: 10.5px; color: #7C7A73;
  }}
</style></head>
<body>
  <div class="sheet">
    <div class="meta-bar">
      <div class="brand-lock">
        {AFDEC_MARK_SVG}
        <span>AFDEC</span>
        <span class="ver">/ v0.1.0</span>
      </div>
      <div class="spec-line"><b>PURE RUST</b> · #![forbid(unsafe_code)] · AVM2 &amp; AVM1 · MCP + JSON-RPC 2.0</div>
    </div>
    <div class="body">
      <div class="left">
        <div>
          <div class="kicker">SWF Semantic Engine &amp; Desktop Workbench</div>
          <h1>Afdec <span>Studio</span></h1>
          <p class="sub">
            100% 纯 Rust 构建的 Flash/SWF 零涟漪反编译引擎、双核编译器、无头矢量渲染器与桌面工作台。支持自带 API Key，或复制一段提示词直连本机 AI CLI 实时检视与编辑。
          </p>
        </div>
        <div class="stats">
          <div>
            <div class="stat-val">28</div>
            <div class="stat-lbl">正交 MCP / JSON-RPC 工具</div>
          </div>
          <div>
            <div class="stat-val">0 deps</div>
            <div class="stat-lbl">无 JVM / Flex / GPU 运行时</div>
          </div>
          <div>
            <div class="stat-val">AVM2 · 1</div>
            <div class="stat-lbl">AS3 &amp; AS1/2 双射方言与校验</div>
          </div>
        </div>
      </div>
      <div class="right">
        <div class="spec-hdr">
          <span>SPECIMEN · swf://rpg_hud/stage</span>
          <span class="spec-pass">avmplus PASS · 0 ripple</span>
        </div>
        <div class="specimen">
          <div class="diff-strip">
            <span class="diff-del">- public static const MAX_SLOTS:int = 30;</span>
            <span class="diff-add">+ public static const MAX_SLOTS:int = 60;</span>
          </div>
          <div class="render-well">
            <img src="data:image/png;base64,{overlay_b64}" />
          </div>
        </div>
        <div class="spec-foot">
          <span>afdec render --debug-overlay</span>
          <span>tiny-skia CPU · RGBA8 PNG</span>
        </div>
      </div>
    </div>
  </div>
</body></html>"""
    path.write_text(html, encoding="utf-8")


def write_render_diff_html(path: Path, demo):
    """Typst-inspired architectural specimen plate for real `tiny-skia` headless outputs."""
    dj = demo["diff_json"]
    pix_pct = dj.get("changed_ratio", 0.0) * 100.0
    text_cnt = len(dj.get("text_changes", []))
    app_cnt = len(dj.get("appearance_changes", []))
    geom_cnt = len(dj.get("geometry_changes", []))
    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head><meta charset="utf-8">
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: 1280px; height: 530px; overflow: hidden;
    background: #F8F7F4; color: #1C1B18;
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Inter", "PingFang SC", sans-serif;
    -webkit-font-smoothing: antialiased;
  }}
  .wrap {{
    width: 1280px; height: 530px; padding: 24px 30px;
    border: 1px solid #DFDDD6;
    background: #F8F7F4;
    display: flex; flex-direction: column; gap: 16px;
  }}
  .hdr {{
    display: flex; align-items: flex-end; justify-content: space-between;
    padding-bottom: 14px; border-bottom: 1px solid #E3E1DB;
  }}
  .hdr h2 {{ font-size: 20px; font-weight: 650; letter-spacing: -0.025em; color: #1C1B18; }}
  .hdr p {{ font-size: 12.5px; color: #63625C; margin-top: 3px; }}
  .hdr code {{
    font-family: "SF Mono", Menlo, monospace; font-size: 11.5px;
    background: #EFEEE9; border: 1px solid #E1DFD8; padding: 0 5px; border-radius: 3px; color: #1C1B18;
  }}
  .metrics {{
    display: flex; background: #FFFFFF; border: 1px solid #DAD8D0; border-radius: 6px; overflow: hidden;
  }}
  .mcell {{
    padding: 6px 12px; font-family: "SF Mono", Menlo, monospace; font-size: 11px; color: #6E6C65;
    border-right: 1px solid #E3E1DB;
  }}
  .mcell:last-child {{ border-right: none; }}
  .mcell b {{ color: #1C1B18; font-weight: 650; margin-left: 4px; }}
  .mcell.hi b {{ color: #D13415; }}
  .mcell.ok b {{ color: #1D7A5F; }}

  .grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px; flex: 1; min-height: 0; }}
  .card {{
    background: #FFFFFF; border: 1px solid #DFDDD6;
    border-radius: 8px; padding: 12px; display: flex; flex-direction: column; gap: 10px;
  }}
  .card-top {{ display: flex; align-items: center; justify-content: space-between; gap: 8px; }}
  .card-title {{
    display: flex; align-items: baseline; gap: 7px;
    font-size: 13.5px; font-weight: 600; color: #1C1B18;
  }}
  .idx {{ font-family: "SF Mono", Menlo, monospace; font-size: 11px; color: #84827A; font-weight: 600; }}
  .idx.accent {{ color: #D13415; }}
  .tag {{
    font-family: "SF Mono", Menlo, monospace; font-size: 10.5px;
    padding: 2px 7px; border-radius: 4px;
    background: #F4F3EE; border: 1px solid #E3E1DB; color: #5C5B55;
  }}
  .tag.ok {{ background: #E8F6EE; border-color: #B3DEC7; color: #1D7A5F; }}

  .img-box {{
    flex: 1; min-height: 0; border-radius: 5px; overflow: hidden;
    border: 1px solid #DAD8D0; background: #0F172A;
    display: flex; align-items: center; justify-content: center; padding: 8px;
  }}
  .img-box img {{ max-width: 100%; max-height: 100%; width: auto; height: auto; object-fit: contain; display: block; }}
  .foot {{ font-size: 12px; color: #5C5B55; line-height: 1.5; }}
  .foot code {{
    font-family: "SF Mono", Menlo, monospace; color: #1C1B18; font-size: 11px;
    background: #F4F3EE; padding: 0 4px; border-radius: 3px;
  }}
</style></head>
<body>
  <div class="wrap">
    <div class="hdr">
      <div>
        <h2>无头矢量渲染、多模态标注与组件级视觉差分</h2>
        <p>由纯 Rust <code>afdec-render</code> (<code>tiny-skia</code>) 无 GPU 确定性光栅化输出，无需 Flash Player 或浏览器</p>
      </div>
      <div class="metrics">
        <div class="mcell hi">PIXEL DIFF <b>{pix_pct:.1f}%</b></div>
        <div class="mcell">TEXT <b>{text_cnt}</b></div>
        <div class="mcell ok">APPEARANCE <b>{app_cnt}</b> · GEOM <b>{geom_cnt}</b></div>
      </div>
    </div>
    <div class="grid">
      <div class="card">
        <div class="card-top">
          <span class="card-title"><span class="idx">01</span> 基线无头光栅渲染</span>
          <span class="tag">r{demo['rev_before']} · Before</span>
        </div>
        <div class="img-box"><img src="data:image/png;base64,{demo['before_b64']}"/></div>
        <div class="foot">通过 <code>visual_write_vg</code> 合成矢量 HUD 与动态文本，由 <code>visual_render</code> 毫秒级输出 RGBA8 PNG。</div>
      </div>
      <div class="card">
        <div class="card-top">
          <span class="card-title"><span class="idx accent">02</span> 多模态 Debug Overlay</span>
          <span class="tag">r{demo['rev_after']} · --debug-overlay</span>
        </div>
        <div class="img-box"><img src="data:image/png;base64,{demo['overlay_b64']}"/></div>
        <div class="foot">自动叠加子实例边框、实例名（<code>slot_grid</code> / <code>cap_txt</code>）与原点准星，便于视觉模型精确定位组件。</div>
      </div>
      <div class="card">
        <div class="card-top">
          <span class="card-title"><span class="idx">03</span> 组件级 + 像素级差分</span>
          <span class="tag ok">r{demo['rev_before']} → r{demo['rev_after']}</span>
        </div>
        <div class="img-box"><img src="data:image/png;base64,{demo['diff_b64']}"/></div>
        <div class="foot">高亮扩容后新解锁格子、文本与外观变化，并同步返回结构化组件差异 JSON 供闭环验证。</div>
      </div>
    </div>
  </div>
</body></html>"""
    path.write_text(html, encoding="utf-8")


def write_architecture_html(path: Path):
    """Swiss Technical Block Architecture Diagram with crisp SVG orthogonal connectors & Lucide icons.
    Zero neon borders, zero radial glow, zero emojis."""
    ic_key = '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="#1C1B18" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M2.586 17.414A2 2 0 0 0 2 18.828V21a1 1 0 0 0 1 1h3a1 1 0 0 0 1-1v-1a1 1 0 0 1 1-1h1a1 1 0 0 0 1-1v-1a1 1 0 0 1 1-1h.172a2 2 0 0 0 1.414-.586l.814-.814a6.5 6.5 0 1 0-4-4z"/><circle cx="16.5" cy="7.5" r=".5" fill="#1C1B18"/></svg>'
    ic_term = '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="#1C1B18" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M12 19h8"/><path d="m4 17 6-6-6-6"/></svg>'
    ic_layers = '<svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="#1C1B18" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M12.83 2.18a2 2 0 0 0-1.66 0L2.6 6.08a1 1 0 0 0 0 1.83l8.58 3.91a2 2 0 0 0 1.66 0l8.58-3.9a1 1 0 0 0 0-1.83z"/><path d="M2 12a1 1 0 0 0 .58.91l8.6 3.91a2 2 0 0 0 1.65 0l8.58-3.9A1 1 0 0 0 22 12"/><path d="M2 17a1 1 0 0 0 .58.91l8.6 3.91a2 2 0 0 0 1.65 0l8.58-3.9A1 1 0 0 0 22 17"/></svg>'
    arrow_svg = '<svg width="12" height="22" viewBox="0 0 12 22" fill="none"><line x1="6" y1="0" x2="6" y2="18" stroke="#9B9890" stroke-width="1.3"/><path d="M2.5 14.5L6 18.5L9.5 14.5" stroke="#9B9890" stroke-width="1.3" stroke-linecap="square"/></svg>'

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head><meta charset="utf-8">
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: 1280px; height: 680px; overflow: hidden;
    background: #F8F7F4; color: #1C1B18;
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "Inter", "PingFang SC", sans-serif;
    -webkit-font-smoothing: antialiased;
  }}
  .wrap {{
    width: 1280px; height: 680px; padding: 24px 32px;
    border: 1px solid #DFDDD6;
    background: #F8F7F4;
    display: flex; flex-direction: column; gap: 0;
  }}
  .top-title {{
    display: flex; justify-content: space-between; align-items: baseline; gap: 16px;
    padding-bottom: 14px; margin-bottom: 14px;
    border-bottom: 1px solid #E3E1DB;
  }}
  .top-title h2 {{ font-size: 19px; font-weight: 650; letter-spacing: -0.025em; color: #1C1B18; white-space: nowrap; }}
  .top-title span {{ font-family: "SF Mono", Menlo, monospace; font-size: 11px; color: #78766E; white-space: nowrap; }}

  .tier {{
    background: #FFFFFF;
    border: 1px solid #DAD8D0;
    border-radius: 8px;
    padding: 13px 16px;
    display: flex; flex-direction: column; gap: 10px;
  }}
  .tier.recessed {{ background: #F2F1EC; }}
  .tier.core {{ flex: 1; }}

  .tier-head {{ display: flex; align-items: center; justify-content: space-between; }}
  .tier-left {{ display: flex; align-items: center; gap: 8px; }}
  .tier-idx {{
    font-family: "SF Mono", Menlo, monospace; font-size: 10.5px; font-weight: 700;
    padding: 1px 6px; border-radius: 4px;
    background: #1C1B18; color: #FDFDFC;
  }}
  .tier-idx.brand {{ background: #D13415; color: #FFFFFF; }}
  .tier-label {{
    font-family: "SF Mono", Menlo, monospace; font-size: 11.5px; font-weight: 650;
    letter-spacing: 0.04em; text-transform: uppercase; color: #1C1B18;
  }}
  .tier-meta {{ font-family: "SF Mono", Menlo, monospace; font-size: 11px; color: #78766E; }}

  .row-3 {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; }}
  .row-4 {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; }}
  .row-5 {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 10px; flex: 1; }}

  .box {{
    background: #FAF9F6; border: 1px solid #E3E1DB;
    border-radius: 6px; padding: 11px 12px;
    display: flex; flex-direction: column; gap: 5px;
  }}
  .tier.recessed .box {{ background: #FFFFFF; }}
  .box.kernel {{ border-top: 2px solid #1C1B18; background: #FDFDFC; }}
  .box.kernel.accent {{ border-top-color: #D13415; }}

  .box h4 {{
    font-size: 13px; font-weight: 600; color: #1C1B18;
    display: flex; align-items: center; gap: 7px;
  }}
  .box .crate-tag {{
    font-family: "SF Mono", Menlo, monospace; font-size: 10.5px; color: #84827A; font-weight: 500;
  }}
  .box p {{ font-size: 11.8px; color: #5C5B55; line-height: 1.48; }}
  .box code {{
    font-family: "SF Mono", Menlo, monospace; font-size: 10.8px; color: #1C1B18;
    background: #EFEEE9; padding: 0 4px; border-radius: 3px;
  }}
  .chips {{ display: flex; flex-wrap: wrap; gap: 4px; margin-top: 3px; }}
  .chip {{
    font-size: 10.5px; font-family: "SF Mono", Menlo, monospace;
    padding: 1px 6px; border-radius: 3px;
    background: #FFFFFF; color: #5C5B55;
    border: 1px solid #DFDDD6;
  }}

  .bus {{
    height: 30px;
    display: flex; align-items: center; justify-content: center; gap: 36px;
  }}
  .bus-item {{
    display: inline-flex; align-items: center; gap: 7px;
    font-family: "SF Mono", Menlo, monospace; font-size: 11px; color: #63625C;
  }}
</style></head>
<body>
  <div class="wrap">
    <div class="top-title">
      <h2>Afdec 全栈架构 — 双模式 AI 客户端 · 共享 MCP 协议层 · 纯 Rust 零涟漪内核</h2>
      <span>SINGLE BINARY · #![forbid(unsafe_code)] · ZERO RUNTIME</span>
    </div>

    <!-- Layer 5 -->
    <div class="tier">
      <div class="tier-head">
        <div class="tier-left">
          <span class="tier-idx brand">L5</span>
          <span class="tier-label">End-User Clients</span>
        </div>
        <span class="tier-meta">macOS Afdec Studio.app · Windows Afdec Studio.exe · afdec ui</span>
      </div>
      <div class="row-3">
        <div class="box">
          <h4>{ic_key} <span>BYOK API Key 直连</span></h4>
          <p>原生流式对话 + 28 工具闭环 + 多模态渲染图回看，Key 以 <code>0600</code> 权限仅存本机。</p>
          <div class="chips">
            <span class="chip">OpenAI / 兼容</span><span class="chip">DeepSeek</span><span class="chip">Claude</span><span class="chip">Gemini</span><span class="chip">Ollama</span>
          </div>
        </div>
        <div class="box">
          <h4>{ic_term} <span>链接自己的 CLI（免填配置）</span></h4>
          <p>一键复制接入提示词发给外部 AI CLI，通过 <code>/mcp</code> 或 <code>mcp-proxy</code> 实时共享工作区。</p>
          <div class="chips">
            <span class="chip">Claude Code</span><span class="chip">Codex CLI</span><span class="chip">Gemini CLI</span><span class="chip">Cursor</span>
          </div>
        </div>
        <div class="box">
          <h4>{ic_layers} <span>实时可视化工作台</span></h4>
          <p>原生文件/目录选择器、AS3/AS2 单元浏览器、舞台无头预览与共享引擎实时活动流。</p>
          <div class="chips">
            <span class="chip">Stage Render</span><span class="chip">Debug Overlay</span><span class="chip">SSE Live Sync</span>
          </div>
        </div>
      </div>
    </div>

    <div class="bus">
      <span class="bus-item">{arrow_svg} <span>Streamable HTTP /mcp + SSE</span></span>
      <span class="bus-item">{arrow_svg} <span>afdec mcp-proxy (stdio ↔ HTTP)</span></span>
      <span class="bus-item">{arrow_svg} <span>Local JSON-RPC 2.0 (Socket / Pipe / TCP)</span></span>
    </div>

    <!-- Layer 4 -->
    <div class="tier recessed">
      <div class="tier-head">
        <div class="tier-left">
          <span class="tier-idx">L4</span>
          <span class="tier-label">Dual-Protocol Daemon &amp; MVCC Transaction Engine</span>
        </div>
        <span class="tier-meta">afdec-proto · afdec-daemon · afdec-engine</span>
      </div>
      <div class="row-4">
        <div class="box">
          <h4>28 个正交语义工具</h4>
          <p><code>serde</code> + <code>schemars</code> 单一契约源，覆盖工作区、语义图、场景、双核代码与视觉。</p>
        </div>
        <div class="box">
          <h4>MVCC 快照 DAG</h4>
          <p><code>TxId</code> 隔离防脏读，<code>RevisionId</code> O(1) 切版本，失败自动原子回滚。</p>
        </div>
        <div class="box">
          <h4>提交前静态校验</h4>
          <p>每次 <code>code_write</code> / <code>commit</code> 必经 AVM2 <code>avmplus</code> + AVM1 边界 + 拓扑校验。</p>
        </div>
        <div class="box">
          <h4>抗漂移补丁与编译</h4>
          <p><code>SemanticPatchRecipe</code> 跨版本重放，及链接宿主域的独立 <code>Patch SWF</code> 编译。</p>
        </div>
      </div>
    </div>

    <div class="bus">
      <span class="bus-item">{arrow_svg} <span>Sync Deterministic Core · All Types Send + Sync · Zero Global Mutable State</span></span>
    </div>

    <!-- Layer 0-3 -->
    <div class="tier core">
      <div class="tier-head">
        <div class="tier-left">
          <span class="tier-idx">L0–L3</span>
          <span class="tier-label">Pure-Rust Zero-Ripple Kernel Crates</span>
        </div>
        <span class="tier-meta">Zero JVM · Zero Flex SDK · Zero GPU Dependency</span>
      </div>
      <div class="row-5">
        <div class="box kernel">
          <span class="crate-tag">LAYER 0</span>
          <h4>afdec-swf</h4>
          <p>FWS / CWS / ZWS 无损容器，保留强制长头与未修改 Tag 原字节直出，零涟漪回写。</p>
        </div>
        <div class="box kernel">
          <span class="crate-tag">LAYER 1</span>
          <h4>afdec-graph</h4>
          <p>多 SWF 语义图、<code>SymbolCard</code> 预制体、时间轴轨道、9 类 <code>XrefGraph</code> 与 <code>impact</code> 切片。</p>
        </div>
        <div class="box kernel accent">
          <span class="crate-tag">LAYER 2</span>
          <h4>avm2 / avm1</h4>
          <p><code>Afdec-AS3</code> / <code>AS2</code> 双射方言、<code>raw_bytecode</code> 混淆隔离与 Tag 253 跨跳对抗。</p>
        </div>
        <div class="box kernel">
          <span class="crate-tag">LAYER 3A</span>
          <h4>afdec-vg</h4>
          <p><code>DefineShape1..4</code> 平面半边网格 ↔ <code>Afdec-VG</code> / SVG 双向无损转换与九宫格。</p>
        </div>
        <div class="box kernel">
          <span class="crate-tag">LAYER 3B</span>
          <h4>afdec-render</h4>
          <p><code>tiny-skia</code> 确定性 CPU 渲染、按需字体 LRU、<code>debug_overlay</code> 与组件级 <code>visual.diff</code>。</p>
        </div>
      </div>
    </div>
  </div>
</body></html>"""
    path.write_text(html, encoding="utf-8")


def frame_screenshot_html(out_html: Path, raw_png_path: Path, title_text: str, subtitle: str):
    """Frames live Studio Paper desktop screenshots on a calm neutral studio mat (#EFEEEA)
    with crisp macOS Light window chrome (inspired by Typst & Zed README presentation)."""
    b64 = base64.b64encode(raw_png_path.read_bytes()).decode("ascii")
    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html {{
    width: 1400px; height: 900px; overflow: hidden;
    background: #EFEEEA;
  }}
  body {{
    width: 1400px; height: 900px; overflow: hidden;
    background: #EFEEEA;
    display: flex; align-items: center; justify-content: center; padding: 26px;
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "PingFang SC", sans-serif;
  }}
  .window {{
    width: 1348px; height: 848px; border-radius: 12px; overflow: hidden;
    border: 1px solid #DEDEDA;
    box-shadow: 0 22px 54px rgba(20, 20, 20, 0.12), 0 2px 6px rgba(20, 20, 20, 0.05);
    display: flex; flex-direction: column; background: #F3F3F1;
  }}
  .titlebar {{
    height: 34px; flex-shrink: 0; background: #F3F3F1;
    border-bottom: 1px solid #DEDEDA;
    display: flex; align-items: center; justify-content: space-between; padding: 0 14px;
  }}
  .lights {{ display: flex; gap: 7px; }}
  .lights span {{
    width: 11px; height: 11px; border-radius: 50%; display: block;
    border: 0.5px solid rgba(0, 0, 0, 0.12);
  }}
  .tb-title {{ font-size: 12px; font-weight: 600; color: #3A3934; letter-spacing: -0.01em; }}
  .tb-sub {{ font-family: "SF Mono", Menlo, monospace; font-size: 11px; color: #84827A; }}
  .content {{ flex: 1; min-height: 0; overflow: hidden; background: #F3F3F1; }}
  .content img {{ width: 100%; height: 100%; object-fit: contain; display: block; }}
</style></head>
<body>
  <div class="window">
    <div class="titlebar">
      <div class="lights">
        <span style="background:#FF5F56"></span>
        <span style="background:#FFBD2E"></span>
        <span style="background:#27C93F"></span>
      </div>
      <div class="tb-title">{title_text}</div>
      <div class="tb-sub">{subtitle}</div>
    </div>
    <div class="content"><img src="data:image/png;base64,{b64}"/></div>
  </div>
</body></html>"""
    out_html.write_text(html, encoding="utf-8")


def write_flashaimaster_card_html(path: Path):
    """Restrained Swiss Editorial Callout Card (zero radial glow, zero gradient pill button)."""
    arrow_up_right = '<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M7 7h10v10"/><path d="M7 17 17 7"/></svg>'
    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head><meta charset="utf-8">
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: 1200px; height: 210px; overflow: hidden;
    background: #F8F7F4;
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "Inter", "PingFang SC", sans-serif;
    color: #1C1B18;
    -webkit-font-smoothing: antialiased;
  }}
  .card {{
    position: relative; width: 1200px; height: 210px;
    padding: 28px 40px 28px 44px;
    background: #FDFDFC;
    border: 1px solid #DFDDD6;
    border-left: 4px solid #D13415;
    display: flex; align-items: center; justify-content: space-between; gap: 36px;
  }}
  .left {{ display: flex; flex-direction: column; gap: 9px; max-width: 840px; }}
  .eyebrow {{
    font-family: "SF Mono", Menlo, "PingFang SC", sans-serif; font-size: 11px; font-weight: 600;
    color: #D13415; letter-spacing: 0.06em;
  }}
  h2 {{ font-size: 25px; font-weight: 700; letter-spacing: -0.02em; line-height: 1.2; color: #1C1B18; }}
  .desc {{ font-size: 13.8px; color: #5C5B55; line-height: 1.6; }}
  .desc code {{
    font-family: "SF Mono", Menlo, monospace; font-size: 12.5px; color: #1C1B18;
    background: #F1F0EC; border: 1px solid #E3E1DB; padding: 0 5px; border-radius: 3px;
  }}
  .specs {{
    font-family: "SF Mono", Menlo, "PingFang SC", sans-serif; font-size: 11.5px; color: #78766E;
    margin-top: 3px; letter-spacing: 0.01em;
  }}
  .right {{
    flex-shrink: 0; display: flex; flex-direction: column; align-items: flex-end; gap: 8px;
  }}
  .cta {{
    display: inline-flex; align-items: center; gap: 8px;
    padding: 11px 22px; border-radius: 6px;
    background: #1C1B18; color: #FDFDFC;
    font-size: 14px; font-weight: 600; letter-spacing: -0.01em;
  }}
  .url {{ font-family: "SF Mono", Menlo, monospace; font-size: 11.5px; color: #78766E; }}
</style></head>
<body>
  <div class="card">
    <div class="left">
      <div class="eyebrow">AFDEC 作者打造的官方旗舰桌面端 · 开箱即用</div>
      <h2>FlashAIMaster — 拖入、游玩并魔改经典 Flash 游戏</h2>
      <p class="desc">免去手动配置 MCP 与 CLI。拖入任意经典 <code>.swf</code> 游戏即可在原生桌面工作台内实时游玩、即时试玩验证，并用自然语言让 AI 修改玩法、数值与界面。</p>
      <div class="specs">零 CLI / MCP 配置  ·  内置原生 Flash 实时游玩  ·  自然语言 AI 魔改  ·  macOS &amp; Windows</div>
    </div>
    <div class="right">
      <div class="cta"><span>体验 FlashAIMaster</span>{arrow_up_right}</div>
      <div class="url">xcil.cc/flashaimaster</div>
    </div>
  </div>
</body></html>"""
    path.write_text(html, encoding="utf-8")


def main():
    if not AFDEC_BIN.is_file():
        raise SystemExit(f"missing release binary: {AFDEC_BIN} (run cargo build --release --bin afdec)")

    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    tmp_root = Path(tempfile.mkdtemp(prefix="afdec-illus-"))
    try:
        snap_bin = tmp_root / "snap_webview"
        print("[1/5] Compiling Swift Retina WKWebView snapshotter...")
        subprocess.check_call(
            [
                "swiftc",
                "-O",
                "-framework",
                "Cocoa",
                "-framework",
                "WebKit",
                str(SCRIPT_DIR / "snap_webview.swift"),
                "-o",
                str(snap_bin),
            ]
        )

        demo_home = tmp_root / "studio_home"
        demo_home.mkdir(parents=True, exist_ok=True)

        print("[2/5] Starting real Afdec Studio server & authoring live demo SWF...")
        env = os.environ.copy()
        env["AFDEC_STUDIO_HOME"] = str(demo_home)
        proc = subprocess.Popen(
            [str(AFDEC_BIN), "ui", "--addr", "127.0.0.1:0", "--no-open", "--print-url-json"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        try:
            boot_line = proc.stdout.readline()
            info = json.loads(boot_line)
            port, token, launch_url = info["port"], info["token"], info["url"]
            base_url = f"http://127.0.0.1:{port}"

            demo = build_demo_swf_and_renders(base_url, token, tmp_root)

            for prov in [
                {
                    "name": "DeepSeek",
                    "kind": "open_ai_compat",
                    "base_url": "https://api.deepseek.com/v1",
                    "api_key": "sk-demo0000000000009f2a",
                    "model": "deepseek-chat",
                    "supports_vision": False,
                    "set_active": False,
                },
                {
                    "name": "Anthropic Claude",
                    "kind": "anthropic",
                    "base_url": "https://api.anthropic.com",
                    "api_key": "sk-ant-demo00000000c41e",
                    "model": "claude-sonnet-4-20250514",
                    "supports_vision": True,
                    "set_active": True,
                },
                {
                    "name": "Google Gemini",
                    "kind": "gemini",
                    "base_url": "https://generativelanguage.googleapis.com",
                    "api_key": "AIzaDemo00000000007b2d",
                    "model": "gemini-2.5-pro",
                    "supports_vision": True,
                    "set_active": False,
                },
            ]:
                api_call(base_url, token, "POST", "/api/providers", prov)

            print("[3/5] Capturing real live Afdec Studio UI screenshots (2x Retina)...")

            # Screenshot A: Main Workbench (Stage Light Indigo + Flash Timeline RunCard + centered real preview)
            js_workbench = tmp_root / "setup_workbench.js"
            js_workbench.write_text(
                f"""
                (async () => {{
                  if (window.afdecSetPalette) window.afdecSetPalette('white-indigo');
                  const overlayB64 = {json.dumps(demo['overlay_b64'])};
                  const chatMsgs = document.getElementById('chatMessages');
                  const emptyEl = document.getElementById('chatEmptyState');
                  if (emptyEl) emptyEl.classList.add('hidden');
                  const chips = document.getElementById('quickChips');
                  if (chips) chips.classList.add('hidden');
                  const icEngine = '<svg class="ic ic-xs" aria-hidden="true"><use href="#ic-engine"></use></svg>';
                  const icChev = '<svg class="ic ic-xs" aria-hidden="true"><use href="#ic-chevron-right"></use></svg>';
                  if (chatMsgs) {{
                    chatMsgs.innerHTML = `
                      <div class="msg-row user">
                        <div class="msg-bubble">请检查 rpg_hud.swf 的背包容量逻辑，把 MAX_SLOTS 从 30 扩容到 60，更新界面并渲染舞台预览。</div>
                      </div>
                      <div class="msg-row assistant">
                        <div class="msg-bubble">
                          <div class="run-block expanded">
                            <button type="button" class="run-chip">
                              <span class="run-chip-marks"><span class="kf kf-hollow"></span><span class="kf kf-diamond"></span></span>
                              <span class="run-chip-label">已执行 3 步</span>
                              <span class="run-chip-sum">${{icEngine}}<span>31ms · 已写入修改 · Anthropic Claude</span></span>
                              <span class="run-chip-chev">${{icChev}}</span>
                            </button>
                            <div class="run-card">
                              <div class="run-ruler" aria-hidden="true"></div>
                              <div class="run-entries">
                                <details class="run-step is-mutating"><summary><span class="run-step-rail"><span class="kf kf-diamond"></span></span><span class="run-step-name">code_write</span><span class="run-step-detail">swf://rpg_hud/as3/game.HudMain · MAX_SLOTS 30 → 60</span><span class="run-step-dur is-ok">16ms</span></summary></details>
                                <details class="run-step"><summary><span class="run-step-rail"><span class="kf kf-hollow"></span></span><span class="run-step-name">code_verify</span><span class="run-step-detail">all_movies · avmplus 0 errors</span><span class="run-step-dur is-ok">3ms</span></summary></details>
                                <details class="run-step"><summary><span class="run-step-rail"><span class="kf kf-hollow"></span></span><span class="run-step-name">visual_render</span><span class="run-step-detail">stage · rpg_hud · debug_overlay</span><span class="run-step-dur is-ok">12ms</span></summary></details>
                              </div>
                            </div>
                          </div>
                          <div class="inline-renders">
                            <div class="inline-render-wrap">
                              <img class="inline-render-img" style="max-height:196px" src="data:image/png;base64,${{overlayB64}}" />
                            </div>
                          </div>
                          <div class="md-body">
                            <p>已完成 <strong>rpg_hud.swf</strong> 扩容与视觉同步，并提交为快照 <code>r{demo['rev_after']}</code>：</p>
                            <ul>
                              <li><strong>AS3 代码微创修改</strong>：<code>swf://rpg_hud/as3/game.HudMain</code> 中 <code>MAX_SLOTS</code> 已由 <code>30</code> 改为 <code>60</code>，其余字节码零漂移。</li>
                              <li><strong>界面与文本同步</strong>：解锁第二排背包格子高亮，更新 <code>cap_txt</code> / <code>tier_txt</code>，<code>avmplus</code> 静态校验通过。</li>
                            </ul>
                          </div>
                        </div>
                      </div>`;
                  }}
                  const chk = document.getElementById('renderOverlayCheck');
                  if (chk) chk.checked = true;
                  const btn = document.getElementById('btnRenderNow');
                  if (btn) btn.click();
                }})();
                """,
                encoding="utf-8",
            )
            raw_wb = tmp_root / "raw_workbench.png"
            subprocess.check_call([str(snap_bin), launch_url, str(raw_wb), "1346", "812", "950", str(js_workbench)])
            wb_frame_html = tmp_root / "frame_workbench.html"
            frame_screenshot_html(wb_frame_html, raw_wb, "Afdec Studio", "macOS / Windows · MCP Live")
            subprocess.check_call([str(snap_bin), str(wb_frame_html), str(ASSETS_DIR / "studio-workbench.png"), "1400", "900", "300"])

            # Screenshot B: Connection Hub — API Key (BYOK) tab
            js_api_hub = tmp_root / "setup_api_hub.js"
            js_api_hub.write_text(
                """
                (() => {
                  if (window.afdecSetTheme) window.afdecSetTheme('light');
                  document.getElementById('btnOpenApiHub')?.click();
                  setTimeout(() => {
                    const banner = document.getElementById('provTestBanner');
                    if (banner) {
                      banner.className = 'test-banner ok';
                      banner.textContent = 'OK · 连接成功 (284 ms) — 回复：OK · 28 个 Afdec 工具已就绪';
                      banner.classList.remove('hidden');
                    }
                  }, 150);
                })();
                """,
                encoding="utf-8",
            )
            subprocess.check_call([str(snap_bin), launch_url, str(ASSETS_DIR / "studio-api-key.png"), "1100", "740", "600", str(js_api_hub)])

            # Screenshot C: Connection Hub — Zero-Form CLI Prompt tab
            js_cli_hub = tmp_root / "setup_cli_hub.js"
            js_cli_hub.write_text(
                f"""
                (() => {{
                  if (window.afdecSetTheme) window.afdecSetTheme('light');
                  document.getElementById('btnOpenCliHub')?.click();
                  setTimeout(() => {{
                    const rawBin = {json.dumps(str(AFDEC_BIN))};
                    const rawPort = {json.dumps(f":{port}/mcp")};
                    for (const id of ['cliPromptPreview', 'snipClaude', 'snipCodex', 'snipJson']) {{
                      const el = document.getElementById(id);
                      if (el && el.textContent) {{
                        el.textContent = el.textContent
                          .split(rawBin).join('/usr/local/bin/afdec')
                          .split(rawPort).join(':8788/mcp');
                      }}
                    }}
                    const pill = document.getElementById('cliConnectStatusPill');
                    if (pill) {{
                      pill.className = 'status-pill pill-ok';
                      pill.textContent = '已联动 · 最近 visual_render';
                    }}
                  }}, 180);
                }})();
                """,
                encoding="utf-8",
            )
            subprocess.check_call([str(snap_bin), launch_url, str(ASSETS_DIR / "studio-cli-bridge.png"), "1100", "740", "600", str(js_cli_hub)])

        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()

        print("[4/5] Rendering Hero Banner, Render/Diff plate, Architecture diagram, and FlashAIMaster card...")
        hero_html = tmp_root / "hero.html"
        write_hero_html(hero_html, demo["overlay_b64"])
        subprocess.check_call([str(snap_bin), str(hero_html), str(ASSETS_DIR / "hero-banner.png"), "1200", "420", "300"])

        rd_html = tmp_root / "render_diff.html"
        write_render_diff_html(rd_html, demo)
        subprocess.check_call([str(snap_bin), str(rd_html), str(ASSETS_DIR / "render-and-diff.png"), "1280", "530", "300"])

        arch_html = tmp_root / "arch.html"
        write_architecture_html(arch_html)
        subprocess.check_call([str(snap_bin), str(arch_html), str(ASSETS_DIR / "architecture-overview.png"), "1280", "680", "300"])

        fam_html = tmp_root / "flashaimaster_card.html"
        write_flashaimaster_card_html(fam_html)
        subprocess.check_call([str(snap_bin), str(fam_html), str(ASSETS_DIR / "flashaimaster-card.png"), "1200", "210", "250"])

        print("[5/5] Done! Generated illustrations in docs/assets/:")
        for p in sorted(ASSETS_DIR.glob("*.png")):
            print(f"  - {p.name}: {p.stat().st_size / 1024:.1f} KB")
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    main()
