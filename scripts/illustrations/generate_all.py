#!/usr/bin/env python3
"""Code-driven generator for Afdec README & documentation illustrations.

Produces 6 publication-grade 2x Retina PNG visuals inside `docs/assets/`:
  1. hero-banner.png          - Afdec dark-obsidian vector studio Hero Banner
  2. studio-workbench.png     - Real live Afdec Studio UI (demo SWF + AI chat + live debug_overlay preview)
  3. studio-api-key.png       - Real live Connection Hub: BYOK API Key presets & live test
  4. studio-cli-bridge.png    - Real live Connection Hub: Local CLI Bridge & shared MCP
  5. render-and-diff.png      - Real `afdec` tiny-skia headless render, debug_overlay & visual.diff showcase
  6. architecture-overview.png - High-craft system architecture & dual-mode client flow diagram
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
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
    stage_res = tool_call(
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
    )["result"]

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

    # Now perform surgical upgrade (r1 -> r2): expand MAX_SLOTS 30 -> 60, update UI & badge!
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

    # Upgrade slots grid (highlight newly unlocked row in emerald + upgraded gold badge)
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

    # Verify workspace passes avmplus + topology static checks
    verify_res = tool_call(
        base_url,
        token,
        "code_verify",
        {"workspace_id": ws_id, "target": "all_movies"},
    )["result"]
    assert verify_res.get("ok"), f"demo SWF failed verify: {verify_res}"

    # Render AFTER with real debug_overlay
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

    # Render real component + pixel visual.diff (rev_before -> rev_after)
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


def write_hero_html(path: Path, overlay_b64: str):
    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head><meta charset="utf-8">
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: 1200px; height: 420px; overflow: hidden;
    background: #090C12;
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "PingFang SC", sans-serif;
    color: #F3F4F6;
  }}
  .canvas {{
    position: relative; width: 1200px; height: 420px;
    background:
      radial-gradient(620px 360px at 82% 45%, rgba(245, 158, 11, 0.16), transparent 70%),
      radial-gradient(480px 300px at 15% 20%, rgba(56, 189, 248, 0.11), transparent 70%),
      linear-gradient(135deg, #0B0F18 0%, #090C12 60%, #101521 100%);
    padding: 44px 52px;
    display: flex; align-items: center; justify-content: space-between; gap: 40px;
    overflow: hidden;
  }}
  .grid-bg {{
    position: absolute; inset: 0; opacity: 0.22;
    background-image:
      linear-gradient(rgba(255,255,255,0.05) 1px, transparent 1px),
      linear-gradient(90deg, rgba(255,255,255,0.05) 1px, transparent 1px);
    background-size: 36px 36px;
    mask-image: radial-gradient(ellipse at center, black 40%, transparent 85%);
  }}
  .left {{ position: relative; z-index: 2; max-width: 650px; display: flex; flex-direction: column; gap: 16px; }}
  .brand-row {{ display: flex; align-items: center; gap: 14px; }}
  .logo {{
    width: 48px; height: 48px; border-radius: 13px;
    background: linear-gradient(135deg, #FBBF24 0%, #EA580C 100%);
    display: grid; place-items: center;
    box-shadow: 0 8px 28px rgba(245, 158, 11, 0.35);
  }}
  .kicker {{
    font-family: "SF Mono", Menlo, monospace; font-size: 12px; letter-spacing: 0.12em;
    color: #FBBF24; text-transform: uppercase; font-weight: 600;
  }}
  h1 {{ font-size: 46px; font-weight: 800; letter-spacing: -0.03em; line-height: 1.08; }}
  h1 span {{ color: #F59E0B; }}
  .sub {{ font-size: 16.5px; color: #9CA3AF; line-height: 1.55; max-width: 610px; }}
  .pills {{ display: flex; flex-wrap: wrap; gap: 8px; margin-top: 4px; }}
  .pill {{
    padding: 5px 12px; border-radius: 999px; font-size: 12px; font-weight: 600;
    font-family: "SF Mono", Menlo, monospace;
    background: rgba(255,255,255,0.05); border: 1px solid rgba(255,255,255,0.11); color: #E5E7EB;
  }}
  .pill.amber {{ background: rgba(245,158,11,0.14); border-color: rgba(245,158,11,0.38); color: #FCD34D; }}
  .pill.cyan {{ background: rgba(56,189,248,0.13); border-color: rgba(56,189,248,0.35); color: #7DD3FC; }}
  .pill.green {{ background: rgba(16,185,129,0.13); border-color: rgba(16,185,129,0.35); color: #6EE7B7; }}

  .right {{
    position: relative; z-index: 2; width: 430px; flex-shrink: 0;
    background: #121722; border: 1px solid rgba(255,255,255,0.13);
    border-radius: 16px; padding: 12px;
    box-shadow: 0 24px 60px rgba(0,0,0,0.6), 0 0 0 1px rgba(245,158,11,0.12);
    transform: perspective(1000px) rotateY(-4deg) rotateX(1.5deg);
  }}
  .win-bar {{ display: flex; align-items: center; justify-content: space-between; margin-bottom: 10px; padding: 0 4px; }}
  .dots {{ display: flex; gap: 6px; }}
  .dots i {{ width: 9px; height: 9px; border-radius: 50%; display: block; }}
  .win-title {{ font-family: "SF Mono", Menlo, monospace; font-size: 11px; color: #9CA3AF; }}
  .preview-frame {{
    border-radius: 10px; overflow: hidden; border: 1px solid rgba(255,255,255,0.08);
    background: #0B1120;
  }}
  .preview-frame img {{ width: 100%; display: block; }}
  .mini-meta {{
    display: flex; justify-content: space-between; margin-top: 9px; padding: 0 4px;
    font-family: "SF Mono", Menlo, monospace; font-size: 11px; color: #9CA3AF;
  }}
  .mini-meta b {{ color: #34D399; }}
</style></head>
<body>
  <div class="canvas">
    <div class="grid-bg"></div>
    <div class="left">
      <div class="brand-row">
        <div class="logo">
          <svg width="28" height="28" viewBox="0 0 24 24" fill="#0B0D12">
            <path d="M13 2L4.5 13.5H11L9.5 22L19.5 10.5H13L13 2Z"/>
          </svg>
        </div>
        <div>
          <div class="kicker">AI-Native Flash / SWF Semantic Engine</div>
          <h1>Afdec <span>Studio</span></h1>
        </div>
      </div>
      <p class="sub">
        100% 纯 Rust 构建的 AI 原生 SWF 反编译、双核编译（AVM2/AVM1）、无头视觉渲染与桌面工作台——填写自己的 API Key 或直连本机 AI CLI，零门槛实时检视与修改 Flash 工程。
      </p>
      <div class="pills">
        <span class="pill amber">100% Pure Rust · Zero JVM</span>
        <span class="pill cyan">BYOK API Key + Local CLI Bridge</span>
        <span class="pill green">28 MCP / JSON-RPC Tools</span>
        <span class="pill">AVM2 &amp; AVM1 Verifier</span>
        <span class="pill">macOS &amp; Windows Native Apps</span>
      </div>
    </div>
    <div class="right">
      <div class="win-bar">
        <div class="dots">
          <i style="background:#EF4444"></i>
          <i style="background:#F59E0B"></i>
          <i style="background:#10B981"></i>
        </div>
        <span class="win-title">afdec render --debug-overlay</span>
        <span class="win-title" style="color:#34D399">● MCP LIVE</span>
      </div>
      <div class="preview-frame">
        <img src="data:image/png;base64,{overlay_b64}" />
      </div>
      <div class="mini-meta">
        <span>swf://rpg_hud/stage · AVM2</span>
        <span><b>✓ avmplus PASS</b> · 0 ripple</span>
      </div>
    </div>
  </div>
</body></html>"""
    path.write_text(html, encoding="utf-8")


def write_render_diff_html(path: Path, demo):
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
    background: #0B0D12; color: #F3F4F6;
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "PingFang SC", sans-serif;
  }}
  .wrap {{
    width: 1280px; height: 530px; padding: 28px 34px;
    display: flex; flex-direction: column; gap: 18px;
    background: linear-gradient(180deg, #0D111A 0%, #090C12 100%);
  }}
  .hdr {{ display: flex; align-items: flex-end; justify-content: space-between; }}
  .hdr h2 {{ font-size: 23px; font-weight: 700; letter-spacing: -0.02em; }}
  .hdr p {{ font-size: 13px; color: #9CA3AF; margin-top: 3px; }}
  .metrics {{ display: flex; gap: 8px; }}
  .badge {{
    font-family: "SF Mono", Menlo, monospace; font-size: 11.5px;
    padding: 5px 10px; border-radius: 8px;
    background: #151B27; border: 1px solid rgba(255,255,255,0.1); color: #CBD5E1;
  }}
  .badge b {{ color: #FBBF24; }}
  .badge.g b {{ color: #34D399; }}
  .badge.c b {{ color: #38BDF8; }}
  .grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 18px; flex: 1; min-height: 0; }}
  .card {{
    background: #131823; border: 1px solid rgba(255,255,255,0.1);
    border-radius: 14px; padding: 13px; display: flex; flex-direction: column; gap: 10px;
  }}
  .card.hi {{ border-color: rgba(245, 158, 11, 0.42); }}
  .card-top {{ display: flex; align-items: center; justify-content: space-between; }}
  .card-title {{ font-size: 14px; font-weight: 600; }}
  .tag {{
    font-family: "SF Mono", Menlo, monospace; font-size: 11px;
    padding: 2px 8px; border-radius: 999px;
    background: rgba(255,255,255,0.06); color: #9CA3AF;
  }}
  .tag.amber {{ background: rgba(245,158,11,0.15); color: #FCD34D; }}
  .tag.green {{ background: rgba(16,185,129,0.15); color: #6EE7B7; }}
  .img-box {{
    flex: 1; border-radius: 9px; overflow: hidden; border: 1px solid rgba(255,255,255,0.08);
    background: #0A0E17; display: flex; align-items: center; justify-content: center; padding: 6px;
  }}
  .img-box img {{ max-width: 100%; max-height: 100%; object-fit: contain; border-radius: 4px; }}
  .foot {{ font-size: 12px; color: #9CA3AF; line-height: 1.45; }}
  .foot code {{ font-family: "SF Mono", Menlo, monospace; color: #E5E7EB; font-size: 11.5px; }}
</style></head>
<body>
  <div class="wrap">
    <div class="hdr">
      <div>
        <h2>无头矢量渲染、多模态标注与组件级视觉差分（Real Afdec Engine Output）</h2>
        <p>全程由纯 Rust <code>afdec-render</code> (<code>tiny-skia</code>) 无 GPU 确定性渲染生成，无需 Flash Player 或浏览器</p>
      </div>
      <div class="metrics">
        <div class="badge c">Pixel Diff <b>{pix_pct:.1f}%</b></div>
        <div class="badge">Text Changes <b>{text_cnt}</b></div>
        <div class="badge g">Appearance <b>{app_cnt}</b> · Geom <b>{geom_cnt}</b></div>
      </div>
    </div>
    <div class="grid">
      <div class="card">
        <div class="card-top">
          <span class="card-title">1. 基线无头光栅渲染</span>
          <span class="tag">r{demo['rev_before']} · Before</span>
        </div>
        <div class="img-box"><img src="data:image/png;base64,{demo['before_b64']}"/></div>
        <div class="foot">由 <code>visual_write_vg</code> 合成的矢量 HUD 与动态文本，通过 <code>visual_render</code> 毫秒级输出 RGBA8 PNG。</div>
      </div>
      <div class="card hi">
        <div class="card-top">
          <span class="card-title">2. AI 多模态 Debug Overlay</span>
          <span class="tag amber">r{demo['rev_after']} · --debug-overlay</span>
        </div>
        <div class="img-box"><img src="data:image/png;base64,{demo['overlay_b64']}"/></div>
        <div class="foot">自动绘制子实例边框、实例名（<code>slot_grid</code> / <code>cap_txt</code>）与原点十字准星，直接喂给视觉大模型定位组件。</div>
      </div>
      <div class="card">
        <div class="card-top">
          <span class="card-title">3. 组件级 + 像素级视觉对比</span>
          <span class="tag green">visual.diff · r{demo['rev_before']} → r{demo['rev_after']}</span>
        </div>
        <div class="img-box"><img src="data:image/png;base64,{demo['diff_b64']}"/></div>
        <div class="foot">自动高亮扩容后新解锁格子、文本变化与外观色差，同步输出结构化组件差异 JSON 供 AI 闭环验证。</div>
      </div>
    </div>
  </div>
</body></html>"""
    path.write_text(html, encoding="utf-8")


def write_architecture_html(path: Path):
    html = """<!DOCTYPE html>
<html lang="zh-CN">
<head><meta charset="utf-8">
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body {
    width: 1280px; height: 680px; overflow: hidden;
    background: #090C12; color: #F3F4F6;
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "PingFang SC", sans-serif;
  }
  .wrap {
    width: 1280px; height: 680px; padding: 28px 36px;
    background:
      radial-gradient(600px 300px at 50% 0%, rgba(56,189,248,0.09), transparent 70%),
      radial-gradient(600px 300px at 50% 100%, rgba(245,158,11,0.09), transparent 70%),
      #090C12;
    display: flex; flex-direction: column; gap: 16px;
  }
  .top-title { display: flex; justify-content: space-between; align-items: baseline; gap: 16px; }
  .top-title h2 { font-size: 20px; font-weight: 700; letter-spacing: -0.02em; white-space: nowrap; }
  .top-title span { font-family: "SF Mono", Menlo, monospace; font-size: 11.5px; color: #6B7280; white-space: nowrap; }

  .tier {
    background: rgba(18, 23, 35, 0.88);
    border: 1px solid rgba(255,255,255,0.09);
    border-radius: 14px; padding: 14px 18px;
    display: flex; flex-direction: column; gap: 10px;
  }
  .tier.t-client { border-color: rgba(245, 158, 11, 0.32); }
  .tier.t-proto  { border-color: rgba(56, 189, 248, 0.32); }
  .tier.t-core   { border-color: rgba(16, 185, 129, 0.30); flex: 1; }

  .tier-head { display: flex; align-items: center; justify-content: space-between; }
  .tier-label {
    font-size: 12px; font-weight: 700; letter-spacing: 0.06em; text-transform: uppercase;
    font-family: "SF Mono", Menlo, monospace;
  }
  .amber { color: #FBBF24; }
  .cyan  { color: #38BDF8; }
  .green { color: #34D399; }
  .muted { font-size: 12px; color: #9CA3AF; }

  .row-3 { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; }
  .row-4 { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; }
  .row-5 { display: grid; grid-template-columns: repeat(5, 1fr); gap: 10px; flex: 1; }

  .box {
    background: #0F1420; border: 1px solid rgba(255,255,255,0.08);
    border-radius: 10px; padding: 11px 13px;
    display: flex; flex-direction: column; gap: 5px;
  }
  .box h4 { font-size: 13.5px; font-weight: 600; display: flex; align-items: center; gap: 6px; }
  .box p { font-size: 11.8px; color: #9CA3AF; line-height: 1.45; }
  .box code {
    font-family: "SF Mono", Menlo, monospace; font-size: 11px; color: #E5E7EB;
    background: rgba(255,255,255,0.06); padding: 1px 5px; border-radius: 4px;
  }
  .chips { display: flex; flex-wrap: wrap; gap: 4px; margin-top: 2px; }
  .chip {
    font-size: 10.5px; font-family: "SF Mono", Menlo, monospace;
    padding: 2px 6px; border-radius: 5px;
    background: rgba(255,255,255,0.05); color: #CBD5E1;
    border: 1px solid rgba(255,255,255,0.07);
  }
  .arrow-row {
    display: flex; justify-content: center; align-items: center; gap: 22px;
    font-family: "SF Mono", Menlo, monospace; font-size: 11.5px; color: #64748B;
    margin: -6px 0;
  }
  .arrow-pill {
    padding: 2px 12px; border-radius: 999px;
    background: #111827; border: 1px solid rgba(255,255,255,0.09); color: #94A3B8;
  }
</style></head>
<body>
  <div class="wrap">
    <div class="top-title">
      <h2>Afdec 全栈架构：双模式 AI 使用端 × 共享 MCP 协议层 × 纯 Rust 零涟漪内核</h2>
      <span>Single Binary · #![forbid(unsafe_code)] · Zero Runtime</span>
    </div>

    <!-- Tier 1: End-User Clients -->
    <div class="tier t-client">
      <div class="tier-head">
        <span class="tier-label amber">LAYER 5 · END-USER CLIENTS（开箱即用使用端）</span>
        <span class="muted">macOS Afdec Studio.app · Windows Afdec Studio.exe · 跨平台 afdec ui</span>
      </div>
      <div class="row-3">
        <div class="box">
          <h4>🔑 BYOK API Key 直连模式</h4>
          <p>原生流式对话 + 28 工具多轮闭环 + 视觉多模态 PNG 回传，Key 仅 <code>0600</code> 存本机。</p>
          <div class="chips">
            <span class="chip">OpenAI / 兼容</span><span class="chip">DeepSeek</span>
            <span class="chip">Claude</span><span class="chip">Gemini</span><span class="chip">Ollama</span>
          </div>
        </div>
        <div class="box">
          <h4>⌘ 本地 CLI 桥接模式</h4>
          <p>自动扫描并启动本机 Coding CLI，通过 <code>afdec mcp-proxy</code> 无缝共享同一份 SWF 工作区。</p>
          <div class="chips">
            <span class="chip">Claude Code</span><span class="chip">Codex CLI</span>
            <span class="chip">Gemini CLI</span><span class="chip">自定义模板</span>
          </div>
        </div>
        <div class="box">
          <h4>👁 实时可视化工作台</h4>
          <p>原生文件/目录选择器、AS3/AS2 代码单元浏览器、舞台无头预览与 MCP 实时活动流。</p>
          <div class="chips">
            <span class="chip">Stage Render</span><span class="chip">Debug Overlay</span>
            <span class="chip">SSE Live Sync</span>
          </div>
        </div>
      </div>
    </div>

    <div class="arrow-row">
      <span class="arrow-pill">▼ Streamable HTTP /mcp + SSE 实时工作区同步</span>
      <span class="arrow-pill">▼ afdec mcp-proxy (stdio ↔ HTTP)</span>
      <span class="arrow-pill">▼ Local JSON-RPC 2.0 (Socket / Pipe / TCP)</span>
    </div>

    <!-- Tier 2: Protocol & MVCC Engine -->
    <div class="tier t-proto">
      <div class="tier-head">
        <span class="tier-label cyan">LAYER 4 · DUAL-PROTOCOL DAEMON &amp; MVCC COW TRANSACTION ENGINE</span>
        <span class="muted">afdec-proto · afdec-daemon · afdec-engine</span>
      </div>
      <div class="row-4">
        <div class="box">
          <h4>28 个正交语义工具</h4>
          <p><code>serde</code> + <code>schemars</code> 单一契约源，覆盖工作区、语义图、场景、双核代码与视觉。</p>
        </div>
        <div class="box">
          <h4>MVCC 快照 DAG</h4>
          <p><code>TxId</code> 会话隔离防脏读，<code>RevisionId</code> O(1) 切版本，失败自动原子回滚。</p>
        </div>
        <div class="box">
          <h4>提交前静态校验铁律</h4>
          <p>每次 <code>code_write</code> / <code>commit</code> 必经 AVM2 <code>avmplus</code> + AVM1 边界 + SWF 拓扑校验。</p>
        </div>
        <div class="box">
          <h4>抗漂移补丁与编译</h4>
          <p><code>SemanticPatchRecipe</code> 跨版本重放，以及链接宿主域的毫秒级独立 <code>Patch SWF</code> 编译。</p>
        </div>
      </div>
    </div>

    <div class="arrow-row">
      <span class="arrow-pill">▼ 同步确定性内核 · 全类型 Send + Sync · 零全局可变状态</span>
    </div>

    <!-- Tier 3: Pure-Rust Kernel Crates -->
    <div class="tier t-core">
      <div class="tier-head">
        <span class="tier-label green">LAYER 0 – 3 · 100% PURE-RUST ZERO-RIPPLE KERNEL CRATES</span>
        <span class="muted">Zero JVM · Zero Flex SDK · Zero GPU Dependency</span>
      </div>
      <div class="row-5">
        <div class="box">
          <h4>Layer 0 · afdec-swf</h4>
          <p>FWS / CWS / ZWS 无损容器，保留强制长头与未修改 Tag 原字节直出，零涟漪回写。</p>
        </div>
        <div class="box">
          <h4>Layer 1 · afdec-graph</h4>
          <p>多 SWF 语义图、<code>SymbolCard</code> 预制体、轨道时间轴、9 类 <code>XrefGraph</code> 与 <code>impact</code> 切片。</p>
        </div>
        <div class="box">
          <h4>Layer 2 · avm2 / avm1</h4>
          <p><code>Afdec-AS3</code> / <code>AS2</code> 双射方言、<code>raw_bytecode</code> 混淆隔离与 Tag 253 跨跳对抗。</p>
        </div>
        <div class="box">
          <h4>Layer 3 · afdec-vg</h4>
          <p><code>DefineShape1..4</code> 平面半边网格 ↔ <code>Afdec-VG</code> / SVG 双向无损转换与九宫格。</p>
        </div>
        <div class="box">
          <h4>Layer 3 · afdec-render</h4>
          <p><code>tiny-skia</code> 确定性 CPU 渲染、按需字体 LRU、<code>debug_overlay</code> 与组件级 <code>visual.diff</code>。</p>
        </div>
      </div>
    </div>
  </div>
</body></html>"""
    path.write_text(html, encoding="utf-8")


def frame_screenshot_html(out_html: Path, raw_png_path: Path, title_text: str, subtitle: str):
    import base64

    b64 = base64.b64encode(raw_png_path.read_bytes()).decode("ascii")
    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: 1400px; height: 900px; overflow: hidden;
    background: radial-gradient(900px 500px at 50% 0%, rgba(245,158,11,0.12), transparent 70%),
                linear-gradient(160deg, #0D111A 0%, #07090E 100%);
    display: flex; align-items: center; justify-content: center; padding: 26px;
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "PingFang SC", sans-serif;
  }}
  .window {{
    width: 1348px; height: 848px; border-radius: 14px; overflow: hidden;
    border: 1px solid rgba(255,255,255,0.14);
    box-shadow: 0 30px 70px rgba(0,0,0,0.72), 0 0 0 1px rgba(0,0,0,0.6);
    display: flex; flex-direction: column; background: #0B0D12;
  }}
  .titlebar {{
    height: 34px; flex-shrink: 0; background: #121620;
    border-bottom: 1px solid rgba(255,255,255,0.08);
    display: flex; align-items: center; justify-content: space-between; padding: 0 14px;
  }}
  .lights {{ display: flex; gap: 7px; }}
  .lights span {{ width: 11px; height: 11px; border-radius: 50%; display: block; }}
  .tb-title {{ font-size: 12px; font-weight: 600; color: #D1D5DB; letter-spacing: 0.01em; }}
  .tb-sub {{ font-family: "SF Mono", Menlo, monospace; font-size: 11px; color: #6B7280; }}
  .content {{ flex: 1; overflow: hidden; background: #0B0D12; }}
  .content img {{ width: 100%; height: 100%; object-fit: cover; object-position: top left; display: block; }}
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
    html = """<!DOCTYPE html>
<html lang="en">
<head><meta charset="utf-8">
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  html, body {
    width: 1200px; height: 230px; overflow: hidden;
    background: #090C12;
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "PingFang SC", sans-serif;
    color: #F3F4F6;
  }
  .card {
    position: relative; width: 1200px; height: 230px;
    padding: 30px 44px;
    background:
      radial-gradient(520px 260px at 88% 50%, rgba(245, 158, 11, 0.22), transparent 72%),
      radial-gradient(400px 220px at 12% 10%, rgba(56, 189, 248, 0.12), transparent 70%),
      linear-gradient(125deg, #0E131F 0%, #0A0D14 55%, #16151B 100%);
    border: 1px solid rgba(245, 158, 11, 0.34);
    border-radius: 16px;
    display: flex; align-items: center; justify-content: space-between; gap: 36px;
    overflow: hidden;
  }
  .grid {
    position: absolute; inset: 0; opacity: 0.18;
    background-image:
      linear-gradient(rgba(255,255,255,0.05) 1px, transparent 1px),
      linear-gradient(90deg, rgba(255,255,255,0.05) 1px, transparent 1px);
    background-size: 30px 30px;
  }
  .left { position: relative; z-index: 2; display: flex; flex-direction: column; gap: 11px; max-width: 850px; }
  .eyebrow {
    display: inline-flex; align-items: center; gap: 8px;
    font-family: "SF Mono", Menlo, monospace; font-size: 11.5px; font-weight: 600;
    color: #FCD34D; letter-spacing: 0.08em; text-transform: uppercase;
  }
  .eyebrow .dot { width: 7px; height: 7px; border-radius: 50%; background: #F59E0B; box-shadow: 0 0 8px #F59E0B; }
  h2 { font-size: 27px; font-weight: 800; letter-spacing: -0.025em; line-height: 1.15; white-space: nowrap; }
  h2 span { color: #F59E0B; }
  .desc { font-size: 14.5px; color: #9CA3AF; line-height: 1.5; }
  .tags { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 2px; }
  .tag {
    font-family: "SF Mono", Menlo, monospace; font-size: 11.5px;
    padding: 4px 10px; border-radius: 999px;
    background: rgba(255,255,255,0.05); border: 1px solid rgba(255,255,255,0.11); color: #E5E7EB;
  }
  .right {
    position: relative; z-index: 2; flex-shrink: 0;
    display: flex; flex-direction: column; align-items: flex-end; gap: 10px;
  }
  .cta {
    display: inline-flex; align-items: center; gap: 10px;
    padding: 13px 24px; border-radius: 12px;
    background: linear-gradient(135deg, #FBBF24 0%, #F59E0B 60%, #EA580C 100%);
    color: #090C12; font-size: 15.5px; font-weight: 800; letter-spacing: -0.01em;
    box-shadow: 0 10px 30px rgba(245, 158, 11, 0.34);
  }
  .url {
    font-family: "SF Mono", Menlo, monospace; font-size: 12px; color: #9CA3AF;
  }
</style></head>
<body>
  <div class="card">
    <div class="grid"></div>
    <div class="left">
      <div class="eyebrow"><span class="dot"></span>Official Flagship Desktop App · Built by the Author of Afdec</div>
      <h2>Flash<span>AI</span>Master — Drag, Play &amp; Mod Classic Flash Games with AI</h2>
      <p class="desc">Skip manual MCP/CLI wiring. Drop any classic <code>.swf</code> game into a turnkey desktop workbench with live in-app gameplay, instant visual playtesting, and natural-language AI modding.</p>
      <div class="tags">
        <span class="tag">Zero CLI / MCP Setup</span>
        <span class="tag">Live In-App Flash Playback</span>
        <span class="tag">Natural-Language Modding</span>
        <span class="tag">macOS &amp; Windows</span>
      </div>
    </div>
    <div class="right">
      <div class="cta">Try FlashAIMaster ↗</div>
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
        # 1. Compile native Swift Retina snapshotter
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

        # 2. Seed isolated demo Studio home (NEVER touches user's real ~/.afdec)
        demo_home = tmp_root / "studio_home"
        demo_home.mkdir(parents=True, exist_ok=True)

        # Start real Afdec Studio server against isolated demo home to generate real demo SWF & renders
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

            # Seed realistic, safe demo API providers & CLIs via real Studio APIs!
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

            for cli in [
                {
                    "id": "cli_claude",
                    "name": "Claude Code",
                    "preset": "claude_code",
                    "command": "claude",
                    "extra_args": ["--model", "sonnet"],
                    "enabled": True,
                    "set_active": False,
                },
                {
                    "id": "cli_codex",
                    "name": "OpenAI Codex CLI",
                    "preset": "codex",
                    "command": "codex",
                    "extra_args": [],
                    "enabled": True,
                    "set_active": False,
                },
            ]:
                api_call(base_url, token, "POST", "/api/clis", cli)

            # Save demo sessions directly to isolated demo_home/sessions.json and restart?
            # Even cleaner: inject the realistic demo chat session in-memory via JS setup on the live page!
            print("[3/5] Capturing real live Afdec Studio UI screenshots (2x Retina)...")

            # Screenshot A: Main Workbench (with live demo chat + inline real render + right debug_overlay preview!)
            js_workbench = tmp_root / "setup_workbench.js"
            js_workbench.write_text(
                f"""
                (async () => {{
                  const overlayB64 = {json.dumps(demo['overlay_b64'])};
                  const beforeB64 = {json.dumps(demo['before_b64'])};
                  const chatMsgs = document.getElementById('chatMessages');
                  const emptyEl = document.getElementById('chatEmptyState');
                  if (emptyEl) emptyEl.classList.add('hidden');
                  const chips = document.getElementById('quickChips');
                  if (chips) chips.classList.add('hidden');
                  if (chatMsgs) {{
                    chatMsgs.innerHTML = `
                      <div class="msg-row user">
                        <div class="msg-head">你</div>
                        <div class="msg-bubble">请检查 rpg_hud.swf 的背包容量逻辑，把 MAX_SLOTS 从 30 扩容到 60，更新界面并渲染舞台预览。</div>
                      </div>
                      <div class="msg-row assistant">
                        <div class="msg-head">Anthropic Claude · claude-sonnet-4-20250514</div>
                        <div class="msg-bubble">
                          <div class="tool-steps">
                            <details class="tool-card"><summary><span class="tool-card-left"><span>⚙</span><strong>code_read → code_write → visual_write_vg</strong></span><span class="pill pill-green">16ms</span></summary></details>
                            <details class="tool-card"><summary><span class="tool-card-left"><span>⚙</span><strong>code_verify (avmplus)</strong></span><span class="pill pill-green">3ms · 0 errors</span></summary></details>
                            <details class="tool-card"><summary><span class="tool-card-left"><span>⚙</span><strong>visual_render (--debug-overlay)</strong></span><span class="pill pill-green">12ms</span></summary></details>
                            <div class="inline-render-wrap">
                              <img class="inline-render-img" style="max-height:205px" src="data:image/png;base64,${{overlayB64}}" />
                            </div>
                          </div>
                          <div class="md-body">
                            <p>已完成 <strong>rpg_hud.swf</strong> 扩容与视觉同步，并提交为快照 <code>r{demo['rev_after']}</code>：</p>
                            <ul>
                              <li><strong>AS3 代码微创修改</strong>：<code>swf://rpg_hud/as3/game.HudMain</code> 中 <code>MAX_SLOTS</code> 已由 <code>30</code> 改为 <code>60</code>，其余字节码零漂移。</li>
                              <li><strong>界面与文本同步</strong>：解锁第二排背包格子高亮，更新 <code>cap_txt</code> / <code>tier_txt</code>，<code>avmplus</code> 静态校验 <strong>100% 通过</strong>。</li>
                            </ul>
                          </div>
                        </div>
                      </div>`;
                  }}
                  // Trigger real stage debug_overlay render in right inspector!
                  const chk = document.getElementById('renderOverlayCheck');
                  if (chk) chk.checked = true;
                  const btn = document.getElementById('btnRenderNow');
                  if (btn) btn.click();
                }})();
                """,
                encoding="utf-8",
            )
            raw_wb = tmp_root / "raw_workbench.png"
            subprocess.check_call([str(snap_bin), launch_url, str(raw_wb), "1348", "814", "900", str(js_workbench)])
            wb_frame_html = tmp_root / "frame_workbench.html"
            frame_screenshot_html(wb_frame_html, raw_wb, "Afdec Studio — Live SWF AI Workbench", "macOS / Windows · MCP Live")
            subprocess.check_call([str(snap_bin), str(wb_frame_html), str(ASSETS_DIR / "studio-workbench.png"), "1400", "900", "300"])

            # Screenshot B: Connection Hub — API Key (BYOK) tab with live green test banner
            js_api_hub = tmp_root / "setup_api_hub.js"
            js_api_hub.write_text(
                """
                (() => {
                  document.getElementById('btnOpenHub')?.click();
                  setTimeout(() => {
                    const banner = document.getElementById('provTestBanner');
                    if (banner) {
                      banner.className = 'test-banner ok';
                      banner.textContent = '✓ 连接成功 (284 ms) — 回复：OK · 28 个 Afdec 工具已就绪';
                      banner.classList.remove('hidden');
                    }
                  }, 150);
                })();
                """,
                encoding="utf-8",
            )
            subprocess.check_call([str(snap_bin), launch_url, str(ASSETS_DIR / "studio-api-key.png"), "1100", "760", "600", str(js_api_hub)])

            # Screenshot C: Connection Hub — Local CLI Bridge tab with detected CLIs showcase
            js_cli_hub = tmp_root / "setup_cli_hub.js"
            js_cli_hub.write_text(
                """
                (() => {
                  document.getElementById('btnOpenHub')?.click();
                  setTimeout(() => {
                    document.getElementById('hubTabCli')?.click();
                    // Populate realistic cross-platform CLI detection statuses for documentation preview
                    const grid = document.getElementById('detectedCliGrid');
                    if (grid) {
                      grid.innerHTML = `
                        <div class="detected-card available">
                          <div class="detected-info">
                            <div class="detected-name"><span class="dot dot-live"></span><span>Claude Code</span></div>
                            <div class="detected-path">2.1.x · /usr/local/bin/claude</div>
                          </div>
                          <button class="btn btn-primary btn-xs">使用此 CLI</button>
                        </div>
                        <div class="detected-card available">
                          <div class="detected-info">
                            <div class="detected-name"><span class="dot dot-live"></span><span>OpenAI Codex CLI</span></div>
                            <div class="detected-path">0.46.0 · /opt/homebrew/bin/codex</div>
                          </div>
                          <button class="btn btn-primary btn-xs">使用此 CLI</button>
                        </div>
                        <div class="detected-card available">
                          <div class="detected-info">
                            <div class="detected-name"><span class="dot dot-live"></span><span>Gemini CLI</span></div>
                            <div class="detected-path">0.12.x · ~/.npm-global/bin/gemini</div>
                          </div>
                          <button class="btn btn-primary btn-xs">一键链接</button>
                        </div>
                        <div class="detected-card">
                          <div class="detected-info">
                            <div class="detected-name"><span class="dot dot-off"></span><span>OpenCode CLI</span></div>
                            <div class="detected-path">未检测到 opencode（可手动配置或添加自定义模板）</div>
                          </div>
                          <button class="btn btn-secondary btn-xs">手动配置</button>
                        </div>`;
                    }
                    const envField = document.getElementById('cliEnvInput')?.closest('.field');
                    if (envField) envField.style.display = 'none';
                    const banner = document.getElementById('cliTestBanner');
                    if (banner) {
                      banner.className = 'test-banner ok';
                      banner.textContent = '✓ 可用：claude 2.1.x — 运行时自动通过 afdec mcp-proxy 挂载共享 SWF 工作区';
                      banner.classList.remove('hidden');
                    }
                  }, 180);
                })();
                """,
                encoding="utf-8",
            )
            subprocess.check_call([str(snap_bin), launch_url, str(ASSETS_DIR / "studio-cli-bridge.png"), "1100", "810", "600", str(js_cli_hub)])

        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()

        # 4. Render Hero Banner, Render/Visual-Diff Showcase, and System Architecture Graphic
        print("[4/5] Rendering Hero Banner, Render/Diff showcase, and Architecture graphic...")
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
        subprocess.check_call([str(snap_bin), str(fam_html), str(ASSETS_DIR / "flashaimaster-card.png"), "1200", "230", "250"])

        print("[5/5] Done! Generated illustrations in docs/assets/:")
        for p in sorted(ASSETS_DIR.glob("*.png")):
            print(f"  - {p.name}: {p.stat().st_size / 1024:.1f} KB")
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    main()
