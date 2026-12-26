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
    """Uses the real Afdec engine to author a hand-crafted ink-and-paper Flash battle stage SWF
    (Knight vs Dragon: Sword -> Sci-Fi Railgun mod), mutate it across revisions (Before -> After),
    and capture real `tiny-skia` PNG renders + `visual_diff`."""
    ws = tool_call(
        base_url,
        token,
        "workspace_create",
        {
            "alias": "boss_stage",
            "vm": "avm2",
            "swf_version": 18,
            "width_px": 560,
            "height_px": 340,
            "fps": 60,
            "bg_color": "#F5F4EEFF",
            "document_class": "game.BattleStage",
        },
    )["result"]
    ws_id = ws["workspace_id"]

    # 1. Full-stage Flash scenic backdrop (sky gradient, sun halo, clouds, layered peaks, castle keep, ground)
    backdrop_svg = """<svg xmlns="http://www.w3.org/2000/svg" width="560" height="340" viewBox="0 0 560 340">
      <defs>
        <linearGradient id="skyGrad" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stop-color="#FCFCFA"/>
          <stop offset="76%" stop-color="#F5F3EC"/>
          <stop offset="100%" stop-color="#ECE9E0"/>
        </linearGradient>
        <linearGradient id="groundGrad" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stop-color="#ECEAE2"/>
          <stop offset="100%" stop-color="#DFDCD2"/>
        </linearGradient>
      </defs>
      <rect x="0" y="0" width="560" height="268" fill="url(#skyGrad)"/>
      <circle cx="272" cy="144" r="66" fill="#FFFFFF" fill-opacity="0.32"/>
      <circle cx="272" cy="144" r="42" fill="#FFFFFF" fill-opacity="0.62"/>
      <path d="M 96 94 L 178 94 C 183 94 186 90 186 86 C 186 81 182 78 177 78 C 175 69 167 64 157 64 C 148 64 140 69 137 76 C 134 74 130 73 126 74 C 119 75 114 80 113 86 L 96 86 C 92 86 90 88 90 90 C 90 92 92 94 96 94 Z" fill="#EAE7DF"/>
      <path d="M 326 88 L 388 88 C 392 88 394 85 394 82 C 394 78 391 76 387 76 C 385 70 379 66 372 66 C 365 66 360 70 357 75 C 353 73 348 75 346 79 L 326 79 C 323 79 321 81 321 83.5 C 321 86 323 88 326 88 Z" fill="#EAE7DF"/>
      <polygon points="0,268 0,214 48,184 98,210 162,162 218,200 272,150 330,196 394,158 458,202 518,172 560,196 560,268" fill="#E3E0D7"/>
      <polygon points="162,162 218,200 184,206" fill="#EEECE4" fill-opacity="0.58"/>
      <polygon points="272,150 330,196 296,204" fill="#EEECE4" fill-opacity="0.58"/>
      <polygon points="394,158 458,202 422,208" fill="#EEECE4" fill-opacity="0.58"/>
      <rect x="253" y="156" width="38" height="58" fill="#CCC8BC"/>
      <rect x="240" y="142" width="16" height="72" fill="#C2BEB1"/>
      <rect x="240" y="136" width="4" height="6" fill="#C2BEB1"/>
      <rect x="246" y="136" width="4" height="6" fill="#C2BEB1"/>
      <rect x="252" y="136" width="4" height="6" fill="#C2BEB1"/>
      <polygon points="247,136 247,122 248.5,122 248.5,124 259,126.5 248.5,129 248.5,136" fill="#AEA99C"/>
      <rect x="288" y="142" width="16" height="72" fill="#C2BEB1"/>
      <rect x="288" y="136" width="4" height="6" fill="#C2BEB1"/>
      <rect x="294" y="136" width="4" height="6" fill="#C2BEB1"/>
      <rect x="300" y="136" width="4" height="6" fill="#C2BEB1"/>
      <polygon points="295,136 295,122 296.5,122 296.5,124 307,126.5 296.5,129 296.5,136" fill="#AEA99C"/>
      <rect x="263" y="136" width="18" height="22" fill="#C7C3B6"/>
      <polygon points="260,137 272,119 284,137" fill="#B5B1A4"/>
      <path d="M 265 214 L 265 194 Q 272 185 279 194 L 279 214 Z" fill="#A5A194"/>
      <rect x="246.5" y="154" width="3" height="9" rx="1.5" fill="#F4F2EC"/>
      <rect x="294.5" y="154" width="3" height="9" rx="1.5" fill="#F4F2EC"/>
      <rect x="270" y="144" width="4" height="8" rx="2" fill="#F4F2EC"/>
      <polygon points="0,268 0,236 66,216 140,242 214,208 282,236 352,212 428,238 498,218 560,234 560,268" fill="#D5D2C8"/>
      <rect x="0" y="266" width="560" height="74" fill="url(#groundGrad)"/>
      <rect x="0" y="265.5" width="560" height="1.5" fill="#B9B5AA"/>
      <path d="M 0 294 C 110 286 200 298 310 292 C 420 286 490 296 560 290 L 560 340 L 0 340 Z" fill="#E2DFD6"/>
      <rect x="34" y="278" width="22" height="2.4" rx="1.2" fill="#C6C2B7"/>
      <rect x="136" y="283" width="16" height="2.2" rx="1.1" fill="#C6C2B7"/>
      <rect x="234" y="277" width="26" height="2.4" rx="1.2" fill="#C6C2B7"/>
      <rect x="344" y="282" width="18" height="2.2" rx="1.1" fill="#C6C2B7"/>
      <rect x="464" y="278" width="24" height="2.4" rx="1.2" fill="#C6C2B7"/>
      <rect x="78" y="308" width="28" height="2.4" rx="1.2" fill="#CCC8BD"/>
      <rect x="288" y="314" width="22" height="2.2" rx="1.1" fill="#CCC8BD"/>
      <rect x="438" y="310" width="30" height="2.4" rx="1.2" fill="#CCC8BD"/>
    </svg>"""
    backdrop_sym = tool_call(
        base_url,
        token,
        "visual_write_vg",
        {"workspace_id": ws_id, "movie": "boss_stage", "format": "svg", "spec_or_svg": backdrop_svg},
    )["result"]

    def make_knight_svg(railgun: bool) -> str:
        hx = 98 if railgun else 106
        cape = (
            f'<path d="M {hx-8} 202 C {hx-29} 210 {hx-42} 228 {hx-52} 246 L {hx-22} 245 C {hx-18} 231 {hx-12} 218 {hx-4} 206 Z" fill="#575651"/>'
            f'<path d="M {hx-10} 208 C {hx-24} 218 {hx-34} 232 {hx-42} 245 L {hx-22} 245 C {hx-18} 232 {hx-12} 220 {hx-6} 210 Z" fill="#3B3A36"/>'
            if railgun
            else f'<path d="M {hx-8} 202 C {hx-26} 212 {hx-38} 232 {hx-48} 253 L {hx-22} 249 C {hx-19} 234 {hx-12} 218 {hx-4} 206 Z" fill="#575651"/>'
            f'<path d="M {hx-10} 208 C {hx-22} 220 {hx-31} 236 {hx-38} 251 L {hx-22} 249 C {hx-18} 234 {hx-12} 220 {hx-6} 210 Z" fill="#3B3A36"/>'
        )
        visor_eye = (
            f'<circle cx="{hx+9.2}" cy="184.1" r="1.8" fill="#4353E0"/>'
            if railgun
            else ""
        )
        weapon = (
            # Sci-Fi Dual-Rail Indigo Railgun (muzzle cleanly at x=185, y=210)
            """
              <rect x="92" y="202" width="50" height="16" rx="4.5" fill="#181817"/>
              <polygon points="108,218 117,218 114,228 106,228" fill="#181817"/>
              <rect x="136" y="201.5" width="48" height="5.2" rx="2.2" fill="#181817"/>
              <rect x="136" y="213.3" width="48" height="5.2" rx="2.2" fill="#181817"/>
              <rect x="134" y="206.7" width="49" height="6.6" fill="#4353E0"/>
              <rect x="136" y="208.7" width="48" height="2.6" rx="1.2" fill="#FFFFFF"/>
              <rect x="145" y="199.5" width="5.5" height="21" rx="2.4" fill="#4353E0" stroke="#181817" stroke-width="1.2"/>
              <rect x="158" y="199.5" width="5.5" height="21" rx="2.4" fill="#4353E0" stroke="#181817" stroke-width="1.2"/>
              <rect x="171" y="199.5" width="5.5" height="21" rx="2.4" fill="#4353E0" stroke="#181817" stroke-width="1.2"/>
              <rect x="114" y="206" width="15" height="8" rx="3" fill="#5F6DE5"/>
              <rect x="117" y="208.5" width="9" height="3" rx="1.5" fill="#FFFFFF" fill-opacity="0.78"/>
              <rect x="123" y="199.5" width="4" height="3" fill="#181817"/>
              <rect x="118" y="194" width="14" height="6" rx="2.5" fill="#EEF0FD" stroke="#4353E0" stroke-width="1.6"/>
            """
            if railgun
            else
            # Classic Steel Broadsword + Heraldic Heater Shield
            """
              <polygon points="127,213 162,175 168,173 166,179 131,217" fill="#E8E6DF" stroke="#181817" stroke-width="2" stroke-linejoin="round"/>
              <polygon points="129,215 168,173 166,179 131,217" fill="#BDB9AE"/>
              <path d="M 121 209 L 135 223" stroke="#181817" stroke-width="5.2" stroke-linecap="round" fill="none"/>
              <path d="M 127 217 L 119 225" stroke="#575651" stroke-width="4.2" stroke-linecap="round" fill="none"/>
              <circle cx="117.5" cy="226.5" r="3.4" fill="#181817"/>
              <path d="M 106 208 L 130 208 L 130 224 C 130 234 123 241 118 244 C 113 241 106 234 106 224 Z" fill="#F5F4EE" stroke="#181817" stroke-width="2.6" stroke-linejoin="round"/>
              <path d="M 111 217 L 118 225 L 125 217 L 125 223 L 118 231 L 111 223 Z" fill="#181817"/>
            """
        )
        return f"""<svg xmlns="http://www.w3.org/2000/svg" width="560" height="340" viewBox="0 0 560 340">
          <ellipse cx="{hx+2}" cy="267" rx="30" ry="4.5" fill="#141414" fill-opacity="0.12"/>
          {cape}
          <path d="M {hx-5} 230 L {hx-15} 260" stroke="#181817" stroke-width="8" stroke-linecap="round" fill="none"/>
          <path d="M {hx+7} 230 L {hx+17} 260" stroke="#181817" stroke-width="8" stroke-linecap="round" fill="none"/>
          <rect x="{hx-23}" y="257" width="15" height="8.5" rx="4" fill="#181817"/>
          <rect x="{hx+11}" y="257" width="17" height="8.5" rx="4" fill="#181817"/>
          <rect x="{hx-13}" y="198" width="28" height="36" rx="8" fill="#181817"/>
          <path d="M {hx-7} 204 L {hx+3} 204 L {hx-1} 218 L {hx-9} 218 Z" fill="#343430"/>
          <rect x="{hx-12}" y="223" width="26" height="3.2" rx="1.2" fill="#F5F4EE"/>
          <rect x="{hx+1}" y="221.5" width="6" height="6.2" rx="1.5" fill="#181817" stroke="#F5F4EE" stroke-width="1.3"/>
          <ellipse cx="{hx-7}" cy="204" rx="9" ry="7" fill="#252522"/>
          <path d="M {hx-12} 202 Q {hx-7} 198 {hx-2} 202" stroke="#5A5954" stroke-width="1.6" fill="none" stroke-linecap="round"/>
          <path d="M {hx-2} 175 C {hx-12} 164 {hx-26} 169 {hx-32} 179 C {hx-22} 179 {hx-12} 177 {hx-2} 180 Z" fill="#575651"/>
          <rect x="{hx-12}" y="173" width="26" height="24" rx="10" fill="#181817"/>
          <path d="M {hx-7} 177 Q {hx} 174 {hx+7} 177" stroke="#454540" stroke-width="2" fill="none" stroke-linecap="round"/>
          <rect x="{hx+2}" y="182" width="11.5" height="4.2" rx="2.1" fill="#F5F4EE"/>
          {visor_eye}
          <rect x="{hx+4}" y="189.5" width="1.6" height="4" rx="0.8" fill="#575651"/>
          <rect x="{hx+8}" y="189.5" width="1.6" height="4" rx="0.8" fill="#575651"/>
          {weapon}
        </svg>"""

    def make_dragon_svg(stunned: bool) -> str:
        dx = 452 if stunned else 446
        dhx = dx - 44 + (7 if stunned else 0)
        dhy = 172 + (3 if stunned else 0)
        belly_ribs = "".join(
            f'<rect x="{dx-22 + bi*11}" y="{231 + (bi%2)*1.5}" width="8" height="3.2" rx="1.5" fill="#F5F4EE"/>'
            for bi in range(4)
        )
        eye = (
            f'<path d="M {dhx+4.5} {dhy+6} L {dhx+11.5} {dhy+12.5} M {dhx+11.5} {dhy+6} L {dhx+4.5} {dhy+12.5}" stroke="#F5F4EE" stroke-width="2.4" stroke-linecap="round" fill="none"/>'
            f'<path d="M {dhx-10} {dhy-8} L {dhx-4} {dhy-3} M {dhx+2} {dhy-12} L {dhx+5} {dhy-6}" stroke="#4353E0" stroke-width="2" stroke-linecap="round" fill="none"/>'
            if stunned
            else f'<ellipse cx="{dhx+8}" cy="{dhy+9}" rx="4.2" ry="3.2" fill="#E88B28"/>'
            f'<ellipse cx="{dhx+7.4}" cy="{dhy+9}" rx="1.4" ry="2.2" fill="#181817"/>'
            f'<circle cx="{dhx+9.2}" cy="{dhy+8}" r="0.9" fill="#FFFFFF"/>'
        )
        return f"""<svg xmlns="http://www.w3.org/2000/svg" width="560" height="340" viewBox="0 0 560 340">
          <ellipse cx="{dx+2}" cy="267" rx="54" ry="5.5" fill="#141414" fill-opacity="0.12"/>
          <path d="M {dx+4} 212 L {dx+42} 134 C {dx+52} 152 {dx+58} 174 {dx+60} 196 C {dx+48} 188 {dx+38} 192 {dx+33} 204 C {dx+24} 196 {dx+14} 200 {dx+4} 212 Z" fill="#5C5A54"/>
          <path d="M {dx+26} 234 C {dx+54} 236 {dx+72} 222 {dx+80} 200" stroke="#181817" stroke-width="8.5" stroke-linecap="round" fill="none"/>
          <polygon points="{dx+82},187 {dx+89},199 {dx+79},206 {dx+73},196" fill="#181817"/>
          <path d="M {dx+14} 216 L {dx+62} 126 C {dx+74} 148 {dx+79} 174 {dx+78} 200 C {dx+66} 190 {dx+54} 194 {dx+48} 207 C {dx+37} 197 {dx+25} 203 {dx+14} 216 Z" fill="#181817"/>
          <path d="M {dx+60} 132 L {dx+48} 204 M {dx+60} 132 L {dx+28} 204" stroke="#3D3C38" stroke-width="1.6" fill="none" stroke-linecap="round"/>
          <rect x="{dx+6}" y="232" width="16" height="28" rx="7" fill="#181817"/>
          <rect x="{dx+1}" y="256" width="22" height="9" rx="4" fill="#181817"/>
          <rect x="{dx-26}" y="234" width="13" height="26" rx="6" fill="#181817"/>
          <rect x="{dx-32}" y="256" width="19" height="9" rx="4" fill="#181817"/>
          <ellipse cx="{dx+2}" cy="224" rx="34" ry="20" fill="#181817"/>
          {belly_ribs}
          <polygon points="{dx-18},203 {dx-11},197 {dx-11},207" fill="#5C5A54"/>
          <polygon points="{dx-23},193 {dx-16},188 {dx-17},197" fill="#5C5A54"/>
          <path d="M {dx-22} 220 C {dx-34} 206 {dhx+14} {dhy+28} {dhx+14} {dhy+12} L {dhx+30} {dhy+16} C {dx-10} 206 {dx-6} 218 {dx-4} 224 Z" fill="#181817"/>
          <polygon points="{dhx+24},{dhy+5} {dhx+42},{dhy-11} {dhx+31},{dhy+10}" fill="#5C5A54"/>
          <polygon points="{dhx+18},{dhy+3} {dhx+35},{dhy-16} {dhx+27},{dhy+8}" fill="#181817"/>
          <path d="M {dhx-16} {dhy+11} C {dhx-16} {dhy+3} {dhx-8} {dhy} {dhx+2} {dhy} L {dhx+24} {dhy} C {dhx+30} {dhy} {dhx+33} {dhy+5} {dhx+33} {dhy+11} C {dhx+33} {dhy+17} {dhx+28} {dhy+20} {dhx+20} {dhy+20} L {dhx-10} {dhy+20} C {dhx-14} {dhy+20} {dhx-16} {dhy+16} {dhx-16} {dhy+11} Z" fill="#181817"/>
          <rect x="{dhx-12}" y="{dhy+23}" width="29" height="7" rx="3.2" fill="#181817"/>
          <polygon points="{dhx-11},{dhy+19} {dhx-6},{dhy+19} {dhx-8.5},{dhy+25}" fill="#F5F4EE"/>
          <polygon points="{dhx-2},{dhy+19} {dhx+2},{dhy+19} {dhx},{dhy+24}" fill="#F5F4EE"/>
          <polygon points="{dhx-8},{dhy+24} {dhx-4},{dhy+24} {dhx-6},{dhy+20}" fill="#F5F4EE"/>
          {eye}
        </svg>"""

    # 2. Hero Knight (v1: classic steel broadsword & heraldic shield)
    knight_sym = tool_call(
        base_url,
        token,
        "visual_write_vg",
        {"workspace_id": ws_id, "movie": "boss_stage", "format": "svg", "spec_or_svg": make_knight_svg(False)},
    )["result"]

    # 3. Boss Dragon (v1: roaring intact boss)
    dragon_sym = tool_call(
        base_url,
        token,
        "visual_write_vg",
        {"workspace_id": ws_id, "movie": "boss_stage", "format": "svg", "spec_or_svg": make_dragon_svg(False)},
    )["result"]

    # 4. Attack FX (v1: dragon's roaring fireball hurtling left toward the knight)
    fireball_svg = """<svg xmlns="http://www.w3.org/2000/svg" width="560" height="340" viewBox="0 0 560 340">
      <path d="M 248 206 C 248 192 265 186 284 190 C 314 196 340 197 364 203 C 338 214 310 218 284 222 C 265 226 248 220 248 206 Z" fill="#D84A1B" fill-opacity="0.22"/>
      <path d="M 255 206 C 255 195 268 191 284 194 C 306 199 327 196 347 203 C 324 209 306 215 284 218 C 268 221 255 217 255 206 Z" fill="#D84A1B"/>
      <path d="M 261 206 C 261 198 271 195 282 198 C 297 201 310 202 323 205 C 310 209 297 212 282 214 C 271 217 261 214 261 206 Z" fill="#EFA035"/>
      <ellipse cx="270" cy="206" rx="8.5" ry="6" fill="#FFFDF7"/>
      <circle cx="338" cy="191" r="2.6" fill="#D84A1B"/>
      <circle cx="354" cy="213" r="2.2" fill="#EFA035"/>
      <circle cx="322" cy="221" r="2.0" fill="#D84A1B"/>
    </svg>"""
    fx_sym = tool_call(
        base_url,
        token,
        "visual_write_vg",
        {"workspace_id": ws_id, "movie": "boss_stage", "format": "svg", "spec_or_svg": fireball_svg},
    )["result"]

    # 5. Dynamic EditText HUD weapon status (tight bounds matching text, identical box across revisions)
    weapon_txt = tool_call(
        base_url,
        token,
        "visual_write_vg",
        {
            "workspace_id": ws_id,
            "movie": "boss_stage",
            "format": "afdec_vg",
            "spec_or_svg": {
                "kind": "edit_text",
                "bounds_px": {"x": 24, "y": 30, "w": 178, "h": 19},
                "font_size_px": 15,
                "color": "#55544EFF",
                "initial_text": "HERO // SWORD · ATK 18",
                "variable_name": "weaponTxt",
            },
        },
    )["result"]

    # 6. Top-right Boss HP bar (v1: full charcoal HP bar)
    boss_hp_v1_svg = """<svg xmlns="http://www.w3.org/2000/svg" width="560" height="340" viewBox="0 0 560 340">
      <polygon points="370,34 374,29 376,34 381,34 383,29 387,34 385,43 378.5,46 372,43" fill="#181817"/>
      <circle cx="375.5" cy="38.5" r="1.4" fill="#F5F4EE"/>
      <circle cx="381.5" cy="38.5" r="1.4" fill="#F5F4EE"/>
      <rect x="394" y="33" width="140" height="11" rx="5.5" fill="#E6E3DA" stroke="#BDB9AE" stroke-width="1.2"/>
      <rect x="396" y="35" width="136" height="7" rx="3.5" fill="#23221F"/>
      <rect x="429" y="35" width="1.2" height="7" fill="#F5F4EE" fill-opacity="0.45"/>
      <rect x="463" y="35" width="1.2" height="7" fill="#F5F4EE" fill-opacity="0.45"/>
      <rect x="497" y="35" width="1.2" height="7" fill="#F5F4EE" fill-opacity="0.45"/>
    </svg>"""
    boss_hp_sym = tool_call(
        base_url,
        token,
        "visual_write_vg",
        {"workspace_id": ws_id, "movie": "boss_stage", "format": "svg", "spec_or_svg": boss_hp_v1_svg},
    )["result"]

    # Place all 6 clean, spatially distinct actors onto Stage -> baseline revision
    tool_call(
        base_url,
        token,
        "scene_mutate_symbol",
        {
            "workspace_id": ws_id,
            "movie": "boss_stage",
            "action": "update",
            "uri": "swf://boss_stage/stage",
            "spec": {
                "timeline_ops": [
                    {"op": "add_track", "depth": 1, "character_id": backdrop_sym["character_id"], "instance_name": "backdrop", "start_frame": 1, "end_frame": 1},
                    {"op": "add_track", "depth": 2, "character_id": knight_sym["character_id"], "instance_name": "hero_knight", "start_frame": 1, "end_frame": 1},
                    {"op": "add_track", "depth": 3, "character_id": dragon_sym["character_id"], "instance_name": "boss_dragon", "start_frame": 1, "end_frame": 1},
                    {"op": "add_track", "depth": 4, "character_id": fx_sym["character_id"], "instance_name": "attack_fx", "start_frame": 1, "end_frame": 1},
                    {"op": "add_track", "depth": 5, "character_id": weapon_txt["character_id"], "instance_name": "weapon_txt", "start_frame": 1, "end_frame": 1},
                    {"op": "add_track", "depth": 6, "character_id": boss_hp_sym["character_id"], "instance_name": "boss_hp", "start_frame": 1, "end_frame": 1},
                ]
            },
        },
    )

    # Add realistic AS3 class with HERO_WEAPON = "SWORD"
    stage_read = tool_call(
        base_url,
        token,
        "code_read",
        {"workspace_id": ws_id, "uri": "swf://boss_stage/as3/game.BattleStage"},
    )["result"]
    as3_v1 = """package game {
    import flash.display.MovieClip;

    public class BattleStage extends MovieClip {
        public static const HERO_WEAPON:String = "SWORD";
        public static const ATTACK_POWER:int = 18;
        public var dragonHp:int = 1000;

        public function BattleStage() {
            super();
        }

        public function firePrimary():int {
            return HERO_WEAPON == "RAILGUN" ? 9999 : ATTACK_POWER;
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
            "uri": "swf://boss_stage/as3/game.BattleStage",
            "expected_hash": stage_read["content_hash"],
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
            "target": {"kind": "stage", "movie": "boss_stage", "frame": 1},
            "scale": 1.5,
        },
    )

    # Perform surgical AI mod (Before -> After): SWORD -> RAILGUN + Indigo mega beam + stunned dragon + drained HP
    as3_v2 = as3_v1.replace('HERO_WEAPON:String = "SWORD";', 'HERO_WEAPON:String = "RAILGUN";')
    tool_call(
        base_url,
        token,
        "code_write",
        {
            "workspace_id": ws_id,
            "uri": "swf://boss_stage/as3/game.BattleStage",
            "expected_hash": w1["new_hash"],
            "source": as3_v2,
        },
    )

    tool_call(
        base_url,
        token,
        "visual_write_vg",
        {
            "workspace_id": ws_id,
            "movie": "boss_stage",
            "target_uri": knight_sym["uri"],
            "format": "svg",
            "spec_or_svg": make_knight_svg(True),
        },
    )

    tool_call(
        base_url,
        token,
        "visual_write_vg",
        {
            "workspace_id": ws_id,
            "movie": "boss_stage",
            "target_uri": dragon_sym["uri"],
            "format": "svg",
            "spec_or_svg": make_dragon_svg(True),
        },
    )

    railgun_beam_svg = """<svg xmlns="http://www.w3.org/2000/svg" width="560" height="340" viewBox="0 0 560 340">
      <rect x="188" y="193" width="190" height="34" rx="17" fill="#4353E0" fill-opacity="0.16"/>
      <rect x="188" y="199" width="192" height="22" rx="11" fill="#4353E0" fill-opacity="0.34"/>
      <rect x="188" y="203.5" width="192" height="13" rx="6.5" fill="#4353E0"/>
      <rect x="188" y="207.2" width="190" height="5.6" rx="2.8" fill="#FFFFFF"/>
      <ellipse cx="228" cy="210" rx="5.5" ry="18" fill="none" stroke="#4353E0" stroke-width="2.2" stroke-opacity="0.85"/>
      <ellipse cx="277" cy="210" rx="6" ry="20" fill="none" stroke="#4353E0" stroke-width="2.0" stroke-opacity="0.65"/>
      <ellipse cx="326" cy="210" rx="6.5" ry="22" fill="none" stroke="#4353E0" stroke-width="1.8" stroke-opacity="0.45"/>
      <ellipse cx="192" cy="210" rx="5" ry="12.5" fill="#FFFFFF" stroke="#4353E0" stroke-width="2"/>
      <circle cx="378" cy="210" r="15" fill="#4353E0" fill-opacity="0.24"/>
      <polygon points="378,191 383,204 392,201 385,210 392,219 383,216 378,229 373,216 366,210 373,204" fill="#4353E0"/>
      <circle cx="378" cy="210" r="7" fill="#FFFFFF"/>
      <path d="M 364 190 L 356 184 M 364 230 L 356 236 M 388 192 L 393 187 M 388 228 L 393 233" stroke="#4353E0" stroke-width="2" stroke-linecap="round" fill="none"/>
    </svg>"""
    tool_call(
        base_url,
        token,
        "visual_write_vg",
        {
            "workspace_id": ws_id,
            "movie": "boss_stage",
            "target_uri": fx_sym["uri"],
            "format": "svg",
            "spec_or_svg": railgun_beam_svg,
        },
    )

    tool_call(
        base_url,
        token,
        "visual_write_vg",
        {
            "workspace_id": ws_id,
            "movie": "boss_stage",
            "target_uri": weapon_txt["uri"],
            "format": "afdec_vg",
            "spec_or_svg": {
                "kind": "edit_text",
                "bounds_px": {"x": 24, "y": 30, "w": 178, "h": 19},
                "font_size_px": 15,
                "color": "#4353E0FF",
                "initial_text": "HERO // RAILGUN · ATK 9999",
                "variable_name": "weaponTxt",
            },
        },
    )

    boss_hp_v2_svg = """<svg xmlns="http://www.w3.org/2000/svg" width="560" height="340" viewBox="0 0 560 340">
      <polygon points="370,34 374,29 376,34 381,34 383,29 387,34 385,43 378.5,46 372,43" fill="#181817"/>
      <path d="M 374 37 L 377 40 M 377 37 L 374 40 M 380 37 L 383 40 M 383 37 L 380 40" stroke="#F5F4EE" stroke-width="1.2" stroke-linecap="round" fill="none"/>
      <rect x="394" y="33" width="140" height="11" rx="5.5" fill="#E6E3DA" stroke="#BDB9AE" stroke-width="1.2"/>
      <rect x="396" y="35" width="54" height="7" rx="3.5" fill="#D83A10" fill-opacity="0.20"/>
      <rect x="396" y="35" width="16" height="7" rx="3.5" fill="#D83A10"/>
      <rect x="429" y="35" width="1.2" height="7" fill="#BDB9AE" fill-opacity="0.5"/>
      <rect x="463" y="35" width="1.2" height="7" fill="#BDB9AE" fill-opacity="0.5"/>
      <rect x="497" y="35" width="1.2" height="7" fill="#BDB9AE" fill-opacity="0.5"/>
    </svg>"""
    last_edit = tool_call(
        base_url,
        token,
        "visual_write_vg",
        {
            "workspace_id": ws_id,
            "movie": "boss_stage",
            "target_uri": boss_hp_sym["uri"],
            "format": "svg",
            "spec_or_svg": boss_hp_v2_svg,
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
            "target": {"kind": "stage", "movie": "boss_stage", "frame": 1},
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
            "target": {"kind": "stage", "movie": "boss_stage", "frame": 1},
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


AFDEC_MARK_SVG = """<svg width="22" height="22" viewBox="0 0 64 64" fill="none">
  <rect width="64" height="64" rx="15" fill="#141414"/>
  <rect x="25" y="8" width="14" height="10" rx="3" fill="#5F6DE5"/>
  <rect x="31" y="16" width="2" height="40" fill="#5F6DE5"/>
  <path d="M32 22C33.3 31 37 34.7 46 36C37 37.3 33.3 41 32 50C30.7 41 27 37.3 18 36C27 34.7 30.7 31 32 22Z" fill="#FFFFFF"/>
</svg>"""


def write_hero_html(path: Path, overlay_b64: str):
    """Stage Visual Language Hero Banner (warm #F3F3F1 casing, crisp #FFFFFF card, ink + single Indigo signal)."""
    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head><meta charset="utf-8">
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: 1200px; height: 420px; overflow: hidden;
    background: #F3F3F1;
    color: #141414;
    font-family: "Instrument Sans", "PingFang SC", -apple-system, BlinkMacSystemFont, sans-serif;
    -webkit-font-smoothing: antialiased;
  }}
  .sheet {{
    width: 1200px; height: 420px;
    border: 1px solid #DEDEDA;
    background: #F3F3F1;
    display: flex; flex-direction: column;
  }}
  .meta-bar {{
    height: 42px; flex-shrink: 0;
    border-bottom: 1px solid #DEDEDA;
    background: #F3F3F1;
    padding: 0 32px;
    display: flex; align-items: center; justify-content: space-between;
  }}
  .brand-lock {{
    display: flex; align-items: center; gap: 9px;
    font-family: "JetBrains Mono", "SF Mono", Menlo, monospace; font-size: 12px; font-weight: 600;
    letter-spacing: 0.04em; color: #141414;
  }}
  .brand-lock .ver {{ color: #6B6B66; font-weight: 500; }}
  .spec-line {{
    font-family: "JetBrains Mono", "SF Mono", Menlo, monospace; font-size: 11px; color: #55554F;
    letter-spacing: 0.03em;
  }}
  .spec-line b {{ color: #141414; font-weight: 600; }}

  .body {{
    height: 376px;
    overflow: hidden;
    display: grid; grid-template-columns: 1.20fr 0.80fr;
  }}
  .left {{
    height: 376px;
    padding: 30px 36px 26px 32px;
    border-right: 1px solid #DEDEDA;
    display: flex; flex-direction: column; justify-content: space-between;
    background: #FFFFFF;
  }}
  .kicker {{
    font-family: "JetBrains Mono", "SF Mono", Menlo, monospace; font-size: 11px; font-weight: 600;
    letter-spacing: 0.08em; text-transform: uppercase; color: #4353E0;
    margin-bottom: 10px;
  }}
  h1 {{
    font-size: 44px; font-weight: 700; letter-spacing: -0.035em; line-height: 1.06;
    color: #141414; margin-bottom: 14px;
  }}
  h1 span {{ color: #6B6B66; font-weight: 450; }}
  .sub {{
    font-size: 14.5px; color: #55554F; line-height: 1.62; max-width: 560px;
  }}
  .stats {{
    display: grid; grid-template-columns: repeat(3, 1fr); gap: 18px;
    border-top: 1px solid #EAEAE7; padding-top: 16px;
  }}
  .stat-val {{
    font-family: "JetBrains Mono", "SF Mono", Menlo, monospace; font-size: 18px; font-weight: 650;
    color: #141414; letter-spacing: -0.02em;
  }}
  .stat-lbl {{
    font-size: 11.5px; color: #6B6B66; margin-top: 2px;
  }}

  .right {{
    height: 376px;
    overflow: hidden;
    background: #F3F3F1;
    padding: 16px 24px 14px;
    display: flex; flex-direction: column; gap: 8px;
  }}
  .spec-hdr {{
    display: flex; align-items: center; justify-content: space-between; flex-shrink: 0;
    font-family: "JetBrains Mono", "SF Mono", Menlo, monospace; font-size: 10.5px; color: #55554F;
  }}
  .spec-pass {{ color: #1F7A45; font-weight: 600; }}

  .specimen {{
    flex: 1; min-height: 0; overflow: hidden;
    background: #FFFFFF;
    border: 1px solid #DEDEDA;
    border-radius: 12px;
    display: flex; flex-direction: column;
    box-shadow: 0 2px 10px rgba(0, 0, 0, 0.05);
  }}
  .diff-strip {{
    flex-shrink: 0;
    padding: 7px 11px;
    background: #FAF9F8;
    border-bottom: 1px solid #EAEAE7;
    font-family: "JetBrains Mono", "SF Mono", Menlo, monospace;
    font-size: 10.5px; line-height: 1.48;
  }}
  .diff-del {{ color: #B3261E; background: #F8EBEB; padding: 0 5px; border-radius: 3px; display: block; }}
  .diff-add {{ color: #1F7A45; background: #E6F0EA; padding: 0 5px; border-radius: 3px; display: block; margin-top: 2px; }}
  .render-well {{
    flex: 1; min-height: 0; overflow: hidden;
    background: #F5F4EE;
    padding: 0;
    display: flex; align-items: center; justify-content: center;
  }}
  .render-well img {{
    width: 100%; height: 100%; max-width: 100%; max-height: 100%;
    object-fit: contain; display: block;
  }}
  .spec-foot {{
    flex-shrink: 0;
    display: flex; justify-content: space-between;
    font-family: "JetBrains Mono", "SF Mono", Menlo, monospace; font-size: 10.5px; color: #6B6B66;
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
          <span>SPECIMEN · swf://boss_stage/stage</span>
          <span class="spec-pass">avmplus PASS · 0 ripple</span>
        </div>
        <div class="specimen">
          <div class="diff-strip">
            <span class="diff-del">- public static const HERO_WEAPON:String = "SWORD";</span>
            <span class="diff-add">+ public static const HERO_WEAPON:String = "RAILGUN";</span>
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
    width: 1280px; height: 464px; overflow: hidden;
    background: #F3F3F1; color: #141414;
    font-family: "Instrument Sans", "PingFang SC", -apple-system, BlinkMacSystemFont, sans-serif;
    -webkit-font-smoothing: antialiased;
  }}
  .wrap {{
    width: 1280px; height: 464px; padding: 22px 28px;
    border: 1px solid #DEDEDA;
    background: #F3F3F1;
    display: flex; flex-direction: column; gap: 14px;
  }}
  .hdr {{
    display: flex; align-items: flex-end; justify-content: space-between;
    padding-bottom: 14px; border-bottom: 1px solid #DEDEDA;
  }}
  .hdr h2 {{ font-size: 20px; font-weight: 700; letter-spacing: -0.025em; color: #141414; }}
  .hdr p {{ font-size: 12.5px; color: #55554F; margin-top: 3px; }}
  .hdr code {{
    font-family: "JetBrains Mono", "SF Mono", Menlo, monospace; font-size: 11.5px;
    background: #E8E8E4; border: 1px solid #DEDEDA; padding: 0 5px; border-radius: 4px; color: #141414;
  }}
  .metrics {{
    display: flex; background: #FFFFFF; border: 1px solid #DEDEDA; border-radius: 9px; overflow: hidden;
  }}
  .mcell {{
    padding: 6px 12px; font-family: "JetBrains Mono", "SF Mono", Menlo, monospace; font-size: 11px; color: #6B6B66;
    border-right: 1px solid #EAEAE7;
  }}
  .mcell:last-child {{ border-right: none; }}
  .mcell b {{ color: #141414; font-weight: 650; margin-left: 4px; }}
  .mcell.hi b {{ color: #4353E0; }}
  .mcell.ok b {{ color: #1F7A45; }}

  .grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px; flex: 1; min-height: 0; }}
  .card {{
    background: #FFFFFF; border: 1px solid #DEDEDA;
    border-radius: 12px; padding: 13px; display: flex; flex-direction: column; gap: 10px;
    box-shadow: 0 1px 4px rgba(0, 0, 0, 0.04);
  }}
  .card-top {{ display: flex; align-items: center; justify-content: space-between; gap: 8px; }}
  .card-title {{
    display: flex; align-items: baseline; gap: 7px;
    font-size: 13.5px; font-weight: 650; color: #141414;
  }}
  .idx {{ font-family: "JetBrains Mono", "SF Mono", Menlo, monospace; font-size: 11px; color: #6B6B66; font-weight: 600; }}
  .idx.accent {{ color: #4353E0; }}
  .tag {{
    font-family: "JetBrains Mono", "SF Mono", Menlo, monospace; font-size: 10.5px;
    padding: 2px 7px; border-radius: 6px;
    background: #F3F3F1; border: 1px solid #DEDEDA; color: #55554F;
  }}
  .tag.ok {{ background: #E6F0EA; border-color: transparent; color: #1F7A45; }}

  .img-box {{
    width: 100%; aspect-ratio: 560 / 340;
    border-radius: 9px; overflow: hidden;
    border: 1px solid #DEDEDA; background: #F5F4EE;
    display: flex; align-items: center; justify-content: center; padding: 0;
  }}
  .img-box img {{ width: 100%; height: 100%; object-fit: contain; display: block; }}
  .foot {{ font-size: 12px; color: #55554F; line-height: 1.5; }}
  .foot code {{
    font-family: "JetBrains Mono", "SF Mono", Menlo, monospace; color: #141414; font-size: 11px;
    background: #EFEFED; padding: 0 4px; border-radius: 4px;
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
        <div class="foot">通过 <code>visual_write_vg</code> 合成矢量舞台角色与动态文本，由 <code>visual_render</code> 毫秒级输出 RGBA8 PNG。</div>
      </div>
      <div class="card">
        <div class="card-top">
          <span class="card-title"><span class="idx accent">02</span> 多模态 Debug Overlay</span>
          <span class="tag">r{demo['rev_after']} · --debug-overlay</span>
        </div>
        <div class="img-box"><img src="data:image/png;base64,{demo['overlay_b64']}"/></div>
        <div class="foot">自动叠加子实例包围盒、实例名（<code>hero_knight</code> / <code>attack_fx</code> / <code>boss_dragon</code>）与原点准星，便于视觉模型定位。</div>
      </div>
      <div class="card">
        <div class="card-top">
          <span class="card-title"><span class="idx">03</span> 组件级 + 像素级差分</span>
          <span class="tag ok">r{demo['rev_before']} → r{demo['rev_after']}</span>
        </div>
        <div class="img-box"><img src="data:image/png;base64,{demo['diff_b64']}"/></div>
        <div class="foot">精准高亮武器魔改、激光光束、受击姿态与血条变化，并同步返回结构化组件差异 JSON 供闭环验证。</div>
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
    background: #F3F3F1; color: #141414;
    font-family: "Instrument Sans", "PingFang SC", -apple-system, BlinkMacSystemFont, sans-serif;
    -webkit-font-smoothing: antialiased;
  }}
  .wrap {{
    width: 1280px; height: 680px; padding: 24px 32px;
    border: 1px solid #DEDEDA;
    background: #F3F3F1;
    display: flex; flex-direction: column; gap: 0;
  }}
  .top-title {{
    display: flex; justify-content: space-between; align-items: baseline; gap: 16px;
    padding-bottom: 14px; margin-bottom: 14px;
    border-bottom: 1px solid #DEDEDA;
  }}
  .top-title h2 {{ font-size: 19px; font-weight: 700; letter-spacing: -0.025em; color: #141414; white-space: nowrap; }}
  .top-title span {{ font-family: "JetBrains Mono", "SF Mono", Menlo, monospace; font-size: 11px; color: #6B6B66; white-space: nowrap; }}

  .tier {{
    background: #FFFFFF;
    border: 1px solid #DEDEDA;
    border-radius: 12px;
    padding: 13px 16px;
    display: flex; flex-direction: column; gap: 10px;
  }}
  .tier.recessed {{ background: #FAF9F8; }}
  .tier.core {{ flex: 1; }}

  .tier-head {{ display: flex; align-items: center; justify-content: space-between; }}
  .tier-left {{ display: flex; align-items: center; gap: 8px; }}
  .tier-idx {{
    font-family: "JetBrains Mono", "SF Mono", Menlo, monospace; font-size: 10.5px; font-weight: 700;
    padding: 2px 7px; border-radius: 6px;
    background: #141414; color: #FFFFFF;
  }}
  .tier-idx.brand {{ background: #4353E0; color: #FFFFFF; }}
  .tier-label {{
    font-family: "JetBrains Mono", "SF Mono", Menlo, monospace; font-size: 11.5px; font-weight: 650;
    letter-spacing: 0.04em; text-transform: uppercase; color: #141414;
  }}
  .tier-meta {{ font-family: "JetBrains Mono", "SF Mono", Menlo, monospace; font-size: 11px; color: #6B6B66; }}

  .row-3 {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; }}
  .row-4 {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; }}
  .row-5 {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 10px; flex: 1; }}

  .box {{
    background: #FAF9F8; border: 1px solid #EAEAE7;
    border-radius: 9px; padding: 11px 12px;
    display: flex; flex-direction: column; gap: 5px;
  }}
  .tier.recessed .box {{ background: #FFFFFF; border-color: #DEDEDA; }}
  .box.kernel {{ border-top: 2px solid #141414; background: #FFFFFF; border-color: #DEDEDA; border-top-color: #141414; }}
  .box.kernel.accent {{ border-top-color: #4353E0; }}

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
    background: #F3F3F1;
    font-family: "Instrument Sans", "PingFang SC", -apple-system, BlinkMacSystemFont, sans-serif;
    color: #141414;
    -webkit-font-smoothing: antialiased;
  }}
  .card {{
    position: relative; width: 1200px; height: 210px;
    padding: 28px 40px 28px 44px;
    background: #FFFFFF;
    border: 1px solid #DEDEDA;
    border-left: 4px solid #4353E0;
    display: flex; align-items: center; justify-content: space-between; gap: 36px;
  }}
  .left {{ display: flex; flex-direction: column; gap: 9px; max-width: 840px; }}
  .eyebrow {{
    font-family: "JetBrains Mono", "SF Mono", Menlo, "PingFang SC", sans-serif; font-size: 11px; font-weight: 600;
    color: #4353E0; letter-spacing: 0.06em;
  }}
  h2 {{ font-size: 25px; font-weight: 700; letter-spacing: -0.02em; line-height: 1.2; color: #141414; }}
  .desc {{ font-size: 13.8px; color: #55554F; line-height: 1.6; }}
  .desc code {{
    font-family: "JetBrains Mono", "SF Mono", Menlo, monospace; font-size: 12.5px; color: #141414;
    background: #EFEFED; border: 1px solid #DEDEDA; padding: 0 5px; border-radius: 4px;
  }}
  .specs {{
    font-family: "JetBrains Mono", "SF Mono", Menlo, "PingFang SC", sans-serif; font-size: 11.5px; color: #6B6B66;
    margin-top: 3px; letter-spacing: 0.01em;
  }}
  .right {{
    flex-shrink: 0; display: flex; flex-direction: column; align-items: flex-end; gap: 8px;
  }}
  .cta {{
    display: inline-flex; align-items: center; gap: 8px;
    padding: 11px 22px; border-radius: 9px;
    background: #141414; color: #FFFFFF;
    font-size: 14px; font-weight: 600; letter-spacing: -0.01em;
  }}
  .url {{ font-family: "JetBrains Mono", "SF Mono", Menlo, monospace; font-size: 11.5px; color: #6B6B66; }}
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
                        <div class="msg-bubble">请检查 boss_stage.swf 的主角武器逻辑，把铁剑魔改成激光炮（RAILGUN），同步更新舞台光束与 Boss 血条并渲染预览。</div>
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
                                <details class="run-step is-mutating"><summary><span class="run-step-rail"><span class="kf kf-diamond"></span></span><span class="run-step-name">code_write</span><span class="run-step-detail">swf://boss_stage/as3/game.BattleStage · HERO_WEAPON → "RAILGUN"</span><span class="run-step-dur is-ok">16ms</span></summary></details>
                                <details class="run-step"><summary><span class="run-step-rail"><span class="kf kf-hollow"></span></span><span class="run-step-name">code_verify</span><span class="run-step-detail">all_movies · avmplus 0 errors</span><span class="run-step-dur is-ok">3ms</span></summary></details>
                                <details class="run-step"><summary><span class="run-step-rail"><span class="kf kf-hollow"></span></span><span class="run-step-name">visual_render</span><span class="run-step-detail">stage · boss_stage · debug_overlay</span><span class="run-step-dur is-ok">12ms</span></summary></details>
                              </div>
                            </div>
                          </div>
                          <div class="inline-renders">
                            <div class="inline-render-wrap">
                              <img class="inline-render-img" style="max-height:192px" src="data:image/png;base64,${{overlayB64}}" />
                            </div>
                          </div>
                          <div class="md-body">
                            <p>已完成 <strong>boss_stage.swf</strong> 武器魔改与舞台同步，并提交为快照 <code>r{demo['rev_after']}</code>：</p>
                            <ul>
                              <li><strong>AS3 微创修改</strong>：<code>game.BattleStage</code> 中 <code>HERO_WEAPON</code> 已改为 <code>"RAILGUN"</code>，其余字节码零漂移。</li>
                              <li><strong>舞台矢量同步</strong>：已更新 <code>hero_knight</code> / <code>attack_fx</code> 激光光束与 <code>boss_hp</code> 血条，<code>avmplus</code> 校验通过。</li>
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
        subprocess.check_call([str(snap_bin), str(rd_html), str(ASSETS_DIR / "render-and-diff.png"), "1280", "464", "300"])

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
