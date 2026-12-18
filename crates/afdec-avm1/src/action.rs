//! Complete AVM1 (SWF 3–8+ & Flash Lite) Action instruction set codec, `PushValue` (types 0..=9),
//! `DefineFunction2` 9 preload/suppress flags, `Try` headers, `ClipEventFlags`, `ButtonCondFlags`,
//! and MovieClip `MovieProperty` indices.

use crate::error::Avm1Error;
use crate::string::Avm1String;
use smallvec::SmallVec;
use std::fmt;
use std::sync::Arc;

/// Canonical AVM1 opcode byte constants.
pub mod opcode {
    // SWF 3
    pub const END: u8 = 0x00;
    pub const NEXT_FRAME: u8 = 0x04;
    pub const PREV_FRAME: u8 = 0x05;
    pub const PLAY: u8 = 0x06;
    pub const STOP: u8 = 0x07;
    pub const TOGGLE_QUALITY: u8 = 0x08;
    pub const STOP_SOUNDS: u8 = 0x09;
    pub const GOTO_FRAME: u8 = 0x81;
    pub const GET_URL: u8 = 0x83;
    pub const WAIT_FOR_FRAME: u8 = 0x8A;
    pub const SET_TARGET: u8 = 0x8B;
    pub const GOTO_LABEL: u8 = 0x8C;

    // SWF 4
    pub const ADD: u8 = 0x0A;
    pub const SUBTRACT: u8 = 0x0B;
    pub const MULTIPLY: u8 = 0x0C;
    pub const DIVIDE: u8 = 0x0D;
    pub const EQUALS: u8 = 0x0E;
    pub const LESS: u8 = 0x0F;
    pub const AND: u8 = 0x10;
    pub const OR: u8 = 0x11;
    pub const NOT: u8 = 0x12;
    pub const STRING_EQUALS: u8 = 0x13;
    pub const STRING_LENGTH: u8 = 0x14;
    pub const STRING_EXTRACT: u8 = 0x15;
    pub const POP: u8 = 0x17;
    pub const TO_INTEGER: u8 = 0x18;
    pub const GET_VARIABLE: u8 = 0x1C;
    pub const SET_VARIABLE: u8 = 0x1D;
    pub const SET_TARGET2: u8 = 0x20;
    pub const STRING_ADD: u8 = 0x21;
    pub const GET_PROPERTY: u8 = 0x22;
    pub const SET_PROPERTY: u8 = 0x23;
    pub const CLONE_SPRITE: u8 = 0x24;
    pub const REMOVE_SPRITE: u8 = 0x25;
    pub const TRACE: u8 = 0x26;
    pub const START_DRAG: u8 = 0x27;
    pub const END_DRAG: u8 = 0x28;
    pub const STRING_LESS: u8 = 0x29;
    pub const RANDOM_NUMBER: u8 = 0x30;
    pub const MB_STRING_LENGTH: u8 = 0x31;
    pub const CHAR_TO_ASCII: u8 = 0x32;
    pub const ASCII_TO_CHAR: u8 = 0x33;
    pub const GET_TIME: u8 = 0x34;
    pub const MB_STRING_EXTRACT: u8 = 0x35;
    pub const MB_CHAR_TO_ASCII: u8 = 0x36;
    pub const MB_ASCII_TO_CHAR: u8 = 0x37;
    pub const WAIT_FOR_FRAME2: u8 = 0x8D;
    pub const PUSH: u8 = 0x96;
    pub const JUMP: u8 = 0x99;
    pub const GET_URL2: u8 = 0x9A;
    pub const IF: u8 = 0x9D;
    pub const CALL: u8 = 0x9E;
    pub const GOTO_FRAME2: u8 = 0x9F;

    // SWF 5
    pub const DELETE: u8 = 0x3A;
    pub const DELETE2: u8 = 0x3B;
    pub const DEFINE_LOCAL: u8 = 0x3C;
    pub const CALL_FUNCTION: u8 = 0x3D;
    pub const RETURN: u8 = 0x3E;
    pub const MODULO: u8 = 0x3F;
    pub const NEW_OBJECT: u8 = 0x40;
    pub const DEFINE_LOCAL2: u8 = 0x41;
    pub const INIT_ARRAY: u8 = 0x42;
    pub const INIT_OBJECT: u8 = 0x43;
    pub const TYPE_OF: u8 = 0x44;
    pub const TARGET_PATH: u8 = 0x45;
    pub const ENUMERATE: u8 = 0x46;
    pub const ADD2: u8 = 0x47;
    pub const LESS2: u8 = 0x48;
    pub const EQUALS2: u8 = 0x49;
    pub const TO_NUMBER: u8 = 0x4A;
    pub const TO_STRING: u8 = 0x4B;
    pub const PUSH_DUPLICATE: u8 = 0x4C;
    pub const STACK_SWAP: u8 = 0x4D;
    pub const GET_MEMBER: u8 = 0x4E;
    pub const SET_MEMBER: u8 = 0x4F;
    pub const INCREMENT: u8 = 0x50;
    pub const DECREMENT: u8 = 0x51;
    pub const CALL_METHOD: u8 = 0x52;
    pub const NEW_METHOD: u8 = 0x53;
    pub const BIT_AND: u8 = 0x60;
    pub const BIT_OR: u8 = 0x61;
    pub const BIT_XOR: u8 = 0x62;
    pub const BIT_LSHIFT: u8 = 0x63;
    pub const BIT_RSHIFT: u8 = 0x64;
    pub const BIT_URSHIFT: u8 = 0x65;
    pub const STORE_REGISTER: u8 = 0x87;
    pub const CONSTANT_POOL: u8 = 0x88;
    pub const STRICT_MODE: u8 = 0x89;
    pub const WITH: u8 = 0x94;
    pub const DEFINE_FUNCTION: u8 = 0x9B;

    // SWF 6
    pub const INSTANCE_OF: u8 = 0x54;
    pub const ENUMERATE2: u8 = 0x55;
    pub const STRICT_EQUALS: u8 = 0x66;
    pub const GREATER: u8 = 0x67;
    pub const STRING_GREATER: u8 = 0x68;

    // SWF 7+ & Flash Lite
    pub const THROW: u8 = 0x2A;
    pub const CAST_OP: u8 = 0x2B;
    pub const IMPLEMENTS_OP: u8 = 0x2C;
    pub const FS_COMMAND2: u8 = 0x2D;
    pub const EXTENDS: u8 = 0x69;
    pub const DEFINE_FUNCTION2: u8 = 0x8E;
    pub const TRY: u8 = 0x8F;
}

/// All 10 `ActionPush` (`0x96`) value types (`0..=9`).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum PushValue {
    /// Type `0`: NUL-terminated string literal.
    String(Avm1String),
    /// Type `1`: IEEE-754 `f32` raw bits (little-endian).
    Float(u32),
    /// Type `2`: `null`.
    Null,
    /// Type `3`: `undefined`.
    Undefined,
    /// Type `4`: Local/global register index (`0..=255`).
    Register(u8),
    /// Type `5`: Boolean (`0` = false, non-zero = true).
    Boolean(bool),
    /// Type `6`: IEEE-754 `f64` canonical bits (wire format is middle-endian `[hi_u32_le][lo_u32_le]`).
    Double(u64),
    /// Type `7`: Signed 32-bit integer (`i32` LE).
    Int(i32),
    /// Type `8`: 8-bit `ConstantPool` index (`0..=255`).
    Constant8(u8),
    /// Type `9`: 16-bit `ConstantPool` index (`0..=65535`).
    Constant16(u16),
}

impl PushValue {
    #[inline]
    pub fn from_f32(v: f32) -> Self {
        Self::Float(v.to_bits())
    }

    #[inline]
    pub fn from_f64(v: f64) -> Self {
        Self::Double(v.to_bits())
    }

    #[inline]
    pub fn encoded_len(&self) -> usize {
        match self {
            Self::String(s) => 1 + s.byte_len() + 1,
            Self::Float(_) => 5,
            Self::Null | Self::Undefined => 1,
            Self::Register(_) | Self::Boolean(_) | Self::Constant8(_) => 2,
            Self::Double(_) => 9,
            Self::Int(_) => 5,
            Self::Constant16(_) => 3,
        }
    }

    pub fn encode(&self, out: &mut Vec<u8>) {
        match self {
            Self::String(s) => {
                out.push(0);
                out.extend_from_slice(s.raw_bytes());
                out.push(0);
            }
            Self::Float(bits) => {
                out.push(1);
                out.extend_from_slice(&bits.to_le_bytes());
            }
            Self::Null => out.push(2),
            Self::Undefined => out.push(3),
            Self::Register(r) => {
                out.push(4);
                out.push(*r);
            }
            Self::Boolean(b) => {
                out.push(5);
                out.push(u8::from(*b));
            }
            Self::Double(bits) => {
                // CRITICAL AVM1 wire format: high 32-bit word LE first, low 32-bit word LE second!
                let hi = (*bits >> 32) as u32;
                let lo = *bits as u32;
                out.push(6);
                out.extend_from_slice(&hi.to_le_bytes());
                out.extend_from_slice(&lo.to_le_bytes());
            }
            Self::Int(v) => {
                out.push(7);
                out.extend_from_slice(&v.to_le_bytes());
            }
            Self::Constant8(idx) => {
                out.push(8);
                out.push(*idx);
            }
            Self::Constant16(idx) => {
                out.push(9);
                out.extend_from_slice(&idx.to_le_bytes());
            }
        }
    }
}

/// Implicit variables that `ActionDefineFunction2` can preload into registers or suppress.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ImplicitVar {
    This,
    Arguments,
    Super,
    Root,
    Parent,
    Global,
}

impl ImplicitVar {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::This => "this",
            Self::Arguments => "arguments",
            Self::Super => "super",
            Self::Root => "_root",
            Self::Parent => "_parent",
            Self::Global => "_global",
        }
    }

    pub fn parse_name(s: &str) -> Option<Self> {
        match s {
            "this" => Some(Self::This),
            "arguments" => Some(Self::Arguments),
            "super" => Some(Self::Super),
            "_root" => Some(Self::Root),
            "_parent" => Some(Self::Parent),
            "_global" => Some(Self::Global),
            _ => None,
        }
    }
}

impl fmt::Display for ImplicitVar {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// All 9 preload/suppress flags + 7 reserved upper bits of `ActionDefineFunction2` (`0x8E`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Function2Flags {
    pub preload_this: bool,
    pub suppress_this: bool,
    pub preload_arguments: bool,
    pub suppress_arguments: bool,
    pub preload_super: bool,
    pub suppress_super: bool,
    pub preload_root: bool,
    pub preload_parent: bool,
    pub preload_global: bool,
    /// Upper 7 reserved bits (`raw_u16 >> 9`), preserved losslessly.
    pub reserved_hi: u8,
}

impl Function2Flags {
    #[inline]
    pub const fn from_raw(raw: u16) -> Self {
        Self {
            preload_this: (raw & 0x0001) != 0,
            suppress_this: (raw & 0x0002) != 0,
            preload_arguments: (raw & 0x0004) != 0,
            suppress_arguments: (raw & 0x0008) != 0,
            preload_super: (raw & 0x0010) != 0,
            suppress_super: (raw & 0x0020) != 0,
            preload_root: (raw & 0x0040) != 0,
            preload_parent: (raw & 0x0080) != 0,
            preload_global: (raw & 0x0100) != 0,
            reserved_hi: (raw >> 9) as u8,
        }
    }

    #[inline]
    pub const fn to_raw(self) -> u16 {
        let mut r = ((self.reserved_hi as u16) & 0x7F) << 9;
        if self.preload_this {
            r |= 0x0001;
        }
        if self.suppress_this {
            r |= 0x0002;
        }
        if self.preload_arguments {
            r |= 0x0004;
        }
        if self.suppress_arguments {
            r |= 0x0008;
        }
        if self.preload_super {
            r |= 0x0010;
        }
        if self.suppress_super {
            r |= 0x0020;
        }
        if self.preload_root {
            r |= 0x0040;
        }
        if self.preload_parent {
            r |= 0x0080;
        }
        if self.preload_global {
            r |= 0x0100;
        }
        r
    }

    /// Computes exact 1-based preloaded register bindings in Flash Player's canonical order:
    /// `this`, `arguments`, `super`, `_root`, `_parent`, `_global`.
    pub fn preload_bindings(self) -> SmallVec<[(u8, ImplicitVar); 6]> {
        let mut out = SmallVec::new();
        let mut reg: u8 = 1;
        let order = [
            (self.preload_this, ImplicitVar::This),
            (self.preload_arguments, ImplicitVar::Arguments),
            (self.preload_super, ImplicitVar::Super),
            (self.preload_root, ImplicitVar::Root),
            (self.preload_parent, ImplicitVar::Parent),
            (self.preload_global, ImplicitVar::Global),
        ];
        for (enabled, var) in order {
            if enabled {
                out.push((reg, var));
                reg = reg.saturating_add(1);
            }
        }
        out
    }

    /// Returns the list of suppressed implicit variables (`this`, `arguments`, `super`).
    pub fn suppressed_vars(self) -> SmallVec<[ImplicitVar; 3]> {
        let mut out = SmallVec::new();
        if self.suppress_this {
            out.push(ImplicitVar::This);
        }
        if self.suppress_arguments {
            out.push(ImplicitVar::Arguments);
        }
        if self.suppress_super {
            out.push(ImplicitVar::Super);
        }
        out
    }

    /// Number of consecutive preloaded registers allocated starting at `r1`.
    #[inline]
    pub const fn preload_count(self) -> u8 {
        self.preload_this as u8
            + self.preload_arguments as u8
            + self.preload_super as u8
            + self.preload_root as u8
            + self.preload_parent as u8
            + self.preload_global as u8
    }
}

/// Parameter entry in `ActionDefineFunction2` (`REGISTERPARAM`).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Function2Param {
    /// `0` = bind as named local variable; `1..register_count` = bind into local register `r[register]`.
    pub register: u8,
    pub name: Avm1String,
}

/// Header payload of `ActionDefineFunction2` (`0x8E`).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct DefineFunction2Header {
    pub name: Avm1String,
    pub register_count: u8,
    pub flags: Function2Flags,
    pub params: Vec<Function2Param>,
    /// Byte length of the function body immediately following this header action.
    pub code_size: u16,
}

/// Catch binding target of `ActionTry` (`0x8F`).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum TryCatchTarget {
    Variable(Avm1String),
    Register(u8),
}

/// Header payload of `ActionTry` (`0x8F`).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct TryHeader {
    /// Upper 5 reserved flag bits (`raw_flags & 0xF8`), preserved losslessly.
    pub reserved_flags: u8,
    pub has_catch: bool,
    pub has_finally: bool,
    pub try_size: u16,
    pub catch_size: u16,
    pub finally_size: u16,
    pub catch_target: TryCatchTarget,
}

/// Bitflags for `ActionGetUrl2` (`0x9A`).
///
/// Real Flash Player wire layout (unlike the known Adobe SWF19 PDF erratum):
/// - Bits `0..=1` (`0x03`): `SendVarsMethod` (`0 = None`, `1 = GET`, `2 = POST`)
/// - Bit `6` (`0x40`): `LoadTargetFlag` (`true` = target is MovieClip/sprite path, `false` = browser window or `_levelN`)
/// - Bit `7` (`0x80`): `LoadVariablesFlag` (`true` = load variables, `false` = load movie/URL)
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct GetUrl2Flags(pub u8);

impl GetUrl2Flags {
    /// `0 = None`, `1 = GET`, `2 = POST`.
    #[inline]
    pub const fn send_vars_method(self) -> u8 {
        self.0 & 0x03
    }

    #[inline]
    pub const fn load_target(self) -> bool {
        (self.0 & 0x40) != 0
    }

    #[inline]
    pub const fn load_variables(self) -> bool {
        (self.0 & 0x80) != 0
    }

    #[inline]
    pub const fn reserved_bits(self) -> u8 {
        self.0 & 0x3C
    }

    #[inline]
    pub const fn from_parts(send_vars_method: u8, load_target: bool, load_variables: bool) -> Self {
        let mut b = send_vars_method & 0x03;
        if load_target {
            b |= 0x40;
        }
        if load_variables {
            b |= 0x80;
        }
        Self(b)
    }
}

/// All 22 standard AVM1 `GetProperty`/`SetProperty` MovieClip property indices (`0..=21`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum MovieProperty {
    X = 0,
    Y = 1,
    XScale = 2,
    YScale = 3,
    CurrentFrame = 4,
    TotalFrames = 5,
    Alpha = 6,
    Visible = 7,
    Width = 8,
    Height = 9,
    Rotation = 10,
    Target = 11,
    FramesLoaded = 12,
    Name = 13,
    DropTarget = 14,
    Url = 15,
    HighQuality = 16,
    FocusRect = 17,
    SoundBufTime = 18,
    Quality = 19,
    XMouse = 20,
    YMouse = 21,
}

impl MovieProperty {
    pub const fn from_index(idx: i32) -> Option<Self> {
        match idx {
            0 => Some(Self::X),
            1 => Some(Self::Y),
            2 => Some(Self::XScale),
            3 => Some(Self::YScale),
            4 => Some(Self::CurrentFrame),
            5 => Some(Self::TotalFrames),
            6 => Some(Self::Alpha),
            7 => Some(Self::Visible),
            8 => Some(Self::Width),
            9 => Some(Self::Height),
            10 => Some(Self::Rotation),
            11 => Some(Self::Target),
            12 => Some(Self::FramesLoaded),
            13 => Some(Self::Name),
            14 => Some(Self::DropTarget),
            15 => Some(Self::Url),
            16 => Some(Self::HighQuality),
            17 => Some(Self::FocusRect),
            18 => Some(Self::SoundBufTime),
            19 => Some(Self::Quality),
            20 => Some(Self::XMouse),
            21 => Some(Self::YMouse),
            _ => None,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::X => "_x",
            Self::Y => "_y",
            Self::XScale => "_xscale",
            Self::YScale => "_yscale",
            Self::CurrentFrame => "_currentframe",
            Self::TotalFrames => "_totalframes",
            Self::Alpha => "_alpha",
            Self::Visible => "_visible",
            Self::Width => "_width",
            Self::Height => "_height",
            Self::Rotation => "_rotation",
            Self::Target => "_target",
            Self::FramesLoaded => "_framesloaded",
            Self::Name => "_name",
            Self::DropTarget => "_droptarget",
            Self::Url => "_url",
            Self::HighQuality => "_highquality",
            Self::FocusRect => "_focusrect",
            Self::SoundBufTime => "_soundbuftime",
            Self::Quality => "_quality",
            Self::XMouse => "_xmouse",
            Self::YMouse => "_ymouse",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        match name.to_ascii_lowercase().as_str() {
            "_x" => Some(Self::X),
            "_y" => Some(Self::Y),
            "_xscale" => Some(Self::XScale),
            "_yscale" => Some(Self::YScale),
            "_currentframe" => Some(Self::CurrentFrame),
            "_totalframes" => Some(Self::TotalFrames),
            "_alpha" => Some(Self::Alpha),
            "_visible" => Some(Self::Visible),
            "_width" => Some(Self::Width),
            "_height" => Some(Self::Height),
            "_rotation" => Some(Self::Rotation),
            "_target" => Some(Self::Target),
            "_framesloaded" => Some(Self::FramesLoaded),
            "_name" => Some(Self::Name),
            "_droptarget" => Some(Self::DropTarget),
            "_url" => Some(Self::Url),
            "_highquality" => Some(Self::HighQuality),
            "_focusrect" => Some(Self::FocusRect),
            "_soundbuftime" => Some(Self::SoundBufTime),
            "_quality" => Some(Self::Quality),
            "_xmouse" => Some(Self::XMouse),
            "_ymouse" => Some(Self::YMouse),
            _ => None,
        }
    }
}

/// Decoded `PlaceObject2/3` `CLIPACTIONS` event flag masks (SWF 5–7, all 19 events).
pub mod clip_event {
    // Byte 0 (bits 0..7)
    pub const LOAD: u32 = 0x0000_0001;
    pub const ENTER_FRAME: u32 = 0x0000_0002;
    pub const UNLOAD: u32 = 0x0000_0004;
    pub const MOUSE_MOVE: u32 = 0x0000_0008;
    pub const MOUSE_DOWN: u32 = 0x0000_0010;
    pub const MOUSE_UP: u32 = 0x0000_0020;
    pub const KEY_DOWN: u32 = 0x0000_0040;
    pub const KEY_UP: u32 = 0x0000_0080;
    // Byte 1 (bits 8..15)
    pub const DATA: u32 = 0x0000_0100;
    pub const INITIALIZE: u32 = 0x0000_0200;
    pub const PRESS: u32 = 0x0000_0400;
    pub const RELEASE: u32 = 0x0000_0800;
    pub const RELEASE_OUTSIDE: u32 = 0x0000_1000;
    pub const ROLL_OVER: u32 = 0x0000_2000;
    pub const ROLL_OUT: u32 = 0x0000_4000;
    pub const DRAG_OVER: u32 = 0x0000_8000;
    // Byte 2 (bits 16..23, SWF 6+)
    pub const DRAG_OUT: u32 = 0x0001_0000;
    pub const KEY_PRESS: u32 = 0x0002_0000;
    pub const CONSTRUCT: u32 = 0x0004_0000;
    /// Bitmask of all standard SWF `CLIPEVENTFLAGS` bits (`bits 0..=18`).
    pub const KNOWN_MASK: u32 = 0x0007_FFFF;

    /// Named `CLIPEVENTFLAGS` bit positions (SWF v19 specification, p.37):
    /// - Byte 0: `KeyUp(0x80)`, `KeyDown(0x40)`, `MouseUp(0x20)`, `MouseDown(0x10)`,
    ///   `MouseMove(0x08)`, `Unload(0x04)`, `EnterFrame(0x02)`, `Load(0x01)`.
    /// - Byte 1: `DragOver(0x8000)`, `RollOut(0x4000)`, `RollOver(0x2000)`,
    ///   `ReleaseOutside(0x1000)`, `Release(0x0800)`, `Press(0x0400)`,
    ///   `Initialize(0x0200)`, `Data(0x0100)`.
    /// - Byte 2: `Construct(0x040000)`, `KeyPress(0x020000)`, `DragOut(0x010000)`.
    pub const ALL_NAMED: &[(u32, &str)] = &[
        (LOAD, "load"),
        (ENTER_FRAME, "enterFrame"),
        (UNLOAD, "unload"),
        (MOUSE_MOVE, "mouseMove"),
        (MOUSE_DOWN, "mouseDown"),
        (MOUSE_UP, "mouseUp"),
        (KEY_DOWN, "keyDown"),
        (KEY_UP, "keyUp"),
        (DATA, "data"),
        (INITIALIZE, "initialize"),
        (PRESS, "press"),
        (RELEASE, "release"),
        (RELEASE_OUTSIDE, "releaseOutside"),
        (ROLL_OVER, "rollOver"),
        (ROLL_OUT, "rollOut"),
        (DRAG_OVER, "dragOver"),
        (DRAG_OUT, "dragOut"),
        (CONSTRUCT, "construct"),
    ];

    /// Formats `event_flags` + optional `key_code` into canonical event names for `onClipEvent(...)`.
    pub fn format_names(flags: u32, key_code: Option<u8>) -> Vec<String> {
        let mut names = Vec::new();
        for &(mask, name) in ALL_NAMED {
            if (flags & mask) != 0 {
                names.push(name.to_owned());
            }
        }
        if (flags & KEY_PRESS) != 0 {
            let kc = key_code.unwrap_or(0);
            names.push(format!("keyPress {}", super::format_key_code(kc)));
        }
        if names.is_empty() {
            names.push(format!("raw_{flags:#x}"));
        }
        names
    }

    /// Formats a canonical URI-safe event token for `As2Target::*ClipEvent`.
    pub fn format_uri_event(flags: u32, key_code: Option<u8>) -> String {
        let mut parts = Vec::new();
        for &(mask, name) in ALL_NAMED {
            if (flags & mask) != 0 {
                parts.push(name.to_owned());
            }
        }
        if (flags & KEY_PRESS) != 0 {
            parts.push(format!("keyPress_{}", key_code.unwrap_or(0)));
        }
        if parts.is_empty() {
            format!("raw_{flags:#x}")
        } else {
            parts.join("_")
        }
    }

    /// Parses a single `onClipEvent` name into its flag bit (excluding `keyPress`).
    pub fn parse_flag_name(name: &str) -> Option<u32> {
        for &(mask, canon) in ALL_NAMED {
            if canon.eq_ignore_ascii_case(name) {
                return Some(mask);
            }
        }
        None
    }
}

/// Decoded `DefineButton2` `BUTTONCONDACTION` condition bitmasks.
pub mod button_cond {
    pub const IDLE_TO_OVER_UP: u16 = 0x0001; // rollOver
    pub const OVER_UP_TO_IDLE: u16 = 0x0002; // rollOut
    pub const OVER_UP_TO_OVER_DOWN: u16 = 0x0004; // press
    pub const OVER_DOWN_TO_OVER_UP: u16 = 0x0008; // release
    pub const OVER_DOWN_TO_OUT_DOWN: u16 = 0x0010; // dragOut
    pub const OUT_DOWN_TO_OVER_DOWN: u16 = 0x0020; // dragOver
    pub const OUT_DOWN_TO_IDLE: u16 = 0x0040; // releaseOutside
    pub const IDLE_TO_OVER_DOWN: u16 = 0x0080; // dragOver (menu)
    pub const OVER_DOWN_TO_IDLE: u16 = 0x0100; // dragOut (menu)

    pub const ALL_NAMED: &[(u16, &str)] = &[
        (OVER_UP_TO_OVER_DOWN, "press"),
        (OVER_DOWN_TO_OVER_UP, "release"),
        (OUT_DOWN_TO_IDLE, "releaseOutside"),
        (IDLE_TO_OVER_UP, "rollOver"),
        (OVER_UP_TO_IDLE, "rollOut"),
        (OUT_DOWN_TO_OVER_DOWN, "dragOver"),
        (OVER_DOWN_TO_OUT_DOWN, "dragOut"),
        (IDLE_TO_OVER_DOWN, "menuDragOver"),
        (OVER_DOWN_TO_IDLE, "menuDragOut"),
    ];

    /// Extracts optional 7-bit `CondKeyPress` key code from upper 7 bits (`cond >> 9`).
    #[inline]
    pub const fn key_code(cond: u16) -> Option<u8> {
        let k = (cond >> 9) as u8;
        if k != 0 {
            Some(k)
        } else {
            None
        }
    }

    pub fn format_names(cond: u16) -> Vec<String> {
        let mut names = Vec::new();
        for &(mask, name) in ALL_NAMED {
            if (cond & mask) != 0 {
                names.push(name.to_owned());
            }
        }
        if let Some(kc) = key_code(cond) {
            names.push(format!("keyPress {}", super::format_key_code(kc)));
        }
        if names.is_empty() {
            names.push("release".to_owned());
        }
        names
    }

    pub fn parse_flag_name(name: &str) -> Option<u16> {
        for &(mask, canon) in ALL_NAMED {
            if canon.eq_ignore_ascii_case(name) {
                return Some(mask);
            }
        }
        None
    }
}

/// Formats a Flash `keyPress` key code into a quoted string literal (`"<Space>"`, `"a"`, etc.).
pub fn format_key_code(code: u8) -> String {
    match code {
        1 => "\"<Left>\"".to_owned(),
        2 => "\"<Right>\"".to_owned(),
        3 => "\"<Home>\"".to_owned(),
        4 => "\"<End>\"".to_owned(),
        5 => "\"<Insert>\"".to_owned(),
        6 => "\"<Delete>\"".to_owned(),
        8 => "\"<Backspace>\"".to_owned(),
        13 => "\"<Enter>\"".to_owned(),
        14 => "\"<Up>\"".to_owned(),
        15 => "\"<Down>\"".to_owned(),
        16 => "\"<PageUp>\"".to_owned(),
        17 => "\"<PageDown>\"".to_owned(),
        18 => "\"<Tab>\"".to_owned(),
        19 => "\"<Escape>\"".to_owned(),
        32 => "\"<Space>\"".to_owned(),
        0x21..=0x7E => {
            let ch = code as char;
            if ch == '"' || ch == '\\' {
                format!("\"\\{ch}\"")
            } else {
                format!("\"{ch}\"")
            }
        }
        other => format!("{other}"),
    }
}

/// Parses a `keyPress` string literal (`"<Space>"`, `"a"`, etc.) into its SWF key code byte.
pub fn parse_key_code_str(s: &str) -> Option<u8> {
    match s {
        "<Left>" => Some(1),
        "<Right>" => Some(2),
        "<Home>" => Some(3),
        "<End>" => Some(4),
        "<Insert>" => Some(5),
        "<Delete>" => Some(6),
        "<Backspace>" => Some(8),
        "<Enter>" => Some(13),
        "<Up>" => Some(14),
        "<Down>" => Some(15),
        "<PageUp>" => Some(16),
        "<PageDown>" => Some(17),
        "<Tab>" => Some(18),
        "<Escape>" => Some(19),
        "<Space>" => Some(32),
        _ => {
            let bytes = s.as_bytes();
            if bytes.len() == 1 {
                Some(bytes[0])
            } else {
                None
            }
        }
    }
}

/// Complete AVM1 Action instruction enum (~90 standard actions + lossless `Unknown` fallback).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Action {
    // SWF 3
    End,
    NextFrame,
    PrevFrame,
    Play,
    Stop,
    ToggleQuality,
    StopSounds,
    GotoFrame(u16),
    GetUrl {
        url: Avm1String,
        target: Avm1String,
    },
    WaitForFrame {
        frame: u16,
        skip_count: u8,
    },
    SetTarget(Avm1String),
    GotoLabel(Avm1String),

    // SWF 4
    Add,
    Subtract,
    Multiply,
    Divide,
    Equals,
    Less,
    And,
    Or,
    Not,
    StringEquals,
    StringLength,
    StringExtract,
    Pop,
    ToInteger,
    GetVariable,
    SetVariable,
    SetTarget2,
    StringAdd,
    GetProperty,
    SetProperty,
    CloneSprite,
    RemoveSprite,
    Trace,
    StartDrag,
    EndDrag,
    StringLess,
    RandomNumber,
    MbStringLength,
    CharToAscii,
    AsciiToChar,
    GetTime,
    MbStringExtract,
    MbCharToAscii,
    MbAsciiToChar,
    WaitForFrame2 {
        skip_count: u8,
    },
    Push(Vec<PushValue>),
    Jump(i16),
    GetUrl2(GetUrl2Flags),
    If(i16),
    Call,
    GotoFrame2 {
        flags: u8,
        scene_bias: Option<u16>,
    },

    // SWF 5
    Delete,
    Delete2,
    DefineLocal,
    CallFunction,
    Return,
    Modulo,
    NewObject,
    DefineLocal2,
    InitArray,
    InitObject,
    TypeOf,
    TargetPath,
    Enumerate,
    Add2,
    Less2,
    Equals2,
    ToNumber,
    ToString,
    PushDuplicate,
    StackSwap,
    GetMember,
    SetMember,
    Increment,
    Decrement,
    CallMethod,
    NewMethod,
    BitAnd,
    BitOr,
    BitXor,
    BitLShift,
    BitRShift,
    BitURShift,
    StoreRegister(u8),
    ConstantPool(Vec<Avm1String>),
    StrictMode(u8),
    With {
        size: u16,
    },
    DefineFunction {
        name: Avm1String,
        params: Vec<Avm1String>,
        code_size: u16,
    },

    // SWF 6
    InstanceOf,
    Enumerate2,
    StrictEquals,
    Greater,
    StringGreater,

    // SWF 7+ & Flash Lite
    Throw,
    CastOp,
    ImplementsOp,
    FsCommand2,
    Extends,
    DefineFunction2(DefineFunction2Header),
    Try(TryHeader),

    /// Lossless fallback for any undocumented or vendor-specific opcode.
    Unknown {
        opcode: u8,
        payload: Arc<[u8]>,
    },
}

impl Action {
    /// Returns the canonical 1-byte opcode of this action.
    #[inline]
    pub const fn opcode(&self) -> u8 {
        use opcode::*;
        match self {
            Self::End => END,
            Self::NextFrame => NEXT_FRAME,
            Self::PrevFrame => PREV_FRAME,
            Self::Play => PLAY,
            Self::Stop => STOP,
            Self::ToggleQuality => TOGGLE_QUALITY,
            Self::StopSounds => STOP_SOUNDS,
            Self::GotoFrame(_) => GOTO_FRAME,
            Self::GetUrl { .. } => GET_URL,
            Self::WaitForFrame { .. } => WAIT_FOR_FRAME,
            Self::SetTarget(_) => SET_TARGET,
            Self::GotoLabel(_) => GOTO_LABEL,
            Self::Add => ADD,
            Self::Subtract => SUBTRACT,
            Self::Multiply => MULTIPLY,
            Self::Divide => DIVIDE,
            Self::Equals => EQUALS,
            Self::Less => LESS,
            Self::And => AND,
            Self::Or => OR,
            Self::Not => NOT,
            Self::StringEquals => STRING_EQUALS,
            Self::StringLength => STRING_LENGTH,
            Self::StringExtract => STRING_EXTRACT,
            Self::Pop => POP,
            Self::ToInteger => TO_INTEGER,
            Self::GetVariable => GET_VARIABLE,
            Self::SetVariable => SET_VARIABLE,
            Self::SetTarget2 => SET_TARGET2,
            Self::StringAdd => STRING_ADD,
            Self::GetProperty => GET_PROPERTY,
            Self::SetProperty => SET_PROPERTY,
            Self::CloneSprite => CLONE_SPRITE,
            Self::RemoveSprite => REMOVE_SPRITE,
            Self::Trace => TRACE,
            Self::StartDrag => START_DRAG,
            Self::EndDrag => END_DRAG,
            Self::StringLess => STRING_LESS,
            Self::RandomNumber => RANDOM_NUMBER,
            Self::MbStringLength => MB_STRING_LENGTH,
            Self::CharToAscii => CHAR_TO_ASCII,
            Self::AsciiToChar => ASCII_TO_CHAR,
            Self::GetTime => GET_TIME,
            Self::MbStringExtract => MB_STRING_EXTRACT,
            Self::MbCharToAscii => MB_CHAR_TO_ASCII,
            Self::MbAsciiToChar => MB_ASCII_TO_CHAR,
            Self::WaitForFrame2 { .. } => WAIT_FOR_FRAME2,
            Self::Push(_) => PUSH,
            Self::Jump(_) => JUMP,
            Self::GetUrl2(_) => GET_URL2,
            Self::If(_) => IF,
            Self::Call => CALL,
            Self::GotoFrame2 { .. } => GOTO_FRAME2,
            Self::Delete => DELETE,
            Self::Delete2 => DELETE2,
            Self::DefineLocal => DEFINE_LOCAL,
            Self::CallFunction => CALL_FUNCTION,
            Self::Return => RETURN,
            Self::Modulo => MODULO,
            Self::NewObject => NEW_OBJECT,
            Self::DefineLocal2 => DEFINE_LOCAL2,
            Self::InitArray => INIT_ARRAY,
            Self::InitObject => INIT_OBJECT,
            Self::TypeOf => TYPE_OF,
            Self::TargetPath => TARGET_PATH,
            Self::Enumerate => ENUMERATE,
            Self::Add2 => ADD2,
            Self::Less2 => LESS2,
            Self::Equals2 => EQUALS2,
            Self::ToNumber => TO_NUMBER,
            Self::ToString => TO_STRING,
            Self::PushDuplicate => PUSH_DUPLICATE,
            Self::StackSwap => STACK_SWAP,
            Self::GetMember => GET_MEMBER,
            Self::SetMember => SET_MEMBER,
            Self::Increment => INCREMENT,
            Self::Decrement => DECREMENT,
            Self::CallMethod => CALL_METHOD,
            Self::NewMethod => NEW_METHOD,
            Self::BitAnd => BIT_AND,
            Self::BitOr => BIT_OR,
            Self::BitXor => BIT_XOR,
            Self::BitLShift => BIT_LSHIFT,
            Self::BitRShift => BIT_RSHIFT,
            Self::BitURShift => BIT_URSHIFT,
            Self::StoreRegister(_) => STORE_REGISTER,
            Self::ConstantPool(_) => CONSTANT_POOL,
            Self::StrictMode(_) => STRICT_MODE,
            Self::With { .. } => WITH,
            Self::DefineFunction { .. } => DEFINE_FUNCTION,
            Self::InstanceOf => INSTANCE_OF,
            Self::Enumerate2 => ENUMERATE2,
            Self::StrictEquals => STRICT_EQUALS,
            Self::Greater => GREATER,
            Self::StringGreater => STRING_GREATER,
            Self::Throw => THROW,
            Self::CastOp => CAST_OP,
            Self::ImplementsOp => IMPLEMENTS_OP,
            Self::FsCommand2 => FS_COMMAND2,
            Self::Extends => EXTENDS,
            Self::DefineFunction2(_) => DEFINE_FUNCTION2,
            Self::Try(_) => TRY,
            Self::Unknown { opcode, .. } => *opcode,
        }
    }

    /// Exact encoded wire byte length of this single action record (header + payload, excluding
    /// external body bytes of `DefineFunction`, `DefineFunction2`, `With`, and `Try`).
    pub fn encoded_len(&self) -> usize {
        let op = self.opcode();
        if op < 0x80 {
            return 1;
        }
        let payload_len = match self {
            Self::GotoFrame(_) | Self::Jump(_) | Self::If(_) | Self::With { .. } => 2,
            Self::StoreRegister(_)
            | Self::StrictMode(_)
            | Self::WaitForFrame2 { .. }
            | Self::GetUrl2(_) => 1,
            Self::WaitForFrame { .. } => 3,
            Self::Call => 0,
            Self::GotoFrame2 { scene_bias, .. } => {
                if scene_bias.is_some() {
                    3
                } else {
                    1
                }
            }
            Self::SetTarget(s) | Self::GotoLabel(s) => s.byte_len() + 1,
            Self::GetUrl { url, target } => url.byte_len() + 1 + target.byte_len() + 1,
            Self::ConstantPool(pool) => {
                2 + pool.iter().map(|s| s.byte_len() + 1).sum::<usize>()
            }
            Self::Push(vals) => vals.iter().map(PushValue::encoded_len).sum(),
            Self::DefineFunction { name, params, .. } => {
                (name.byte_len() + 1)
                    + 2
                    + params.iter().map(|p| p.byte_len() + 1).sum::<usize>()
                    + 2
            }
            Self::DefineFunction2(h) => {
                (h.name.byte_len() + 1)
                    + 2
                    + 1
                    + 2
                    + h.params
                        .iter()
                        .map(|p| 1 + p.name.byte_len() + 1)
                        .sum::<usize>()
                    + 2
            }
            Self::Try(h) => {
                let target_len = match &h.catch_target {
                    TryCatchTarget::Variable(s) => s.byte_len() + 1,
                    TryCatchTarget::Register(_) => 1,
                };
                1 + 2 + 2 + 2 + target_len
            }
            Self::Unknown { payload, .. } => payload.len(),
            _ => 0,
        };
        3 + payload_len
    }
}

/// A decoded AVM1 instruction anchored at its virtual byte offset.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedAction {
    /// Virtual byte offset of this instruction's opcode byte.
    pub offset: u32,
    /// Exact wire byte length of this instruction's own record (`1` for `< 0x80`, `3 + len` for `>= 0x80`).
    pub byte_len: u32,
    pub action: Action,
}

impl DecodedAction {
    /// Virtual byte offset immediately following this instruction record.
    #[inline]
    pub const fn end_offset(&self) -> u32 {
        self.offset + self.byte_len
    }
}

fn read_c_string_slice(payload: &[u8], pos: &mut usize) -> Avm1String {
    if *pos >= payload.len() {
        return Avm1String::empty();
    }
    let start = *pos;
    if let Some(rel_nul) = payload[start..].iter().position(|&b| b == 0) {
        let s = Avm1String::from_raw_bytes(&payload[start..start + rel_nul]);
        *pos = start + rel_nul + 1;
        s
    } else {
        let s = Avm1String::from_raw_bytes(&payload[start..]);
        *pos = payload.len();
        s
    }
}

fn read_u8_p(
    payload: &[u8],
    pos: &mut usize,
    op: u8,
    byte_offset: u32,
) -> Result<u8, Avm1Error> {
    if *pos >= payload.len() {
        return Err(Avm1Error::MalformedAction {
            byte_offset,
            opcode: op,
            detail: "truncated u8 operand".to_owned(),
        });
    }
    let v = payload[*pos];
    *pos += 1;
    Ok(v)
}

fn read_u16_p(
    payload: &[u8],
    pos: &mut usize,
    op: u8,
    byte_offset: u32,
) -> Result<u16, Avm1Error> {
    if *pos + 2 > payload.len() {
        return Err(Avm1Error::MalformedAction {
            byte_offset,
            opcode: op,
            detail: "truncated u16 operand".to_owned(),
        });
    }
    let v = u16::from_le_bytes([payload[*pos], payload[*pos + 1]]);
    *pos += 2;
    Ok(v)
}

fn read_i16_p(
    payload: &[u8],
    pos: &mut usize,
    op: u8,
    byte_offset: u32,
) -> Result<i16, Avm1Error> {
    Ok(read_u16_p(payload, pos, op, byte_offset)? as i16)
}

fn read_u32_p(
    payload: &[u8],
    pos: &mut usize,
    op: u8,
    byte_offset: u32,
) -> Result<u32, Avm1Error> {
    if *pos + 4 > payload.len() {
        return Err(Avm1Error::MalformedAction {
            byte_offset,
            opcode: op,
            detail: "truncated u32 operand".to_owned(),
        });
    }
    let v = u32::from_le_bytes([
        payload[*pos],
        payload[*pos + 1],
        payload[*pos + 2],
        payload[*pos + 3],
    ]);
    *pos += 4;
    Ok(v)
}

/// Decodes a single AVM1 action at `buf[pos]` within `[0..limit)`, tagging it with
/// `virtual_offset = base_virtual_offset + pos as u32`.
pub fn decode_action_at(
    buf: &[u8],
    pos: usize,
    limit: usize,
    base_virtual_offset: u32,
) -> Result<DecodedAction, Avm1Error> {
    let limit = limit.min(buf.len());
    let voff = base_virtual_offset.wrapping_add(pos as u32);
    if pos >= limit {
        return Err(Avm1Error::UnexpectedEof {
            byte_offset: voff,
            needed: 1,
            remaining: 0,
        });
    }

    let op = buf[pos];
    if op < 0x80 {
        let action = decode_short_action(op);
        return Ok(DecodedAction {
            offset: voff,
            byte_len: 1,
            action,
        });
    }

    if pos + 3 > limit {
        return Err(Avm1Error::UnexpectedEof {
            byte_offset: voff,
            needed: 3,
            remaining: limit - pos,
        });
    }
    let len = u16::from_le_bytes([buf[pos + 1], buf[pos + 2]]) as usize;
    let pay_start = pos + 3;
    let pay_end = pay_start + len;
    if pay_end > limit {
        return Err(Avm1Error::UnexpectedEof {
            byte_offset: voff,
            needed: 3 + len,
            remaining: limit - pos,
        });
    }
    let payload = &buf[pay_start..pay_end];
    let action = decode_long_action(op, payload, voff)?;
    Ok(DecodedAction {
        offset: voff,
        byte_len: (3 + len) as u32,
        action,
    })
}

fn decode_short_action(op: u8) -> Action {
    use opcode::*;
    match op {
        END => Action::End,
        NEXT_FRAME => Action::NextFrame,
        PREV_FRAME => Action::PrevFrame,
        PLAY => Action::Play,
        STOP => Action::Stop,
        TOGGLE_QUALITY => Action::ToggleQuality,
        STOP_SOUNDS => Action::StopSounds,
        ADD => Action::Add,
        SUBTRACT => Action::Subtract,
        MULTIPLY => Action::Multiply,
        DIVIDE => Action::Divide,
        EQUALS => Action::Equals,
        LESS => Action::Less,
        AND => Action::And,
        OR => Action::Or,
        NOT => Action::Not,
        STRING_EQUALS => Action::StringEquals,
        STRING_LENGTH => Action::StringLength,
        STRING_EXTRACT => Action::StringExtract,
        POP => Action::Pop,
        TO_INTEGER => Action::ToInteger,
        GET_VARIABLE => Action::GetVariable,
        SET_VARIABLE => Action::SetVariable,
        SET_TARGET2 => Action::SetTarget2,
        STRING_ADD => Action::StringAdd,
        GET_PROPERTY => Action::GetProperty,
        SET_PROPERTY => Action::SetProperty,
        CLONE_SPRITE => Action::CloneSprite,
        REMOVE_SPRITE => Action::RemoveSprite,
        TRACE => Action::Trace,
        START_DRAG => Action::StartDrag,
        END_DRAG => Action::EndDrag,
        STRING_LESS => Action::StringLess,
        THROW => Action::Throw,
        CAST_OP => Action::CastOp,
        IMPLEMENTS_OP => Action::ImplementsOp,
        FS_COMMAND2 => Action::FsCommand2,
        RANDOM_NUMBER => Action::RandomNumber,
        MB_STRING_LENGTH => Action::MbStringLength,
        CHAR_TO_ASCII => Action::CharToAscii,
        ASCII_TO_CHAR => Action::AsciiToChar,
        GET_TIME => Action::GetTime,
        MB_STRING_EXTRACT => Action::MbStringExtract,
        MB_CHAR_TO_ASCII => Action::MbCharToAscii,
        MB_ASCII_TO_CHAR => Action::MbAsciiToChar,
        DELETE => Action::Delete,
        DELETE2 => Action::Delete2,
        DEFINE_LOCAL => Action::DefineLocal,
        CALL_FUNCTION => Action::CallFunction,
        RETURN => Action::Return,
        MODULO => Action::Modulo,
        NEW_OBJECT => Action::NewObject,
        DEFINE_LOCAL2 => Action::DefineLocal2,
        INIT_ARRAY => Action::InitArray,
        INIT_OBJECT => Action::InitObject,
        TYPE_OF => Action::TypeOf,
        TARGET_PATH => Action::TargetPath,
        ENUMERATE => Action::Enumerate,
        ADD2 => Action::Add2,
        LESS2 => Action::Less2,
        EQUALS2 => Action::Equals2,
        TO_NUMBER => Action::ToNumber,
        TO_STRING => Action::ToString,
        PUSH_DUPLICATE => Action::PushDuplicate,
        STACK_SWAP => Action::StackSwap,
        GET_MEMBER => Action::GetMember,
        SET_MEMBER => Action::SetMember,
        INCREMENT => Action::Increment,
        DECREMENT => Action::Decrement,
        CALL_METHOD => Action::CallMethod,
        NEW_METHOD => Action::NewMethod,
        INSTANCE_OF => Action::InstanceOf,
        ENUMERATE2 => Action::Enumerate2,
        BIT_AND => Action::BitAnd,
        BIT_OR => Action::BitOr,
        BIT_XOR => Action::BitXor,
        BIT_LSHIFT => Action::BitLShift,
        BIT_RSHIFT => Action::BitRShift,
        BIT_URSHIFT => Action::BitURShift,
        STRICT_EQUALS => Action::StrictEquals,
        GREATER => Action::Greater,
        STRING_GREATER => Action::StringGreater,
        EXTENDS => Action::Extends,
        other => Action::Unknown {
            opcode: other,
            payload: Arc::from([] as [u8; 0]),
        },
    }
}

fn decode_long_action(op: u8, payload: &[u8], voff: u32) -> Result<Action, Avm1Error> {
    use opcode::*;
    let mut p = 0usize;
    match op {
        GOTO_FRAME => Ok(Action::GotoFrame(read_u16_p(payload, &mut p, op, voff)?)),
        GET_URL => {
            let url = read_c_string_slice(payload, &mut p);
            let target = read_c_string_slice(payload, &mut p);
            Ok(Action::GetUrl { url, target })
        }
        STORE_REGISTER => Ok(Action::StoreRegister(read_u8_p(
            payload, &mut p, op, voff,
        )?)),
        CONSTANT_POOL => {
            let count = usize::from(read_u16_p(payload, &mut p, op, voff)?);
            let mut constants = Vec::with_capacity(count.min(1024));
            for _ in 0..count {
                constants.push(read_c_string_slice(payload, &mut p));
            }
            Ok(Action::ConstantPool(constants))
        }
        STRICT_MODE => Ok(Action::StrictMode(read_u8_p(payload, &mut p, op, voff)?)),
        WAIT_FOR_FRAME => {
            let frame = read_u16_p(payload, &mut p, op, voff)?;
            let skip_count = read_u8_p(payload, &mut p, op, voff)?;
            Ok(Action::WaitForFrame { frame, skip_count })
        }
        SET_TARGET => Ok(Action::SetTarget(read_c_string_slice(payload, &mut p))),
        GOTO_LABEL => Ok(Action::GotoLabel(read_c_string_slice(payload, &mut p))),
        WAIT_FOR_FRAME2 => {
            let skip_count = read_u8_p(payload, &mut p, op, voff)?;
            Ok(Action::WaitForFrame2 { skip_count })
        }
        DEFINE_FUNCTION2 => {
            let name = read_c_string_slice(payload, &mut p);
            let num_params = usize::from(read_u16_p(payload, &mut p, op, voff)?);
            let register_count = read_u8_p(payload, &mut p, op, voff)?;
            let raw_flags = read_u16_p(payload, &mut p, op, voff)?;
            let flags = Function2Flags::from_raw(raw_flags);
            let mut params = Vec::with_capacity(num_params.min(64));
            for _ in 0..num_params {
                let register = read_u8_p(payload, &mut p, op, voff)?;
                let pname = read_c_string_slice(payload, &mut p);
                params.push(Function2Param {
                    register,
                    name: pname,
                });
            }
            let code_size = read_u16_p(payload, &mut p, op, voff)?;
            Ok(Action::DefineFunction2(DefineFunction2Header {
                name,
                register_count,
                flags,
                params,
                code_size,
            }))
        }
        TRY => {
            let flags = read_u8_p(payload, &mut p, op, voff)?;
            let try_size = read_u16_p(payload, &mut p, op, voff)?;
            let catch_size = read_u16_p(payload, &mut p, op, voff)?;
            let finally_size = read_u16_p(payload, &mut p, op, voff)?;
            let catch_in_reg = (flags & 0x04) != 0;
            let catch_target = if catch_in_reg {
                TryCatchTarget::Register(read_u8_p(payload, &mut p, op, voff)?)
            } else {
                TryCatchTarget::Variable(read_c_string_slice(payload, &mut p))
            };
            Ok(Action::Try(TryHeader {
                reserved_flags: flags & 0xF8,
                has_catch: (flags & 0x01) != 0,
                has_finally: (flags & 0x02) != 0,
                try_size,
                catch_size,
                finally_size,
                catch_target,
            }))
        }
        WITH => Ok(Action::With {
            size: read_u16_p(payload, &mut p, op, voff)?,
        }),
        PUSH => {
            let mut values = Vec::new();
            while p < payload.len() {
                let ty = payload[p];
                p += 1;
                let v = match ty {
                    0 => PushValue::String(read_c_string_slice(payload, &mut p)),
                    1 => PushValue::Float(read_u32_p(payload, &mut p, op, voff)?),
                    2 => PushValue::Null,
                    3 => PushValue::Undefined,
                    4 => PushValue::Register(read_u8_p(payload, &mut p, op, voff)?),
                    5 => PushValue::Boolean(read_u8_p(payload, &mut p, op, voff)? != 0),
                    6 => {
                        // CRITICAL AVM1 wire format: high 32-bit word LE first, low 32-bit word LE second!
                        let hi = read_u32_p(payload, &mut p, op, voff)?;
                        let lo = read_u32_p(payload, &mut p, op, voff)?;
                        let bits = (u64::from(hi) << 32) | u64::from(lo);
                        PushValue::Double(bits)
                    }
                    7 => PushValue::Int(read_u32_p(payload, &mut p, op, voff)? as i32),
                    8 => PushValue::Constant8(read_u8_p(payload, &mut p, op, voff)?),
                    9 => PushValue::Constant16(read_u16_p(payload, &mut p, op, voff)?),
                    other => {
                        return Err(Avm1Error::MalformedAction {
                            byte_offset: voff,
                            opcode: op,
                            detail: format!("unknown ActionPush value type {other}"),
                        });
                    }
                };
                values.push(v);
            }
            Ok(Action::Push(values))
        }
        JUMP => Ok(Action::Jump(read_i16_p(payload, &mut p, op, voff)?)),
        GET_URL2 => Ok(Action::GetUrl2(GetUrl2Flags(read_u8_p(
            payload, &mut p, op, voff,
        )?))),
        DEFINE_FUNCTION => {
            let name = read_c_string_slice(payload, &mut p);
            let num_params = usize::from(read_u16_p(payload, &mut p, op, voff)?);
            let mut params = Vec::with_capacity(num_params.min(64));
            for _ in 0..num_params {
                params.push(read_c_string_slice(payload, &mut p));
            }
            let code_size = read_u16_p(payload, &mut p, op, voff)?;
            Ok(Action::DefineFunction {
                name,
                params,
                code_size,
            })
        }
        IF => Ok(Action::If(read_i16_p(payload, &mut p, op, voff)?)),
        CALL => Ok(Action::Call),
        GOTO_FRAME2 => {
            let flags = read_u8_p(payload, &mut p, op, voff)?;
            let scene_bias = if (flags & 0x02) != 0 {
                Some(read_u16_p(payload, &mut p, op, voff)?)
            } else {
                None
            };
            Ok(Action::GotoFrame2 { flags, scene_bias })
        }
        other => Ok(Action::Unknown {
            opcode: other,
            payload: Arc::from(payload),
        }),
    }
}

/// Linearly decodes an entire clean AVM1 action byte slice up to its end (including `Action::End`).
pub fn decode_actions_linear(bytes: &[u8]) -> Result<Vec<DecodedAction>, Avm1Error> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < bytes.len() {
        let dec = decode_action_at(bytes, pos, bytes.len(), 0)?;
        pos += dec.byte_len as usize;
        out.push(dec);
    }
    Ok(out)
}

/// Encodes a single AVM1 [`Action`] into `out`.
pub fn encode_action(action: &Action, out: &mut Vec<u8>) -> Result<(), Avm1Error> {
    let op = action.opcode();
    if op < 0x80 {
        if let Action::Unknown { payload, .. } = action {
            if !payload.is_empty() {
                return Err(Avm1Error::MalformedAction {
                    byte_offset: out.len() as u32,
                    opcode: op,
                    detail: "opcode < 0x80 cannot carry a non-empty payload".to_owned(),
                });
            }
        }
        out.push(op);
        return Ok(());
    }

    let check_c_str = |s: &Avm1String| -> Result<(), Avm1Error> {
        if s.contains_interior_nul() {
            Err(Avm1Error::MalformedAction {
                byte_offset: out.len() as u32,
                opcode: op,
                detail: "AVM1 C-string operand cannot contain interior NUL byte".to_owned(),
            })
        } else {
            Ok(())
        }
    };

    let mut payload = Vec::new();
    match action {
        Action::GotoFrame(frame) => payload.extend_from_slice(&frame.to_le_bytes()),
        Action::GetUrl { url, target } => {
            check_c_str(url)?;
            check_c_str(target)?;
            payload.extend_from_slice(url.raw_bytes());
            payload.push(0);
            payload.extend_from_slice(target.raw_bytes());
            payload.push(0);
        }
        Action::StoreRegister(reg) => payload.push(*reg),
        Action::ConstantPool(pool) => {
            let count = u16::try_from(pool.len()).map_err(|_| Avm1Error::PayloadLengthOverflow {
                opcode: op,
                len: pool.len(),
            })?;
            payload.extend_from_slice(&count.to_le_bytes());
            for s in pool {
                check_c_str(s)?;
                payload.extend_from_slice(s.raw_bytes());
                payload.push(0);
            }
        }
        Action::StrictMode(m) => payload.push(*m),
        Action::WaitForFrame { frame, skip_count } => {
            payload.extend_from_slice(&frame.to_le_bytes());
            payload.push(*skip_count);
        }
        Action::SetTarget(s) | Action::GotoLabel(s) => {
            check_c_str(s)?;
            payload.extend_from_slice(s.raw_bytes());
            payload.push(0);
        }
        Action::WaitForFrame2 { skip_count } => payload.push(*skip_count),
        Action::DefineFunction2(h) => {
            check_c_str(&h.name)?;
            payload.extend_from_slice(h.name.raw_bytes());
            payload.push(0);
            let nparams =
                u16::try_from(h.params.len()).map_err(|_| Avm1Error::PayloadLengthOverflow {
                    opcode: op,
                    len: h.params.len(),
                })?;
            payload.extend_from_slice(&nparams.to_le_bytes());
            payload.push(h.register_count);
            payload.extend_from_slice(&h.flags.to_raw().to_le_bytes());
            for p in &h.params {
                check_c_str(&p.name)?;
                payload.push(p.register);
                payload.extend_from_slice(p.name.raw_bytes());
                payload.push(0);
            }
            payload.extend_from_slice(&h.code_size.to_le_bytes());
        }
        Action::Try(h) => {
            let mut flags = h.reserved_flags & 0xF8;
            if h.has_catch {
                flags |= 0x01;
            }
            if h.has_finally {
                flags |= 0x02;
            }
            if matches!(h.catch_target, TryCatchTarget::Register(_)) {
                flags |= 0x04;
            }
            payload.push(flags);
            payload.extend_from_slice(&h.try_size.to_le_bytes());
            payload.extend_from_slice(&h.catch_size.to_le_bytes());
            payload.extend_from_slice(&h.finally_size.to_le_bytes());
            match &h.catch_target {
                TryCatchTarget::Variable(s) => {
                    check_c_str(s)?;
                    payload.extend_from_slice(s.raw_bytes());
                    payload.push(0);
                }
                TryCatchTarget::Register(r) => payload.push(*r),
            }
        }
        Action::With { size } => payload.extend_from_slice(&size.to_le_bytes()),
        Action::Push(vals) => {
            for v in vals {
                if let PushValue::String(s) = v {
                    check_c_str(s)?;
                }
                v.encode(&mut payload);
            }
        }
        Action::Jump(off) | Action::If(off) => payload.extend_from_slice(&off.to_le_bytes()),
        Action::GetUrl2(f) => payload.push(f.0),
        Action::DefineFunction {
            name,
            params,
            code_size,
        } => {
            check_c_str(name)?;
            payload.extend_from_slice(name.raw_bytes());
            payload.push(0);
            let nparams =
                u16::try_from(params.len()).map_err(|_| Avm1Error::PayloadLengthOverflow {
                    opcode: op,
                    len: params.len(),
                })?;
            payload.extend_from_slice(&nparams.to_le_bytes());
            for p in params {
                check_c_str(p)?;
                payload.extend_from_slice(p.raw_bytes());
                payload.push(0);
            }
            payload.extend_from_slice(&code_size.to_le_bytes());
        }
        Action::Call => {
            // 0x9E >= 0x80: 0-byte payload => writes [0x9E, 0x00, 0x00] below!
        }
        Action::GotoFrame2 { flags, scene_bias } => {
            let mut f = *flags;
            if scene_bias.is_some() {
                f |= 0x02;
            } else {
                f &= !0x02;
            }
            payload.push(f);
            if let Some(bias) = scene_bias {
                payload.extend_from_slice(&bias.to_le_bytes());
            }
        }
        Action::Unknown { payload: raw, .. } => payload.extend_from_slice(raw),
        _ => {}
    }

    let len_u16 = u16::try_from(payload.len()).map_err(|_| Avm1Error::PayloadLengthOverflow {
        opcode: op,
        len: payload.len(),
    })?;
    out.push(op);
    out.extend_from_slice(&len_u16.to_le_bytes());
    out.extend_from_slice(&payload);
    Ok(())
}

/// Encodes a slice of AVM1 [`Action`]s into a fresh byte vector.
pub fn encode_actions(actions: &[Action]) -> Result<Vec<u8>, Avm1Error> {
    let cap: usize = actions.iter().map(Action::encoded_len).sum();
    let mut out = Vec::with_capacity(cap);
    for a in actions {
        encode_action(a, &mut out)?;
    }
    Ok(out)
}
