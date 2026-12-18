//! Complete `DoABC` / `DoABC2` binary parser, surgical incremental serializer, optional
//! `compact_pools: true` Mark-and-Sweep GC emitter, and `afdec-swf` `SwfContainer` bridge.

use crate::error::AbcError;
use crate::io::{AbcReader, AbcWriter};
use crate::op::{decode_instructions, RelocCode};
use crate::pool::{ConstantKind, ConstantPool, PoolReachability, PoolRemap};
use crate::types::{
    AbcFileSnapshot, ClassInfo, ExceptionInfo, InstanceFlags, InstanceInfo, MetadataInfo,
    MetadataItem, MethodBodySlot, MethodCodeStorage, MethodFlags, MethodInfo, OptionDetail,
    ScriptInfo, TraitAttr, TraitData, TraitInfo,
};
use afdec_core::{AbcId, ByteSpan, TagSlotId};
use afdec_swf::tag::DoAbc2Tag;
use afdec_swf::{PayloadSlice, SwfContainer, SwfString, TagPayload, TypedTag};
use std::sync::Arc;

/// Options controlling ABC binary emission.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct AbcEmitOptions {
    /// When `false` (default), uses Append-Only CoW surgical mode: untouched `MethodBodySlot`s
    /// copy their original bytecode slice verbatim with zero re-encoding.
    /// When `true`, performs full Mark-and-Sweep reachability GC on the constant pool, remaps
    /// all `u30` operands, and relocates all branch / `lookupswitch` / exception byte offsets.
    pub compact_pools: bool,
}

/// Telemetry returned by [`emit_abc`] and [`write_abc_to_swf`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct AbcEmitStats {
    pub bytes_written: usize,
    pub dirty_bodies_emitted: usize,
    pub untouched_bodies_verbatim: usize,
    pub pools_compacted: bool,
    pub swf_tag_marked_dirty: bool,
}

/// Parses a standalone raw ABC byte slice (not yet attached to a `SwfContainer` slot).
pub fn parse_abc_standalone(abc_id: AbcId, bytes: &[u8]) -> Result<AbcFileSnapshot, AbcError> {
    let backing: Arc<[u8]> = Arc::from(bytes);
    let span = ByteSpan::new(0, bytes.len() as u32);
    parse_abc_from_backing(
        abc_id,
        TagSlotId(0),
        true,
        0,
        String::new(),
        backing,
        span,
    )
}

/// Parses an ABC binary block from `span` inside `backing_bytes` (zero-copy `Arc` sharing with
/// `SwfContainer.raw.bytes`), anchoring every untouched `MethodBodySlot` to `MethodCodeStorage::Original(ByteSpan)`.
pub fn parse_abc_from_backing(
    abc_id: AbcId,
    tag_slot: TagSlotId,
    is_do_abc2: bool,
    flags: u32,
    name: String,
    backing_bytes: Arc<[u8]>,
    span: ByteSpan,
) -> Result<AbcFileSnapshot, AbcError> {
    let slice = span.try_slice(&backing_bytes).ok_or_else(|| AbcError::MalformedAbc {
        byte_offset: span.start,
        detail: format!(
            "ABC span {span} exceeds backing buffer length {}",
            backing_bytes.len()
        ),
    })?;
    let mut reader = AbcReader::new(slice, span.start);

    let minor_version = reader.read_u16()?;
    let major_version = reader.read_u16()?;
    let has_exc_var_name = major_version > 46 || (major_version == 46 && minor_version >= 16);

    let cpool = ConstantPool::parse(&mut reader)?;

    // 1. method_info
    let method_count = reader.read_u30()? as usize;
    let mut methods = Vec::with_capacity(method_count.min(65536));
    for _ in 0..method_count {
        let param_count = reader.read_u30()? as usize;
        let return_type = reader.read_u30()?;
        check_pool_bound("multinames", return_type, cpool.multiname_len())?;
        let mut param_types = Vec::with_capacity(param_count.min(4096));
        for _ in 0..param_count {
            let pt = reader.read_u30()?;
            check_pool_bound("multinames", pt, cpool.multiname_len())?;
            param_types.push(pt);
        }
        let mname = reader.read_u30()?;
        check_pool_bound("strings", mname, cpool.string_len())?;
        let mflags = MethodFlags(reader.read_u8()?);

        let options = if mflags.contains(MethodFlags::HAS_OPTIONAL) {
            let opt_count = reader.read_u30()? as usize;
            let mut opts = Vec::with_capacity(opt_count.min(4096));
            for _ in 0..opt_count {
                let val = reader.read_u30()?;
                let kind_off = reader.abs_pos();
                let kind = ConstantKind::from_u8(reader.read_u8()?, kind_off)?;
                check_constant_bound(&cpool, val, kind)?;
                opts.push(OptionDetail { val, kind });
            }
            Some(opts)
        } else {
            None
        };

        let param_names = if mflags.contains(MethodFlags::HAS_PARAM_NAMES) {
            let mut pnames = Vec::with_capacity(param_count.min(4096));
            for _ in 0..param_count {
                let pn = reader.read_u30()?;
                check_pool_bound("strings", pn, cpool.string_len())?;
                pnames.push(pn);
            }
            Some(pnames)
        } else {
            None
        };

        methods.push(Arc::new(MethodInfo {
            param_types,
            return_type,
            name: mname,
            flags: mflags,
            options,
            param_names,
        }));
    }

    // 2. metadata_info (PLANAR wire layout: all keys[0..item_count], then all values[0..item_count])
    let metadata_count = reader.read_u30()? as usize;
    let mut metadata = Vec::with_capacity(metadata_count.min(65536));
    for _ in 0..metadata_count {
        let md_name = reader.read_u30()?;
        check_pool_bound("strings", md_name, cpool.string_len())?;
        let item_count = reader.read_u30()? as usize;
        let mut keys = Vec::with_capacity(item_count.min(4096));
        for _ in 0..item_count {
            let k = reader.read_u30()?;
            check_pool_bound("strings", k, cpool.string_len())?;
            keys.push(k);
        }
        let mut items = Vec::with_capacity(item_count.min(4096));
        for key in keys {
            let value = reader.read_u30()?;
            check_pool_bound("strings", value, cpool.string_len())?;
            items.push(MetadataItem { key, value });
        }
        metadata.push(Arc::new(MetadataInfo {
            name: md_name,
            items,
        }));
    }

    // 3. instance_info & class_info
    let class_count = reader.read_u30()? as usize;
    let mut instances = Vec::with_capacity(class_count.min(65536));
    for _ in 0..class_count {
        let iname = reader.read_u30()?;
        check_pool_bound("multinames", iname, cpool.multiname_len())?;
        let super_name = reader.read_u30()?;
        check_pool_bound("multinames", super_name, cpool.multiname_len())?;
        let iflags = InstanceFlags(reader.read_u8()?);
        let protected_ns = if iflags.contains(InstanceFlags::CLASS_PROTECTED_NS) {
            let pns = reader.read_u30()?;
            check_pool_bound("namespaces", pns, cpool.namespace_len())?;
            Some(pns)
        } else {
            None
        };
        let intf_count = reader.read_u30()? as usize;
        let mut interfaces = Vec::with_capacity(intf_count.min(4096));
        for _ in 0..intf_count {
            let intf = reader.read_u30()?;
            check_pool_bound("multinames", intf, cpool.multiname_len())?;
            interfaces.push(intf);
        }
        let iinit = reader.read_u30()?;
        check_entity_bound("methods", iinit, methods.len() as u32)?;
        let traits = parse_traits(
            &mut reader,
            &cpool,
            methods.len() as u32,
            metadata.len() as u32,
            class_count as u32,
        )?;
        instances.push(Arc::new(InstanceInfo {
            name: iname,
            super_name,
            flags: iflags,
            protected_ns,
            interfaces,
            iinit,
            traits,
        }));
    }

    let mut classes = Vec::with_capacity(class_count.min(65536));
    for _ in 0..class_count {
        let cinit = reader.read_u30()?;
        check_entity_bound("methods", cinit, methods.len() as u32)?;
        let traits = parse_traits(
            &mut reader,
            &cpool,
            methods.len() as u32,
            metadata.len() as u32,
            class_count as u32,
        )?;
        classes.push(Arc::new(ClassInfo { cinit, traits }));
    }

    // 4. script_info
    let script_count = reader.read_u30()? as usize;
    let mut scripts = Vec::with_capacity(script_count.min(65536));
    for _ in 0..script_count {
        let init = reader.read_u30()?;
        check_entity_bound("methods", init, methods.len() as u32)?;
        let traits = parse_traits(
            &mut reader,
            &cpool,
            methods.len() as u32,
            metadata.len() as u32,
            class_count as u32,
        )?;
        scripts.push(Arc::new(ScriptInfo { init, traits }));
    }

    // 5. method_body_info
    let body_count = reader.read_u30()? as usize;
    let mut bodies = Vec::with_capacity(body_count.min(65536));
    for _ in 0..body_count {
        let method_idx = reader.read_u30()?;
        check_entity_bound("methods", method_idx, methods.len() as u32)?;
        let max_stack = reader.read_u30()?;
        let local_count = reader.read_u30()?;
        let init_scope_depth = reader.read_u30()?;
        let max_scope_depth = reader.read_u30()?;
        let code_len = reader.read_u30()? as usize;
        let code_span = reader.read_span(code_len)?;

        let exc_count = reader.read_u30()? as usize;
        let mut exceptions = Vec::with_capacity(exc_count.min(4096));
        for _ in 0..exc_count {
            let from = reader.read_u30()?;
            let to = reader.read_u30()?;
            let target = reader.read_u30()?;
            let exc_type = reader.read_u30()?;
            check_pool_bound("multinames", exc_type, cpool.multiname_len())?;
            let var_name = if has_exc_var_name {
                let vn = reader.read_u30()?;
                check_pool_bound("multinames", vn, cpool.multiname_len())?;
                vn
            } else {
                0
            };
            exceptions.push(ExceptionInfo {
                from,
                to,
                target,
                exc_type,
                var_name,
            });
        }

        let traits = parse_traits(
            &mut reader,
            &cpool,
            methods.len() as u32,
            metadata.len() as u32,
            class_count as u32,
        )?;

        bodies.push(Arc::new(MethodBodySlot {
            method_idx,
            max_stack,
            local_count,
            init_scope_depth,
            max_scope_depth,
            code: MethodCodeStorage::Original(code_span),
            exceptions,
            traits,
            dirty: false,
        }));
    }

    if !reader.is_eof() {
        return Err(AbcError::MalformedAbc {
            byte_offset: reader.abs_pos(),
            detail: format!("{} unexpected trailing bytes after ABC method_body table", reader.remaining()),
        });
    }

    Ok(AbcFileSnapshot {
        abc_id,
        tag_slot,
        is_do_abc2,
        flags,
        name,
        minor_version,
        major_version,
        backing_bytes,
        cpool: Arc::new(cpool),
        methods,
        metadata,
        instances,
        classes,
        scripts,
        bodies,
        structure_dirty: false,
        semantic_cache: crate::index::AbcIndexCache::new(),
    })
}

/// Extracts and parses all `DoABC` (Tag 72) and `DoABC2` (Tag 82) blocks from `container`
/// with zero-copy `Arc` sharing of `container.raw.bytes`.
pub fn extract_abcs_from_swf(container: &SwfContainer) -> Result<Vec<AbcFileSnapshot>, AbcError> {
    let mut out = Vec::new();
    let mut next_abc_id: u32 = 0;

    for slot in &container.tags {
        let TagPayload::Parsed(ref typed) = slot.payload else {
            continue;
        };
        match &**typed {
            TypedTag::DoAbc(payload) => {
                let (backing, span) = resolve_payload_backing(payload, &container.raw.bytes);
                let snap = parse_abc_from_backing(
                    AbcId(next_abc_id),
                    slot.slot_id,
                    false,
                    0,
                    String::new(),
                    backing,
                    span,
                )?;
                out.push(snap);
                next_abc_id = next_abc_id.saturating_add(1);
            }
            TypedTag::DoAbc2(tag) => {
                let (backing, span) = resolve_payload_backing(&tag.abc_data, &container.raw.bytes);
                let snap = parse_abc_from_backing(
                    AbcId(next_abc_id),
                    slot.slot_id,
                    true,
                    tag.flags,
                    tag.name.as_str().to_owned(),
                    backing,
                    span,
                )?;
                out.push(snap);
                next_abc_id = next_abc_id.saturating_add(1);
            }
            _ => {}
        }
    }

    Ok(out)
}

fn resolve_payload_backing(payload: &PayloadSlice, raw_bytes: &Arc<[u8]>) -> (Arc<[u8]>, ByteSpan) {
    match payload {
        PayloadSlice::Span(span) => (Arc::clone(raw_bytes), *span),
        PayloadSlice::Owned(buf) => (Arc::clone(buf), ByteSpan::new(0, buf.len() as u32)),
    }
}

/// Serializes `snapshot` into ABC wire bytes.
///
/// - When `opts.compact_pools == false` (default): writes Append-Only CoW constant pools and
///   copies every untouched `MethodBodySlot`'s original bytecode verbatim.
/// - When `opts.compact_pools == true`: performs full Mark-and-Sweep GC on the constant pool,
///   remaps all `u30` pool indices, and relocates all branch / `lookupswitch` / exception offsets.
pub fn emit_abc(
    snapshot: &AbcFileSnapshot,
    opts: &AbcEmitOptions,
) -> Result<(Vec<u8>, AbcEmitStats), AbcError> {
    if opts.compact_pools {
        return emit_abc_compacted(snapshot);
    }

    if snapshot.instances.len() != snapshot.classes.len() {
        return Err(AbcError::MalformedAbc {
            byte_offset: 0,
            detail: format!(
                "instances.len() ({}) != classes.len() ({})",
                snapshot.instances.len(),
                snapshot.classes.len()
            ),
        });
    }

    let mut writer = AbcWriter::with_capacity(snapshot.backing_bytes.len().min(1024 * 1024));
    writer.write_u16(snapshot.minor_version);
    writer.write_u16(snapshot.major_version);
    let has_exc_var_name = snapshot.has_exception_var_name();

    snapshot.cpool.write(&mut writer, false)?;
    write_methods(&mut writer, &snapshot.methods)?;
    write_metadata(&mut writer, &snapshot.metadata)?;
    write_instances_and_classes(&mut writer, &snapshot.instances, &snapshot.classes)?;
    write_scripts(&mut writer, &snapshot.scripts)?;

    let body_count =
        u32::try_from(snapshot.bodies.len()).map_err(|_| AbcError::U30Overflow(u32::MAX))?;
    writer.write_u30(body_count)?;

    let mut stats = AbcEmitStats::default();
    for body in &snapshot.bodies {
        writer.write_u30(body.method_idx)?;
        writer.write_u30(body.max_stack)?;
        writer.write_u30(body.local_count)?;
        writer.write_u30(body.init_scope_depth)?;
        writer.write_u30(body.max_scope_depth)?;

        let code = body.code_bytes(&snapshot.backing_bytes);
        if body.dirty {
            stats.dirty_bodies_emitted += 1;
        } else {
            stats.untouched_bodies_verbatim += 1;
        }
        let code_len = u32::try_from(code.len()).map_err(|_| AbcError::U30Overflow(u32::MAX))?;
        writer.write_u30(code_len)?;
        writer.write_bytes(code);

        write_exceptions(&mut writer, &body.exceptions, has_exc_var_name)?;
        write_traits(&mut writer, &body.traits)?;
    }

    let bytes = writer.into_bytes();
    stats.bytes_written = bytes.len();
    Ok((bytes, stats))
}

/// Writes `snapshot` back into its corresponding `DoABC` / `DoABC2` `TagSlot` in `container`.
///
/// If `!snapshot.has_any_dirty() && !opts.compact_pools`, leaves the SWF `TagSlot` clean so
/// Layer 0 `afdec-swf::emit_swf` stays on its zero-ripple verbatim Fast Path.
pub fn write_abc_to_swf(
    container: &mut SwfContainer,
    snapshot: &AbcFileSnapshot,
    opts: &AbcEmitOptions,
) -> Result<AbcEmitStats, AbcError> {
    let slot = container
        .tags
        .iter_mut()
        .find(|s| s.slot_id == snapshot.tag_slot)
        .ok_or(AbcError::SwfSlotNotFound(snapshot.tag_slot))?;

    let tag_envelope_changed = match &slot.payload {
        TagPayload::Parsed(typed) => match &**typed {
            TypedTag::DoAbc(_) => snapshot.is_do_abc2,
            TypedTag::DoAbc2(tag) => {
                !snapshot.is_do_abc2
                    || tag.flags != snapshot.flags
                    || tag.name.as_str() != snapshot.name
            }
            _ => true,
        },
        TagPayload::Opaque { .. } => true,
    };

    if !snapshot.has_any_dirty() && !tag_envelope_changed && !opts.compact_pools {
        return Ok(AbcEmitStats {
            bytes_written: 0,
            dirty_bodies_emitted: 0,
            untouched_bodies_verbatim: snapshot.bodies.len(),
            pools_compacted: false,
            swf_tag_marked_dirty: false,
        });
    }

    let (abc_bytes, mut stats) = emit_abc(snapshot, opts)?;
    let owned = PayloadSlice::from_owned(abc_bytes);

    match &mut slot.payload {
        TagPayload::Parsed(ref mut typed) => match std::sync::Arc::make_mut(typed) {
            TypedTag::DoAbc(ref mut data) => {
                *data = owned;
            }
            TypedTag::DoAbc2(ref mut tag) => {
                tag.flags = snapshot.flags;
                if tag.name.as_str() != snapshot.name {
                    tag.name = SwfString::from_utf8(&snapshot.name);
                }
                tag.abc_data = owned;
            }
            other => {
                return Err(AbcError::NotAnAbcTag {
                    slot_id: slot.slot_id,
                    code: other.tag_code(),
                });
            }
        },
        TagPayload::Opaque { .. } => {
            return Err(AbcError::NotAnAbcTag {
                slot_id: slot.slot_id,
                code: slot.code,
            });
        }
    }

    if !snapshot.is_do_abc2 && slot.code == afdec_swf::tag_code::DO_ABC2 {
        slot.payload = TagPayload::Parsed(Arc::new(TypedTag::DoAbc(
            match &slot.payload {
                TagPayload::Parsed(t) => match &**t {
                    TypedTag::DoAbc2(d) => d.abc_data.clone(),
                    _ => PayloadSlice::empty_owned(),
                },
                TagPayload::Opaque { .. } => PayloadSlice::empty_owned(),
            },
        )));
        slot.code = afdec_swf::tag_code::DO_ABC;
    } else if snapshot.is_do_abc2 && slot.code == afdec_swf::tag_code::DO_ABC {
        let data = match &slot.payload {
            TagPayload::Parsed(t) => match &**t {
                TypedTag::DoAbc(d) => d.clone(),
                _ => PayloadSlice::empty_owned(),
            },
            TagPayload::Opaque { .. } => PayloadSlice::empty_owned(),
        };
        slot.payload = TagPayload::Parsed(Arc::new(TypedTag::DoAbc2(DoAbc2Tag {
            flags: snapshot.flags,
            name: SwfString::from_utf8(&snapshot.name),
            abc_data: data,
        })));
        slot.code = afdec_swf::tag_code::DO_ABC2;
    }

    slot.dirty = true;
    stats.swf_tag_marked_dirty = true;
    Ok(stats)
}

// ============================================================================
// Reachability Mark-and-Sweep Pool Compaction Mode (`compact_pools: true`)
// ============================================================================

fn emit_abc_compacted(snapshot: &AbcFileSnapshot) -> Result<(Vec<u8>, AbcEmitStats), AbcError> {
    if snapshot.instances.len() != snapshot.classes.len() {
        return Err(AbcError::MalformedAbc {
            byte_offset: 0,
            detail: format!(
                "instances.len() ({}) != classes.len() ({})",
                snapshot.instances.len(),
                snapshot.classes.len()
            ),
        });
    }

    // 1. Decode all method bodies into symbolic RelocCode so instruction operands & branch
    //    offsets can be accurately remapped and relocated.
    let mut reloc_bodies = Vec::with_capacity(snapshot.bodies.len());
    for body in &snapshot.bodies {
        let raw_code = body.code_bytes(&snapshot.backing_bytes);
        let decoded = decode_instructions(raw_code)?;
        let reloc = RelocCode::from_decoded(&decoded, raw_code.len() as u32, &body.exceptions);
        reloc_bodies.push(reloc);
    }

    // 2. Mark all reachable constant pool entries from structural roots + instructions.
    let mut reach = PoolReachability::new(&snapshot.cpool);
    for m in &snapshot.methods {
        reach.mark_multiname(m.return_type);
        for &pt in &m.param_types {
            reach.mark_multiname(pt);
        }
        reach.mark_string(m.name);
        if let Some(ref opts) = m.options {
            for opt in opts {
                reach.mark_constant(opt.val, opt.kind);
            }
        }
        if let Some(ref pnames) = m.param_names {
            for &pn in pnames {
                reach.mark_string(pn);
            }
        }
    }
    for md in &snapshot.metadata {
        reach.mark_string(md.name);
        for item in &md.items {
            reach.mark_string(item.key);
            reach.mark_string(item.value);
        }
    }
    for inst in &snapshot.instances {
        reach.mark_multiname(inst.name);
        reach.mark_multiname(inst.super_name);
        if let Some(pns) = inst.protected_ns {
            reach.mark_namespace(pns);
        }
        for &intf in &inst.interfaces {
            reach.mark_multiname(intf);
        }
        mark_traits_reach(&inst.traits, &mut reach);
    }
    for cls in &snapshot.classes {
        mark_traits_reach(&cls.traits, &mut reach);
    }
    for sc in &snapshot.scripts {
        mark_traits_reach(&sc.traits, &mut reach);
    }
    for (body, reloc) in snapshot.bodies.iter().zip(reloc_bodies.iter()) {
        for exc in &body.exceptions {
            reach.mark_multiname(exc.exc_type);
            reach.mark_multiname(exc.var_name);
        }
        mark_traits_reach(&body.traits, &mut reach);
        for ins in &reloc.instrs {
            ins.mark_pool_refs(&mut reach);
        }
    }
    reach.close_transitive(&snapshot.cpool);

    // 3. Compact constant pool and obtain 7 index remapping tables.
    let (compacted_pool, remap) = snapshot.cpool.compact(&reach)?;

    // 4. Rewrite structural tables with remapped indices.
    let methods: Vec<Arc<MethodInfo>> = snapshot
        .methods
        .iter()
        .map(|m| {
            Arc::new(MethodInfo {
                param_types: m
                    .param_types
                    .iter()
                    .map(|&pt| remap.remap_multiname(pt))
                    .collect(),
                return_type: remap.remap_multiname(m.return_type),
                name: remap.remap_string(m.name),
                flags: m.flags,
                options: m.options.as_ref().map(|opts| {
                    opts.iter()
                        .map(|o| OptionDetail {
                            val: remap.remap_constant(o.val, o.kind),
                            kind: o.kind,
                        })
                        .collect()
                }),
                param_names: m
                    .param_names
                    .as_ref()
                    .map(|pns| pns.iter().map(|&pn| remap.remap_string(pn)).collect()),
            })
        })
        .collect();

    let metadata: Vec<Arc<MetadataInfo>> = snapshot
        .metadata
        .iter()
        .map(|md| {
            Arc::new(MetadataInfo {
                name: remap.remap_string(md.name),
                items: md
                    .items
                    .iter()
                    .map(|it| MetadataItem {
                        key: remap.remap_string(it.key),
                        value: remap.remap_string(it.value),
                    })
                    .collect(),
            })
        })
        .collect();

    let instances: Vec<Arc<InstanceInfo>> = snapshot
        .instances
        .iter()
        .map(|inst| {
            Arc::new(InstanceInfo {
                name: remap.remap_multiname(inst.name),
                super_name: remap.remap_multiname(inst.super_name),
                flags: inst.flags,
                protected_ns: inst.protected_ns.map(|ns| remap.remap_namespace(ns)),
                interfaces: inst
                    .interfaces
                    .iter()
                    .map(|&i| remap.remap_multiname(i))
                    .collect(),
                iinit: inst.iinit,
                traits: remap_traits(&inst.traits, &remap),
            })
        })
        .collect();

    let classes: Vec<Arc<ClassInfo>> = snapshot
        .classes
        .iter()
        .map(|c| {
            Arc::new(ClassInfo {
                cinit: c.cinit,
                traits: remap_traits(&c.traits, &remap),
            })
        })
        .collect();

    let scripts: Vec<Arc<ScriptInfo>> = snapshot
        .scripts
        .iter()
        .map(|s| {
            Arc::new(ScriptInfo {
                init: s.init,
                traits: remap_traits(&s.traits, &remap),
            })
        })
        .collect();

    // 5. Serialize compacted ABC with relocated method bodies.
    let mut writer = AbcWriter::new();
    writer.write_u16(snapshot.minor_version);
    writer.write_u16(snapshot.major_version);
    let has_exc_var_name = snapshot.has_exception_var_name();

    compacted_pool.write(&mut writer, true)?;
    write_methods(&mut writer, &methods)?;
    write_metadata(&mut writer, &metadata)?;
    write_instances_and_classes(&mut writer, &instances, &classes)?;
    write_scripts(&mut writer, &scripts)?;

    let body_count =
        u32::try_from(snapshot.bodies.len()).map_err(|_| AbcError::U30Overflow(u32::MAX))?;
    writer.write_u30(body_count)?;

    for (body, mut reloc) in snapshot.bodies.iter().zip(reloc_bodies) {
        for ins in &mut reloc.instrs {
            ins.remap_pool_refs(&remap);
        }
        for exc in &mut reloc.exceptions {
            exc.exc_type = remap.remap_multiname(exc.exc_type);
            exc.var_name = remap.remap_multiname(exc.var_name);
        }
        let (new_code, new_excs) = reloc.encode()?;
        let new_traits = remap_traits(&body.traits, &remap);

        writer.write_u30(body.method_idx)?;
        writer.write_u30(body.max_stack)?;
        writer.write_u30(body.local_count)?;
        writer.write_u30(body.init_scope_depth)?;
        writer.write_u30(body.max_scope_depth)?;
        let code_len =
            u32::try_from(new_code.len()).map_err(|_| AbcError::U30Overflow(u32::MAX))?;
        writer.write_u30(code_len)?;
        writer.write_bytes(&new_code);
        write_exceptions(&mut writer, &new_excs, has_exc_var_name)?;
        write_traits(&mut writer, &new_traits)?;
    }

    let bytes = writer.into_bytes();
    let stats = AbcEmitStats {
        bytes_written: bytes.len(),
        dirty_bodies_emitted: snapshot.bodies.len(),
        untouched_bodies_verbatim: 0,
        pools_compacted: true,
        swf_tag_marked_dirty: false,
    };
    Ok((bytes, stats))
}

// ============================================================================
// Internal Structural Read / Write / Validation Helpers
// ============================================================================

#[inline]
fn check_pool_bound(pool: &'static str, index: u32, len: u32) -> Result<(), AbcError> {
    if index > len {
        return Err(AbcError::PoolIndexOutOfBounds { pool, index, len });
    }
    Ok(())
}

#[inline]
fn check_entity_bound(entity: &'static str, index: u32, len: u32) -> Result<(), AbcError> {
    if index >= len {
        return Err(AbcError::EntityIndexOutOfBounds { entity, index, len });
    }
    Ok(())
}

fn check_constant_bound(cpool: &ConstantPool, val: u32, kind: ConstantKind) -> Result<(), AbcError> {
    match kind {
        ConstantKind::Int => check_pool_bound("ints", val, cpool.int_len()),
        ConstantKind::Uint => check_pool_bound("uints", val, cpool.uint_len()),
        ConstantKind::Double => check_pool_bound("doubles", val, cpool.double_len()),
        ConstantKind::Utf8 => check_pool_bound("strings", val, cpool.string_len()),
        ConstantKind::Namespace
        | ConstantKind::PackageNamespace
        | ConstantKind::PackageInternalNs
        | ConstantKind::ProtectedNamespace
        | ConstantKind::ExplicitNamespace
        | ConstantKind::StaticProtectedNs
        | ConstantKind::PrivateNs => check_pool_bound("namespaces", val, cpool.namespace_len()),
        ConstantKind::Undefined
        | ConstantKind::Float
        | ConstantKind::False
        | ConstantKind::True
        | ConstantKind::Null => Ok(()),
    }
}

fn parse_traits(
    reader: &mut AbcReader<'_>,
    cpool: &ConstantPool,
    method_count: u32,
    metadata_count: u32,
    class_count: u32,
) -> Result<Vec<TraitInfo>, AbcError> {
    let trait_count = reader.read_u30()? as usize;
    let mut traits = Vec::with_capacity(trait_count.min(4096));
    for _ in 0..trait_count {
        let name = reader.read_u30()?;
        check_pool_bound("multinames", name, cpool.multiname_len())?;
        let kind_off = reader.abs_pos();
        let kind_and_attr = reader.read_u8()?;
        let kind_nibble = kind_and_attr & 0x0F;
        let attr = TraitAttr(kind_and_attr >> 4);

        let data = match kind_nibble {
            0 | 6 => {
                let slot_id = reader.read_u30()?;
                let type_name = reader.read_u30()?;
                check_pool_bound("multinames", type_name, cpool.multiname_len())?;
                let vindex = reader.read_u30()?;
                let vkind = if vindex != 0 {
                    let vk_off = reader.abs_pos();
                    let k = ConstantKind::from_u8(reader.read_u8()?, vk_off)?;
                    check_constant_bound(cpool, vindex, k)?;
                    Some(k)
                } else {
                    None
                };
                if kind_nibble == 0 {
                    TraitData::Slot {
                        slot_id,
                        type_name,
                        vindex,
                        vkind,
                    }
                } else {
                    TraitData::Const {
                        slot_id,
                        type_name,
                        vindex,
                        vkind,
                    }
                }
            }
            1..=3 => {
                let disp_id = reader.read_u30()?;
                let method = reader.read_u30()?;
                check_entity_bound("methods", method, method_count)?;
                match kind_nibble {
                    1 => TraitData::Method { disp_id, method },
                    2 => TraitData::Getter { disp_id, method },
                    _ => TraitData::Setter { disp_id, method },
                }
            }
            4 => {
                let slot_id = reader.read_u30()?;
                let class_idx = reader.read_u30()?;
                check_entity_bound("classes", class_idx, class_count)?;
                TraitData::Class { slot_id, class_idx }
            }
            5 => {
                let slot_id = reader.read_u30()?;
                let function = reader.read_u30()?;
                check_entity_bound("methods", function, method_count)?;
                TraitData::Function { slot_id, function }
            }
            other => {
                return Err(AbcError::InvalidTraitKind {
                    byte_offset: kind_off,
                    kind: other,
                });
            }
        };

        let metadata = if attr.contains(TraitAttr::METADATA) {
            let md_count = reader.read_u30()? as usize;
            let mut mds = Vec::with_capacity(md_count.min(256));
            for _ in 0..md_count {
                let md_idx = reader.read_u30()?;
                check_entity_bound("metadata", md_idx, metadata_count)?;
                mds.push(md_idx);
            }
            Some(mds)
        } else {
            None
        };

        traits.push(TraitInfo {
            name,
            attr,
            data,
            metadata,
        });
    }
    Ok(traits)
}

fn write_methods(writer: &mut AbcWriter, methods: &[Arc<MethodInfo>]) -> Result<(), AbcError> {
    let count = u32::try_from(methods.len()).map_err(|_| AbcError::U30Overflow(u32::MAX))?;
    writer.write_u30(count)?;
    for m in methods {
        let pcount =
            u32::try_from(m.param_types.len()).map_err(|_| AbcError::U30Overflow(u32::MAX))?;
        writer.write_u30(pcount)?;
        writer.write_u30(m.return_type)?;
        for &pt in &m.param_types {
            writer.write_u30(pt)?;
        }
        writer.write_u30(m.name)?;
        let mut flags = m.flags;
        if m.options.is_some() {
            flags.insert(MethodFlags::HAS_OPTIONAL);
        } else {
            flags.remove(MethodFlags::HAS_OPTIONAL);
        }
        if m.param_names.is_some() {
            flags.insert(MethodFlags::HAS_PARAM_NAMES);
        } else {
            flags.remove(MethodFlags::HAS_PARAM_NAMES);
        }
        writer.write_u8(flags.0);
        if let Some(ref opts) = m.options {
            let ocount = u32::try_from(opts.len()).map_err(|_| AbcError::U30Overflow(u32::MAX))?;
            writer.write_u30(ocount)?;
            for opt in opts {
                writer.write_u30(opt.val)?;
                writer.write_u8(opt.kind.to_u8());
            }
        }
        if let Some(ref pnames) = m.param_names {
            if pnames.len() != m.param_types.len() {
                return Err(AbcError::MalformedAbc {
                    byte_offset: writer.len() as u32,
                    detail: format!(
                        "MethodInfo param_names.len() ({}) != param_types.len() ({})",
                        pnames.len(),
                        m.param_types.len()
                    ),
                });
            }
            for &pn in pnames {
                writer.write_u30(pn)?;
            }
        }
    }
    Ok(())
}

fn write_metadata(writer: &mut AbcWriter, metadata: &[Arc<MetadataInfo>]) -> Result<(), AbcError> {
    let count = u32::try_from(metadata.len()).map_err(|_| AbcError::U30Overflow(u32::MAX))?;
    writer.write_u30(count)?;
    for md in metadata {
        writer.write_u30(md.name)?;
        let icount = u32::try_from(md.items.len()).map_err(|_| AbcError::U30Overflow(u32::MAX))?;
        writer.write_u30(icount)?;
        // Planar layout per avmplus/Tamarin errata: all keys first, then all values.
        for item in &md.items {
            writer.write_u30(item.key)?;
        }
        for item in &md.items {
            writer.write_u30(item.value)?;
        }
    }
    Ok(())
}

fn write_traits(writer: &mut AbcWriter, traits: &[TraitInfo]) -> Result<(), AbcError> {
    let count = u32::try_from(traits.len()).map_err(|_| AbcError::U30Overflow(u32::MAX))?;
    writer.write_u30(count)?;
    for tr in traits {
        writer.write_u30(tr.name)?;
        let mut attr = tr.attr;
        if tr.metadata.is_some() {
            attr.insert(TraitAttr::METADATA);
        } else {
            attr.remove(TraitAttr::METADATA);
        }
        writer.write_u8((attr.0 << 4) | (tr.data.kind_nibble() & 0x0F));
        match &tr.data {
            TraitData::Slot {
                slot_id,
                type_name,
                vindex,
                vkind,
            }
            | TraitData::Const {
                slot_id,
                type_name,
                vindex,
                vkind,
            } => {
                writer.write_u30(*slot_id)?;
                writer.write_u30(*type_name)?;
                writer.write_u30(*vindex)?;
                if *vindex != 0 {
                    let k = vkind.ok_or_else(|| AbcError::MalformedAbc {
                        byte_offset: writer.len() as u32,
                        detail: "Slot/Const trait with non-zero vindex missing vkind".to_owned(),
                    })?;
                    writer.write_u8(k.to_u8());
                }
            }
            TraitData::Method { disp_id, method }
            | TraitData::Getter { disp_id, method }
            | TraitData::Setter { disp_id, method } => {
                writer.write_u30(*disp_id)?;
                writer.write_u30(*method)?;
            }
            TraitData::Class { slot_id, class_idx } => {
                writer.write_u30(*slot_id)?;
                writer.write_u30(*class_idx)?;
            }
            TraitData::Function { slot_id, function } => {
                writer.write_u30(*slot_id)?;
                writer.write_u30(*function)?;
            }
        }
        if let Some(ref mds) = tr.metadata {
            let mcount = u32::try_from(mds.len()).map_err(|_| AbcError::U30Overflow(u32::MAX))?;
            writer.write_u30(mcount)?;
            for &md_idx in mds {
                writer.write_u30(md_idx)?;
            }
        }
    }
    Ok(())
}

fn write_instances_and_classes(
    writer: &mut AbcWriter,
    instances: &[Arc<InstanceInfo>],
    classes: &[Arc<ClassInfo>],
) -> Result<(), AbcError> {
    let count = u32::try_from(instances.len()).map_err(|_| AbcError::U30Overflow(u32::MAX))?;
    writer.write_u30(count)?;
    for inst in instances {
        writer.write_u30(inst.name)?;
        writer.write_u30(inst.super_name)?;
        let mut flags = inst.flags;
        if inst.protected_ns.is_some() {
            flags.insert(InstanceFlags::CLASS_PROTECTED_NS);
        } else {
            flags.remove(InstanceFlags::CLASS_PROTECTED_NS);
        }
        writer.write_u8(flags.0);
        if let Some(pns) = inst.protected_ns {
            writer.write_u30(pns)?;
        }
        let icount =
            u32::try_from(inst.interfaces.len()).map_err(|_| AbcError::U30Overflow(u32::MAX))?;
        writer.write_u30(icount)?;
        for &intf in &inst.interfaces {
            writer.write_u30(intf)?;
        }
        writer.write_u30(inst.iinit)?;
        write_traits(writer, &inst.traits)?;
    }
    for cls in classes {
        writer.write_u30(cls.cinit)?;
        write_traits(writer, &cls.traits)?;
    }
    Ok(())
}

fn write_scripts(writer: &mut AbcWriter, scripts: &[Arc<ScriptInfo>]) -> Result<(), AbcError> {
    let count = u32::try_from(scripts.len()).map_err(|_| AbcError::U30Overflow(u32::MAX))?;
    writer.write_u30(count)?;
    for sc in scripts {
        writer.write_u30(sc.init)?;
        write_traits(writer, &sc.traits)?;
    }
    Ok(())
}

fn write_exceptions(
    writer: &mut AbcWriter,
    exceptions: &[ExceptionInfo],
    has_var_name: bool,
) -> Result<(), AbcError> {
    let count = u32::try_from(exceptions.len()).map_err(|_| AbcError::U30Overflow(u32::MAX))?;
    writer.write_u30(count)?;
    for exc in exceptions {
        writer.write_u30(exc.from)?;
        writer.write_u30(exc.to)?;
        writer.write_u30(exc.target)?;
        writer.write_u30(exc.exc_type)?;
        if has_var_name {
            writer.write_u30(exc.var_name)?;
        }
    }
    Ok(())
}

fn mark_traits_reach(traits: &[TraitInfo], reach: &mut PoolReachability) {
    for tr in traits {
        reach.mark_multiname(tr.name);
        match &tr.data {
            TraitData::Slot {
                type_name,
                vindex,
                vkind,
                ..
            }
            | TraitData::Const {
                type_name,
                vindex,
                vkind,
                ..
            } => {
                reach.mark_multiname(*type_name);
                if *vindex != 0 {
                    if let Some(k) = *vkind {
                        reach.mark_constant(*vindex, k);
                    }
                }
            }
            TraitData::Method { .. }
            | TraitData::Getter { .. }
            | TraitData::Setter { .. }
            | TraitData::Class { .. }
            | TraitData::Function { .. } => {}
        }
    }
}

fn remap_traits(traits: &[TraitInfo], remap: &PoolRemap) -> Vec<TraitInfo> {
    traits
        .iter()
        .map(|tr| {
            let data = match &tr.data {
                TraitData::Slot {
                    slot_id,
                    type_name,
                    vindex,
                    vkind,
                } => TraitData::Slot {
                    slot_id: *slot_id,
                    type_name: remap.remap_multiname(*type_name),
                    vindex: if *vindex != 0 {
                        vkind.map_or(*vindex, |k| remap.remap_constant(*vindex, k))
                    } else {
                        0
                    },
                    vkind: *vkind,
                },
                TraitData::Const {
                    slot_id,
                    type_name,
                    vindex,
                    vkind,
                } => TraitData::Const {
                    slot_id: *slot_id,
                    type_name: remap.remap_multiname(*type_name),
                    vindex: if *vindex != 0 {
                        vkind.map_or(*vindex, |k| remap.remap_constant(*vindex, k))
                    } else {
                        0
                    },
                    vkind: *vkind,
                },
                other => other.clone(),
            };
            TraitInfo {
                name: remap.remap_multiname(tr.name),
                attr: tr.attr,
                data,
                metadata: tr.metadata.clone(),
            }
        })
        .collect()
}
