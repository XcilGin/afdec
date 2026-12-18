//! Fingerprint just the constant-pool entries used by an AS3 entity. Sibling
//! revisions can append different literals at the same index. Hashing the
//! whole pool would instead invalidate every unrelated method in the ABC.

use afdec_avm2::op::{scan_bytecode_references, BytecodeReference};
use afdec_avm2::{AbcFileSnapshot, ConstantKind, ConstantPool, MultinameInfo};
use blake3::Hasher;
use rustc_hash::FxHashSet;
use smallvec::SmallVec;

fn string(h: &mut Hasher, pool: &ConstantPool, id: u32) {
    if let Ok(Some(value)) = pool.get_string(id) {
        h.update(&(value.byte_len() as u64).to_le_bytes());
        h.update(value.raw_bytes());
    }
}

fn namespace(h: &mut Hasher, pool: &ConstantPool, id: u32) {
    h.update(&id.to_le_bytes());
    if let Ok(Some(ns)) = pool.get_namespace(id) {
        h.update(&[ns.kind as u8]);
        string(h, pool, ns.name);
    }
}

pub(super) fn constant(h: &mut Hasher, pool: &ConstantPool, kind: ConstantKind, id: u32) {
    use ConstantKind::*;
    h.update(&[kind as u8]);
    h.update(&id.to_le_bytes());
    match kind {
        Int => {
            if let Ok(value) = pool.get_int(id) {
                h.update(&value.to_le_bytes());
            }
        }
        Uint => {
            if let Ok(value) = pool.get_uint(id) {
                h.update(&value.to_le_bytes());
            }
        }
        Double => {
            if let Ok(bits) = pool.get_double_bits(id) {
                h.update(&bits.to_le_bytes());
            }
        }
        Utf8 => string(h, pool, id),
        PrivateNs | Namespace | PackageNamespace | PackageInternalNs | ProtectedNamespace
        | ExplicitNamespace | StaticProtectedNs => namespace(h, pool, id),
        Undefined | False | True | Null | Float => {}
    }
}

pub(super) fn multiname(h: &mut Hasher, pool: &ConstantPool, id: u32) {
    use MultinameInfo::*;
    let mut pending = SmallVec::<[u32; 4]>::new();
    let mut expanded = FxHashSet::default();
    pending.push(id);
    while let Some(idx) = pending.pop() {
        h.update(&idx.to_le_bytes());
        let Ok(Some(mn)) = pool.get_multiname(idx) else {
            continue;
        };
        h.update(&[mn.kind_byte()]);
        match mn {
            QName { ns, name } | QNameA { ns, name } => {
                namespace(h, pool, *ns);
                string(h, pool, *name);
            }
            RTQName { name } | RTQNameA { name } => string(h, pool, *name),
            Multiname { ns_set, .. }
            | MultinameA { ns_set, .. }
            | MultinameL { ns_set }
            | MultinameLA { ns_set } => {
                if let Multiname { name, .. } | MultinameA { name, .. } = mn {
                    string(h, pool, *name);
                }
                if let Ok(Some(set)) = pool.get_ns_set(*ns_set) {
                    h.update(&(set.as_slice().len() as u64).to_le_bytes());
                    for &ns in set.as_slice() {
                        namespace(h, pool, ns);
                    }
                }
            }
            TypeName { qname, params } if expanded.insert(idx) => {
                h.update(&(params.len() as u64).to_le_bytes());
                pending.extend_from_slice(params);
                pending.push(*qname);
            }
            TypeName { .. } | RTQNameL | RTQNameLA => {}
        }
    }
}

pub(super) fn method(abc: &AbcFileSnapshot, method_idx: u32) -> String {
    let mut h = Hasher::new();
    h.update(b"afdec.as3.method.v2:");
    let pool = &abc.cpool;
    let mut pending = SmallVec::<[u32; 4]>::new();
    let mut visited = FxHashSet::default();
    pending.push(method_idx);
    while let Some(idx) = pending.pop() {
        if let Some(m) = abc.methods.get(idx as usize) {
            multiname(&mut h, pool, m.return_type);
            h.update(&[m.flags.0]);
            h.update(&(m.param_types.len() as u64).to_le_bytes());
            for &ty in &m.param_types {
                multiname(&mut h, pool, ty);
            }
            if let Some(options) = &m.options {
                h.update(&(options.len() as u64).to_le_bytes());
                for opt in options {
                    constant(&mut h, pool, opt.kind, opt.val);
                }
            }
            if let Some(names) = &m.param_names {
                for &id in names {
                    string(&mut h, pool, id);
                }
            }
        }
        let Some((_, body)) = abc.body_for_method(idx) else {
            continue;
        };
        h.update(&body.max_stack.to_le_bytes());
        h.update(&body.local_count.to_le_bytes());
        h.update(&body.init_scope_depth.to_le_bytes());
        h.update(&body.max_scope_depth.to_le_bytes());
        let code = body.code_bytes(&abc.backing_bytes);
        h.update(&(code.len() as u64).to_le_bytes());
        h.update(code);
        // Raw and partially decoded bodies still contribute their entire byte stream.
        let scan = scan_bytecode_references(code, |reference| match reference {
            BytecodeReference::Constant(kind, id) => constant(&mut h, pool, kind, id),
            BytecodeReference::Multiname(_, id) => multiname(&mut h, pool, id),
            BytecodeReference::Closure(child) => {
                if child != method_idx && visited.insert(child) {
                    pending.push(child);
                }
            }
        });
        h.update(&[u8::from(scan.is_ok())]);
        h.update(&(body.exceptions.len() as u64).to_le_bytes());
        for exc in &body.exceptions {
            h.update(&exc.from.to_le_bytes());
            h.update(&exc.to.to_le_bytes());
            h.update(&exc.target.to_le_bytes());
            multiname(&mut h, pool, exc.exc_type);
            multiname(&mut h, pool, exc.var_name);
        }
    }
    h.finalize().to_hex().to_string()
}
