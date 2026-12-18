//! CFG reachability, RPO, Cooper-Harvey-Kennedy Dominator & Post-Dominator Trees,
//! Natural Loop Forest, and Minimal Single-Entry Single-Exit (SESE) Irreducible / Malformed
//! Exception Region Isolator.
//!
//! Strictly uses Dominator-based back-edge and SCC analysis (never physical bytecode offset
//! comparisons) so Adobe ASC's backward-offset `while` and `lookupswitch` layouts are
//! classified with 100% accuracy.

use crate::cfg::{Avm2Cfg, BasicBlockId, BranchEdgeTarget, Terminator};
use crate::types::ExceptionInfo;
use rustc_hash::{FxHashMap, FxHashSet};
use std::collections::VecDeque;

/// Natural loop discovered by Dominator back-edges `u -> header` where `dominates(header, u)`.
#[derive(Debug, Clone)]
pub struct NaturalLoop {
    pub header: BasicBlockId,
    /// All blocks belonging to this loop (including `header`).
    pub body: FxHashSet<BasicBlockId>,
    /// Blocks inside `body` that have a back-edge targeting `header`.
    pub latches: Vec<BasicBlockId>,
    /// Blocks outside `body` targeted by normal edges from inside `body`.
    pub exits: Vec<BasicBlockId>,
}

/// Minimal Single-Entry, At-Most-Single-Normal-Exit region isolated into `raw_bytecode`.
#[derive(Debug, Clone)]
pub struct IsolatedRawRegion {
    /// Unique entry block dominating all blocks in `blocks`.
    pub entry: BasicBlockId,
    /// Ordered set of blocks belonging to the isolated region (RPO-sorted).
    pub blocks: Vec<BasicBlockId>,
    pub block_set: FxHashSet<BasicBlockId>,
    /// Unique normal continuation block immediately after this region (if any).
    pub exit: Option<BasicBlockId>,
    /// `true` if any block inside `blocks` jumps back to `entry`; if `false`, straight-line
    /// statements at the beginning of `entry` before its terminator may remain high-level AS3.
    pub entry_has_internal_pred: bool,
}

/// Complete CFG structural analysis consumed by stack lifting and control-flow structuring.
#[derive(Debug, Clone)]
pub struct CfgAnalysis {
    pub num_blocks: usize,
    pub reachable: Vec<bool>,
    /// Normal (non-exception) successors per block.
    pub normal_succs: Vec<Vec<BasicBlockId>>,
    /// Normal (non-exception) predecessors per block (from reachable blocks only).
    pub normal_preds: Vec<Vec<BasicBlockId>>,
    /// All successors (normal + reachable exception handler targets).
    pub all_succs: Vec<Vec<BasicBlockId>>,
    /// All predecessors (normal + exception edges from reachable blocks).
    pub all_preds: Vec<Vec<BasicBlockId>>,
    /// Reverse Post-Order over reachable blocks.
    pub rpo: Vec<BasicBlockId>,
    /// Block index -> position in `rpo` (`u32::MAX` if unreachable).
    pub rpo_idx: Vec<u32>,
    /// Immediate dominator per block (`None` for entry block 0 or unreachable blocks).
    pub idom: Vec<Option<BasicBlockId>>,
    pub dom_children: Vec<Vec<BasicBlockId>>,
    dom_in: Vec<u32>,
    dom_out: Vec<u32>,
    /// Immediate post-dominator per block (`None` means virtual `EXIT` or unreachable).
    pub ipdom: Vec<Option<BasicBlockId>>,
    /// Natural loops keyed by loop header block ID.
    pub natural_loops: FxHashMap<BasicBlockId, NaturalLoop>,
    /// Isolated irreducible / malformed-exception regions keyed by their unique entry block.
    pub isolated_regions: FxHashMap<BasicBlockId, IsolatedRawRegion>,
    /// Every block belonging to any isolated region -> its region's entry block.
    pub block_to_isolated_entry: FxHashMap<BasicBlockId, BasicBlockId>,
    /// Catch target blocks (each valid `ExceptionInfo.target`).
    pub catch_targets: FxHashSet<BasicBlockId>,
}

impl CfgAnalysis {
    /// Analyzes `cfg` and `exceptions` to produce dominators, post-dominators, natural loops,
    /// and minimal SESE isolated regions for any irreducible cycles or malformed exception bounds.
    pub fn analyze(cfg: &Avm2Cfg, exceptions: &[ExceptionInfo]) -> Self {
        let n = cfg.blocks.len();
        if n == 0 {
            return Self::empty();
        }

        let mut normal_succs: Vec<Vec<BasicBlockId>> = vec![Vec::new(); n];
        let mut all_succs: Vec<Vec<BasicBlockId>> = vec![Vec::new(); n];
        let mut catch_targets: FxHashSet<BasicBlockId> = FxHashSet::default();

        for (i, blk) in cfg.blocks.iter().enumerate() {
            let mut push_normal = |t: BranchEdgeTarget| {
                if let BranchEdgeTarget::Block(bid) = t {
                    if !normal_succs[i].contains(&bid) {
                        normal_succs[i].push(bid);
                    }
                    if !all_succs[i].contains(&bid) {
                        all_succs[i].push(bid);
                    }
                }
            };
            match &blk.terminator {
                Terminator::Fallthrough(t) | Terminator::Jump(t) => push_normal(*t),
                Terminator::CondBranch { taken, fallthrough } => {
                    // Visit fallthrough before taken so RPO keeps linear code natural
                    push_normal(*fallthrough);
                    push_normal(*taken);
                }
                Terminator::LookupSwitch {
                    default_target,
                    case_targets,
                } => {
                    for &ct in case_targets {
                        push_normal(ct);
                    }
                    push_normal(*default_target);
                }
                Terminator::ReturnVoid | Terminator::ReturnValue | Terminator::Throw => {}
            }

            // Exception edges from blocks containing at least one potentially-throwing instruction
            let has_throwing = cfg.block_instrs(blk).iter().any(|ins| ins.op.can_throw());
            if has_throwing {
                for &exc_idx in &blk.active_exceptions {
                    if let Some(BranchEdgeTarget::Block(tgt)) =
                        cfg.exception_targets.get(exc_idx as usize)
                    {
                        catch_targets.insert(*tgt);
                        if !all_succs[i].contains(tgt) {
                            all_succs[i].push(*tgt);
                        }
                    }
                }
            }
        }

        // 1. Iterative DFS over `all_succs` from entry block 0 to compute reachability, RPO,
        //    and DFS intervals `[dfs_in, dfs_out]`.
        let mut reachable = vec![false; n];
        let mut dfs_in = vec![0u32; n];
        let mut dfs_out = vec![0u32; n];
        let mut postorder: Vec<BasicBlockId> = Vec::with_capacity(n);
        {
            let mut timer = 0u32;
            let mut stack: Vec<(usize, usize)> = Vec::with_capacity(n);
            reachable[0] = true;
            timer += 1;
            dfs_in[0] = timer;
            stack.push((0, 0));

            while let Some((u, next_idx)) = stack.last_mut() {
                let u_val = *u;
                if *next_idx < all_succs[u_val].len() {
                    let v = all_succs[u_val][*next_idx].0 as usize;
                    *next_idx += 1;
                    if !reachable[v] {
                        reachable[v] = true;
                        timer += 1;
                        dfs_in[v] = timer;
                        stack.push((v, 0));
                    }
                } else {
                    timer += 1;
                    dfs_out[u_val] = timer;
                    postorder.push(BasicBlockId(u_val as u32));
                    stack.pop();
                }
            }
        }

        let mut rpo = postorder;
        rpo.reverse();
        let mut rpo_idx = vec![u32::MAX; n];
        for (pos, &bid) in rpo.iter().enumerate() {
            rpo_idx[bid.0 as usize] = pos as u32;
        }

        // Build predecessor lists restricted to reachable blocks
        let mut normal_preds: Vec<Vec<BasicBlockId>> = vec![Vec::new(); n];
        let mut all_preds: Vec<Vec<BasicBlockId>> = vec![Vec::new(); n];
        for &u_bid in &rpo {
            let u = u_bid.0 as usize;
            for &v_bid in &normal_succs[u] {
                let v = v_bid.0 as usize;
                if reachable[v] && !normal_preds[v].contains(&u_bid) {
                    normal_preds[v].push(u_bid);
                }
            }
            for &v_bid in &all_succs[u] {
                let v = v_bid.0 as usize;
                if reachable[v] && !all_preds[v].contains(&u_bid) {
                    all_preds[v].push(u_bid);
                }
            }
        }

        // 2. Cooper-Harvey-Kennedy iterative Dominator Tree
        let idom = compute_dominators(n, &rpo, &rpo_idx, &all_preds);
        let mut dom_children: Vec<Vec<BasicBlockId>> = vec![Vec::new(); n];
        for &bid in rpo.iter().skip(1) {
            if let Some(p) = idom[bid.0 as usize] {
                dom_children[p.0 as usize].push(bid);
            }
        }
        let (dom_in, dom_out) = compute_dom_euler(n, &dom_children);

        // 3. Post-Dominator Tree on normal CFG (with virtual EXIT node = n)
        let ipdom = compute_post_dominators(n, &rpo, &normal_succs, &normal_preds);

        let mut analysis = Self {
            num_blocks: n,
            reachable,
            normal_succs,
            normal_preds,
            all_succs,
            all_preds,
            rpo,
            rpo_idx,
            idom,
            dom_children,
            dom_in,
            dom_out,
            ipdom,
            natural_loops: FxHashMap::default(),
            isolated_regions: FxHashMap::default(),
            block_to_isolated_entry: FxHashMap::default(),
            catch_targets,
        };

        // 4. Detect irreducible multi-entry cycles + malformed exception regions
        let mut irreducible_seeds: Vec<FxHashSet<BasicBlockId>> = Vec::new();

        // 4a. Normal-edge DFS retreating edges that do NOT satisfy dominates(v, u)
        {
            let mut n_vis = vec![0u8; n]; // 0=unvisited, 1=on-stack, 2=done
            let mut stack: Vec<(usize, usize)> = Vec::new();
            for &start_bid in &analysis.rpo {
                let s = start_bid.0 as usize;
                if n_vis[s] != 0 {
                    continue;
                }
                n_vis[s] = 1;
                stack.push((s, 0));
                while let Some((u, idx)) = stack.last_mut() {
                    let u_val = *u;
                    if *idx < analysis.normal_succs[u_val].len() {
                        let v_bid = analysis.normal_succs[u_val][*idx];
                        let v = v_bid.0 as usize;
                        *idx += 1;
                        if !analysis.reachable[v] {
                            continue;
                        }
                        if n_vis[v] == 0 {
                            n_vis[v] = 1;
                            stack.push((v, 0));
                        } else if n_vis[v] == 1 {
                            // Retreating edge u_val -> v_bid
                            let u_bid = BasicBlockId(u_val as u32);
                            if !analysis.dominates(v_bid, u_bid) {
                                // Collect nodes on DFS stack from v down to u
                                let mut seed = FxHashSet::default();
                                if let Some(pos) = stack.iter().position(|&(node, _)| node == v) {
                                    for &(node, _) in &stack[pos..] {
                                        seed.insert(BasicBlockId(node as u32));
                                    }
                                } else {
                                    seed.insert(u_bid);
                                    seed.insert(v_bid);
                                }
                                irreducible_seeds.push(seed);
                            }
                        }
                    } else {
                        n_vis[u_val] = 2;
                        stack.pop();
                    }
                }
            }
        }

        // 4b. Tarjan SCC analysis on normal CFG: any SCC with >= 2 distinct entry nodes
        //     from outside the SCC (or a cycle where natural-loop backward BFS escapes domination)
        let sccs = tarjan_sccs(n, &analysis.rpo, &analysis.normal_succs, &analysis.reachable);
        for scc in &sccs {
            let is_cycle = scc.len() >= 2
                || (scc.len() == 1
                    && analysis.normal_succs[scc[0].0 as usize].contains(&scc[0]));
            if !is_cycle {
                continue;
            }
            let scc_set: FxHashSet<BasicBlockId> = scc.iter().copied().collect();
            let mut entries: Vec<BasicBlockId> = Vec::new();
            for &b in scc {
                let is_entry = b == BasicBlockId(0)
                    || analysis.normal_preds[b.0 as usize]
                        .iter()
                        .any(|p| !scc_set.contains(p))
                    || analysis.catch_targets.contains(&b);
                if is_entry {
                    entries.push(b);
                }
            }
            if entries.len() != 1
                || !scc.iter().all(|&b| analysis.dominates(entries[0], b))
            {
                irreducible_seeds.push(scc_set);
            }
        }

        // 4c. Check for overlapping or mid-try-entry malformed exception regions
        let exc_seeds = detect_malformed_exceptions(cfg, exceptions, &analysis);
        irreducible_seeds.extend(exc_seeds);

        // 4d. Check natural back-edges whose backward BFS escapes header domination
        let mut back_edges_by_header: FxHashMap<BasicBlockId, Vec<BasicBlockId>> =
            FxHashMap::default();
        for &u_bid in &analysis.rpo {
            for &v_bid in &analysis.normal_succs[u_bid.0 as usize] {
                if analysis.reachable[v_bid.0 as usize] && analysis.dominates(v_bid, u_bid) {
                    back_edges_by_header.entry(v_bid).or_default().push(u_bid);
                }
            }
        }
        for (&header, latches) in &back_edges_by_header {
            let mut body = FxHashSet::default();
            body.insert(header);
            let mut q = VecDeque::new();
            let mut escaped_dom = false;
            for &latch in latches {
                if body.insert(latch) {
                    q.push_back(latch);
                }
            }
            while let Some(cur) = q.pop_front() {
                if !analysis.dominates(header, cur) {
                    escaped_dom = true;
                }
                for &p in &analysis.normal_preds[cur.0 as usize] {
                    if body.insert(p) {
                        q.push_back(p);
                    }
                }
            }
            if escaped_dom {
                irreducible_seeds.push(body);
            } else {
                let mut exits = Vec::new();
                for &b in &body {
                    for &s in &analysis.normal_succs[b.0 as usize] {
                        if analysis.reachable[s.0 as usize]
                            && !body.contains(&s)
                            && !exits.contains(&s)
                        {
                            exits.push(s);
                        }
                    }
                }
                exits.sort_by_key(|b| analysis.rpo_idx[b.0 as usize]);
                analysis.natural_loops.insert(
                    header,
                    NaturalLoop {
                        header,
                        body,
                        latches: latches.clone(),
                        exits,
                    },
                );
            }
        }

        // 5. Merge overlapping irreducible seeds and compute minimal SESE regions
        if !irreducible_seeds.is_empty() {
            let merged_regions = build_sese_isolated_regions(
                &analysis,
                cfg,
                exceptions,
                irreducible_seeds,
            );
            for region in merged_regions {
                let entry = region.entry;
                for &b in &region.blocks {
                    analysis.block_to_isolated_entry.insert(b, entry);
                }
                analysis.isolated_regions.insert(entry, region);
            }
        }

        analysis
    }

    fn empty() -> Self {
        Self {
            num_blocks: 0,
            reachable: Vec::new(),
            normal_succs: Vec::new(),
            normal_preds: Vec::new(),
            all_succs: Vec::new(),
            all_preds: Vec::new(),
            rpo: Vec::new(),
            rpo_idx: Vec::new(),
            idom: Vec::new(),
            dom_children: Vec::new(),
            dom_in: Vec::new(),
            dom_out: Vec::new(),
            ipdom: Vec::new(),
            natural_loops: FxHashMap::default(),
            isolated_regions: FxHashMap::default(),
            block_to_isolated_entry: FxHashMap::default(),
            catch_targets: FxHashSet::default(),
        }
    }

    /// Returns `true` iff `a` dominates `b` in $O(1)$ time.
    #[inline]
    pub fn dominates(&self, a: BasicBlockId, b: BasicBlockId) -> bool {
        let ai = a.0 as usize;
        let bi = b.0 as usize;
        if ai >= self.num_blocks || bi >= self.num_blocks {
            return false;
        }
        if !self.reachable[ai] || !self.reachable[bi] {
            return false;
        }
        self.dom_in[ai] <= self.dom_in[bi] && self.dom_out[bi] <= self.dom_out[ai]
    }

    /// Returns the number of reachable blocks in the Dominator Tree subtree rooted at `b` in $O(1)$ time.
    #[inline]
    pub fn dom_subtree_size(&self, b: BasicBlockId) -> u32 {
        let idx = b.0 as usize;
        if idx >= self.dom_in.len() || !self.reachable[idx] {
            return 0;
        }
        self.dom_out[idx].saturating_sub(self.dom_in[idx]).div_ceil(2)
    }

    /// Computes the Least Common Ancestor of `a` and `b` in the Dominator Tree.
    pub fn lca_dom(&self, mut a: BasicBlockId, mut b: BasicBlockId) -> BasicBlockId {
        let mut guard = 0usize;
        while a != b && guard <= self.num_blocks {
            guard += 1;
            if self.dominates(a, b) {
                return a;
            }
            if self.dominates(b, a) {
                return b;
            }
            if self.rpo_idx[a.0 as usize] > self.rpo_idx[b.0 as usize] {
                if let Some(p) = self.idom[a.0 as usize] {
                    a = p;
                } else {
                    return BasicBlockId(0);
                }
            } else if let Some(p) = self.idom[b.0 as usize] {
                b = p;
            } else {
                return BasicBlockId(0);
            }
        }
        a
    }

    /// Returns `true` if `b` belongs to any SESE isolated `raw_bytecode` region.
    #[inline]
    pub fn is_isolated(&self, b: BasicBlockId) -> bool {
        self.block_to_isolated_entry.contains_key(&b)
    }
}

fn compute_dominators(
    n: usize,
    rpo: &[BasicBlockId],
    rpo_idx: &[u32],
    all_preds: &[Vec<BasicBlockId>],
) -> Vec<Option<BasicBlockId>> {
    let mut idom: Vec<Option<BasicBlockId>> = vec![None; n];
    if rpo.is_empty() {
        return idom;
    }
    let entry = rpo[0];
    idom[entry.0 as usize] = Some(entry);

    let intersect = |mut b1: BasicBlockId, mut b2: BasicBlockId, idom: &[Option<BasicBlockId>]| {
        while b1 != b2 {
            while rpo_idx[b1.0 as usize] > rpo_idx[b2.0 as usize] {
                b1 = idom[b1.0 as usize].unwrap_or(entry);
            }
            while rpo_idx[b2.0 as usize] > rpo_idx[b1.0 as usize] {
                b2 = idom[b2.0 as usize].unwrap_or(entry);
            }
        }
        b1
    };

    let mut changed = true;
    while changed {
        changed = false;
        for &b in rpo.iter().skip(1) {
            let mut new_idom: Option<BasicBlockId> = None;
            for &p in &all_preds[b.0 as usize] {
                if idom[p.0 as usize].is_some() {
                    new_idom = Some(match new_idom {
                        None => p,
                        Some(cur) => intersect(p, cur, &idom),
                    });
                }
            }
            if let Some(ni) = new_idom {
                if idom[b.0 as usize] != Some(ni) {
                    idom[b.0 as usize] = Some(ni);
                    changed = true;
                }
            }
        }
    }

    idom[entry.0 as usize] = None;
    idom
}

fn compute_dom_euler(n: usize, dom_children: &[Vec<BasicBlockId>]) -> (Vec<u32>, Vec<u32>) {
    let mut dom_in = vec![0u32; n];
    let mut dom_out = vec![0u32; n];
    if n == 0 {
        return (dom_in, dom_out);
    }
    let mut timer = 0u32;
    let mut stack: Vec<(usize, usize)> = vec![(0, 0)];
    timer += 1;
    dom_in[0] = timer;
    while let Some((u, idx)) = stack.last_mut() {
        let u_val = *u;
        if *idx < dom_children[u_val].len() {
            let c = dom_children[u_val][*idx].0 as usize;
            *idx += 1;
            timer += 1;
            dom_in[c] = timer;
            stack.push((c, 0));
        } else {
            timer += 1;
            dom_out[u_val] = timer;
            stack.pop();
        }
    }
    (dom_in, dom_out)
}

fn compute_post_dominators(
    n: usize,
    rpo: &[BasicBlockId],
    normal_succs: &[Vec<BasicBlockId>],
    normal_preds: &[Vec<BasicBlockId>],
) -> Vec<Option<BasicBlockId>> {
    // Virtual EXIT node index is `n`.
    let exit_node = n;
    let total = n + 1;
    let mut rev_succs: Vec<Vec<usize>> = vec![Vec::new(); total];
    let mut rev_preds: Vec<Vec<usize>> = vec![Vec::new(); total];

    let mut reachable_set = vec![false; n];
    for &b in rpo {
        reachable_set[b.0 as usize] = true;
    }

    for &b in rpo {
        let u = b.0 as usize;
        if normal_succs[u].is_empty() {
            rev_succs[exit_node].push(u);
            rev_preds[u].push(exit_node);
        } else {
            for &s in &normal_succs[u] {
                let v = s.0 as usize;
                if reachable_set[v] {
                    rev_succs[v].push(u);
                    rev_preds[u].push(v);
                }
            }
        }
    }

    // Ensure every reachable node (including infinite loops) is reachable from virtual EXIT in reverse graph
    fn bfs_mark(rev_succs: &[Vec<usize>], start: usize, vis: &mut [bool]) {
        let mut q = VecDeque::new();
        if !vis[start] {
            vis[start] = true;
            q.push_back(start);
        }
        while let Some(u) = q.pop_front() {
            for &v in &rev_succs[u] {
                if !vis[v] {
                    vis[v] = true;
                    q.push_back(v);
                }
            }
        }
    }

    let mut vis_from_exit = vec![false; total];
    bfs_mark(&rev_succs, exit_node, &mut vis_from_exit);

    // Connect highest-RPO unvisited reachable node (infinite loop exit) to EXIT until all covered
    for &b in rpo.iter().rev() {
        let u = b.0 as usize;
        if !vis_from_exit[u] {
            rev_succs[exit_node].push(u);
            rev_preds[u].push(exit_node);
            bfs_mark(&rev_succs, u, &mut vis_from_exit);
        }
    }

    // Reverse graph DFS RPO from `exit_node`
    let mut rev_vis = vec![false; total];
    let mut rev_post: Vec<usize> = Vec::with_capacity(total);
    let mut stack: Vec<(usize, usize)> = vec![(exit_node, 0)];
    rev_vis[exit_node] = true;
    while let Some((u, idx)) = stack.last_mut() {
        let u_val = *u;
        if *idx < rev_succs[u_val].len() {
            let v = rev_succs[u_val][*idx];
            *idx += 1;
            if !rev_vis[v] {
                rev_vis[v] = true;
                stack.push((v, 0));
            }
        } else {
            rev_post.push(u_val);
            stack.pop();
        }
    }
    rev_post.reverse();
    let mut rev_rpo_idx = vec![usize::MAX; total];
    for (pos, &node) in rev_post.iter().enumerate() {
        rev_rpo_idx[node] = pos;
    }

    let mut pidom: Vec<Option<usize>> = vec![None; total];
    pidom[exit_node] = Some(exit_node);

    let intersect = |mut b1: usize, mut b2: usize, pidom: &[Option<usize>]| {
        while b1 != b2 {
            while rev_rpo_idx[b1] > rev_rpo_idx[b2] {
                b1 = pidom[b1].unwrap_or(exit_node);
            }
            while rev_rpo_idx[b2] > rev_rpo_idx[b1] {
                b2 = pidom[b2].unwrap_or(exit_node);
            }
        }
        b1
    };

    let mut changed = true;
    while changed {
        changed = false;
        for &u in rev_post.iter().skip(1) {
            let mut new_id: Option<usize> = None;
            for &p in &rev_preds[u] {
                if pidom[p].is_some() {
                    new_id = Some(match new_id {
                        None => p,
                        Some(cur) => intersect(p, cur, &pidom),
                    });
                }
            }
            if let Some(ni) = new_id {
                if pidom[u] != Some(ni) {
                    pidom[u] = Some(ni);
                    changed = true;
                }
            }
        }
    }

    let _ = normal_preds;
    let mut out = vec![None; n];
    for i in 0..n {
        if let Some(p) = pidom[i] {
            if p < n {
                out[i] = Some(BasicBlockId(p as u32));
            }
        }
    }
    out
}

fn tarjan_sccs(
    n: usize,
    rpo: &[BasicBlockId],
    succs: &[Vec<BasicBlockId>],
    reachable: &[bool],
) -> Vec<Vec<BasicBlockId>> {
    let mut index = vec![u32::MAX; n];
    let mut lowlink = vec![u32::MAX; n];
    let mut on_stack = vec![false; n];
    let mut tarjan_stack: Vec<usize> = Vec::new();
    let mut next_index = 0u32;
    let mut sccs = Vec::new();

    for &start_bid in rpo {
        let start = start_bid.0 as usize;
        if index[start] != u32::MAX {
            continue;
        }
        let mut call_stack: Vec<(usize, usize)> = Vec::new();
        index[start] = next_index;
        lowlink[start] = next_index;
        next_index += 1;
        tarjan_stack.push(start);
        on_stack[start] = true;
        call_stack.push((start, 0));

        while let Some((v, child_idx)) = call_stack.last_mut() {
            let v_val = *v;
            if *child_idx < succs[v_val].len() {
                let w = succs[v_val][*child_idx].0 as usize;
                *child_idx += 1;
                if !reachable[w] {
                    continue;
                }
                if index[w] == u32::MAX {
                    index[w] = next_index;
                    lowlink[w] = next_index;
                    next_index += 1;
                    tarjan_stack.push(w);
                    on_stack[w] = true;
                    call_stack.push((w, 0));
                } else if on_stack[w] {
                    lowlink[v_val] = lowlink[v_val].min(index[w]);
                }
            } else {
                if lowlink[v_val] == index[v_val] {
                    let mut comp = Vec::new();
                    while let Some(w) = tarjan_stack.pop() {
                        on_stack[w] = false;
                        comp.push(BasicBlockId(w as u32));
                        if w == v_val {
                            break;
                        }
                    }
                    sccs.push(comp);
                }
                call_stack.pop();
                if let Some((parent, _)) = call_stack.last() {
                    lowlink[*parent] = lowlink[*parent].min(lowlink[v_val]);
                }
            }
        }
    }

    sccs
}

fn detect_malformed_exceptions(
    cfg: &Avm2Cfg,
    exceptions: &[ExceptionInfo],
    analysis: &CfgAnalysis,
) -> Vec<FxHashSet<BasicBlockId>> {
    let mut seeds = Vec::new();
    let valid_excs: Vec<(usize, &ExceptionInfo)> = exceptions
        .iter()
        .enumerate()
        .filter(|(i, _)| {
            matches!(
                cfg.exception_targets.get(*i),
                Some(BranchEdgeTarget::Block(tgt)) if analysis.reachable[tgt.0 as usize]
            )
        })
        .collect();

    // 1. Overlapping ranges: from1 < from2 < to1 < to2
    for i in 0..valid_excs.len() {
        let (_, e1) = valid_excs[i];
        for &(_, e2) in valid_excs.iter().skip(i + 1) {
            let overlap = (e1.from < e2.from && e2.from < e1.to && e1.to < e2.to)
                || (e2.from < e1.from && e1.from < e2.to && e2.to < e1.to);
            if overlap {
                let mut set = FxHashSet::default();
                let lo = e1.from.min(e2.from);
                let hi = e1.to.max(e2.to);
                for blk in &cfg.blocks {
                    if analysis.reachable[blk.id.0 as usize]
                        && blk.start_offset >= lo
                        && blk.start_offset < hi
                    {
                        set.insert(blk.id);
                    }
                }
                if let Some(BranchEdgeTarget::Block(t1)) =
                    cfg.exception_targets.get(valid_excs[i].0)
                {
                    set.insert(*t1);
                }
                if !set.is_empty() {
                    seeds.push(set);
                }
            }
        }
    }

    // 2. Normal jump from outside [from, to) directly into an interior block (start_offset > from)
    for &(exc_idx, exc) in &valid_excs {
        let mut try_blocks = FxHashSet::default();
        for blk in &cfg.blocks {
            if analysis.reachable[blk.id.0 as usize]
                && blk.start_offset >= exc.from
                && blk.start_offset < exc.to
            {
                try_blocks.insert(blk.id);
            }
        }
        let Some(from_bid) = cfg.block_by_offset(exc.from) else {
            continue;
        };
        let mut bad_jump = false;
        for &b in &try_blocks {
            if b == from_bid {
                continue;
            }
            for &p in &analysis.normal_preds[b.0 as usize] {
                if !try_blocks.contains(&p) {
                    bad_jump = true;
                    break;
                }
            }
            if bad_jump {
                break;
            }
        }
        if bad_jump {
            let mut set = try_blocks;
            if let Some(BranchEdgeTarget::Block(tgt)) = cfg.exception_targets.get(exc_idx) {
                set.insert(*tgt);
            }
            seeds.push(set);
        }
    }

    seeds
}

fn build_sese_isolated_regions(
    analysis: &CfgAnalysis,
    cfg: &Avm2Cfg,
    exceptions: &[ExceptionInfo],
    raw_seeds: Vec<FxHashSet<BasicBlockId>>,
) -> Vec<IsolatedRawRegion> {
    // Expand each seed into a Single-Entry, At-Most-Single-Normal-Exit region, then merge any overlapping regions.
    let expand = |seed: FxHashSet<BasicBlockId>| -> IsolatedRawRegion {
        let mut s = seed;
        let mut d = *s.iter().next().unwrap_or(&BasicBlockId(0));
        for &b in &s {
            d = analysis.lca_dom(d, b);
        }
        s.insert(d);

        let mut outer_guard = 0usize;
        loop {
            outer_guard += 1;
            if outer_guard > analysis.num_blocks * 4 + 8 {
                break;
            }
            let mut changed = false;

            // Step A: Close predecessors of all x in S \ {d} so `d` is the UNIQUE entry!
            let snapshot: Vec<BasicBlockId> = s.iter().copied().collect();
            for x in snapshot {
                if x == d {
                    continue;
                }
                for &p in &analysis.all_preds[x.0 as usize] {
                    if !s.contains(&p) {
                        if !analysis.dominates(d, p) {
                            d = analysis.lca_dom(d, p);
                            s.insert(d);
                        }
                        s.insert(p);
                        changed = true;
                    }
                }
            }

            // Step B: If any valid ExceptionInfo intersects S, include its protected range & target
            for (exc_idx, exc) in exceptions.iter().enumerate() {
                let Some(BranchEdgeTarget::Block(tgt)) = cfg.exception_targets.get(exc_idx) else {
                    continue;
                };
                if !analysis.reachable[tgt.0 as usize] {
                    continue;
                }
                let mut exc_blocks = Vec::new();
                let mut intersects = s.contains(tgt);
                for blk in &cfg.blocks {
                    if analysis.reachable[blk.id.0 as usize]
                        && blk.start_offset >= exc.from
                        && blk.start_offset < exc.to
                    {
                        if s.contains(&blk.id) {
                            intersects = true;
                        }
                        exc_blocks.push(blk.id);
                    }
                }
                if intersects {
                    exc_blocks.push(*tgt);
                    for eb in exc_blocks {
                        if !s.contains(&eb) {
                            if !analysis.dominates(d, eb) {
                                d = analysis.lca_dom(d, eb);
                                s.insert(d);
                            }
                            s.insert(eb);
                            changed = true;
                        }
                    }
                }
            }

            if changed {
                continue;
            }

            // Step C: Check normal exits leaving S
            let mut exits: Vec<BasicBlockId> = Vec::new();
            for &b in &s {
                for &succ in &analysis.normal_succs[b.0 as usize] {
                    if analysis.reachable[succ.0 as usize]
                        && !s.contains(&succ)
                        && !exits.contains(&succ)
                    {
                        exits.push(succ);
                    }
                }
            }
            if exits.len() <= 1 {
                let exit = exits.into_iter().next();
                let mut blocks: Vec<BasicBlockId> = s.iter().copied().collect();
                blocks.sort_by_key(|b| analysis.rpo_idx[b.0 as usize]);
                let entry_has_internal_pred = analysis.normal_preds[d.0 as usize]
                    .iter()
                    .any(|p| s.contains(p));
                return IsolatedRawRegion {
                    entry: d,
                    blocks,
                    block_set: s,
                    exit,
                    entry_has_internal_pred,
                };
            }

            // Multiple exits: absorb earliest-RPO exit dominated by `d`, or lift `d` to `idom[d]`
            exits.sort_by_key(|b| analysis.rpo_idx[b.0 as usize]);
            if let Some(&dom_exit) = exits.iter().find(|&&e| analysis.dominates(d, e)) {
                s.insert(dom_exit);
            } else if let Some(parent) = analysis.idom[d.0 as usize] {
                d = parent;
                s.insert(d);
            } else {
                // Absorb first exit as fallback (entry is already block 0)
                s.insert(exits[0]);
            }
        }

        let mut blocks: Vec<BasicBlockId> = s.iter().copied().collect();
        blocks.sort_by_key(|b| analysis.rpo_idx[b.0 as usize]);
        let entry_has_internal_pred = analysis.normal_preds[d.0 as usize]
            .iter()
            .any(|p| s.contains(p));
        IsolatedRawRegion {
            entry: d,
            blocks,
            block_set: s,
            exit: None,
            entry_has_internal_pred,
        }
    };

    let mut regions: Vec<IsolatedRawRegion> = raw_seeds.into_iter().map(&expand).collect();

    // Merge overlapping regions until pairwise disjoint
    loop {
        let mut merged_any = false;
        let mut i = 0;
        while i < regions.len() {
            let mut j = i + 1;
            while j < regions.len() {
                let overlaps = regions[i]
                    .block_set
                    .iter()
                    .any(|b| regions[j].block_set.contains(b));
                if overlaps {
                    let mut combined = regions[i].block_set.clone();
                    combined.extend(regions[j].block_set.iter().copied());
                    regions.remove(j);
                    regions[i] = expand(combined);
                    merged_any = true;
                } else {
                    j += 1;
                }
            }
            i += 1;
        }
        if !merged_any {
            break;
        }
    }

    regions
}
