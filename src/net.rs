//! Value network inference, reading the file written by `python -m chesster.export`.
//!
//! First layer = accumulator: the sum of one weight row per piece on the board, kept for both colours' points of view
//! and updated per move (only the squares a move changes). Its weights are stored as int16 (one scale for the layer) and
//! summed in i32, so incremental updates are exact: no drift, and a position gets the same value whatever path reached it. Later layers: ReLU, then either an fp matmul, or for ternary
//! layers int8 activations (absmax per vector, round half to even, as PyTorch) times int8 {-1,0,1} weights summed in
//! integers per group, then scaled.

use crate::position::{Move, Position, EMPTY, KING_T, PAWN_T, ROOK_T, WHITE};
use std::fs;

pub const INPUTS: usize = 768;
pub const EXTRA: usize = 12;
/// Halfmove-clock bucket (10) + repetition (2), after the extras (Python `model.COUNTERS`). Applied at evaluation time, not in
/// the accumulator: they are the same for both points of view and depend on the game history, which the accumulator does not see.
pub const COUNTERS: usize = 12;

/// Counter features: bucket min(halfmove / 10, 9), plus "seen once" or "seen twice or more" when the position repeats.
/// `pieces` = number of piece-square inputs (768 x king buckets).
#[inline]
pub fn counter_features(pieces: usize, halfmove: u16, rep: u8) -> ([usize; 2], usize) {
    let base = pieces + EXTRA;
    let mut f = [base + (halfmove as usize / 10).min(9), 0];
    let n = if rep == 0 {
        1
    } else {
        f[1] = base + 10 + (rep.min(2) as usize - 1);
        2
    };
    (f, n)
}

/// Castling / en-passant input features of `pos` from `persp`'s side (same layout as Python `model.extra_bits`):
/// 768..771 = own king-side, own queen-side, opponent king-side, opponent queen-side right; 772 + file = en-passant file,
/// set only when a pawn of the side to move stands next to the pushed pawn. Returns the features and how many are set.
/// `pieces` = number of piece-square inputs before them (768 x king buckets).
#[inline]
pub fn extras(pos: &Position, persp: usize, pieces: usize) -> ([usize; 5], usize) {
    let (mut f, mut n) = ([0usize; 5], 0);
    let c = pos.castling as usize;
    let (own, opp) = if persp == WHITE { (c & 3, c >> 2) } else { (c >> 2, c & 3) };
    for (i, bit) in [own & 1, own >> 1 & 1, opp & 1, opp >> 1 & 1].into_iter().enumerate() {
        if bit != 0 {
            f[n] = pieces + i;
            n += 1;
        }
    }
    if pos.ep < 64 {
        let ep = pos.ep as usize;
        let file = ep & 7;
        let pawn = (pos.side * 6 + PAWN_T) as u8;
        let row = if pos.side == WHITE { ep - 8 } else { ep + 8 }; // square of the pushed pawn; capturers stand beside it
        if (file > 0 && pos.board[row - 1] == pawn) || (file < 7 && pos.board[row + 1] == pawn) {
            f[n] = pieces + 4 + file;
            n += 1;
        }
    }
    (f, n)
}

pub enum Weights {
    Fp(Vec<f32>),
    /// q[out][in], scale[out][in / group]
    Ternary { q: Vec<i8>, scale: Vec<f32>, group: usize },
}

pub struct Layer {
    pub inp: usize,
    pub out: usize,
    pub act_bits: u32,
    /// activations quantised to 0..2^bits-1 (they are non-negative after ReLU) instead of -qmax..qmax
    pub unsigned: bool,
    pub w: Weights,
    pub b: Vec<f32>,
}

pub struct Net {
    pub h0: usize,
    /// King buckets: piece-square inputs are repeated per bucket of the own king's square (in that side's frame), as in
    /// Stockfish's HalfKA idea. `kmap[sq]` = bucket; one bucket (all zeros) = the plain 768 inputs.
    pub kmap: [u8; 64],
    /// 768 x number of buckets: where the castling / en-passant and counter inputs start
    pub pieces: usize,
    /// `pieces` piece-square inputs, + 12 with 4 castling rights + 8 en-passant files (see `extras`), + 12 more with the counters
    pub n_in: usize,
    /// w0[feature * h0 + j], int16; real weight = w0 * s0
    pub w0: Vec<i16>,
    /// bias in the same units as the accumulator
    pub b0: Vec<i32>,
    pub s0: f32,
    pub layers: Vec<Layer>,
    /// CPU has AVX2 + FMA (checked at load): use the SIMD ternary kernel
    pub avx2: bool,
}

/// Accumulators for White's and Black's point of view.
#[derive(Clone)]
pub struct Acc {
    pub v: [Vec<i32>; 2],
}

/// Reusable scratch buffers for `Net::evaluate_with_scratch` (avoids per-node heap allocations).
pub struct EvalScratch {
    a: Vec<f32>,
    b: Vec<f32>,
    xi: Vec<i8>,
}

impl EvalScratch {
    pub fn new(h0: usize) -> Self {
        Self { a: vec![0.0; h0], b: vec![0.0; h0], xi: vec![0; h0] }
    }
}

/// Finny cache slot for one (perspective, king-bucket) entry.
pub struct FinnySlot {
    acc: Vec<i32>,
    board: [u8; 64],
    extras: ([usize; 5], usize),
}

/// First-layer input index of the piece `code` (color * 6 + type) on `sq`, from `persp`'s side (same as Python `feature`).
#[inline]
pub fn feature(persp: usize, code: u8, sq: usize) -> usize {
    let (color, t) = (code as usize / 6, code as usize % 6);
    let sq = if persp == WHITE { sq } else { sq ^ 56 };
    (if color == persp { 0 } else { 6 }) * 64 + t * 64 + sq
}

struct Reader<'a> {
    d: &'a [u8],
    i: usize,
}

impl<'a> Reader<'a> {
    fn bytes(&mut self, n: usize) -> Result<&'a [u8], String> {
        let s = self.d.get(self.i..self.i + n).ok_or("net file truncated")?;
        self.i += n;
        Ok(s)
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.bytes(4)?.try_into().unwrap()))
    }
    fn f32s(&mut self, n: usize) -> Result<Vec<f32>, String> {
        Ok(self.bytes(4 * n)?.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect())
    }
    fn i8s(&mut self, n: usize) -> Result<Vec<i8>, String> {
        Ok(self.bytes(n)?.iter().map(|&b| b as i8).collect())
    }
}

/// The net shipped with this release, built into the executable (nets/chesster-run5d.chnet).
pub const DEFAULT_NET: &[u8] = include_bytes!("../nets/chesster-run5d.chnet");
pub const DEFAULT_NET_NAME: &str = "<default>";

impl Net {
    /// Loads a net file, or the net built into the executable when `path` is empty or `<default>`.
    pub fn load(path: &str) -> Result<Net, String> {
        if path.is_empty() || path == DEFAULT_NET_NAME {
            return Net::from_bytes(DEFAULT_NET, DEFAULT_NET_NAME);
        }
        let d = fs::read(path).map_err(|e| format!("{path}: {e}"))?;
        Net::from_bytes(&d, path)
    }

    /// Parses a net from memory; `path` only labels error messages.
    pub fn from_bytes(d: &[u8], path: &str) -> Result<Net, String> {
        let mut r = Reader { d, i: 0 };
        let (v2, v3) = match r.bytes(8)? {
            b"CHSTNET1" => (false, false),
            b"CHSTNET2" => (true, false),
            b"CHSTNET3" => (true, true),
            _ => return Err(format!("{path}: not a Chesster net file (export with python -m chesster.export)")),
        };
        let (n, h0) = (r.u32()? as usize, r.u32()? as usize);
        let n_in = if v2 { r.u32()? as usize } else { INPUTS };
        let mut kmap = [0u8; 64];
        let nb = if v3 {
            let nb = r.u32()? as usize;
            kmap.copy_from_slice(r.bytes(64)?);
            if nb == 0 || kmap.iter().any(|&b| b as usize >= nb) {
                return Err(format!("{path}: bad king-bucket map ({nb} buckets)"));
            }
            nb
        } else {
            1
        };
        let pieces = INPUTS * nb;
        if n_in != pieces && n_in != pieces + EXTRA && n_in != pieces + EXTRA + COUNTERS {
            return Err(format!("{path}: {n_in} inputs (expected {pieces}, {} or {})", pieces + EXTRA, pieces + EXTRA + COUNTERS));
        }
        let w0 = r.f32s(n_in * h0)?;
        let b0 = r.f32s(h0)?;
        let mut layers = Vec::with_capacity(n);
        for _ in 0..n {
            let (kind, inp, out, group, act_bits) = (r.u32()?, r.u32()? as usize, r.u32()? as usize, r.u32()? as usize, r.u32()?);
            let unsigned = v2 && r.u32()? == 1;
            if kind == 1 && group == 0 {
                return Err(format!("{path}: ternary layer with group 0"));
            }
            let w = if kind == 1 {
                let q = r.i8s(out * inp)?;
                let scale = r.f32s(out * (inp / group))?;
                Weights::Ternary { q, scale, group }
            } else {
                Weights::Fp(r.f32s(out * inp)?)
            };
            layers.push(Layer { inp, out, act_bits, unsigned, w, b: r.f32s(out)? });
        }
        if r.i != d.len() {
            return Err(format!("{path}: {} trailing bytes", d.len() - r.i));
        }
        if h0 == 0 {
            return Err(format!("{path}: first layer has no outputs"));
        }
        check_layers(&layers, h0, 1).map_err(|e| format!("{path}: {e}"))?;
        let mut net = Net::from_parts(h0, &w0, &b0, layers, has_avx2());
        net.kmap = kmap;
        net.pieces = pieces;
        Ok(net)
    }

    /// Quantise the first layer: s0 = max |w| / 32767, weights to int16, bias to i32 in the same units.
    pub fn from_parts(h0: usize, w0: &[f32], b0: &[f32], layers: Vec<Layer>, avx2: bool) -> Net {
        let s0 = w0.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-12) / 32767.0;
        let w0: Vec<i16> = w0.iter().map(|v| (v / s0).round() as i16).collect();
        let b0 = b0.iter().map(|v| (v / s0).round() as i32).collect();
        Net { h0, kmap: [0; 64], pieces: INPUTS, n_in: w0.len() / h0, w0, b0, s0, layers, avx2 }
    }

    #[inline]
    fn add_row(&self, acc: &mut [i32], f: usize) {
        for (a, &w) in acc.iter_mut().zip(&self.w0[f * self.h0..(f + 1) * self.h0]) {
            *a += w as i32;
        }
    }

    #[inline]
    fn sub_row(&self, acc: &mut [i32], f: usize) {
        for (a, &w) in acc.iter_mut().zip(&self.w0[f * self.h0..(f + 1) * self.h0]) {
            *a -= w as i32;
        }
    }

    /// Single-pass fused accumulator update: `out = prev - sum(subs) + sum(adds)`.
    #[inline]
    fn apply_diff(&self, prev: &[i32], out: &mut [i32], subs: &[usize], adds: &[usize]) {
        let h0 = self.h0;
        if self.avx2 && subs.len() == 1 && adds.len() == 1 {
            // SAFETY: avx2 checked at load; all slices have length h0.
            unsafe { diff_1_1_avx2(prev, out, &self.w0[subs[0] * h0..(subs[0] + 1) * h0], &self.w0[adds[0] * h0..(adds[0] + 1) * h0]) };
            return;
        }
        if self.avx2 && subs.len() == 2 && adds.len() == 1 {
            // SAFETY: avx2 checked at load; all slices have length h0.
            unsafe {
                diff_2_1_avx2(
                    prev,
                    out,
                    &self.w0[subs[0] * h0..(subs[0] + 1) * h0],
                    &self.w0[subs[1] * h0..(subs[1] + 1) * h0],
                    &self.w0[adds[0] * h0..(adds[0] + 1) * h0],
                )
            };
            return;
        }
        out.copy_from_slice(prev);
        for &f in subs {
            self.sub_row(out, f);
        }
        for &f in adds {
            self.add_row(out, f);
        }
    }

    /// Offset of the piece-square block used by `persp` in `pos`: 768 x the bucket of its own king's square.
    #[inline]
    fn bucket_base(&self, pos: &Position, persp: usize) -> usize {
        if self.pieces == INPUTS {
            return 0;
        }
        let k = pos.king_sq(persp);
        INPUTS * self.kmap[if persp == WHITE { k } else { k ^ 56 }] as usize
    }

    fn fresh_persp(&self, pos: &Position, persp: usize, v: &mut [i32]) {
        v.copy_from_slice(&self.b0);
        let base = self.bucket_base(pos, persp);
        for sq in 0..64 {
            let code = pos.board[sq];
            if code != EMPTY {
                self.add_row(v, base + feature(persp, code, sq));
            }
        }
        if self.n_in > self.pieces {
            let (f, n) = extras(pos, persp, self.pieces);
            for &i in &f[..n] {
                self.add_row(v, i);
            }
        }
    }

    pub fn fresh(&self, pos: &Position) -> Acc {
        let mut v = [self.b0.clone(), self.b0.clone()];
        for persp in 0..2 {
            self.fresh_persp(pos, persp, &mut v[persp]);
        }
        Acc { v }
    }

    /// Accumulator after `m`, from the one before it. `before` is the position the move was made in, `after` the result.
    pub fn update(&self, prev: &Acc, out: &mut Acc, before: &Position, m: Move, after: &Position) {
        self.update_with_finny(prev, out, before, m, after, None);
    }

    /// Finny cache entry for one (perspective, king-bucket) slot.
    pub fn new_finny_slots(&self) -> Vec<FinnySlot> {
        let nb = self.pieces / INPUTS;
        (0..2 * nb)
            .map(|_| FinnySlot { acc: self.b0.clone(), board: [EMPTY; 64], extras: ([0; 5], 0) })
            .collect()
    }

    /// Accumulator update using optional Finny cache on king-bucket crossings (identical to `fresh_persp`).
    pub fn update_with_finny(
        &self,
        prev: &Acc,
        out: &mut Acc,
        before: &Position,
        m: Move,
        after: &Position,
        mut finny: Option<&mut [FinnySlot]>,
    ) {
        let (from, to) = (m.from as usize, m.to as usize);
        let mut touched = [from, to, 64, 64];
        let t = before.board[from] as usize % 6;
        if t == PAWN_T && m.to == before.ep && before.board[to] == EMPTY {
            touched[2] = if before.side == WHITE { to - 8 } else { to + 8 };
        }
        if t == KING_T && from.abs_diff(to) == 2 {
            let (rf, rt) = if to > from { (from + 3, from + 1) } else { (from - 4, from - 1) };
            touched[2] = rf;
            touched[3] = rt;
            debug_assert_eq!(after.board[rt] as usize % 6, ROOK_T);
        }
        let nb = self.pieces / INPUTS;
        for persp in 0..2 {
            let base = self.bucket_base(after, persp);
            if base != self.bucket_base(before, persp) {
                if let Some(ref mut slots) = finny {
                    let b_idx = base / INPUTS;
                    let slot = &mut slots[persp * nb + b_idx];
                    for sq in 0..64 {
                        let old = slot.board[sq];
                        let new = after.board[sq];
                        if old != new {
                            if old != EMPTY {
                                self.sub_row(&mut slot.acc, base + feature(persp, old, sq));
                            }
                            if new != EMPTY {
                                self.add_row(&mut slot.acc, base + feature(persp, new, sq));
                            }
                            slot.board[sq] = new;
                        }
                    }
                    if self.n_in > self.pieces {
                        let cur = extras(after, persp, self.pieces);
                        if slot.extras.0[..slot.extras.1] != cur.0[..cur.1] {
                            for &i in &slot.extras.0[..slot.extras.1] {
                                self.sub_row(&mut slot.acc, i);
                            }
                            for &i in &cur.0[..cur.1] {
                                self.add_row(&mut slot.acc, i);
                            }
                            slot.extras = cur;
                        }
                    }
                    out.v[persp].copy_from_slice(&slot.acc);
                } else {
                    self.fresh_persp(after, persp, &mut out.v[persp]);
                }
                continue;
            }
            let mut subs = [0usize; 10];
            let mut adds = [0usize; 10];
            let (mut ns, mut na) = (0usize, 0usize);
            for &sq in touched.iter().filter(|&&s| s < 64) {
                let (old, new) = (before.board[sq], after.board[sq]);
                if old != new {
                    if old != EMPTY {
                        subs[ns] = base + feature(persp, old, sq);
                        ns += 1;
                    }
                    if new != EMPTY {
                        adds[na] = base + feature(persp, new, sq);
                        na += 1;
                    }
                }
            }
            if self.n_in > self.pieces {
                let ((fb, nb), (fa, na2)) = (extras(before, persp, self.pieces), extras(after, persp, self.pieces));
                if fb[..nb] != fa[..na2] {
                    for &i in &fb[..nb] {
                        subs[ns] = i;
                        ns += 1;
                    }
                    for &i in &fa[..na2] {
                        adds[na] = i;
                        na += 1;
                    }
                }
            }
            self.apply_diff(&prev.v[persp], &mut out.v[persp], &subs[..ns], &adds[..na]);
        }
    }

    /// The net has the halfmove-clock / repetition inputs.
    #[inline]
    pub fn has_counters(&self) -> bool {
        self.n_in == self.pieces + EXTRA + COUNTERS
    }

    /// Value logit from the side to move's point of view (repetition count 0).
    pub fn evaluate(&self, pos: &Position, acc: &Acc) -> f32 {
        self.evaluate_rep(pos, acc, 0)
    }

    /// Value logit using thread-local scratch buffers (convenience entry point for `eval` / tests / benchmarks).
    pub fn evaluate_rep(&self, pos: &Position, acc: &Acc, rep: u8) -> f32 {
        std::thread_local! {
            static SCRATCH: std::cell::RefCell<EvalScratch> = std::cell::RefCell::new(EvalScratch::new(0));
        }
        SCRATCH.with(|cell| {
            let mut sc = cell.borrow_mut();
            self.evaluate_with_scratch(pos, acc, rep, &mut sc)
        })
    }

    /// Value logit using caller-owned `EvalScratch` buffers (zero heap allocation on the search hot path).
    pub fn evaluate_with_scratch(&self, pos: &Position, acc: &Acc, rep: u8, sc: &mut EvalScratch) -> f32 {
        if sc.a.len() < self.h0 {
            sc.a.resize(self.h0, 0.0);
            sc.b.resize(self.h0, 0.0);
            sc.xi.resize(self.h0, 0);
        }
        let a = &acc.v[pos.side];
        let mut x_len = self.h0;
        let x = &mut sc.a[..x_len];
        if self.has_counters() {
            let mut tmp_i = [0i32; 4096];
            let (f, n) = counter_features(self.pieces, pos.halfmove, rep);
            if x_len <= tmp_i.len() {
                tmp_i[..x_len].copy_from_slice(a);
                for &i in &f[..n] {
                    self.add_row(&mut tmp_i[..x_len], i);
                }
                for (dst, &v) in x.iter_mut().zip(&tmp_i[..x_len]) {
                    *dst = (v as f32 * self.s0).max(0.0);
                }
            } else {
                let mut s = a.to_vec();
                for &i in &f[..n] {
                    self.add_row(&mut s, i);
                }
                for (dst, &v) in x.iter_mut().zip(&s) {
                    *dst = (v as f32 * self.s0).max(0.0);
                }
            }
        } else if self.avx2 {
            // SAFETY: avx2 checked at load; a and x both have length x_len.
            unsafe { acc_to_relu_f32_avx2(a, x, self.s0) };
        } else {
            for (dst, &v) in x.iter_mut().zip(a) {
                *dst = (v as f32 * self.s0).max(0.0);
            }
        }

        let mut use_a_as_src = true;
        for (li, l) in self.layers.iter().enumerate() {
            let (src_full, dst_full) = if use_a_as_src { (&mut sc.a, &mut sc.b) } else { (&mut sc.b, &mut sc.a) };
            let src = &mut src_full[..x_len];
            // Layer 0 already had ReLU applied during accumulator conversion above.
            if li > 0 {
                for v in src.iter_mut() {
                    *v = v.max(0.0);
                }
            }
            if dst_full.len() < l.out {
                dst_full.resize(l.out, 0.0);
            }
            let y = &mut dst_full[..l.out];
            y.copy_from_slice(&l.b);
            match &l.w {
                Weights::Fp(w) => {
                    if l.act_bits != 0 {
                        quantize(src, l.act_bits); // not produced by the current trainer, kept for completeness
                    }
                    for (o, yo) in y.iter_mut().enumerate() {
                        *yo += dot_f32(&w[o * l.inp..(o + 1) * l.inp], src);
                    }
                }
                Weights::Ternary { q, scale, group } => {
                    let s = if l.act_bits != 0 {
                        let qmax = if l.unsigned { ((1i32 << l.act_bits) - 1) as f32 } else { ((1i32 << (l.act_bits - 1)) - 1) as f32 };
                        let s = if self.avx2 {
                            // SAFETY: avx2 checked at load.
                            unsafe { absmax_avx2(src) }.max(1e-5) / qmax
                        } else {
                            src.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-5) / qmax
                        };
                        if sc.xi.len() < l.inp {
                            sc.xi.resize(l.inp, 0);
                        }
                        let xi = &mut sc.xi[..l.inp];
                        if self.avx2 && l.inp >= 32 {
                            // SAFETY: avx2 checked at load; src and xi have length l.inp.
                            unsafe { quant_to_i8_avx2(src, xi, s, qmax, l.unsigned) };
                        } else if l.unsigned {
                            for (dst, &v) in xi.iter_mut().zip(src.iter()) {
                                *dst = (v / s).round_ties_even().clamp(0.0, qmax) as u8 as i8;
                            }
                        } else {
                            for (dst, &v) in xi.iter_mut().zip(src.iter()) {
                                *dst = (v / s).round_ties_even().clamp(-qmax, qmax) as i8;
                            }
                        }
                        s
                    } else {
                        unreachable!("ternary layer without activation quantisation after the first layer")
                    };
                    let xi = &sc.xi[..l.inp];
                    let ng = l.inp / group;
                    let mut o = 0usize;
                    if *group == 64 && self.avx2 {
                        while o + 4 <= l.out {
                            // SAFETY: avx2 + fma checked at load; 4 output rows and ng full 64-wide groups are in bounds.
                            let tots = unsafe {
                                if l.unsigned {
                                    rows4_ternary64_avx2_u(&q[o * l.inp..(o + 4) * l.inp], xi, &scale[o * ng..(o + 4) * ng], l.inp, ng)
                                } else {
                                    rows4_ternary64_avx2(&q[o * l.inp..(o + 4) * l.inp], xi, &scale[o * ng..(o + 4) * ng], l.inp, ng)
                                }
                            };
                            for k in 0..4 {
                                y[o + k] += s * tots[k];
                            }
                            o += 4;
                        }
                    }
                    while o < l.out {
                        let row = &q[o * l.inp..(o + 1) * l.inp];
                        let sc_row = &scale[o * ng..(o + 1) * ng];
                        let tot = if *group == 64 && self.avx2 {
                            // SAFETY: avx2 + fma checked at load; the row, activations and scales hold ng full 64-wide groups.
                            unsafe { if l.unsigned { row_ternary64_avx2_u(row, xi, sc_row) } else { row_ternary64_avx2(row, xi, sc_row) } }
                        } else if *group == 32 && l.inp == 32 && self.avx2 {
                            // SAFETY: avx2 checked at load; row and xi are exactly 32 bytes.
                            unsafe {
                                let d = if l.unsigned { dot_ternary32_avx2_u(row, xi) } else { dot_ternary32_avx2(row, xi) };
                                sc_row[0] * d as f32
                            }
                        } else {
                            let mut t = 0f32;
                            for g in 0..ng {
                                let r = &row[g * group..(g + 1) * group];
                                let a = &xi[g * group..(g + 1) * group];
                                t += sc_row[g] * (if l.unsigned { dot_ternary_u(r, a) } else { dot_ternary(r, a) }) as f32;
                            }
                            t
                        };
                        y[o] += s * tot;
                        o += 1;
                    }
                }
            }
            x_len = l.out;
            use_a_as_src = !use_a_as_src;
        }
        if use_a_as_src { sc.a[0] } else { sc.b[0] }
    }
}

/// Checks the layer shapes a net file declares before any of them is used: each layer reads what the one before it wrote
/// (the first reads `first_in` values), the last writes `last_out`, and ternary layers have whole groups and 1-8 bit
/// activations. The evaluation (and its unchecked AVX2 kernels) relies on all of this; a file that breaks it was a crash, a
/// silently wrong value or an out-of-bounds write.
pub fn check_layers(layers: &[Layer], first_in: usize, last_out: usize) -> Result<(), String> {
    let mut width = first_in;
    for (i, l) in layers.iter().enumerate() {
        let n = i + 1;
        if l.inp != width {
            return Err(format!("layer {n} reads {} values but the layer before it writes {width}", l.inp));
        }
        if l.out == 0 {
            return Err(format!("layer {n} has no outputs"));
        }
        if l.act_bits > 8 {
            return Err(format!("layer {n}: {}-bit activations (at most 8)", l.act_bits));
        }
        if let Weights::Ternary { group, .. } = &l.w {
            if *group == 0 || l.inp % group != 0 {
                return Err(format!("layer {n}: {} inputs do not split into groups of {group}", l.inp));
            }
            if l.act_bits == 0 {
                return Err(format!("layer {n}: ternary layer without activation quantisation"));
            }
        }
        width = l.out;
    }
    if layers.is_empty() || width != last_out {
        return Err(format!("the last layer writes {width} values (expected {last_out})"));
    }
    Ok(())
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn diff_1_1_avx2(prev: &[i32], out: &mut [i32], sub0: &[i16], add0: &[i16]) {
    use std::arch::x86_64::*;
    let n = prev.len();
    let mut i = 0usize;
    while i + 8 <= n {
        let p = _mm256_loadu_si256(prev.as_ptr().add(i) as *const __m256i);
        let s16 = _mm_loadu_si128(sub0.as_ptr().add(i) as *const __m128i);
        let a16 = _mm_loadu_si128(add0.as_ptr().add(i) as *const __m128i);
        let r = _mm256_add_epi32(_mm256_sub_epi32(p, _mm256_cvtepi16_epi32(s16)), _mm256_cvtepi16_epi32(a16));
        _mm256_storeu_si256(out.as_mut_ptr().add(i) as *mut __m256i, r);
        i += 8;
    }
    while i < n {
        out[i] = prev[i] - sub0[i] as i32 + add0[i] as i32;
        i += 1;
    }
}

#[cfg(not(target_arch = "x86_64"))]
unsafe fn diff_1_1_avx2(_: &[i32], _: &mut [i32], _: &[i16], _: &[i16]) {
    unreachable!()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn diff_2_1_avx2(prev: &[i32], out: &mut [i32], sub0: &[i16], sub1: &[i16], add0: &[i16]) {
    use std::arch::x86_64::*;
    let n = prev.len();
    let mut i = 0usize;
    while i + 8 <= n {
        let p = _mm256_loadu_si256(prev.as_ptr().add(i) as *const __m256i);
        let s0 = _mm256_cvtepi16_epi32(_mm_loadu_si128(sub0.as_ptr().add(i) as *const __m128i));
        let s1 = _mm256_cvtepi16_epi32(_mm_loadu_si128(sub1.as_ptr().add(i) as *const __m128i));
        let a0 = _mm256_cvtepi16_epi32(_mm_loadu_si128(add0.as_ptr().add(i) as *const __m128i));
        let r = _mm256_add_epi32(_mm256_sub_epi32(_mm256_sub_epi32(p, s0), s1), a0);
        _mm256_storeu_si256(out.as_mut_ptr().add(i) as *mut __m256i, r);
        i += 8;
    }
    while i < n {
        out[i] = prev[i] - sub0[i] as i32 - sub1[i] as i32 + add0[i] as i32;
        i += 1;
    }
}

#[cfg(not(target_arch = "x86_64"))]
unsafe fn diff_2_1_avx2(_: &[i32], _: &mut [i32], _: &[i16], _: &[i16], _: &[i16]) {
    unreachable!()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn acc_to_relu_f32_avx2(a: &[i32], x: &mut [f32], s0: f32) {
    use std::arch::x86_64::*;
    let n = a.len();
    let vs = _mm256_set1_ps(s0);
    let vz = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 8 <= n {
        let vi = _mm256_loadu_si256(a.as_ptr().add(i) as *const __m256i);
        let vf = _mm256_max_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(vi), vs), vz);
        _mm256_storeu_ps(x.as_mut_ptr().add(i), vf);
        i += 8;
    }
    while i < n {
        x[i] = (a[i] as f32 * s0).max(0.0);
        i += 1;
    }
}

#[cfg(not(target_arch = "x86_64"))]
unsafe fn acc_to_relu_f32_avx2(_: &[i32], _: &mut [f32], _: f32) {
    unreachable!()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn absmax_avx2(x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let sign_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFF_FFFFu32 as i32));
    let mut vmax = _mm256_setzero_ps();
    let mut i = 0usize;
    let n = x.len();
    while i + 8 <= n {
        let v = _mm256_and_ps(_mm256_loadu_ps(x.as_ptr().add(i)), sign_mask);
        vmax = _mm256_max_ps(vmax, v);
        i += 8;
    }
    let lo = _mm256_castps256_ps128(vmax);
    let hi = _mm256_extractf128_ps(vmax, 1);
    let m4 = _mm_max_ps(lo, hi);
    let m2 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
    let m1 = _mm_max_ss(m2, _mm_shuffle_ps(m2, m2, 1));
    let mut m = _mm_cvtss_f32(m1);
    while i < n {
        m = m.max(x[i].abs());
        i += 1;
    }
    m
}

#[cfg(not(target_arch = "x86_64"))]
unsafe fn absmax_avx2(_: &[f32]) -> f32 {
    unreachable!()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn quant_to_i8_avx2(x: &[f32], xi: &mut [i8], s: f32, qmax: f32, unsigned: bool) {
    use std::arch::x86_64::*;
    let vs = _mm256_set1_ps(s);
    let vhi = _mm256_set1_ps(qmax);
    let vlo = _mm256_set1_ps(if unsigned { 0.0 } else { -qmax });
    let perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    let n = x.len();
    let mut i = 0usize;
    while i + 32 <= n {
        let f0 = _mm256_min_ps(_mm256_max_ps(_mm256_div_ps(_mm256_loadu_ps(x.as_ptr().add(i)), vs), vlo), vhi);
        let f1 = _mm256_min_ps(_mm256_max_ps(_mm256_div_ps(_mm256_loadu_ps(x.as_ptr().add(i + 8)), vs), vlo), vhi);
        let f2 = _mm256_min_ps(_mm256_max_ps(_mm256_div_ps(_mm256_loadu_ps(x.as_ptr().add(i + 16)), vs), vlo), vhi);
        let f3 = _mm256_min_ps(_mm256_max_ps(_mm256_div_ps(_mm256_loadu_ps(x.as_ptr().add(i + 24)), vs), vlo), vhi);
        // `_mm256_cvtps_epi32` uses default IEEE round-half-to-even (matches `f32::round_ties_even`).
        let i0 = _mm256_cvtps_epi32(f0);
        let i1 = _mm256_cvtps_epi32(f1);
        let i2 = _mm256_cvtps_epi32(f2);
        let i3 = _mm256_cvtps_epi32(f3);
        let p0 = _mm256_packs_epi32(i0, i1);
        let p1 = _mm256_packs_epi32(i2, i3);
        let b = if unsigned { _mm256_packus_epi16(p0, p1) } else { _mm256_packs_epi16(p0, p1) };
        let ordered = _mm256_permutevar8x32_epi32(b, perm);
        _mm256_storeu_si256(xi.as_mut_ptr().add(i) as *mut __m256i, ordered);
        i += 32;
    }
    while i < n {
        let q = (x[i] / s).round_ties_even();
        xi[i] = if unsigned { q.clamp(0.0, qmax) as u8 as i8 } else { q.clamp(-qmax, qmax) as i8 };
        i += 1;
    }
}

#[cfg(not(target_arch = "x86_64"))]
unsafe fn quant_to_i8_avx2(_: &[f32], _: &mut [i8], _: f32, _: f32, _: bool) {
    unreachable!()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn rows4_ternary64_avx2(w: &[i8], x: &[i8], scales: &[f32], inp: usize, ng: usize) -> [f32; 4] {
    use std::arch::x86_64::*;
    let ones8 = _mm256_set1_epi8(1);
    let ones16 = _mm256_set1_epi16(1);
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();
    let (w0p, w1p, w2p, w3p) = (w.as_ptr(), w.as_ptr().add(inp), w.as_ptr().add(2 * inp), w.as_ptr().add(3 * inp));
    let xp = x.as_ptr();
    for g in 0..ng {
        let o = g * 64;
        let x0 = _mm256_loadu_si256(xp.add(o) as *const __m256i);
        let x1 = _mm256_loadu_si256(xp.add(o + 32) as *const __m256i);

        macro_rules! step {
            ($wp:expr, $acc:expr, $row_idx:expr) => {{
                let w0 = _mm256_loadu_si256($wp.add(o) as *const __m256i);
                let w1 = _mm256_loadu_si256($wp.add(o + 32) as *const __m256i);
                let p0 = _mm256_maddubs_epi16(ones8, _mm256_sign_epi8(x0, w0));
                let p1 = _mm256_maddubs_epi16(ones8, _mm256_sign_epi8(x1, w1));
                let s32 = _mm256_madd_epi16(_mm256_add_epi16(p0, p1), ones16);
                $acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s32), _mm256_set1_ps(*scales.get_unchecked($row_idx * ng + g)), $acc);
            }};
        }
        step!(w0p, a0, 0);
        step!(w1p, a1, 1);
        step!(w2p, a2, 2);
        step!(w3p, a3, 3);
    }
    let hsum = |acc: __m256| -> f32 {
        let lo = _mm256_castps256_ps128(acc);
        let hi = _mm256_extractf128_ps(acc, 1);
        let s4 = _mm_add_ps(lo, hi);
        let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
        let s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
        _mm_cvtss_f32(s1)
    };
    [hsum(a0), hsum(a1), hsum(a2), hsum(a3)]
}

#[cfg(not(target_arch = "x86_64"))]
unsafe fn rows4_ternary64_avx2(_: &[i8], _: &[i8], _: &[f32], _: usize, _: usize) -> [f32; 4] {
    unreachable!()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn rows4_ternary64_avx2_u(w: &[i8], x: &[i8], scales: &[f32], inp: usize, ng: usize) -> [f32; 4] {
    use std::arch::x86_64::*;
    let ones16 = _mm256_set1_epi16(1);
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();
    let (w0p, w1p, w2p, w3p) = (w.as_ptr(), w.as_ptr().add(inp), w.as_ptr().add(2 * inp), w.as_ptr().add(3 * inp));
    let xp = x.as_ptr();
    for g in 0..ng {
        let o = g * 64;
        let x0 = _mm256_loadu_si256(xp.add(o) as *const __m256i);
        let x1 = _mm256_loadu_si256(xp.add(o + 32) as *const __m256i);

        macro_rules! step {
            ($wp:expr, $acc:expr, $row_idx:expr) => {{
                let w0 = _mm256_loadu_si256($wp.add(o) as *const __m256i);
                let w1 = _mm256_loadu_si256($wp.add(o + 32) as *const __m256i);
                let p0 = _mm256_maddubs_epi16(x0, w0);
                let p1 = _mm256_maddubs_epi16(x1, w1);
                let s32 = _mm256_madd_epi16(_mm256_add_epi16(p0, p1), ones16);
                $acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s32), _mm256_set1_ps(*scales.get_unchecked($row_idx * ng + g)), $acc);
            }};
        }
        step!(w0p, a0, 0);
        step!(w1p, a1, 1);
        step!(w2p, a2, 2);
        step!(w3p, a3, 3);
    }
    let hsum = |acc: __m256| -> f32 {
        let lo = _mm256_castps256_ps128(acc);
        let hi = _mm256_extractf128_ps(acc, 1);
        let s4 = _mm_add_ps(lo, hi);
        let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
        let s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
        _mm_cvtss_f32(s1)
    };
    [hsum(a0), hsum(a1), hsum(a2), hsum(a3)]
}

#[cfg(not(target_arch = "x86_64"))]
unsafe fn rows4_ternary64_avx2_u(_: &[i8], _: &[i8], _: &[f32], _: usize, _: usize) -> [f32; 4] {
    unreachable!()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_ternary32_avx2(w: &[i8], x: &[i8]) -> i32 {
    use std::arch::x86_64::*;
    let ones8 = _mm256_set1_epi8(1);
    let ones16 = _mm256_set1_epi16(1);
    let w0 = _mm256_loadu_si256(w.as_ptr() as *const __m256i);
    let x0 = _mm256_loadu_si256(x.as_ptr() as *const __m256i);
    let p0 = _mm256_maddubs_epi16(ones8, _mm256_sign_epi8(x0, w0));
    let s32 = _mm256_madd_epi16(p0, ones16);
    let lo = _mm256_castsi256_si128(s32);
    let hi = _mm256_extracti128_si256(s32, 1);
    let s4 = _mm_add_epi32(lo, hi);
    let s2 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0b01_00_11_10));
    let s1 = _mm_add_epi32(s2, _mm_shuffle_epi32(s2, 0b10_11_00_01));
    _mm_cvtsi128_si32(s1)
}

#[cfg(not(target_arch = "x86_64"))]
unsafe fn dot_ternary32_avx2(_: &[i8], _: &[i8]) -> i32 {
    unreachable!()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_ternary32_avx2_u(w: &[i8], x: &[i8]) -> i32 {
    use std::arch::x86_64::*;
    let ones16 = _mm256_set1_epi16(1);
    let w0 = _mm256_loadu_si256(w.as_ptr() as *const __m256i);
    let x0 = _mm256_loadu_si256(x.as_ptr() as *const __m256i);
    let p0 = _mm256_maddubs_epi16(x0, w0);
    let s32 = _mm256_madd_epi16(p0, ones16);
    let lo = _mm256_castsi256_si128(s32);
    let hi = _mm256_extracti128_si256(s32, 1);
    let s4 = _mm_add_epi32(lo, hi);
    let s2 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0b01_00_11_10));
    let s1 = _mm_add_epi32(s2, _mm_shuffle_epi32(s2, 0b10_11_00_01));
    _mm_cvtsi128_si32(s1)
}

#[cfg(not(target_arch = "x86_64"))]
unsafe fn dot_ternary32_avx2_u(_: &[i8], _: &[i8]) -> i32 {
    unreachable!()
}

/// Float dot product with 8 independent partial sums, so the compiler can use SIMD (a single running sum cannot be reordered).
#[inline]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; 8];
    let (ca, cb) = (a.chunks_exact(8), b.chunks_exact(8));
    let tail: f32 = ca.remainder().iter().zip(cb.remainder()).map(|(x, y)| x * y).sum();
    for (x, y) in ca.zip(cb) {
        for i in 0..8 {
            acc[i] += x[i] * y[i];
        }
    }
    acc.iter().sum::<f32>() + tail
}

/// One output row of a ternary layer with 64-wide groups: for each group, sign(w) applied to the int8 activations (exact x * w for
/// w in {-1, 0, 1}), pairwise sums to i16 then i32, converted and multiplied by the group scale into 8 float lanes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn row_ternary64_avx2(w: &[i8], x: &[i8], scales: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let ones8 = _mm256_set1_epi8(1);
    let ones16 = _mm256_set1_epi16(1);
    let mut acc = _mm256_setzero_ps();
    let (wp, xp) = (w.as_ptr(), x.as_ptr());
    for (g, &sc) in scales.iter().enumerate() {
        let o = g * 64;
        let w0 = _mm256_loadu_si256(wp.add(o) as *const __m256i);
        let w1 = _mm256_loadu_si256(wp.add(o + 32) as *const __m256i);
        let x0 = _mm256_loadu_si256(xp.add(o) as *const __m256i);
        let x1 = _mm256_loadu_si256(xp.add(o + 32) as *const __m256i);
        let p0 = _mm256_maddubs_epi16(ones8, _mm256_sign_epi8(x0, w0));
        let p1 = _mm256_maddubs_epi16(ones8, _mm256_sign_epi8(x1, w1));
        let s32 = _mm256_madd_epi16(_mm256_add_epi16(p0, p1), ones16);
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s32), _mm256_set1_ps(sc), acc);
    }
    let lo = _mm256_castps256_ps128(acc);
    let hi = _mm256_extractf128_ps(acc, 1);
    let s4 = _mm_add_ps(lo, hi);
    let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    let s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
    _mm_cvtss_f32(s1)
}

#[cfg(not(target_arch = "x86_64"))]
unsafe fn row_ternary64_avx2(_: &[i8], _: &[i8], _: &[f32]) -> f32 {
    unreachable!()
}

/// As `row_ternary64_avx2` for unsigned activations (0..255, stored in the i8 buffer): maddubs multiplies u8 x by i8 w directly;
/// a pair sums to at most 510, so nothing saturates.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn row_ternary64_avx2_u(w: &[i8], x: &[i8], scales: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let ones16 = _mm256_set1_epi16(1);
    let mut acc = _mm256_setzero_ps();
    let (wp, xp) = (w.as_ptr(), x.as_ptr());
    for (g, &sc) in scales.iter().enumerate() {
        let o = g * 64;
        let w0 = _mm256_loadu_si256(wp.add(o) as *const __m256i);
        let w1 = _mm256_loadu_si256(wp.add(o + 32) as *const __m256i);
        let x0 = _mm256_loadu_si256(xp.add(o) as *const __m256i);
        let x1 = _mm256_loadu_si256(xp.add(o + 32) as *const __m256i);
        let p0 = _mm256_maddubs_epi16(x0, w0);
        let p1 = _mm256_maddubs_epi16(x1, w1);
        let s32 = _mm256_madd_epi16(_mm256_add_epi16(p0, p1), ones16);
        acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(s32), _mm256_set1_ps(sc), acc);
    }
    let lo = _mm256_castps256_ps128(acc);
    let hi = _mm256_extractf128_ps(acc, 1);
    let s4 = _mm_add_ps(lo, hi);
    let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    let s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
    _mm_cvtss_f32(s1)
}

#[cfg(not(target_arch = "x86_64"))]
unsafe fn row_ternary64_avx2_u(_: &[i8], _: &[i8], _: &[f32]) -> f32 {
    unreachable!()
}

/// Ternary weights times unsigned activations (0..255 stored in i8).
#[inline]
fn dot_ternary_u(w: &[i8], x: &[i8]) -> i32 {
    w.iter().zip(x).map(|(&a, &b)| a as i32 * (b as u8) as i32).sum()
}

/// Ternary weights (-1, 0, 1) times int8 activations. Each product is at most 127 in size, so 16 lanes of i16 hold the sums of
/// up to 258 products without overflow; groups are 64 wide or less in practice, but long rows are split to stay safe.
#[inline]
fn dot_ternary(w: &[i8], x: &[i8]) -> i32 {
    let mut total = 0i32;
    for (wc, xc) in w.chunks(256).zip(x.chunks(256)) {
        let mut acc = [0i16; 16];
        let (cw, cx) = (wc.chunks_exact(16), xc.chunks_exact(16));
        total += cw.remainder().iter().zip(cx.remainder()).map(|(&a, &b)| a as i32 * b as i32).sum::<i32>();
        for (a, b) in cw.zip(cx) {
            for i in 0..16 {
                acc[i] += a[i] as i16 * b[i] as i16;
            }
        }
        total += acc.iter().map(|&v| v as i32).sum::<i32>();
    }
    total
}

fn has_avx2() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

fn quantize(x: &mut [f32], bits: u32) {
    let qmax = ((1i32 << (bits - 1)) - 1) as f32;
    let s = x.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-5) / qmax;
    for v in x.iter_mut() {
        *v = (*v / s).round_ties_even().clamp(-qmax, qmax) * s;
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A small random net built in memory (fp first layer, one ternary layer, fp head) for accumulator tests.
    pub(crate) fn random_net() -> Net {
        random_net_with(INPUTS, false)
    }

    /// `n_in` = 768 or 780 (castling / en-passant inputs); `unsigned` = 0..255 activations.
    pub(crate) fn random_net_with(n_in: usize, unsigned: bool) -> Net {
        let mut s = 7u64;
        let mut rnd = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s % 2001) as f32 / 1000.0 - 1.0
        };
        let h0 = 32;
        let w0: Vec<f32> = (0..n_in * h0).map(|_| rnd() * 0.1).collect();
        let b0: Vec<f32> = (0..h0).map(|_| rnd() * 0.1).collect();
        let q = (0..16 * h0).map(|_| (rnd() * 1.5).round().clamp(-1.0, 1.0) as i8).collect();
        let scale = (0..16 * (h0 / 16)).map(|_| rnd().abs() + 0.1).collect();
        let l1 = Layer { inp: h0, out: 16, act_bits: 8, unsigned, w: Weights::Ternary { q, scale, group: 16 }, b: (0..16).map(|_| rnd()).collect() };
        let head = Layer { inp: 16, out: 1, act_bits: 0, unsigned: false, w: Weights::Fp((0..16).map(|_| rnd()).collect()), b: vec![0.1] };
        Net::from_parts(h0, &w0, &b0, vec![l1, head], false)
    }

    /// A CHSTNET1 file with the given first-layer width and (kind, inputs, outputs, group, act_bits) layers, sizes consistent.
    fn net_file(h0: usize, layers: &[(u32, usize, usize, usize, u32)]) -> Vec<u8> {
        let mut b = b"CHSTNET1".to_vec();
        b.extend((layers.len() as u32).to_le_bytes());
        b.extend((h0 as u32).to_le_bytes());
        let f32s = |b: &mut Vec<u8>, n: usize, v: f32| (0..n).for_each(|_| b.extend(v.to_le_bytes()));
        f32s(&mut b, INPUTS * h0 + h0, 0.01);
        for &(kind, inp, out, group, bits) in layers {
            for v in [kind, inp as u32, out as u32, group as u32, bits] {
                b.extend(v.to_le_bytes());
            }
            if kind == 1 {
                b.extend(std::iter::repeat(1u8).take(inp * out));
                f32s(&mut b, out * if group > 0 { inp / group } else { 0 }, 0.5);
            } else {
                f32s(&mut b, inp * out, 0.01);
            }
            f32s(&mut b, out, 0.0);
        }
        b
    }

    /// Net files whose layer shapes do not fit together are refused at load (they used to crash, give wrong values, or write
    /// past a buffer in the AVX2 kernels).
    #[test]
    fn malformed_net_files_are_rejected() {
        assert!(Net::from_bytes(&net_file(64, &[(1, 64, 32, 64, 8), (0, 32, 1, 0, 0)]), "ok").is_ok());
        for (name, h0, layers) in [
            ("no hidden units", 0, vec![(0, 0, 1, 0, 0)]),
            ("group 0", 64, vec![(1, 64, 32, 0, 8), (0, 32, 1, 0, 0)]),
            ("ternary without activation bits", 64, vec![(1, 64, 32, 64, 0), (0, 32, 1, 0, 0)]),
            ("inputs not whole groups", 64, vec![(1, 64, 32, 48, 8), (0, 32, 1, 0, 0)]),
            ("chain mismatch", 64, vec![(1, 64, 32, 64, 8), (0, 16, 1, 0, 0)]),
            ("wider layer then narrower reader", 32, vec![(0, 32, 512, 0, 0), (1, 64, 1, 64, 8)]),
            ("no output", 64, vec![(1, 64, 32, 64, 8), (0, 32, 0, 0, 0)]),
            ("two outputs", 64, vec![(1, 64, 32, 64, 8), (0, 32, 2, 0, 0)]),
            ("no layers", 64, vec![]),
            ("16-bit activations", 64, vec![(1, 64, 32, 64, 16), (0, 32, 1, 0, 0)]),
        ] {
            assert!(Net::from_bytes(&net_file(h0, &layers), name).is_err(), "accepted: {name}");
        }
        assert!(Net::load(DEFAULT_NET_NAME).is_ok());
    }

    /// The AVX2 ternary kernel must give exactly the scalar result (same integer group sums; floats may differ in order only).
    #[test]
    fn avx2_kernel_matches_scalar() {
        if !has_avx2() {
            return;
        }
        let mut s = 3u64;
        let mut rnd = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        for _ in 0..200 {
            let n = 64 * (1 + (rnd() % 16) as usize);
            let w: Vec<i8> = (0..n).map(|_| (rnd() % 3) as i8 - 1).collect();
            let x: Vec<i8> = (0..n).map(|_| ((rnd() % 255) as i32 - 127) as i8).collect();
            let sc: Vec<f32> = (0..n / 64).map(|_| (rnd() % 1000) as f32 / 997.0 + 0.01).collect();
            let scalar: f32 = (0..n / 64).map(|g| sc[g] * dot_ternary(&w[g * 64..(g + 1) * 64], &x[g * 64..(g + 1) * 64]) as f32).sum();
            let simd = unsafe { row_ternary64_avx2(&w, &x, &sc) };
            assert!((scalar - simd).abs() <= 1e-3 * scalar.abs().max(1.0), "{scalar} vs {simd}");
            let xu: Vec<i8> = (0..n).map(|_| (rnd() % 256) as u8 as i8).collect(); // unsigned activations, 0..255
            let scalar: f32 = (0..n / 64).map(|g| sc[g] * dot_ternary_u(&w[g * 64..(g + 1) * 64], &xu[g * 64..(g + 1) * 64]) as f32).sum();
            let simd = unsafe { row_ternary64_avx2_u(&w, &xu, &sc) };
            assert!((scalar - simd).abs() <= 1e-3 * scalar.abs().max(1.0), "unsigned: {scalar} vs {simd}");
        }
    }

    /// Incremental accumulator must equal a fresh one along random games (castling, en passant, promotion included).
    #[test]
    fn accumulator_incremental() {
        for net in [random_net(), random_net_with(INPUTS + EXTRA, true)] {
            accumulator_check(&net);
        }
        // king buckets: 8 by own king square (back-rank files in pairs, second rank in halves, ranks 3-4, the rest)
        let mut kmap = [0u8; 64];
        for (sq, b) in kmap.iter_mut().enumerate() {
            *b = match sq / 8 {
                0 => (sq % 8 / 2) as u8,
                1 => 4 + (sq % 8 / 4) as u8,
                2 | 3 => 6,
                _ => 7,
            };
        }
        let mut net = random_net_with(INPUTS * 8 + EXTRA, true);
        net.kmap = kmap;
        net.pieces = INPUTS * 8;
        accumulator_check(&net);
    }

    fn accumulator_check(net: &Net) {
        let mut seed = 99u64;
        let fens = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
            "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
        ];
        for fen in fens {
            for _ in 0..30 {
                let mut p = Position::from_fen(fen).unwrap();
                let mut acc = net.fresh(&p);
                let mut next_acc = acc.clone();
                let mut finny = net.new_finny_slots();
                for _ in 0..100 {
                    let moves = p.legal_moves();
                    if moves.is_empty() {
                        break;
                    }
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    let m = moves[(seed % moves.len() as u64) as usize];
                    let q = p.make(m);
                    net.update_with_finny(&acc, &mut next_acc, &p, m, &q, Some(&mut finny));
                    std::mem::swap(&mut acc, &mut next_acc);
                    p = q;
                    let f = net.fresh(&p);
                    assert!(acc.v == f.v, "incremental accumulator differs from fresh (integer sums must be exact)");
                    assert_eq!(net.evaluate(&p, &acc), net.evaluate(&p, &f));
                }
            }
        }
    }
}
