//! Alpha-beta search with the value net as evaluator (port of the Python engine, chesster/engine.py).
//!
//! Negamax + capture quiescence, iterative deepening, fixed-size transposition table (score, depth, bound, best move),
//! principal variation search, check extension, null-move pruning, late-move reductions,
//! move ordering: TT move, captures by MVV-LVA, promotions, two killer moves per ply, history table for quiet moves.
//! Scores are integer centipawns from the side to move's view: 400 x the net's logit (the trainer's scale). Mate = +/-MATE.

use crate::net::{Acc, EvalScratch, FinnySlot, Net};
use crate::attacks::{bishop, rook, KING, KNIGHT, PAWN};
use crate::position::{Move, MoveList, Position, BISHOP_T, EMPTY, KING_T, KNIGHT_T, PAWN_T, QUEEN_T, ROOK_T, WHITE};
use std::time::Instant;

pub const MATE: i32 = 30_000;
pub const MATE_BOUND: i32 = MATE - 1_000;
pub const MAX_PLY: usize = 128;
const INF: i32 = MATE + 1;
const PIECE_VALUE: [i32; 6] = [1, 3, 3, 5, 9, 0];
const EXACT: u8 = 0;
const LOWER: u8 = 1;
const UPPER: u8 = 2;
/// Piece values for static exchange evaluation and delta pruning, in the net's score units (400 x logit; a pawn is about 100).
const SEE_VAL: [i32; 6] = [100, 320, 330, 500, 950, 20_000];
const HIST_MAX: i32 = 16_384;
/// "No move" marker in the per-ply record of the move made (null move, root of the search).
const NO_MOVED: u16 = u16::MAX;
const CORR_SIZE: usize = 16_384;
const CORR_GRAIN: i32 = 256;
const CORR_LIMIT: i32 = 100 * CORR_GRAIN;
const NO_EVAL: i16 = i16::MIN;

#[derive(Clone, Copy)]
struct Entry {
    key: u64,
    mv: Move,
    score: i32,
    eval: i16,
    depth: i8,
    flag: u8,
    age: u8,
}

impl Default for Entry {
    fn default() -> Self {
        Self { key: 0, mv: Move::default(), score: 0, eval: NO_EVAL, depth: 0, flag: 0, age: 0 }
    }
}

#[derive(Clone, Copy)]
struct LazyStep {
    ready: bool,
    is_null: bool,
    mv: Move,
}

impl Default for LazyStep {
    fn default() -> Self {
        Self { ready: false, is_null: false, mv: Move::default() }
    }
}

pub struct Searcher<'a> {
    net: &'a Net,
    tt: Vec<Entry>,
    mask: usize,
    acc: Vec<Acc>,
    acc_steps: Vec<LazyStep>,
    pos_stack: Vec<Position>,
    finny: Vec<FinnySlot>,
    scratch: EvalScratch,
    /// hashes of the game so far plus the current search path (repetition detection)
    hist: Vec<u64>,
    killers: [[Move; 2]; MAX_PLY],
    history: Box<[[[i32; 64]; 64]; 2]>,
    pub nodes: u64,
    deadline: Option<Instant>,
    /// `go nodes N`: stop after N nodes (u64::MAX = no limit). Repeatable, unlike a time limit.
    pub node_limit: u64,
    stopped: bool,
    /// Feature switches for ablation tests (`--off pvs,ext,nmp,lmr,qev`); all on by default.
    pub use_pvs: bool,
    pub use_ext: bool,
    pub use_nmp: bool,
    pub use_lmr: bool,
    /// Search check evasions in quiescence instead of standing pat while in check. Off by default: 54/120 against the
    /// plain version in testing; enable with `--off +qev`.
    pub use_qev: bool,
    /// Scale the net's score toward a draw as the 50-move counter rises: v * (200 - halfmove) / 200 (Stockfish does the same
    /// after its net). Off by default until games say otherwise; enable with `--off +r50`. The transposition table keys on the
    /// position only, so a stored score may come from a different counter value (Stockfish accepts this too).
    pub use_r50: bool,
    // Search switches. qsee, rfp, fut, asp, tm and hmal passed SPRT on 2026-11-14 and are on by default
    // (`--off name` disables one); qtt is off (`--off +name` enables one).
    /// Quiescence: skip captures that lose material by static exchange, and captures that cannot reach alpha (delta pruning).
    pub use_qsee: bool,
    /// Reverse futility: at shallow depth, a static eval far above beta returns at once.
    pub use_rfp: bool,
    /// Futility and late-move pruning of quiet moves at shallow depth.
    pub use_fut: bool,
    /// History with penalties for quiet moves tried before a cutoff, bounded by "gravity", and used to adjust reductions.
    pub use_hmal: bool,
    /// Aspiration windows at the root; the first root move gets its real window directly.
    pub use_asp: bool,
    /// Time: keep the best move of an interrupted iteration; do not start an iteration after `soft_ms`.
    pub use_tm: bool,
    /// Transposition table probe and store in quiescence.
    pub use_qtt: bool,
    /// Quiescence variants from Stockfish's qsearch (2026-11-16), off by default, each tested by SPRT then the A/B gauntlet:
    /// `qevl`: search check evasions only in the first quiescence plies (qd <= 2; at qd 0 the main search never leaves a check),
    /// instead of never (default) or on every ply (`qev`, lost 54/120);
    /// `qmc`: after two moves, skip quiet-ending captures that do not give check or promote (move-count pruning);
    /// `qfh`: damp a stand-pat fail-high toward beta, (441 * eval + 583 * beta) / 1024 as in Stockfish.
    pub use_qev1: bool,
    pub use_qmc: bool,
    pub use_qfh: bool,
    // Batch 2 switches, all off by default until SPRT (`--off +name` enables one).
    /// Probe the table and try the early returns before generating moves (speed). Stalemate at a leaf is then not seen.
    pub use_lazy: bool,
    /// Internal iterative reduction: one ply less when the table has no move for this node.
    pub use_iir: bool,
    /// Order captures that lose material by static exchange after the quiet moves.
    pub use_seeo: bool,
    /// Skip captures that lose much material by static exchange at shallow depth.
    pub use_seep: bool,
    /// Singular extension: extend the table move when every other move is clearly worse; multi-cut when they are not.
    pub use_sing: bool,
    /// Move left out of the search at each ply (singular test).
    excluded: [Move; MAX_PLY],
    // Batch 3 (2026-11-15), each off until it passes SPRT.
    /// Improving flag: static eval higher than two plies ago; prune and reduce less when improving, more when not.
    pub use_impr: bool,
    /// Correction history: a running average of (search score - static eval) per pawn structure, added to the static eval.
    pub use_corr: bool,
    /// Continuation history: quiet-move scores indexed by the previous move (piece, to) and this move (piece, to).
    pub use_cont: bool,
    /// Two-way bucketed TT with age replacement and cached static evaluation (`--off +tt2`).
    pub use_tt2: bool,
    tt_age: u8,
    /// Static eval at each ply of the current path (-INF when in check or not computed).
    stat_stack: [i32; MAX_PLY + 1],
    /// piece * 64 + to of the move made at each ply of the current path (NO_MOVED after a null move).
    moved: [u16; MAX_PLY + 1],
    cont: Vec<i32>,
    corr: Vec<i32>,
    /// Soft time limit for this move (set by the caller before `best_move`; only read when `use_tm`).
    pub soft_ms: Option<u64>,
}

pub struct Info {
    pub depth: i32,
    pub score: i32,
    pub nodes: u64,
    pub ms: u128,
    pub best: Move,
}

impl<'a> Searcher<'a> {
    pub fn new(net: &'a Net, tt_mb: usize) -> Searcher<'a> {
        let n = (tt_mb * 1024 * 1024 / std::mem::size_of::<Entry>()).next_power_of_two() / 2;
        let acc = (0..MAX_PLY + 2).map(|_| Acc { v: [vec![0; net.h0], vec![0; net.h0]] }).collect();
        let acc_steps = vec![LazyStep::default(); MAX_PLY + 2];
        let pos_stack = vec![Position::startpos(); MAX_PLY + 2];
        let finny = net.new_finny_slots();
        let scratch = EvalScratch::new(net.h0);
        Searcher {
            net,
            tt: vec![Entry::default(); n.max(1024)],
            mask: n.max(1024) - 1,
            acc,
            acc_steps,
            pos_stack,
            finny,
            scratch,
            hist: Vec::new(),
            killers: [[Move::default(); 2]; MAX_PLY],
            history: Box::new([[[0; 64]; 64]; 2]),
            nodes: 0,
            deadline: None,
            node_limit: u64::MAX,
            stopped: false,
            use_pvs: true,
            use_ext: true,
            use_nmp: true,
            use_lmr: true,
            use_qev: false,
            use_r50: false,
            use_qsee: true,
            use_rfp: true,
            use_fut: true,
            use_hmal: true,
            use_asp: true,
            use_tm: true,
            use_qtt: false,
            use_qev1: false,
            use_qmc: false,
            use_qfh: false,
            use_lazy: false,
            use_iir: false,
            use_seeo: false,
            use_seep: true, // on by default: +37 +/-18 Elo together with use_sing in testing
            use_sing: true,
            use_impr: false,
            use_corr: false,
            use_cont: false,
            use_tt2: false,
            tt_age: 0,
            stat_stack: [-INF; MAX_PLY + 1],
            moved: [NO_MOVED; MAX_PLY + 1],
            cont: vec![0; 768 * 768],
            corr: vec![0; 2 * CORR_SIZE],
            excluded: [Move::default(); MAX_PLY],
            soft_ms: None,
        }
    }

    pub fn new_game(&mut self) {
        self.tt.iter_mut().for_each(|e| *e = Entry::default());
        self.cont.iter_mut().for_each(|h| *h = 0);
        self.corr.iter_mut().for_each(|h| *h = 0);
    }

    #[inline]
    fn corr_index(pos: &Position) -> usize {
        let k = pos.bb[0][PAWN_T].wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ pos.bb[1][PAWN_T].wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
        pos.side * CORR_SIZE + (k >> 50) as usize
    }

    /// Index into `cont` for move `m` of `pos` at `ply`, or None when the previous move is unknown.
    #[inline]
    fn cont_index(&self, pos: &Position, m: Move, ply: usize) -> Option<usize> {
        if ply == 0 || ply > MAX_PLY || self.moved[ply - 1] == NO_MOVED {
            return None;
        }
        Some(self.moved[ply - 1] as usize * 768 + pos.board[m.from as usize] as usize * 64 + m.to as usize)
    }

    /// Materialize lazy accumulators up to `ply` on demand.
    #[inline]
    fn ensure_acc(&mut self, ply: usize) {
        if self.acc_steps[ply].ready {
            return;
        }
        let mut k = ply;
        while k > 0 && !self.acc_steps[k].ready {
            k -= 1;
        }
        for j in k..ply {
            let step = self.acc_steps[j + 1];
            let (lo, hi) = self.acc.split_at_mut(j + 1);
            if step.is_null {
                hi[0].v[0].copy_from_slice(&lo[j].v[0]);
                hi[0].v[1].copy_from_slice(&lo[j].v[1]);
            } else {
                self.net.update_with_finny(
                    &lo[j],
                    &mut hi[0],
                    &self.pos_stack[j],
                    step.mv,
                    &self.pos_stack[j + 1],
                    Some(&mut self.finny),
                );
            }
            self.acc_steps[j + 1].ready = true;
        }
    }

    #[inline]
    fn tt_probe(&self, hash: u64) -> Entry {
        let slot = (hash as usize) & self.mask;
        if !self.use_tt2 {
            return self.tt[slot];
        }
        let b0 = slot & !1;
        let e0 = self.tt[b0];
        if e0.key == hash {
            return e0;
        }
        let e1 = self.tt[b0 | 1];
        if e1.key == hash {
            return e1;
        }
        Entry::default()
    }

    #[inline]
    fn tt_store(&mut self, hash: u64, mv: Move, score: i32, eval: i16, depth: i8, flag: u8, qsearch: bool) {
        let slot = (hash as usize) & self.mask;
        if !self.use_tt2 {
            if !qsearch || self.tt[slot].depth <= 0 {
                self.tt[slot] = Entry { key: hash, mv, score, eval, depth, flag, age: self.tt_age };
            }
            return;
        }
        let b0 = slot & !1;
        let b1 = b0 | 1;
        let (e0, e1) = (self.tt[b0], self.tt[b1]);
        let target = if e0.key == hash || e0.key == 0 {
            b0
        } else if e1.key == hash || e1.key == 0 {
            b1
        } else {
            let s0 = (e0.age == self.tt_age) as i32 * 1024 + e0.depth as i32;
            let s1 = (e1.age == self.tt_age) as i32 * 1024 + e1.depth as i32;
            if s0 <= s1 { b0 } else { b1 }
        };
        if qsearch && self.tt[target].key == hash && self.tt[target].depth > 0 {
            return;
        }
        let prev = self.tt[target];
        let keep_mv = if mv == Move::default() && prev.key == hash { prev.mv } else { mv };
        let keep_eval = if eval == NO_EVAL && prev.key == hash { prev.eval } else { eval };
        self.tt[target] = Entry { key: hash, mv: keep_mv, score, eval: keep_eval, depth, flag, age: self.tt_age };
    }

    #[inline]
    fn evaluate(&mut self, pos: &Position, ply: usize) -> i32 {
        self.ensure_acc(ply);
        let rep = if self.net.has_counters() { self.rep_count(pos) } else { 0 };
        let mut v = (self.net.evaluate_with_scratch(pos, &self.acc[ply], rep, &mut self.scratch) * 400.0).round() as i32;
        if self.use_r50 {
            v = v * (200 - pos.halfmove.min(100) as i32) / 200;
        }
        v.clamp(-MATE_BOUND + 1, MATE_BOUND - 1)
    }

    /// Defer accumulator update for ply + 1 after `m` until `evaluate` is actually needed.
    #[inline]
    fn push_acc(&mut self, ply: usize, _before: &Position, m: Move, after: &Position) {
        self.pos_stack[ply + 1] = *after;
        self.acc_steps[ply + 1] = LazyStep { ready: false, is_null: false, mv: m };
    }

    #[inline]
    fn out_of_time(&mut self) -> bool {
        if self.nodes >= self.node_limit {
            self.stopped = true;
        }
        if self.nodes & 1023 == 0 {
            if let Some(d) = self.deadline {
                if Instant::now() >= d {
                    self.stopped = true;
                }
            }
        }
        self.stopped
    }

    /// The current position (last entry of hist) occurred before, with the same side to move, since the last irreversible move.
    fn is_repetition(&self, halfmove: u16) -> bool {
        let n = self.hist.len();
        let key = self.hist[n - 1];
        let back = (halfmove as usize).min(n - 1);
        (2..=back).step_by(2).any(|i| self.hist[n - 1 - i] == key)
    }

    /// Earlier occurrences of `pos` (same side to move) since the last irreversible move, capped at 2: the repetition input of nets
    /// with counters. 0 when `pos` is not the last entry of hist (quiescence children, reached by captures: nothing repeats).
    /// Inside the search a repetition is already scored as a draw before evaluation, so this is non-zero mainly at the root.
    fn rep_count(&self, pos: &Position) -> u8 {
        let n = self.hist.len();
        if n == 0 || self.hist[n - 1] != pos.hash {
            return 0;
        }
        let back = (pos.halfmove as usize).min(n - 1);
        (2..=back).step_by(2).filter(|&i| self.hist[n - 1 - i] == pos.hash).count().min(2) as u8
    }

    fn order_score(&self, pos: &Position, m: Move, tt_move: Move, ply: usize) -> i32 {
        if m == tt_move {
            return 1_000_000;
        }
        let victim = pos.board[m.to as usize];
        let attacker = pos.board[m.from as usize] as usize % 6;
        if victim != EMPTY {
            let mvv = 10 * PIECE_VALUE[victim as usize % 6] - PIECE_VALUE[attacker];
            // a capture by a more valuable piece may lose material: if it does, try it after the quiet moves
            if self.use_seeo && ply < MAX_PLY && PIECE_VALUE[attacker] > PIECE_VALUE[victim as usize % 6] && see(pos, m) < 0 {
                return -100_000 + mvv;
            }
            return 100_000 + mvv;
        }
        if attacker == PAWN_T && m.to == pos.ep {
            return 100_000 + 10 - 1;
        }
        if m.promo != 0 {
            return 90_000;
        }
        if ply < MAX_PLY && (self.killers[ply][0] == m || self.killers[ply][1] == m) {
            return 80_000;
        }
        let mut h = self.history[pos.side][m.from as usize][m.to as usize];
        if self.use_cont {
            if let Some(i) = self.cont_index(pos, m, ply) {
                h += self.cont[i];
            }
        }
        h
    }

    #[inline]
    fn score_moves(&self, pos: &Position, moves: &[Move], tt_move: Move, ply: usize, out: &mut [(i32, usize); 256]) -> usize {
        let len = moves.len();
        for (i, &m) in moves.iter().enumerate() {
            out[i] = (self.order_score(pos, m, tt_move, ply), i);
        }
        out[..len].sort_unstable_by(|a, b| b.0.cmp(&a.0));
        len
    }

    fn sorted(&self, pos: &Position, moves: Vec<Move>, tt_move: Move, ply: usize) -> Vec<Move> {
        let mut scored: Vec<(i32, Move)> = moves.into_iter().map(|m| (self.order_score(pos, m, tt_move, ply), m)).collect();
        scored.sort_unstable_by(|a, b| b.0.cmp(&a.0));
        scored.into_iter().map(|(_, m)| m).collect()
    }

    fn quiesce(&mut self, pos: &Position, mut alpha: i32, beta: i32, ply: usize, qd: u32) -> i32 {
        self.nodes += 1;
        if self.out_of_time() {
            return 0;
        }
        // In check there is no "stand pat": the side to move must answer the check, and the net never trained on positions in
        // check (the quiet filter drops them). So search every evasion; no legal move is mate.
        let in_check = (self.use_qev || (self.use_qev1 && qd <= 2)) && ply < MAX_PLY && pos.in_check();
        let alpha0 = alpha;
        let e = self.tt_probe(pos.hash);
        let mut tt_move = Move::default();
        if self.use_qtt && !in_check && e.key == pos.hash {
            tt_move = e.mv;
            let s = e.score;
            if s.abs() < MATE_BOUND && (e.flag == EXACT || (e.flag == LOWER && s >= beta) || (e.flag == UPPER && s <= alpha)) {
                return s;
            }
        }
        let mut best = -INF;
        let mut best_move = Move::default();
        let mut stand = -INF;
        if !in_check {
            stand = if self.use_tt2 && !self.use_r50 && e.key == pos.hash && e.eval != NO_EVAL {
                e.eval as i32
            } else {
                self.evaluate(pos, ply)
            };
            if stand >= beta || ply >= MAX_PLY {
                if self.use_qtt {
                    self.tt_store(pos.hash, Move::default(), stand, stand as i16, 0, LOWER, true);
                }
                if self.use_qfh && stand.abs() < MATE_BOUND && beta.abs() < MATE_BOUND {
                    return (441 * stand + 583 * beta) / 1024;
                }
                return stand;
            }
            alpha = alpha.max(stand);
            best = stand;
        }
        let mut moves = MoveList::new();
        pos.pseudo_moves_into(&mut moves, !in_check);
        let mut scored = [(0i32, 0usize); 256];
        let n_moves = self.score_moves(pos, moves.as_slice(), tt_move, MAX_PLY, &mut scored);
        let mut any = false;
        let mut searched = 0u32;
        for &(_, idx) in &scored[..n_moves] {
            let m = moves.moves[idx];
            if self.use_qsee && !in_check {
                if m.promo == 0 {
                    let victim = pos.board[m.to as usize];
                    let gain = if victim != EMPTY { SEE_VAL[victim as usize % 6] } else { SEE_VAL[PAWN_T] };
                    if stand + gain + 200 <= alpha {
                        continue; // even winning this piece for nothing does not reach alpha
                    }
                }
                if see(pos, m) < 0 {
                    continue; // loses material on the square
                }
            }
            let next = pos.make(m);
            if !pos.is_legal_after(&next) {
                continue;
            }
            if self.use_qmc && !in_check && searched >= 2 && m.promo == 0 && !next.in_check() {
                continue; // move-count pruning: the best two captures were tried; the rest rarely matter
            }
            any = true;
            searched += 1;
            self.push_acc(ply, pos, m, &next);
            let score = -self.quiesce(&next, -beta, -alpha, ply + 1, qd + 1);
            if self.stopped {
                return 0;
            }
            if score >= beta {
                if self.use_qtt && !in_check {
                    self.tt_store(pos.hash, m, score, stand as i16, 0, LOWER, true);
                }
                return score;
            }
            if score > best {
                best = score;
                best_move = m;
            }
            alpha = alpha.max(score);
        }
        if in_check && !any {
            return -MATE + ply as i32;
        }
        if self.use_qtt && !in_check {
            let flag = if alpha <= alpha0 { UPPER } else { EXACT };
            self.tt_store(pos.hash, best_move, alpha, stand as i16, 0, flag, true);
        }
        if in_check { best } else { alpha }
    }

    /// Null move: defer accumulator copy until evaluated.
    #[inline]
    fn null_acc(&mut self, ply: usize, after: &Position) {
        self.pos_stack[ply + 1] = *after;
        self.acc_steps[ply + 1] = LazyStep { ready: false, is_null: true, mv: Move::default() };
    }

    fn search(&mut self, pos: &Position, depth: i32, mut alpha: i32, beta: i32, ply: usize, can_null: bool) -> i32 {
        if self.out_of_time() {
            return 0;
        }
        if ply > 0 && pos.halfmove >= 100 {
            // Checkmate overrides the 50-move rule; only draw if not checkmated.
            if pos.in_check() && !pos.has_legal_move() {
                return -MATE + ply as i32;
            }
            return 0;
        }
        if ply > 0 && self.is_repetition(pos.halfmove) {
            return 0; // a repetition inside the search counts as a draw
        }
        let lazy = self.use_lazy;
        let in_check = pos.in_check();
        if !lazy && !pos.has_legal_move() {
            return if in_check { -MATE + ply as i32 } else { 0 };
        }
        if insufficient_material(pos) {
            return 0;
        }
        // Check extension: never drop into quiescence while in check, and look one ply further along forcing lines.
        let mut depth = if self.use_ext && in_check && ply < MAX_PLY / 2 { depth + 1 } else { depth };
        if depth <= 0 || ply >= MAX_PLY - 1 {
            return self.quiesce(pos, alpha, beta, ply, 0);
        }
        self.nodes += 1;
        let pv = beta - alpha > 1;

        let e = self.tt_probe(pos.hash);
        let none = Move::default();
        let excl = self.excluded[ply];
        let mut tt_move = none;
        if e.key == pos.hash {
            tt_move = e.mv;
            if ply > 0 && excl == none && (!pv || !self.use_pvs) && e.depth as i32 >= depth && e.score.abs() < MATE_BOUND {
                let s = e.score;
                if e.flag == EXACT || (e.flag == LOWER && s >= beta) || (e.flag == UPPER && s <= alpha) {
                    return s;
                }
            }
        }

        if self.use_iir && depth >= 4 && tt_move == none && !in_check && excl == none {
            depth -= 1; // nothing known about this node: search it cheaper, the next visit has a move to try first
        }

        // Static evaluation, needed at every node by the shallow-depth pruning below (otherwise computed only for null move).
        let need_static = self.use_rfp || self.use_fut || self.use_impr || self.use_corr;
        let raw_stat = if need_static && !in_check {
            if self.use_tt2 && !self.use_r50 && e.key == pos.hash && e.eval != NO_EVAL {
                e.eval as i32
            } else {
                self.evaluate(pos, ply)
            }
        } else {
            -INF
        };
        let stat = if self.use_corr && raw_stat != -INF {
            (raw_stat + self.corr[Self::corr_index(pos)] / CORR_GRAIN).clamp(-MATE_BOUND + 1, MATE_BOUND - 1)
        } else {
            raw_stat
        };
        self.stat_stack[ply] = stat;
        // Improving: the side to move stands better than at its previous turn. Unknown (in check then or now) counts as not.
        let improving = stat != -INF && ply >= 2 && self.stat_stack[ply - 2] != -INF && stat > self.stat_stack[ply - 2];
        let imp = (self.use_impr && improving) as i32;
        let not_imp = (self.use_impr && !improving) as i32;
        // Reverse futility: far above beta at shallow depth, so trust the evaluation.
        if self.use_rfp && !pv && !in_check && depth <= 7 && beta.abs() < MATE_BOUND && stat - 80 * (depth - imp) >= beta {
            return stat;
        }

        // Null-move pruning: if passing still beats beta, a real move will too (unsafe in zugzwang, so only with pieces left).
        if self.use_nmp && !pv && !in_check && can_null && depth >= 3 && ply > 0 && beta.abs() < MATE_BOUND && has_pieces(pos) {
            if (if need_static { stat } else { self.evaluate(pos, ply) }) >= beta {
                let r = 3 + depth / 6;
                let next = pos.make_null();
                self.null_acc(ply, &next);
                self.moved[ply] = NO_MOVED;
                self.hist.push(next.hash);
                let score = -self.search(&next, depth - 1 - r, -beta, -beta + 1, ply + 1, false);
                self.hist.pop();
                if self.stopped {
                    return 0;
                }
                if score >= beta {
                    return if score >= MATE_BOUND { beta } else { score };
                }
            }
        }

        let mut pseudo = MoveList::new();
        pos.pseudo_moves_into(&mut pseudo, false);

        // Singular test: search the other moves at half depth below the table score. If none comes near, the table move is
        // the only good one and gets one more ply; if they reach beta anyway, the node fails high without the full search.
        let mut sing_ext = 0;
        if self.use_sing && ply > 0 && ply < MAX_PLY / 2 && depth >= 6 && excl == none && e.key == pos.hash && tt_move != none
            && e.depth as i32 >= depth - 3 && e.flag != UPPER && e.score.abs() < MATE_BOUND
            && pseudo.as_slice().contains(&tt_move) && pos.is_legal_after(&pos.make(tt_move))
        {
            let sbeta = e.score - 2 * depth;
            self.excluded[ply] = tt_move;
            let s = self.search(pos, (depth - 1) / 2, sbeta - 1, sbeta, ply, false);
            self.excluded[ply] = none;
            if self.stopped {
                return 0;
            }
            if s < sbeta {
                sing_ext = 1;
            } else if !pv && sbeta >= beta {
                return sbeta;
            }
        }

        let alpha0 = alpha;
        let (mut best, mut best_move) = (-INF, Move::default());
        let mut scored = [(0i32, 0usize); 256];
        let n_pseudo = self.score_moves(pos, pseudo.as_slice(), tt_move, ply, &mut scored);
        let mut tried = [Move::default(); 48];
        let mut n_tried = 0;
        let mut n = 0usize;
        for &(ord, idx) in &scored[..n_pseudo] {
            let m = pseudo.moves[idx];
            let next = pos.make(m);
            if !pos.is_legal_after(&next) {
                continue;
            }
            if best_move == Move::default() {
                best_move = m;
            }
            let move_idx = n;
            n += 1;
            if m == excl {
                continue;
            }
            let quiet = pos.board[m.to as usize] == EMPTY && m.promo == 0 && !(pos.board[m.from as usize] as usize % 6 == PAWN_T && m.to == pos.ep);
            // Shallow-depth pruning of late quiet moves: by count (late-move pruning) and by hopeless static eval (futility).
            if self.use_fut && !pv && move_idx > 0 && quiet && !in_check && ord < 80_000 && best > -MATE_BOUND && depth <= 6 {
                if move_idx as i32 >= (4 + depth * depth) / (1 + not_imp) {
                    continue;
                }
                if depth <= 5 && stat + 100 + 90 * depth <= alpha && !next.in_check() {
                    continue;
                }
            }
            if self.use_seep && !pv && move_idx > 0 && !quiet && m.promo == 0 && !in_check && best > -MATE_BOUND && depth <= 6
                && see(pos, m) < -100 * depth && !next.in_check()
            {
                continue;
            }
            self.push_acc(ply, pos, m, &next);
            self.hist.push(next.hash);
            self.moved[ply] = pos.board[m.from as usize] as u16 * 64 + m.to as u16;
            let score = if move_idx == 0 || !self.use_pvs {
                let ext = if m == tt_move { sing_ext } else { 0 };
                -self.search(&next, depth - 1 + ext, -beta, -alpha, ply + 1, true)
            } else {
                // Late-move reduction for quiet, non-killer, non-checking moves far down the list; principal variation search:
                // null window first, full re-search only when the move might be better.
                let mut r = 0;
                if self.use_lmr && depth >= 3 && quiet && !in_check && move_idx >= 3 && ord < 80_000 && !next.in_check() {
                    r = LMR[(depth as usize).min(63)][move_idx.min(63)];
                    if pv {
                        r -= 1;
                    }
                    r += not_imp;
                    if self.use_hmal {
                        // `ord` is the history score here (quiet, not a killer)
                        if ord < -3000 {
                            r += 1;
                        } else if ord > 6000 {
                            r -= 1;
                        }
                    }
                    r = r.clamp(0, depth - 2);
                }
                let mut s = -self.search(&next, depth - 1 - r, -alpha - 1, -alpha, ply + 1, true);
                if s > alpha && r > 0 {
                    s = -self.search(&next, depth - 1, -alpha - 1, -alpha, ply + 1, true);
                }
                if s > alpha && s < beta && pv {
                    s = -self.search(&next, depth - 1, -beta, -alpha, ply + 1, true);
                }
                s
            };
            self.hist.pop();
            if self.stopped {
                return 0;
            }
            if score > best {
                best = score;
                best_move = m;
            }
            alpha = alpha.max(score);
            if alpha >= beta {
                if quiet {
                    if self.killers[ply][0] != m {
                        self.killers[ply][1] = self.killers[ply][0];
                        self.killers[ply][0] = m;
                    }
                    if self.use_hmal {
                        let bonus = (16 * depth * depth).min(1200);
                        let side = &mut self.history[pos.side];
                        let h = &mut side[m.from as usize][m.to as usize];
                        *h += bonus - *h * bonus / HIST_MAX;
                        for q in &tried[..n_tried] {
                            let h = &mut side[q.from as usize][q.to as usize];
                            *h -= bonus + *h * bonus / HIST_MAX;
                        }
                    } else {
                        let h = &mut self.history[pos.side][m.from as usize][m.to as usize];
                        *h = (*h + depth * depth).min(70_000);
                    }
                    if self.use_cont {
                        let bonus = (16 * depth * depth).min(1200);
                        if let Some(i) = self.cont_index(pos, m, ply) {
                            let h = &mut self.cont[i];
                            *h += bonus - *h * bonus / HIST_MAX;
                        }
                        for q in &tried[..n_tried] {
                            if let Some(i) = self.cont_index(pos, *q, ply) {
                                let h = &mut self.cont[i];
                                *h -= bonus + *h * bonus / HIST_MAX;
                            }
                        }
                    }
                }
                break;
            }
            if quiet && n_tried < tried.len() {
                tried[n_tried] = m;
                n_tried += 1;
            }
        }
        if excl != none {
            return if best == -INF { alpha0 } else { best }; // a partial search: nothing to store
        }
        if n == 0 {
            return if in_check { -MATE + ply as i32 } else { 0 };
        }
        let flag = if best <= alpha0 { UPPER } else if best >= beta { LOWER } else { EXACT };
        // Correction history: move the stored error for this pawn structure toward (search score - static eval), unless the
        // score is only a bound on the wrong side of the eval or the best move is a capture (its gain is not an eval error).
        if self.use_corr && raw_stat != -INF && best.abs() < MATE_BOUND
            && (flag == UPPER || (pos.board[best_move.to as usize] == EMPTY && best_move.promo == 0))
            && !(flag == LOWER && best <= raw_stat) && !(flag == UPPER && best >= raw_stat)
        {
            let w = (depth + 1).min(16);
            let c = &mut self.corr[Self::corr_index(pos)];
            *c = ((*c * (256 - w) + (best - raw_stat).clamp(-400, 400) * CORR_GRAIN * w) / 256).clamp(-CORR_LIMIT, CORR_LIMIT);
        }
        let stored_eval = if raw_stat != -INF { raw_stat as i16 } else { NO_EVAL };
        self.tt_store(pos.hash, best_move, best, stored_eval, depth.min(i8::MAX as i32) as i8, flag, false);
        best
    }

    /// Iterative deepening from `pos`; `game` = hashes of earlier positions in the game (oldest first, excluding `pos`).
    pub fn best_move(
        &mut self,
        pos: &Position,
        game: &[u64],
        max_depth: i32,
        time_ms: Option<u64>,
        mut info: impl FnMut(&Info),
    ) -> Option<Move> {
        let t0 = Instant::now();
        self.deadline = time_ms.map(|ms| t0 + std::time::Duration::from_millis(ms));
        self.stopped = false;
        self.nodes = 0;
        self.tt_age = self.tt_age.wrapping_add(1);
        self.killers = [[Move::default(); 2]; MAX_PLY];
        for side in self.history.iter_mut() {
            for row in side.iter_mut() {
                row.iter_mut().for_each(|h| *h /= 8);
            }
        }
        self.cont.iter_mut().for_each(|h| *h /= 2);
        self.stat_stack = [-INF; MAX_PLY + 1];
        self.moved = [NO_MOVED; MAX_PLY + 1];
        self.acc[0] = self.net.fresh(pos);
        self.acc_steps[0] = LazyStep { ready: true, is_null: false, mv: Move::default() };
        self.pos_stack[0] = *pos;
        self.hist.clear();
        self.hist.extend_from_slice(game);
        self.hist.push(pos.hash);

        let root = pos.legal_moves();
        if root.is_empty() {
            return None;
        }
        let mut best = root[0];
        let mut prev: i32 = 0;
        for depth in 1..=max_depth.min(MAX_PLY as i32 - 2) {
            let mut ordered = self.sorted(pos, root.clone(), best, 0);
            // Aspiration: search a narrow window around the last score, widening on a miss.
            let mut delta = 25;
            let (mut lo, mut hi) =
                if self.use_asp && depth >= 5 && prev.abs() < MATE_BOUND { (prev - delta, prev + delta) } else { (-INF, INF) };
            let (cur, cur_score) = loop {
                let (cur, score) = self.root(pos, &ordered, depth, lo, hi);
                if self.stopped {
                    break (cur, score);
                }
                delta *= 4;
                if score <= lo && lo > -INF {
                    lo = if delta > 500 { -INF } else { score - delta };
                } else if score >= hi && hi < INF {
                    hi = if delta > 500 { INF } else { score + delta };
                    best = cur; // proven better than the window: a safe move to keep if time runs out
                    let i = ordered.iter().position(|m| *m == cur).unwrap_or(0);
                    ordered[..=i].rotate_right(1);
                } else {
                    break (cur, score);
                }
            };
            if self.stopped {
                // Without use_tm: keep the last fully searched depth's move. With it: a move that finished its search in this
                // iteration is at least as good as the previous best, which was searched first.
                if self.use_tm && cur_score > -INF {
                    best = cur;
                }
                break;
            }
            best = cur;
            prev = cur_score;
            info(&Info { depth, score: cur_score, nodes: self.nodes, ms: t0.elapsed().as_millis(), best });
            if cur_score.abs() >= MATE_BOUND {
                break; // forced mate found
            }
            if self.use_tm && self.soft_ms.is_some_and(|soft| t0.elapsed().as_millis() as u64 >= soft) {
                break; // the next iteration would probably not finish
            }
        }
        Some(best)
    }

    /// One root iteration inside the window (lo, hi): best move and its score (-INF if none finished).
    fn root(&mut self, pos: &Position, moves: &[Move], depth: i32, lo: i32, hi: i32) -> (Move, i32) {
        let mut alpha = lo;
        let (mut cur, mut cur_score) = (moves[0], -INF);
        for &m in moves {
            let next = pos.make(m);
            self.push_acc(0, pos, m, &next);
            self.hist.push(next.hash);
            self.moved[0] = pos.board[m.from as usize] as u16 * 64 + m.to as u16;
            let first = cur_score == -INF;
            let mut score;
            if first || !self.use_pvs {
                score = -self.search(&next, depth - 1, -hi, -alpha, 1, true);
            } else {
                score = -self.search(&next, depth - 1, -alpha - 1, -alpha, 1, true);
                if score > alpha {
                    score = -self.search(&next, depth - 1, -hi, -alpha, 1, true);
                }
            }
            self.hist.pop();
            if self.stopped {
                break;
            }
            if first || score > alpha {
                cur = m;
                cur_score = score;
            }
            alpha = alpha.max(score);
            if alpha >= hi {
                break;
            }
        }
        (cur, cur_score)
    }
}

/// All pieces of both sides attacking `sq`, given the occupancy `occ` (so pieces behind a removed one are found).
fn attackers_to(pos: &Position, sq: usize, occ: u64) -> u64 {
    let b = &pos.bb;
    (PAWN[1][sq] & b[0][PAWN_T])
        | (PAWN[0][sq] & b[1][PAWN_T])
        | (KNIGHT[sq] & (b[0][KNIGHT_T] | b[1][KNIGHT_T]))
        | (KING[sq] & (b[0][KING_T] | b[1][KING_T]))
        | (bishop(sq, occ) & (b[0][BISHOP_T] | b[1][BISHOP_T] | b[0][QUEEN_T] | b[1][QUEEN_T]))
        | (rook(sq, occ) & (b[0][ROOK_T] | b[1][ROOK_T] | b[0][QUEEN_T] | b[1][QUEEN_T]))
}

/// Static exchange evaluation: material won or lost by `m` if both sides keep capturing on its target square with their
/// least valuable piece, each side free to stop. In SEE_VAL units. Pins and promotions during the exchange are ignored.
pub fn see(pos: &Position, m: Move) -> i32 {
    let (from, to) = (m.from as usize, m.to as usize);
    let mut on_sq = pos.board[from] as usize % 6; // the piece standing on `to` after the latest capture
    let mut occ = pos.all();
    let mut gain = [0i32; 32];
    let victim = pos.board[to];
    if victim != EMPTY {
        gain[0] = SEE_VAL[victim as usize % 6];
    } else if on_sq == PAWN_T && m.to == pos.ep {
        gain[0] = SEE_VAL[PAWN_T];
        occ ^= 1u64 << (if pos.side == WHITE { to - 8 } else { to + 8 });
    }
    if m.promo != 0 {
        gain[0] += SEE_VAL[m.promo as usize] - SEE_VAL[PAWN_T];
        on_sq = m.promo as usize;
    }
    occ ^= 1u64 << from;
    let b = &pos.bb;
    let diag = b[0][BISHOP_T] | b[1][BISHOP_T] | b[0][QUEEN_T] | b[1][QUEEN_T];
    let orth = b[0][ROOK_T] | b[1][ROOK_T] | b[0][QUEEN_T] | b[1][QUEEN_T];
    let mut att = attackers_to(pos, to, occ) & occ;
    let mut side = 1 - pos.side;
    let mut d = 0;
    loop {
        let mine = att & pos.occ[side];
        if mine == 0 {
            break;
        }
        let t = (0..6).find(|&t| mine & b[side][t] != 0).unwrap();
        if t == KING_T && att & pos.occ[1 - side] != 0 {
            break; // the king cannot capture into an attack
        }
        d += 1;
        gain[d] = SEE_VAL[on_sq] - gain[d - 1];
        on_sq = t;
        let piece = mine & b[side][t];
        occ ^= piece & piece.wrapping_neg();
        if t == PAWN_T || t == BISHOP_T || t == QUEEN_T {
            att |= bishop(to, occ) & diag;
        }
        if t == ROOK_T || t == QUEEN_T {
            att |= rook(to, occ) & orth;
        }
        att &= occ;
        side = 1 - side;
        if d >= 31 {
            break;
        }
    }
    while d > 0 {
        gain[d - 1] = -(-gain[d - 1]).max(gain[d]);
        d -= 1;
    }
    gain[0]
}

/// K vs K, K+minor vs K: no mate possible (same cases as python-chess's is_insufficient_material for these).
fn insufficient_material(pos: &Position) -> bool {
    let mut minors = 0;
    for c in 0..2 {
        let b = &pos.bb[c];
        if b[PAWN_T] | b[3] | b[4] != 0 {
            return false;
        }
        minors += (b[1] | b[2]).count_ones();
    }
    let _ = KING_T;
    minors <= 1
}

/// Side to move has a knight, bishop, rook or queen (null move is unsound in pawn-only endings: zugzwang).
fn has_pieces(pos: &Position) -> bool {
    let b = &pos.bb[pos.side];
    b[1] | b[2] | b[3] | b[4] != 0
}

/// Late-move reduction in plies by [depth][move number], the usual log-log shape.
static LMR: std::sync::LazyLock<[[i32; 64]; 64]> = std::sync::LazyLock::new(|| {
    let mut t = [[0; 64]; 64];
    for d in 1..64 {
        for n in 1..64 {
            t[d][n] = (0.75 + (d as f64).ln() * (n as f64).ln() / 2.25) as i32;
        }
    }
    t
});

#[cfg(test)]
mod tests {
    use super::*;
    use crate::net::tests::random_net;

    fn solve(fen: &str, depth: i32) -> (String, i32) {
        let net = random_net();
        let mut s = Searcher::new(&net, 16);
        let pos = Position::from_fen(fen).unwrap();
        let mut score = 0;
        let m = s.best_move(&pos, &[], depth, None, |i| score = i.score).unwrap();
        (m.uci(), score)
    }

    /// Mates must be found and scored as mates whatever the net says (pruning must not hide them).
    #[test]
    fn finds_mates() {
        for (fen, mv, depth) in [
            ("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1", "a1a8", 2),                                     // back rank, mate in 1
            ("r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5Q2/PPPP1PPP/RNB1K1NR w KQkq - 4 4", "f3f7", 2),      // scholar's mate
            ("r5k1/5ppp/8/8/8/8/3R1PPP/3R2K1 w - - 0 1", "d2d8", 4),                                 // mate in 2
            ("6k1/8/6K1/8/8/8/8/R7 w - - 0 1", "a1a8", 2),                                           // K+R, mate in 1
        ] {
            let (got, score) = solve(fen, depth);
            assert_eq!(got, mv, "{fen}");
            assert!(score >= MATE_BOUND, "{fen}: score {score}");
        }
    }

    /// Being mated is seen too: the only move that delays mate is chosen... here, the only legal-and-safe defence.
    #[test]
    fn sees_mate_against() {
        // Black to move; the back rank is weak, ...h6 (luft) or a rook guard is needed; any search must not report a win.
        let (_, score) = solve("6k1/5ppp/8/8/8/8/5PPP/R5K1 b - - 0 1", 4);
        assert!(score < MATE_BOUND);
    }

    /// Checkmate on halfmove 100 overrides the 50-move rule draw.
    #[test]
    fn fifty_move_mate_overrides_draw() {
        let (got, score) = solve("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 99 90", 2);
        assert_eq!(got, "a1a8");
        assert!(score >= MATE_BOUND, "score {score} should be mate, not 50-move draw");
    }

    #[test]
    fn static_exchange() {
        let see_of = |fen: &str, mv: &str| {
            let p = Position::from_fen(fen).unwrap();
            see(&p, p.parse_uci(mv).unwrap())
        };
        assert_eq!(see_of("4k3/8/8/3p4/8/8/3R4/4K3 w - - 0 1", "d2d5"), 100); // free pawn
        assert_eq!(see_of("4k3/8/4p3/3p4/8/8/3R4/4K3 w - - 0 1", "d2d5"), 100 - 500); // defended pawn, rook lost
        assert_eq!(see_of("4k3/8/4p3/3p4/4P3/8/8/4K3 w - - 0 1", "e4d5"), 0); // pawn trade
        assert_eq!(see_of("4k3/8/4p3/3p4/8/8/3R4/3RK3 w - - 0 1", "d2d5"), 100 - 500 + 100); // second rook recaptures
        assert_eq!(see_of("4k3/8/1n6/3p4/8/5B2/8/4K3 w - - 0 1", "f3d5"), 100 - 330); // knight recaptures the bishop
        assert_eq!(see_of("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1", "e5d6"), 100); // en passant
        assert_eq!(see_of("8/8/3k4/3p4/8/8/3Q4/4K3 w - - 0 1", "d2d5"), 100 - 950); // king recaptures an unprotected queen
        assert_eq!(see_of("8/8/3k4/3p4/8/8/3Q4/3RK3 w - - 0 1", "d2d5"), 100); // king may not recapture: the rook guards
    }

    /// The sprint switches must not hide mates or produce illegal moves.
    #[test]
    fn sprint_switches_keep_mates() {
        let net = random_net();
        for (fen, mv, depth) in [
            ("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1", "a1a8", 2),
            ("r5k1/5ppp/8/8/8/8/3R1PPP/3R2K1 w - - 0 1", "d2d8", 5),
            ("6k1/8/6K1/8/8/8/8/R7 w - - 0 1", "a1a8", 6),
        ] {
            let mut s = Searcher::new(&net, 16);
            (s.use_qsee, s.use_rfp, s.use_fut, s.use_hmal, s.use_asp, s.use_tm, s.use_qtt) = (true, true, true, true, true, true, true);
            (s.use_lazy, s.use_iir, s.use_seeo, s.use_seep, s.use_sing) = (true, true, true, true, true);
            (s.use_impr, s.use_corr, s.use_cont) = (true, true, true);
            let pos = Position::from_fen(fen).unwrap();
            let mut score = 0;
            let m = s.best_move(&pos, &[], depth, None, |i| score = i.score).unwrap();
            assert_eq!(m.uci(), mv, "{fen}");
            assert!(score >= MATE_BOUND, "{fen}: score {score}");
        }
    }

    /// Random games: every chosen move is legal (search with all pruning on, short time).
    #[test]
    fn legal_moves_in_random_play() {
        let net = random_net();
        let mut s = Searcher::new(&net, 16);
        let mut seed = 99u64;
        for _game in 0..3 {
            let mut pos = Position::startpos();
            let mut hist = Vec::new();
            for _ply in 0..80 {
                let legal = pos.legal_moves();
                if legal.is_empty() || pos.halfmove >= 100 {
                    break;
                }
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                let m = if seed % 3 == 0 { legal[(seed >> 8) as usize % legal.len()] } else { s.best_move(&pos, &hist, 4, None, |_| {}).unwrap() };
                assert!(legal.contains(&m));
                hist.push(pos.hash);
                pos = pos.make(m);
            }
        }
    }
}
