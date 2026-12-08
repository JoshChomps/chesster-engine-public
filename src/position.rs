//! Board state, FEN, copy-make move application, legal move generation, Zobrist hash.
//! Copy-make (each move returns a new Position) avoids unmake bugs; the struct is small enough that copying is cheap.

use crate::attacks::{bishop, rook, Bb, KING, KNIGHT, PAWN};

pub const WHITE: usize = 0;
pub const BLACK: usize = 1;
pub const PAWN_T: usize = 0;
pub const KNIGHT_T: usize = 1;
pub const BISHOP_T: usize = 2;
pub const ROOK_T: usize = 3;
pub const QUEEN_T: usize = 4;
pub const KING_T: usize = 5;
pub const EMPTY: u8 = 0xFF;

const WK: u8 = 1;
const WQ: u8 = 2;
const BK: u8 = 4;
const BQ: u8 = 8;

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Move {
    pub from: u8,
    pub to: u8,
    /// 0 = none, else piece type (KNIGHT_T..=QUEEN_T)
    pub promo: u8,
}

/// Stack-allocated move list (zero heap allocations on the search hot path).
pub struct MoveList {
    pub moves: [Move; 256],
    pub len: usize,
}

impl MoveList {
    #[inline]
    pub fn new() -> Self {
        Self { moves: [Move::default(); 256], len: 0 }
    }
    #[inline]
    pub fn push(&mut self, m: Move) {
        debug_assert!(self.len < 256);
        self.moves[self.len] = m;
        self.len += 1;
    }
    #[inline]
    pub fn as_slice(&self) -> &[Move] {
        &self.moves[..self.len]
    }
}

pub trait MoveSink {
    fn push_move(&mut self, m: Move);
}

impl MoveSink for Vec<Move> {
    #[inline]
    fn push_move(&mut self, m: Move) {
        self.push(m);
    }
}

impl MoveSink for MoveList {
    #[inline]
    fn push_move(&mut self, m: Move) {
        self.push(m);
    }
}

impl Move {
    pub fn uci(&self) -> String {
        let sq = |s: u8| format!("{}{}", (b'a' + s % 8) as char, (b'1' + s / 8) as char);
        let p = match self.promo as usize {
            KNIGHT_T => "n",
            BISHOP_T => "b",
            ROOK_T => "r",
            QUEEN_T => "q",
            _ => "",
        };
        format!("{}{}{}", sq(self.from), sq(self.to), p)
    }
}

// ---- Zobrist keys from a fixed-seed xorshift, built at compile time ----
const fn xorshift(mut x: u64) -> u64 {
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    x
}

struct Keys {
    piece: [[u64; 64]; 12],
    castle: [u64; 16],
    ep: [u64; 8],
    side: u64,
}

const fn build_keys() -> Keys {
    let mut s = 0x9E37_79B9_7F4A_7C15u64;
    let mut k = Keys { piece: [[0; 64]; 12], castle: [0; 16], ep: [0; 8], side: 0 };
    let mut p = 0;
    while p < 12 {
        let mut q = 0;
        while q < 64 {
            s = xorshift(s);
            k.piece[p][q] = s;
            q += 1;
        }
        p += 1;
    }
    let mut i = 0;
    while i < 16 {
        s = xorshift(s);
        k.castle[i] = s;
        i += 1;
    }
    i = 0;
    while i < 8 {
        s = xorshift(s);
        k.ep[i] = s;
        i += 1;
    }
    k.side = xorshift(s);
    k
}

static KEYS: Keys = build_keys();

/// Castling rights that survive a move touching each square (king and rook home squares clear rights).
const fn build_castle_mask() -> [u8; 64] {
    let mut m = [0x0F; 64];
    m[4] = !(WK | WQ) & 0x0F;
    m[0] = !WQ & 0x0F;
    m[7] = !WK & 0x0F;
    m[60] = !(BK | BQ) & 0x0F;
    m[56] = !BQ & 0x0F;
    m[63] = !BK & 0x0F;
    m
}
static CASTLE_MASK: [u8; 64] = build_castle_mask();

#[derive(Clone, Copy)]
pub struct Position {
    pub bb: [[Bb; 6]; 2],
    pub occ: [Bb; 2],
    /// Mailbox: EMPTY or color * 6 + piece type
    pub board: [u8; 64],
    pub side: usize,
    pub castling: u8,
    /// En-passant target square, or 64 for none
    pub ep: u8,
    pub halfmove: u16,
    pub fullmove: u16,
    pub hash: u64,
}

impl Position {
    pub fn startpos() -> Position {
        Position::from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1").unwrap()
    }

    pub fn from_fen(fen: &str) -> Result<Position, String> {
        let f: Vec<&str> = fen.split_whitespace().collect();
        if f.len() < 4 {
            return Err(format!("bad FEN: {fen}"));
        }
        let mut p = Position {
            bb: [[0; 6]; 2],
            occ: [0; 2],
            board: [EMPTY; 64],
            side: WHITE,
            castling: 0,
            ep: 64,
            halfmove: 0,
            fullmove: 1,
            hash: 0,
        };
        let (mut r, mut c) = (7i32, 0i32);
        for ch in f[0].chars() {
            match ch {
                '/' => {
                    if c != 8 {
                        return Err(format!("bad FEN board (rank {} has {c} squares): {fen}", r + 1));
                    }
                    r -= 1;
                    c = 0;
                }
                '1'..='8' => c += ch as i32 - '0' as i32,
                _ => {
                    let t = "pnbrqk".find(ch.to_ascii_lowercase()).ok_or(format!("bad piece {ch}"))?;
                    let color = if ch.is_ascii_uppercase() { WHITE } else { BLACK };
                    if !(0..8).contains(&r) || !(0..8).contains(&c) {
                        return Err(format!("bad FEN board: {fen}"));
                    }
                    p.put(color, t, (r * 8 + c) as usize);
                    c += 1;
                }
            }
            if c > 8 {
                return Err(format!("bad FEN board (rank {} too long): {fen}", r + 1));
            }
        }
        if r != 0 || c != 8 {
            return Err(format!("bad FEN board (needs 8 ranks of 8 squares): {fen}"));
        }
        p.side = match f[1] {
            "w" => WHITE,
            "b" => BLACK,
            s => return Err(format!("bad side to move {s}: {fen}")),
        };
        // The move generator assumes one king per side, no pawns on the first or last rank, and a side not to move that is
        // not in check (else a king could be captured). Reject anything else instead of crashing later.
        for color in [WHITE, BLACK] {
            if p.bb[color][KING_T].count_ones() != 1 {
                return Err(format!("FEN needs exactly one king per side: {fen}"));
            }
        }
        if (p.bb[WHITE][PAWN_T] | p.bb[BLACK][PAWN_T]) & 0xFF00_0000_0000_00FF != 0 {
            return Err(format!("pawn on the first or last rank: {fen}"));
        }
        if p.attacked(p.king_sq(1 - p.side), p.side) {
            return Err(format!("side not to move is in check: {fen}"));
        }
        for ch in f[2].chars() {
            p.castling |= match ch {
                'K' => WK,
                'Q' => WQ,
                'k' => BK,
                'q' => BQ,
                '-' => 0,
                _ => return Err(format!("bad castling rights {}: {fen}", f[2])),
            };
        }
        // Keep only castling rights whose king and rook stand on their home squares (castling code moves them blindly).
        let bbs = p.bb;
        let home = |color: usize, t: usize, sq: usize| bbs[color][t] >> sq & 1 != 0;
        for (right, color, king, rook) in [(WK, WHITE, 4, 7), (WQ, WHITE, 4, 0), (BK, BLACK, 60, 63), (BQ, BLACK, 60, 56)] {
            if p.castling & right != 0 && !(home(color, KING_T, king) && home(color, ROOK_T, rook)) {
                p.castling &= !right;
            }
        }
        if f[3] != "-" {
            let b = f[3].as_bytes();
            if b.len() != 2 || !(b'a'..=b'h').contains(&b[0]) || !(b'1'..=b'8').contains(&b[1]) {
                return Err(format!("bad ep square in FEN: {fen}"));
            }
            let sq = (b[1] - b'1') * 8 + (b[0] - b'a');
            // Keep the ep square only where a pawn can just have made a double step past it; otherwise ignore it.
            let (rank, pusher) = if p.side == WHITE { (5, sq as i32 - 8) } else { (2, sq as i32 + 8) };
            if sq / 8 == rank && p.board[sq as usize] == EMPTY && home(1 - p.side, PAWN_T, pusher as usize) {
                p.ep = sq;
            }
        }
        p.halfmove = f.get(4).and_then(|s| s.parse().ok()).unwrap_or(0);
        p.fullmove = f.get(5).and_then(|s| s.parse().ok()).unwrap_or(1);
        p.hash ^= KEYS.castle[p.castling as usize];
        if p.side == BLACK {
            p.hash ^= KEYS.side;
        }
        p.hash ^= p.ep_key();
        Ok(p)
    }

    #[inline]
    fn put(&mut self, color: usize, t: usize, sq: usize) {
        let b = 1u64 << sq;
        self.bb[color][t] |= b;
        self.occ[color] |= b;
        self.board[sq] = (color * 6 + t) as u8;
        self.hash ^= KEYS.piece[color * 6 + t][sq];
    }

    #[inline]
    fn remove(&mut self, sq: usize) {
        let code = self.board[sq] as usize;
        let (color, t) = (code / 6, code % 6);
        let b = 1u64 << sq;
        self.bb[color][t] &= !b;
        self.occ[color] &= !b;
        self.board[sq] = EMPTY;
        self.hash ^= KEYS.piece[code][sq];
    }

    /// Ep file key only when a pawn of the side to move could capture there (like python-chess / polyglot).
    #[inline]
    fn ep_key(&self) -> u64 {
        if self.ep < 64 && PAWN[1 - self.side][self.ep as usize] & self.bb[self.side][PAWN_T] != 0 {
            KEYS.ep[(self.ep % 8) as usize]
        } else {
            0
        }
    }

    #[inline]
    pub fn all(&self) -> Bb {
        self.occ[0] | self.occ[1]
    }

    #[inline]
    pub fn king_sq(&self, color: usize) -> usize {
        self.bb[color][KING_T].trailing_zeros() as usize
    }

    /// Is `sq` attacked by `by`?
    #[inline]
    pub fn attacked(&self, sq: usize, by: usize) -> bool {
        let b = &self.bb[by];
        let occ = self.all();
        PAWN[1 - by][sq] & b[PAWN_T] != 0
            || KNIGHT[sq] & b[KNIGHT_T] != 0
            || KING[sq] & b[KING_T] != 0
            || bishop(sq, occ) & (b[BISHOP_T] | b[QUEEN_T]) != 0
            || rook(sq, occ) & (b[ROOK_T] | b[QUEEN_T]) != 0
    }

    #[inline]
    pub fn in_check(&self) -> bool {
        self.attacked(self.king_sq(self.side), 1 - self.side)
    }

    #[inline]
    pub fn piece_type_at(&self, sq: usize) -> Option<usize> {
        let c = self.board[sq];
        (c != EMPTY).then(|| c as usize % 6)
    }

    #[inline]
    pub fn is_capture(&self, m: Move) -> bool {
        self.board[m.to as usize] != EMPTY
            || (m.to == self.ep && self.board[m.from as usize] as usize % 6 == PAWN_T)
    }

    /// Apply a (pseudo-legal) move, returning the new position.
    pub fn make(&self, m: Move) -> Position {
        let mut p = *self;
        let (from, to) = (m.from as usize, m.to as usize);
        let us = self.side;
        let t = self.board[from] as usize % 6;
        let mut capture = false;
        p.hash ^= self.ep_key() ^ KEYS.castle[self.castling as usize];
        if p.board[to] != EMPTY {
            p.remove(to);
            capture = true;
        } else if t == PAWN_T && to as u8 == self.ep {
            p.remove(if us == WHITE { to - 8 } else { to + 8 });
            capture = true;
        }
        p.remove(from);
        p.put(us, if m.promo != 0 { m.promo as usize } else { t }, to);
        if t == KING_T && from.abs_diff(to) == 2 {
            let (rf, rt) = if to > from { (from + 3, from + 1) } else { (from - 4, from - 1) };
            p.remove(rf);
            p.put(us, ROOK_T, rt);
        }
        p.castling &= CASTLE_MASK[from] & CASTLE_MASK[to];
        p.ep = if t == PAWN_T && from.abs_diff(to) == 16 { ((from + to) / 2) as u8 } else { 64 };
        p.halfmove = if t == PAWN_T || capture { 0 } else { self.halfmove + 1 };
        if us == BLACK {
            p.fullmove += 1;
        }
        p.side = 1 - us;
        p.hash ^= KEYS.side ^ KEYS.castle[p.castling as usize] ^ p.ep_key();
        p
    }

    /// Pass the turn (for null-move pruning later).
    pub fn make_null(&self) -> Position {
        let mut p = *self;
        p.hash ^= self.ep_key() ^ KEYS.side;
        p.ep = 64;
        p.side = 1 - self.side;
        p.halfmove += 1;
        p
    }

    fn push_targets(&self, from: usize, mut targets: Bb, out: &mut impl MoveSink) {
        while targets != 0 {
            let to = targets.trailing_zeros() as u8;
            targets &= targets - 1;
            out.push_move(Move { from: from as u8, to, promo: 0 });
        }
    }

    /// Pseudo-legal moves into a `Vec<Move>` (public convenience wrapper).
    pub fn pseudo_moves(&self, out: &mut Vec<Move>, captures_only: bool) {
        self.pseudo_moves_into(out, captures_only);
    }

    /// Pseudo-legal moves (may leave own king in check). `captures_only` also keeps promotions.
    pub fn pseudo_moves_into(&self, out: &mut impl MoveSink, captures_only: bool) {
        let us = self.side;
        let them = 1 - us;
        let own = self.occ[us];
        let enemy = self.occ[them];
        let occ = own | enemy;
        let mask = if captures_only { enemy } else { !own };

        // pawns
        let mut pawns = self.bb[us][PAWN_T];
        let (fwd, start_rank, promo_rank): (i32, usize, usize) = if us == WHITE { (8, 1, 7) } else { (-8, 6, 0) };
        let ep_bb = if self.ep < 64 { 1u64 << self.ep } else { 0 };
        while pawns != 0 {
            let from = pawns.trailing_zeros() as usize;
            pawns &= pawns - 1;
            let push_promo = |to: usize, out: &mut dyn FnMut(Move)| {
                if to / 8 == promo_rank {
                    for pt in [QUEEN_T, KNIGHT_T, ROOK_T, BISHOP_T] {
                        out(Move { from: from as u8, to: to as u8, promo: pt as u8 });
                    }
                } else {
                    out(Move { from: from as u8, to: to as u8, promo: 0 });
                }
            };
            let one = (from as i32 + fwd) as usize;
            if occ & (1 << one) == 0 && (!captures_only || one / 8 == promo_rank) {
                push_promo(one, &mut |m| out.push_move(m));
                if !captures_only && from / 8 == start_rank {
                    let two = (one as i32 + fwd) as usize;
                    if occ & (1 << two) == 0 {
                        out.push_move(Move { from: from as u8, to: two as u8, promo: 0 });
                    }
                }
            }
            let mut caps = PAWN[us][from] & (enemy | ep_bb);
            while caps != 0 {
                let to = caps.trailing_zeros() as usize;
                caps &= caps - 1;
                push_promo(to, &mut |m| out.push_move(m));
            }
        }
        // pieces
        for (t, f) in [(KNIGHT_T, 0), (BISHOP_T, 1), (ROOK_T, 2), (QUEEN_T, 3), (KING_T, 4)] {
            let mut pcs = self.bb[us][t];
            while pcs != 0 {
                let from = pcs.trailing_zeros() as usize;
                pcs &= pcs - 1;
                let att = match f {
                    0 => KNIGHT[from],
                    1 => bishop(from, occ),
                    2 => rook(from, occ),
                    3 => bishop(from, occ) | rook(from, occ),
                    _ => KING[from],
                };
                self.push_targets(from, att & mask, out);
            }
        }
        // castling: rights, empty path, king not in check and not passing through an attacked square
        if !captures_only {
            let (k_side, q_side, base) = if us == WHITE { (WK, WQ, 0usize) } else { (BK, BQ, 56usize) };
            let ks = base + 4;
            if self.castling & (k_side | q_side) != 0 && !self.attacked(ks, them) {
                if self.castling & k_side != 0
                    && occ & (0b11 << (base + 5)) == 0
                    && !self.attacked(base + 5, them)
                    && !self.attacked(base + 6, them)
                {
                    out.push_move(Move { from: ks as u8, to: (base + 6) as u8, promo: 0 });
                }
                if self.castling & q_side != 0
                    && occ & (0b111 << (base + 1)) == 0
                    && !self.attacked(base + 3, them)
                    && !self.attacked(base + 2, them)
                {
                    out.push_move(Move { from: ks as u8, to: (base + 2) as u8, promo: 0 });
                }
            }
        }
    }

    /// True if at least one legal move exists (stops on the first legal move).
    pub fn has_legal_move(&self) -> bool {
        let mut list = MoveList::new();
        self.pseudo_moves_into(&mut list, false);
        list.as_slice().iter().any(|&m| self.is_legal_after(&self.make(m)))
    }

    /// Does this pseudo-legal move leave the mover's king safe?
    #[inline]
    pub fn is_legal_after(&self, next: &Position) -> bool {
        !next.attacked(next.king_sq(self.side), next.side)
    }

    pub fn legal_moves(&self) -> Vec<Move> {
        let mut pseudo = MoveList::new();
        self.pseudo_moves_into(&mut pseudo, false);
        pseudo.as_slice().iter().copied().filter(|&m| self.is_legal_after(&self.make(m))).collect()
    }

    pub fn parse_uci(&self, s: &str) -> Option<Move> {
        self.legal_moves().into_iter().find(|m| m.uci() == s)
    }

    pub fn perft(&self, depth: u32) -> u64 {
        if depth == 0 {
            return 1;
        }
        let mut pseudo = MoveList::new();
        self.pseudo_moves_into(&mut pseudo, false);
        let mut n = 0;
        for &m in pseudo.as_slice() {
            let next = self.make(m);
            if self.is_legal_after(&next) {
                n += if depth == 1 { 1 } else { next.perft(depth - 1) };
            }
        }
        n
    }

    /// Recompute the hash from scratch (tests that incremental updates are right).
    pub fn full_hash(&self) -> u64 {
        let mut h = 0;
        for sq in 0..64 {
            if self.board[sq] != EMPTY {
                h ^= KEYS.piece[self.board[sq] as usize][sq];
            }
        }
        h ^= KEYS.castle[self.castling as usize] ^ self.ep_key();
        if self.side == BLACK {
            h ^= KEYS.side;
        }
        h
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn malformed_fens_are_rejected_not_panicking() {
        for fen in [
            "8/8/8/8/8/8/8/8 w - - 0 1",                // no kings
            "4k3/8/8/8/8/8/8/8 w - - 0 1",              // one king
            "4k3/8/8/8/8/8/8/4K2K w - - 0 1",           // two white kings
            "P3k3/8/8/8/8/8/8/4K3 w - - 0 1",           // pawn on the last rank
            "4k2R/8/8/8/8/8/8/4K3 w - - 0 1",           // black (not to move) in check
            "rnbqkbnr/pppppppp/8/8/8/8 w KQkq - 0 1",   // six ranks
            "4k3/8/8/8/8/8/8/4K3 w - z9 0 1",           // bad ep square
            "4k3/8/8/8/8/8/8/4K3 w - e 0 1",            // short ep square
            "4k3/8/8/8/8/8/8/4K3 x - - 0 1",            // bad side
            "4k3/8/8/8/8/8/8/4K3 w X - 0 1",            // bad castling letter
            "4k3/9/8/8/8/8/8/4K3 w - - 0 1",            // bad digit
            "4k3/8/8/8/8/8/8/4K3 w",                    // too few fields
        ] {
            assert!(Position::from_fen(fen).is_err(), "accepted {fen}");
        }
    }

    #[test]
    fn impossible_castling_and_ep_are_dropped() {
        let bare = Position::from_fen("4k3/8/8/8/8/8/8/4K3 w - - 0 1").unwrap();
        let p = Position::from_fen("4k3/8/8/8/8/8/8/4K3 w KQkq e6 0 1").unwrap();
        assert_eq!((p.castling, p.ep, p.hash), (0, 64, bare.hash));
        assert_eq!(p.perft(3), bare.perft(3));
        let q = Position::from_fen("4k2r/8/8/8/8/8/8/R3K3 w KQkq - 0 1").unwrap();
        assert_eq!(q.castling, WQ | BK);
        let e = Position::from_fen("rnbqkbnr/ppp1pppp/8/3pP3/8/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 3").unwrap();
        assert_eq!(e.ep, 43);
        let s = Position::from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1").unwrap();
        assert_eq!((s.hash, s.castling), (Position::startpos().hash, Position::startpos().castling));
    }
}
