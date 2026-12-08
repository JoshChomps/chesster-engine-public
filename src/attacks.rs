//! Precomputed attack tables ("how the pieces move"), built at compile time.
//! Squares: a1 = 0 ... h8 = 63 (same as python-chess). Sliders use the classical ray method:
//! a precomputed ray per direction, cut at the first blocker.

pub type Bb = u64;

const fn bit(sq: i32) -> Bb {
    1u64 << sq
}

/// Squares reachable from `sq` by the given (file, rank) steps, one step each (knight, king).
const fn leaper(sq: i32, steps: &[(i32, i32)]) -> Bb {
    let (f, r) = (sq % 8, sq / 8);
    let mut bb = 0;
    let mut i = 0;
    while i < steps.len() {
        let (nf, nr) = (f + steps[i].0, r + steps[i].1);
        if nf >= 0 && nf < 8 && nr >= 0 && nr < 8 {
            bb |= bit(nr * 8 + nf);
        }
        i += 1;
    }
    bb
}

const KNIGHT_STEPS: [(i32, i32); 8] = [(1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2)];
const KING_STEPS: [(i32, i32); 8] = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)];
/// Ray directions: N, E, NE, NW (increasing square index), then S, W, SE, SW (decreasing).
const DIRS: [(i32, i32); 8] = [(0, 1), (1, 0), (1, 1), (-1, 1), (0, -1), (-1, 0), (1, -1), (-1, -1)];

const fn build_leaper(steps: &[(i32, i32)]) -> [Bb; 64] {
    let mut t = [0; 64];
    let mut sq = 0;
    while sq < 64 {
        t[sq] = leaper(sq as i32, steps);
        sq += 1;
    }
    t
}

const fn build_pawn() -> [[Bb; 64]; 2] {
    let mut t = [[0; 64]; 2];
    let mut sq = 0;
    while sq < 64 {
        t[0][sq] = leaper(sq as i32, &[(-1, 1), (1, 1)]); // white captures towards rank 8
        t[1][sq] = leaper(sq as i32, &[(-1, -1), (1, -1)]);
        sq += 1;
    }
    t
}

const fn build_rays() -> [[Bb; 64]; 8] {
    let mut t = [[0; 64]; 8];
    let mut d = 0;
    while d < 8 {
        let mut sq = 0;
        while sq < 64 {
            let (mut f, mut r) = (sq as i32 % 8, sq as i32 / 8);
            let mut bb = 0;
            loop {
                f += DIRS[d].0;
                r += DIRS[d].1;
                if f < 0 || f > 7 || r < 0 || r > 7 {
                    break;
                }
                bb |= bit(r * 8 + f);
            }
            t[d][sq] = bb;
            sq += 1;
        }
        d += 1;
    }
    t
}

pub static KNIGHT: [Bb; 64] = build_leaper(&KNIGHT_STEPS);
pub static KING: [Bb; 64] = build_leaper(&KING_STEPS);
/// PAWN[color][sq]: squares a pawn of `color` on `sq` attacks (color 0 = white).
pub static PAWN: [[Bb; 64]; 2] = build_pawn();
static RAYS: [[Bb; 64]; 8] = build_rays();

#[inline]
fn ray(d: usize, sq: usize, occ: Bb) -> Bb {
    let r = RAYS[d][sq];
    let blockers = r & occ;
    if blockers == 0 {
        return r;
    }
    let first = if d < 4 { blockers.trailing_zeros() } else { 63 - blockers.leading_zeros() } as usize;
    r ^ RAYS[d][first]
}

#[inline]
pub fn rook(sq: usize, occ: Bb) -> Bb {
    ray(0, sq, occ) | ray(1, sq, occ) | ray(4, sq, occ) | ray(5, sq, occ)
}

#[inline]
pub fn bishop(sq: usize, occ: Bb) -> Bb {
    ray(2, sq, occ) | ray(3, sq, occ) | ray(6, sq, occ) | ray(7, sq, occ)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn tables() {
        assert_eq!(KNIGHT[0].count_ones(), 2); // a1
        assert_eq!(KNIGHT[27].count_ones(), 8); // d4
        assert_eq!(KING[0].count_ones(), 3);
        assert_eq!(rook(0, 0).count_ones(), 14);
        assert_eq!(bishop(27, 0).count_ones(), 13);
        assert_eq!(rook(0, 1 << 8 | 1 << 1), (1 << 8) | (1 << 1)); // blocked both ways
    }
}
