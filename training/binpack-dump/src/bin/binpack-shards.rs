// binpack-shards: Stockfish .binpack files -> fixed-size row shards for the trainer (numpy .npy, memory-mappable).
//
// Usage: binpack-shards --out DIR [--every K] [--offset R] [--max N] [--val-every 50] [--shard-rows 50000000]
//                       [--max-score 10000] [--quiet] FILE.binpack [FILE2 ...]
//   --every K / --offset R  keep entry number i (counted over all files, from 1, as binpack-dump) when (i + R) % K == 0
//   --max N                 stop after N rows written (train + validation)
//   --val-every V           a row goes to validation when crc32(idx bytes + x byte) % V == 0 (same rule as binpack_data.py)
//   --max-score S           drop rows with |score| >= S (mate and tablebase range); VALUE_NONE (32002) is always dropped
//   --quiet                 drop rows where the side to move is in check or the stored move is a capture (as data.quiet_mask)
// Output: DIR/train_000.npy, train_001.npy, ..., DIR/val_000.npy, DIR/manifest.json.
// Row (72 bytes, little endian), numpy dtype in chesster/shards.py:
//   idx i16[32]  piece indices, side-to-move view, pad 768 (as data.fast_row)
//   score i16    Stockfish internal units, side to move (about 2.57 per UCI centipawn)
//   pol u16      stored move, from*64+to in the side-to-move frame
//   ply u16
//   x u8         castling / en-passant byte (as data.fast_extra)
//   flags u8     bits 0-1: result + 1 (0 loss, 1 draw, 2 win, side to move); bit 2: in check; bit 3: move is a capture
use std::fs::File;
use std::io::{BufWriter, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use sfbinpack::chess::{castling_rights::CastlingRights, color::Color, coords::Square, piece::Piece, piecetype::PieceType, position::Position};
use sfbinpack::CompressedTrainingDataEntryReader;

const VALUE_NONE: i16 = 32002;
const PAD: i16 = 768;
const ROW: usize = 72;
const HEADER: usize = 256; // .npy header, padded so it can be rewritten in place with the final row count
const DESCR: &str = "[('idx', '<i2', (32,)), ('score', '<i2'), ('pol', '<u2'), ('ply', '<u2'), ('x', 'u1'), ('flags', 'u1')]";

/// Piece indices, policy index, capture flag and castling / en-passant byte, read straight from the decoded position (no FEN
/// round trip, which cost about 10 us a row). Same values and the same piece order as chesster/data.py fast_row and
/// fast_extra on the FEN (tests/test_shards.py checks this row by row).
fn row_of(pos: &Position, uci: &str) -> Option<([i16; 32], u16, bool, u8)> {
    let black = pos.side_to_move() == Color::Black;
    let mut idx = [PAD; 32];
    let mut occ = [false; 64]; // in the side-to-move frame
    let mut pawn = [false; 64];
    let mut n = 0usize;
    for rank in (0..8u32).rev() {
        for file in 0..8u32 {
            let sq = rank * 8 + file;
            let p = pos.piece_at(Square::new(sq));
            if p == Piece::NONE {
                continue;
            }
            let pt = p.piece_type().ordinal() as i16;
            let own = (p.color() == Color::White) != black;
            let s = if black { sq ^ 56 } else { sq } as usize;
            if n >= 32 {
                return None;
            }
            idx[n] = ((if own { 0 } else { 6 }) + pt) * 64 + s as i16;
            occ[s] = true;
            pawn[s] = pt == 0;
            n += 1;
        }
    }
    let b = uci.as_bytes();
    if b.len() < 4 {
        return None;
    }
    let sq = |f: u8, r: u8| -> Option<usize> {
        let (f, r) = (f.checked_sub(b'a')?, r.checked_sub(b'1')?);
        if f < 8 && r < 8 { Some((f + 8 * r) as usize) } else { None }
    };
    let (mut f, mut t) = (sq(b[0], b[1])?, sq(b[2], b[3])?);
    if black {
        f ^= 56;
        t ^= 56;
    }
    let capture = occ[t] || (pawn[f] && f % 8 != t % 8);
    let cr = pos.castling_rights();
    let has = |r: CastlingRights| cr.contains(r) as u8;
    let (ok, oq, tk, tq) = if black {
        (CastlingRights::BLACK_KING_SIDE, CastlingRights::BLACK_QUEEN_SIDE, CastlingRights::WHITE_KING_SIDE, CastlingRights::WHITE_QUEEN_SIDE)
    } else {
        (CastlingRights::WHITE_KING_SIDE, CastlingRights::WHITE_QUEEN_SIDE, CastlingRights::BLACK_KING_SIDE, CastlingRights::BLACK_QUEEN_SIDE)
    };
    let mut x = has(ok) | has(oq) << 1 | has(tk) << 2 | has(tq) << 3;
    let ep = pos.ep_square();
    if ep != Square::NONE {
        let ef = (ep.index() % 8) as i32;
        let rank = if black { 3 } else { 4 }; // where a pawn of the side to move must stand to capture en passant
        let mine = Piece::new(PieceType::Pawn, pos.side_to_move());
        let at = |fl: i32| fl >= 0 && fl < 8 && pos.piece_at(Square::new(rank * 8 + fl as u32)) == mine;
        if at(ef - 1) || at(ef + 1) {
            x |= ((ef + 1) as u8) << 4;
        }
    }
    Some((idx, (f * 64 + t) as u16, capture, x))
}

struct Shards {
    dir: PathBuf,
    prefix: &'static str,
    per: u64,
    cur: Option<(BufWriter<File>, u64)>,
    files: Vec<(String, u64)>,
}

impl Shards {
    fn new(dir: &Path, prefix: &'static str, per: u64) -> Self {
        Shards { dir: dir.to_path_buf(), prefix, per, cur: None, files: Vec::new() }
    }

    fn header(rows: u64) -> Vec<u8> {
        let mut h = format!("{{'descr': {DESCR}, 'fortran_order': False, 'shape': ({rows},), }}");
        while h.len() < HEADER - 10 - 1 {
            h.push(' ');
        }
        h.push('\n');
        let mut out = b"\x93NUMPY\x01\x00".to_vec();
        out.extend_from_slice(&(h.len() as u16).to_le_bytes());
        out.extend_from_slice(h.as_bytes());
        assert_eq!(out.len(), HEADER);
        out
    }

    fn push(&mut self, row: &[u8; ROW]) {
        if self.cur.as_ref().map_or(true, |(_, n)| *n >= self.per) {
            self.close();
            let name = format!("{}_{:03}.npy", self.prefix, self.files.len());
            let mut w = BufWriter::with_capacity(1 << 22, File::create(self.dir.join(&name)).expect("create shard"));
            w.write_all(&Self::header(0)).unwrap();
            self.files.push((name, 0));
            self.cur = Some((w, 0));
        }
        let (w, n) = self.cur.as_mut().unwrap();
        w.write_all(row).unwrap();
        *n += 1;
    }

    fn close(&mut self) {
        if let Some((w, n)) = self.cur.take() {
            let mut f = w.into_inner().expect("flush shard");
            f.seek(SeekFrom::Start(0)).unwrap();
            f.write_all(&Self::header(n)).unwrap();
            self.files.last_mut().unwrap().1 = n;
        }
    }
}

fn main() {
    let (mut every, mut offset, mut max, mut val_every, mut per, mut max_score, mut quiet) =
        (1u64, 0u64, u64::MAX, 50u32, 50_000_000u64, 10000i32, false);
    let (mut out, mut files) = (None::<PathBuf>, Vec::new());
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut num = |name: &str| -> u64 { args.next().and_then(|v| v.parse().ok()).unwrap_or_else(|| panic!("{name} N")) };
        match a.as_str() {
            "--every" => every = num("--every"),
            "--offset" => offset = num("--offset"),
            "--max" => max = num("--max"),
            "--val-every" => val_every = num("--val-every") as u32,
            "--shard-rows" => per = num("--shard-rows"),
            "--max-score" => max_score = num("--max-score") as i32,
            "--quiet" => quiet = true,
            "--out" => out = args.next().map(PathBuf::from),
            _ => files.push(a),
        }
    }
    let Some(out) = out else {
        eprintln!("usage: binpack-shards --out DIR [--every K] [--offset R] [--max N] [--val-every V] [--shard-rows N] [--max-score S] [--quiet] FILE ...");
        std::process::exit(2);
    };
    if files.is_empty() || every == 0 || val_every == 0 {
        eprintln!("need at least one file; --every and --val-every must be positive");
        std::process::exit(2);
    }
    std::fs::create_dir_all(&out).expect("create --out");
    let (mut tr, mut va) = (Shards::new(&out, "train", per), Shards::new(&out, "val", per));
    let (mut seen, mut written, mut no_score, mut big, mut loud, mut bad) = (0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
    let t0 = std::time::Instant::now();
    let mut row = [0u8; ROW];
    'files: for f in &files {
        let file = File::open(f).unwrap_or_else(|e| panic!("{f}: {e}"));
        let mut reader = CompressedTrainingDataEntryReader::new(file).unwrap_or_else(|e| panic!("{f}: {e:?}"));
        while reader.has_next() {
            let e = reader.next();
            seen += 1;
            if (seen + offset) % every != 0 {
                continue;
            }
            if e.score == VALUE_NONE {
                no_score += 1;
                continue;
            }
            if (e.score as i32).abs() >= max_score {
                big += 1;
                continue;
            }
            let Some((idx, pol, capture, x)) = row_of(&e.pos, &e.mv.as_uci()) else {
                bad += 1;
                continue;
            };
            let check = e.pos.is_checked(e.pos.side_to_move());
            if quiet && (check || capture) {
                loud += 1;
                continue;
            }
            for (k, v) in idx.iter().enumerate() {
                row[2 * k..2 * k + 2].copy_from_slice(&v.to_le_bytes());
            }
            row[64..66].copy_from_slice(&e.score.to_le_bytes());
            row[66..68].copy_from_slice(&pol.to_le_bytes());
            row[68..70].copy_from_slice(&e.ply.to_le_bytes());
            row[70] = x;
            row[71] = ((e.result.clamp(-1, 1) + 1) as u8) | (check as u8) << 2 | (capture as u8) << 3;
            let mut h = crc32fast::Hasher::new();
            h.update(&row[..64]);
            h.update(&[x]);
            if h.finalize() % val_every == 0 { va.push(&row) } else { tr.push(&row) }
            written += 1;
            if written % 10_000_000 == 0 {
                eprintln!("  {written} rows written, {seen} entries read, {:.0} s", t0.elapsed().as_secs_f64());
            }
            if written >= max {
                break 'files;
            }
        }
    }
    tr.close();
    va.close();
    let list = |s: &Shards| s.files.iter().map(|(n, r)| format!("{{\"file\": \"{n}\", \"rows\": {r}}}")).collect::<Vec<_>>().join(", ");
    let sum = |s: &Shards| s.files.iter().map(|(_, r)| r).sum::<u64>();
    let manifest = format!(
        "{{\"format\": \"chesster-shards-1\", \"row_bytes\": {ROW}, \"sources\": {:?}, \"every\": {every}, \"offset\": {offset}, \
         \"val_every\": {val_every}, \"max_score\": {max_score}, \"quiet\": {quiet}, \"entries_read\": {seen}, \"no_score\": {no_score}, \
         \"over_max_score\": {big}, \"dropped_not_quiet\": {loud}, \"unreadable\": {bad}, \"train_rows\": {}, \"val_rows\": {}, \
         \"train\": [{}], \"val\": [{}], \"seconds\": {:.0}}}\n",
        files, sum(&tr), sum(&va), list(&tr), list(&va), t0.elapsed().as_secs_f64());
    std::fs::write(out.join("manifest.json"), &manifest).expect("write manifest");
    eprintln!("{manifest}");
}
