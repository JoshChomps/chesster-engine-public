// binpack-dump: Stockfish .binpack training data -> text rows, one position per line:
//     fen;uci_move;score;ply;result
// score: centipawns in Stockfish's internal units, side to move's view. result: -1 / 0 / 1 for the side to move.
// Usage: binpack-dump [--max N] [--every K] FILE.binpack [FILE2.binpack ...]   (rows on stdout, counts on stderr)
//   --max N    stop after N rows written          --every K  write one row in K (the rest are still decoded: the format is a chain)
// Rows whose score is Stockfish's VALUE_NONE (32002) are skipped. Read by chesster/binpack_data.py.
use std::fs::File;
use std::io::{BufWriter, Write};

use sfbinpack::CompressedTrainingDataEntryReader;

const VALUE_NONE: i16 = 32002;

fn main() {
    let mut max = u64::MAX;
    let mut every = 1u64;
    let mut files = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--max" => max = args.next().and_then(|v| v.parse().ok()).expect("--max N"),
            "--every" => every = args.next().and_then(|v| v.parse().ok()).expect("--every K"),
            _ => files.push(a),
        }
    }
    if files.is_empty() || every == 0 {
        eprintln!("usage: binpack-dump [--max N] [--every K] FILE.binpack ...");
        std::process::exit(2);
    }
    let stdout = std::io::stdout();
    let mut out = BufWriter::with_capacity(1 << 20, stdout.lock());
    let (mut read, mut written, mut skipped) = (0u64, 0u64, 0u64);
    'files: for f in &files {
        let file = File::open(f).unwrap_or_else(|e| panic!("{f}: {e}"));
        let mut reader = CompressedTrainingDataEntryReader::new(file).unwrap_or_else(|e| panic!("{f}: {e:?}"));
        while reader.has_next() {
            let e = reader.next();
            read += 1;
            if e.score == VALUE_NONE {
                skipped += 1;
                continue;
            }
            if read % every != 0 {
                continue;
            }
            let fen = match e.pos.fen() {
                Ok(s) => s,
                Err(_) => {
                    skipped += 1;
                    continue;
                }
            };
            if writeln!(out, "{};{};{};{};{}", fen, e.mv.as_uci(), e.score, e.ply, e.result).is_err() {
                break 'files; // reader closed the pipe
            }
            written += 1;
            if written >= max {
                break 'files;
            }
        }
    }
    let _ = out.flush();
    eprintln!("read={read} written={written} skipped={skipped}");
}
