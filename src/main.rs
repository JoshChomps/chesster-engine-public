//! Chesster: a UCI chess engine with a small neural-network evaluation and alpha-beta search.
//!
//!   chesster [uci] [--net X.chnet] [--hash MB]   UCI engine (the default without arguments, as GUIs start engines).
//!       Without --net it uses the net built into the executable; `setoption name EvalFile value X` also works.
//!   chesster bench [net.chnet] [depth]   fixed-depth search of 10 positions: node count (a build signature) and speed
//!   chesster perft <depth> [fen]     count move sequences, with per-move breakdown ("divide")
//!   chesster perft-suite [--deep]    the published perft table (chessprogramming.org), plus timings
//!   chesster eval [net.chnet]        read FENs from stdin, print the value logit (side to move) per line
//!   chesster eval-bench [net.chnet]  speed of incremental accumulator updates + evaluation along random games
//!   chesster drift [net.chnet]       accumulator drift over long games (0 with the integer accumulator)

mod attacks;
#[allow(dead_code)] // search-side helpers (in_check, make_null, ...) are used from step 3 on
mod net;
#[allow(dead_code)]
mod position;
mod search;
mod uci;

use net::Net;
use position::Position;
use std::io::BufRead;
use std::time::Instant;

/// Published perft table (chessprogramming.org "Perft Results" positions 1-5), then deeper checks.
const SUITE: &[(&str, u32, u64)] = &[
    ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 4, 197281),
    ("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 3, 97862),
    ("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 5, 674624),
    ("r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", 4, 422333),
    ("rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", 3, 62379),
];
const DEEP: &[(&str, u32, u64)] = &[
    ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 6, 119060324),
    ("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 5, 193690690),
    ("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 7, 178633661),
    ("r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", 5, 15833292),
    ("rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", 5, 89941194),
    ("r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10", 5, 164075551),
];

fn suite(deep: bool) -> bool {
    let mut ok = true;
    let mut total = 0u64;
    let t0 = Instant::now();
    for &(fen, d, want) in SUITE.iter().chain(if deep { DEEP } else { &[] }) {
        let t = Instant::now();
        let got = Position::from_fen(fen).unwrap().perft(d);
        total += got;
        let good = got == want;
        ok &= good;
        println!("perft {d}: {got:>10} expected {want:>10} {} {:.2}s  {fen}", if good { "OK      " } else { "MISMATCH" }, t.elapsed().as_secs_f64());
    }
    let s = t0.elapsed().as_secs_f64();
    println!("{} nodes in {s:.2}s = {:.1}M nodes/s", total, total as f64 / s / 1e6);
    println!("{}", if ok { "ALL MATCH" } else { "FAILED" });
    ok
}

/// Random games: one incremental accumulator update + one evaluation per move, the work a search does per node.
fn eval_bench(net: &Net) {
    let mut seed = 1u64;
    let (mut n, mut sink) = (0u64, 0f32);
    let t = Instant::now();
    while t.elapsed().as_secs_f64() < 3.0 {
        let mut p = Position::startpos();
        let mut acc = net.fresh(&p);
        let mut next = acc.clone();
        for _ in 0..120 {
            let moves = p.legal_moves();
            if moves.is_empty() {
                break;
            }
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let m = moves[(seed % moves.len() as u64) as usize];
            let q = p.make(m);
            net.update(&acc, &mut next, &p, m, &q);
            std::mem::swap(&mut acc, &mut next);
            p = q;
            sink += net.evaluate(&p, &acc);
            n += 1;
        }
    }
    let s = t.elapsed().as_secs_f64();
    // split: evaluation alone on a fixed accumulator, and update alone
    let p = Position::startpos();
    let acc = net.fresh(&p);
    let t2 = Instant::now();
    for _ in 0..2000 {
        sink += net.evaluate(&p, &acc);
    }
    let ev = t2.elapsed().as_secs_f64() / 2000.0 * 1e6;
    let m = p.legal_moves()[0];
    let q = p.make(m);
    let mut out = acc.clone();
    let t3 = Instant::now();
    for _ in 0..20000 {
        net.update(&acc, &mut out, &p, m, &q);
        sink += out.v[0][0] as f32;
    }
    let up = t3.elapsed().as_secs_f64() / 20000.0 * 1e6;
    println!("  evaluate {ev:.1} us, update {up:.2} us");
    println!("net h0={} layers={}: {n} update+evals in {s:.2}s = {:.0} per second (checksum {sink:.3})", net.h0, net.layers.len() + 1, n as f64 / s);
}

/// Accumulator drift: incremental updates over whole random games (up to 1000 plies, no refresh) vs a fresh sum.
fn drift(net: &Net) {
    let mut seed = 5u64;
    let (mut worst_acc, mut worst_val, mut plies) = (0f32, 0f32, 0u64);
    for _ in 0..200 {
        let mut p = Position::startpos();
        let mut acc = net.fresh(&p);
        let mut next = acc.clone();
        for _ in 0..1000 {
            let moves = p.legal_moves();
            if moves.is_empty() {
                break;
            }
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            let m = moves[(seed % moves.len() as u64) as usize];
            let q = p.make(m);
            net.update(&acc, &mut next, &p, m, &q);
            std::mem::swap(&mut acc, &mut next);
            p = q;
            plies += 1;
        }
        let f = net.fresh(&p);
        for c in 0..2 {
            for (a, b) in acc.v[c].iter().zip(&f.v[c]) {
                worst_acc = worst_acc.max((a - b).abs() as f32 * net.s0);
            }
        }
        worst_val = worst_val.max((net.evaluate(&p, &acc) - net.evaluate(&p, &f)).abs());
    }
    println!("{plies} plies over 200 games: worst accumulator drift {worst_acc:.2e}, worst value drift {worst_val:.2e} logit = {:.4} cp", 400.0 * worst_val);
}

/// Fixed positions for `chesster bench <net> [depth] [--off flags]`: openings, middlegames, endgames.
const BENCH: &[&str] = &[
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r1bq1rk1/pp2bppp/2n1pn2/2pp4/3P1B2/2PBPN2/PP1N1PPP/R2Q1RK1 b - - 0 8",
    "r2q1rk1/1b2bppp/p1n1pn2/1p6/3P4/1BN2N2/PP2QPPP/R1B2RK1 w - - 0 13",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "2r3k1/pp3pp1/4p2p/3pP3/3P1P2/1P2q3/P2Q2PP/5RK1 w - - 0 24",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
    "8/5pk1/6p1/3R3p/4P2P/5PK1/r7/8 w - - 0 40",
    "3r2k1/1p3ppp/p1n1b3/4p3/4P3/1NP1BP2/PP4PP/3R2K1 b - - 0 22",
    "6k1/3b1pp1/p3p2p/1p1nP3/3N1P2/P5P1/1P3K1P/3B4 w - - 0 30",
];

/// Search each bench position to a fixed depth: nodes, time and the moves chosen (a signature of the search's behaviour).
fn bench(args: &[String]) {
    // bench [net.chnet] [depth] [--off flags]; a number first means the built-in net at that depth
    let pos_args: Vec<&String> = args[1..].iter().take_while(|a| !a.starts_with("--")).collect();
    let (net, depth_arg) = match pos_args.first() {
        Some(a) if a.parse::<i32>().is_err() => (a.as_str(), pos_args.get(1)),
        first => (net::DEFAULT_NET_NAME, first),
    };
    let depth: i32 = depth_arg.and_then(|s| s.parse().ok()).unwrap_or(9);
    let off = uci::flag(args, "--off").unwrap_or_default();
    // Each position gets a fresh searcher (empty hash table) so the node count does not depend on order; only the searches are
    // timed, not the hash-table allocation.
    let mut us = 0u128;
    let (mut total, mut sig) = (0u64, String::new());
    for fen in BENCH {
        let mut s = uci::load(net, 64, &off).unwrap_or_else(|e| panic!("{e}"));
        let pos = Position::from_fen(fen).expect("bad FEN");
        let t = Instant::now();
        let m = s.best_move(&pos, &[], depth, None, |_| {});
        us += t.elapsed().as_micros();
        println!("{:>10} {} {fen}", s.nodes, m.map(|m| m.uci()).unwrap_or_default());
        total += s.nodes;
        sig.push_str(&m.map(|m| m.uci()).unwrap_or_default());
        sig.push(' ');
    }
    let (ms, nps) = (us / 1000, total as u128 * 1_000_000 / us.max(1));
    println!("depth {depth} nodes {total} time {ms} ms nps {nps} moves {sig}");
    println!("{total} nodes {nps} nps");
}

/// Optional net path after the command; the built-in net when absent.
fn net_arg(args: &[String]) -> &str {
    args.get(1).map_or(net::DEFAULT_NET_NAME, String::as_str)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        None | Some("uci") | Some("--net") | Some("--hash") => uci::run(&args),
        Some("perft") => {
            let d: u32 = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(5);
            let p = match args.get(2) {
                Some(_) => Position::from_fen(&args[2..].join(" ")).expect("bad FEN"),
                None => Position::startpos(),
            };
            let t = Instant::now();
            let mut total = 0;
            for m in p.legal_moves() {
                let n = if d > 1 { p.make(m).perft(d - 1) } else { 1 };
                println!("{}: {n}", m.uci());
                total += n;
            }
            println!("\nnodes {total} in {:.2}s", t.elapsed().as_secs_f64());
        }
        Some("perft-suite") => {
            if !suite(args.iter().any(|a| a == "--deep")) {
                std::process::exit(1);
            }
        }
        Some("eval") => {
            let net = Net::load(net_arg(&args)).unwrap_or_else(|e| panic!("{e}"));
            for line in std::io::stdin().lock().lines() {
                let line = line.unwrap();
                if line.trim().is_empty() {
                    continue;
                }
                // "FEN" or "FEN | rep": rep = earlier occurrences of the position (only nets with counter inputs use it)
                let (fen, rep) = line.split_once('|').map_or((line.as_str(), 0), |(f, r)| (f, r.trim().parse().unwrap_or(0)));
                let p = Position::from_fen(fen.trim()).expect("bad FEN");
                println!("{}", net.evaluate_rep(&p, &net.fresh(&p), rep));
            }
        }
        Some("bench") => bench(&args),
        Some("drift") => drift(&Net::load(net_arg(&args)).unwrap_or_else(|e| panic!("{e}"))),
        Some("eval-bench") => eval_bench(&Net::load(net_arg(&args)).unwrap_or_else(|e| panic!("{e}"))),
        _ => eprintln!("usage: chesster [uci] | bench [net] [depth] | perft <depth> [fen] | perft-suite [--deep] | eval [net] | eval-bench [net] | drift [net]"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn perft_suite() {
        for &(fen, d, want) in SUITE {
            assert_eq!(Position::from_fen(fen).unwrap().perft(d), want, "{fen}");
        }
    }

    /// The incrementally updated hash must equal a from-scratch hash along random games.
    #[test]
    fn hash_incremental() {
        let mut seed = 12345u64;
        for &(fen, _, _) in SUITE {
            for _ in 0..20 {
                let mut p = Position::from_fen(fen).unwrap();
                for _ in 0..80 {
                    let moves = p.legal_moves();
                    if moves.is_empty() {
                        break;
                    }
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    p = p.make(moves[(seed % moves.len() as u64) as usize]);
                    assert_eq!(p.hash, p.full_hash());
                }
            }
        }
    }
}
