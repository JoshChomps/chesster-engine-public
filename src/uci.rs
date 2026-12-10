//! UCI loop (fastchess, cutechess, lichess-bot, GUIs). Searches synchronously: `stop` and pondering are not supported yet.

use crate::net::Net;
use crate::position::{Position, WHITE};
use crate::search::{Searcher, MATE, MATE_BOUND};
use std::io::BufRead;

pub fn flag(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1).cloned())
}

fn value_after<'a>(tok: &[&'a str], key: &str) -> Option<&'a str> {
    tok.iter().position(|t| *t == key).and_then(|i| tok.get(i + 1)).copied()
}

/// Thinking time for this move: movetime, or about 1/30 of the clock plus most of the increment, never near the flag.
/// Returns (hard limit, soft limit). Without `tm` there is no soft limit and the hard limit is the whole allocation. With it,
/// no new iteration starts after half the allocation, and one in progress may run to three times the allocation.
fn think_ms(tok: &[&str], white: bool, tm: bool) -> Option<(u64, Option<u64>)> {
    let get = |k: &str| value_after(tok, k).and_then(|v| v.parse::<i64>().ok());
    if let Some(mt) = get("movetime") {
        return Some(((mt - 30).max(5) as u64, None));
    }
    let left = get(if white { "wtime" } else { "btime" })?;
    let inc = get(if white { "winc" } else { "binc" }).unwrap_or(0);
    let cap = left / 2 - 50;
    let base = left / 30 + inc * 8 / 10;
    if tm {
        Some(((base * 3).min(cap).max(5) as u64, Some(base.min(cap).max(5) as u64 / 2)))
    } else {
        Some((base.min(cap).max(5) as u64, None))
    }
}

pub fn load(path: &str, hash_mb: usize, off: &str) -> Result<Searcher<'static>, String> {
    // Each distinct net is loaded once and lives for the rest of the process (the searcher borrows it as 'static), so a
    // new Hash size or a switch back to an earlier net reuses it instead of leaking another copy. The file's modification
    // time is part of the key, so a net re-exported under the same name is read again.
    type Key = (String, Option<std::time::SystemTime>);
    static NETS: std::sync::Mutex<Vec<(Key, &'static Net)>> = std::sync::Mutex::new(Vec::new());
    let key: Key = (path.to_string(), std::fs::metadata(path).and_then(|m| m.modified()).ok());
    let mut nets = NETS.lock().unwrap_or_else(|e| e.into_inner());
    let net: &'static Net = match nets.iter().find(|(k, _)| *k == key) {
        Some(&(_, n)) => n,
        None => {
            let n: &'static Net = Box::leak(Box::new(Net::load(path)?));
            nets.push((key, n));
            n
        }
    };
    let mut s = Searcher::new(net, hash_mb);
    for f in off.split(',').filter(|f| !f.is_empty()) {
        match f {
            "pvs" => s.use_pvs = false,
            "ext" => s.use_ext = false,
            "nmp" => s.use_nmp = false,
            "lmr" => s.use_lmr = false,
            "qev" => s.use_qev = false,
            "+qev" => s.use_qev = true, // off by default (no gain in 120 games); `--off +qev` turns it on for tests
            "+r50" => s.use_r50 = true, // 50-move eval scaling, off by default until tested
            "qsee" => s.use_qsee = false,
            "rfp" => s.use_rfp = false,
            "fut" => s.use_fut = false,
            "asp" => s.use_asp = false,
            "tm" => s.use_tm = false,
            "hmal" => s.use_hmal = false,
            "+qsee" => s.use_qsee = true,
            "+rfp" => s.use_rfp = true,
            "+fut" => s.use_fut = true,
            "+hmal" => s.use_hmal = true,
            "+asp" => s.use_asp = true,
            "+tm" => s.use_tm = true,
            "+qtt" => s.use_qtt = true,
            "+lazy" => s.use_lazy = true,
            "+iir" => s.use_iir = true,
            "+seeo" => s.use_seeo = true,
            "+seep" => s.use_seep = true, // on by default since 2026-11-16; "seep" turns it off
            "+sing" => s.use_sing = true,
            "seep" => s.use_seep = false,
            "sing" => s.use_sing = false,
            "+impr" => s.use_impr = true,
            "+corr" => s.use_corr = true,
            "+cont" => s.use_cont = true,
            "+qevl" => s.use_qev1 = true,
            "+qmc" => s.use_qmc = true,
            "+qfh" => s.use_qfh = true,
            "+tt2" => s.use_tt2 = true,
            "tt2" => s.use_tt2 = false,
            _ => println!("info string unknown --off feature {f} (pvs, ext, nmp, lmr, seep, sing, +qev, +r50, +qsee, +rfp, +fut, +hmal, +asp, +tm, +qtt, +lazy, +iir, +seeo, +seep, +sing, +impr, +corr, +cont, +qevl, +qmc, +qfh, +tt2)"),
        }
    }
    Ok(s)
}

pub fn run(args: &[String]) {
    let mut net_path = flag(args, "--net").unwrap_or_else(|| crate::net::DEFAULT_NET_NAME.to_string());
    let mut hash_mb: usize = flag(args, "--hash").and_then(|v| v.parse::<usize>().ok()).map_or(64, |v| v.clamp(1, 4096));
    let off = flag(args, "--off").unwrap_or_default(); // ablation: search features to disable
    let mut loaded: Option<(String, usize, Searcher<'static>)> = None;
    let mut pos = Position::startpos();
    let mut game: Vec<u64> = Vec::new();
    let mut bad_pos = false; // last `position` command was rejected

    for line in std::io::stdin().lock().lines() {
        let Ok(line) = line else { break };
        let tok: Vec<&str> = line.trim_start_matches('\u{feff}').split_whitespace().collect();
        match tok.first().copied() {
            Some("uci") => {
                println!("id name Chesster {}", env!("CARGO_PKG_VERSION"));
                println!("id author Josh");
                println!("option name EvalFile type string default {net_path}");
                println!("option name Hash type spin default {hash_mb} min 1 max 4096");
                println!("uciok");
            }
            Some("setoption") => {
                let name = value_after(&tok, "name").unwrap_or("");
                let value = tok.iter().position(|t| *t == "value").map(|i| tok[i + 1..].join(" ")).unwrap_or_default();
                if name.eq_ignore_ascii_case("EvalFile") {
                    net_path = if value.trim().is_empty() { crate::net::DEFAULT_NET_NAME.to_string() } else { value };
                    loaded = None; // load again at the next isready / go, even for the same name (the file may be new)
                } else if name.eq_ignore_ascii_case("Hash") {
                    hash_mb = value.parse::<usize>().map_or(hash_mb, |v| v.clamp(1, 4096)); // as advertised
                }
            }
            Some("isready") | Some("go") => {
                if loaded.as_ref().map_or(true, |(p, h, _)| *p != net_path || *h != hash_mb) {
                    match load(&net_path, hash_mb, &off) {
                        Ok(s) => loaded = Some((net_path.clone(), hash_mb, s)),
                        Err(e) => {
                            println!("info string cannot load net: {e}");
                            loaded = None;
                        }
                    }
                }
                if tok[0] == "isready" {
                    println!("readyok");
                    continue;
                }
                let Some((_, _, s)) = loaded.as_mut() else {
                    println!("bestmove 0000");
                    continue;
                };
                if bad_pos {
                    println!("bestmove 0000");
                    continue;
                }
                let depth = value_after(&tok, "depth").and_then(|v| v.parse().ok());
                let nodes: Option<u64> = value_after(&tok, "nodes").and_then(|v| v.parse().ok());
                s.node_limit = nodes.unwrap_or(u64::MAX);
                // A clock or movetime applies also when depth or nodes is given (the first limit reached ends the search);
                // with none of them, 5 s.
                let time = think_ms(&tok, pos.side == WHITE, s.use_tm);
                let limits = if time.is_none() && depth.is_none() && nodes.is_none() { Some((5000, None)) } else { time };
                s.soft_ms = limits.and_then(|l| l.1);
                let best = s.best_move(&pos, &game, depth.unwrap_or(64), limits.map(|l| l.0), |i| {
                    let score = if i.score.abs() >= MATE_BOUND {
                        let moves = (MATE - i.score.abs() + 1) / 2;
                        format!("mate {}", if i.score > 0 { moves } else { -moves })
                    } else {
                        format!("cp {}", i.score)
                    };
                    let nps = i.nodes as u128 * 1000 / i.ms.max(1);
                    println!("info depth {} score {score} nodes {} nps {nps} time {} pv {}", i.depth, i.nodes, i.ms, i.best.uci());
                });
                println!("bestmove {}", best.map(|m| m.uci()).unwrap_or_else(|| "0000".into()));
            }
            Some("ucinewgame") => {
                if let Some((_, _, s)) = loaded.as_mut() {
                    s.new_game();
                }
            }
            Some("position") => {
                let mi = tok.iter().position(|t| *t == "moves");
                bad_pos = false;
                pos = if tok.get(1) == Some(&"fen") {
                    Position::from_fen(&tok[2..mi.unwrap_or(tok.len())].join(" ")).unwrap_or_else(|e| {
                        println!("info string {e} (position ignored)");
                        bad_pos = true;
                        Position::startpos()
                    })
                } else {
                    Position::startpos()
                };
                game.clear();
                for mv in mi.filter(|_| !bad_pos).map_or(&[][..], |i| &tok[i + 1..]) {
                    match pos.parse_uci(mv) {
                        Some(m) => {
                            game.push(pos.hash);
                            pos = pos.make(m);
                        }
                        None => {
                            // Searching the position before the bad move would answer for the wrong side or the wrong
                            // position; refuse it as a bad FEN is refused (`go` answers bestmove 0000).
                            println!("info string illegal move in position command: {mv} (position ignored)");
                            bad_pos = true;
                            break;
                        }
                    }
                }
            }
            Some("quit") => break,
            _ => {}
        }
    }
}
