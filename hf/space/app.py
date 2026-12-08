"""Play Chesster in the browser: a Gradio front end over the engine's UCI interface."""
import os
import stat
import threading

import chess
import chess.engine
import chess.pgn
import chess.svg
import gradio as gr

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE_PATH = os.environ.get("CHESSTER", os.path.join(HERE, "engine", "chesster"))
if os.name != "nt" and os.path.exists(ENGINE_PATH):
    os.chmod(ENGINE_PATH, os.stat(ENGINE_PATH).st_mode | stat.S_IEXEC)

_engine = None
_lock = threading.Lock()  # one search at a time: the engine is single-threaded


def engine():
    global _engine
    if _engine is None:
        _engine = chess.engine.SimpleEngine.popen_uci(ENGINE_PATH)
    return _engine


def think(board, seconds):
    """Engine move and a one-line summary of its search."""
    global _engine
    with _lock:
        try:
            r = engine().play(board, chess.engine.Limit(time=seconds), info=chess.engine.INFO_SCORE | chess.engine.INFO_BASIC)
        except chess.engine.EngineTerminatedError:
            _engine = None  # restart on the next call
            r = engine().play(board, chess.engine.Limit(time=seconds), info=chess.engine.INFO_SCORE | chess.engine.INFO_BASIC)
    score = r.info.get("score")
    s = ""
    if score is not None:
        w = score.white()
        s = f"mate {w.mate()}" if w.is_mate() else f"{w.score() / 100:+.2f}"
    return r.move, f"Chesster played {board.san(r.move)}  (eval {s} for White, depth {r.info.get('depth', '?')}, " \
                   f"{r.info.get('nodes', 0):,} nodes)"


def render(state, note=""):
    board = chess.Board()
    for m in state["moves"]:
        board.push(chess.Move.from_uci(m))
    last = board.peek() if board.move_stack else None
    check = board.king(board.turn) if board.is_check() else None
    svg = chess.svg.board(board, size=480, lastmove=last, check=check, flipped=state["color"] == "black")
    if board.is_game_over():
        note = (note + "\n" if note else "") + f"Game over: {board.result()} ({board.outcome().termination.name.lower()})"
    game = chess.pgn.Game.from_board(board)
    game.headers["White"] = "You" if state["color"] == "white" else "Chesster"
    game.headers["Black"] = "Chesster" if state["color"] == "white" else "You"
    game.headers["Event"] = "Chesster on Hugging Face"
    pgn = str(game).split("\n\n", 1)[-1]
    return f'<div style="max-width:480px">{svg}</div>', note, pgn


def board_of(state):
    b = chess.Board()
    for m in state["moves"]:
        b.push(chess.Move.from_uci(m))
    return b


def new_game(color, seconds):
    state = {"color": color, "moves": []}
    note = "New game. Type a move like e4, Nf3 or e2e4."
    if color == "black":
        b = chess.Board()
        mv, note = think(b, seconds)
        state["moves"].append(mv.uci())
    return (state, *render(state, note))


def play(move_text, state, seconds):
    b = board_of(state)
    if b.is_game_over():
        return (state, *render(state), "")
    text = move_text.strip()
    try:
        mv = b.parse_san(text)
    except ValueError:
        try:
            mv = chess.Move.from_uci(text.lower())
            if mv not in b.legal_moves:
                raise ValueError
        except ValueError:
            return (state, *render(state, f"'{text}' is not a legal move here."), move_text)
    b.push(mv)
    state["moves"].append(mv.uci())
    note = ""
    if not b.is_game_over():
        reply, note = think(b, seconds)
        state["moves"].append(reply.uci())
    return (state, *render(state, note), "")


def undo(state):
    # take back your last move and Chesster's reply
    n = 2 if len(state["moves"]) >= 2 else len(state["moves"])
    if state["color"] == "black" and len(state["moves"]) <= 1:
        n = 0  # keep Chesster's first move
    state["moves"] = state["moves"][: len(state["moves"]) - n]
    return (state, *render(state, "Took back a move."))


with gr.Blocks(title="Play Chesster") as demo:
    gr.Markdown(
        "# Play Chesster\n"
        "Chesster is a UCI chess engine with a small neural-network evaluation and alpha-beta search, about 2600 against "
        "Stockfish 19 at its `UCI_Elo` setting. It runs here on a shared CPU, one move at a time, so give it a moment."
    )
    state = gr.State({"color": "white", "moves": []})
    with gr.Row():
        with gr.Column(scale=3):
            board_html = gr.HTML()
        with gr.Column(scale=2):
            note = gr.Textbox(label="Chesster", interactive=False, lines=2)
            move = gr.Textbox(label="Your move (SAN like Nf3, or UCI like g1f3)", placeholder="e4")
            with gr.Row():
                go = gr.Button("Play move", variant="primary")
                back = gr.Button("Take back")
            seconds = gr.Slider(0.2, 5.0, value=1.0, step=0.1, label="Chesster's thinking time per move (seconds)")
            with gr.Row():
                as_white = gr.Button("New game as White")
                as_black = gr.Button("New game as Black")
            pgn = gr.Textbox(label="Moves (PGN)", interactive=False, lines=4)
    gr.Markdown("Source, downloads and how it was trained and tested: [model page](https://huggingface.co/JoshChomps/chesster) and [GitHub](https://github.com/JoshChomps/chesster-engine-public).")

    outs = [state, board_html, note, pgn]
    go.click(play, [move, state, seconds], outs + [move])
    move.submit(play, [move, state, seconds], outs + [move])
    back.click(undo, [state], outs)
    as_white.click(lambda s: new_game("white", s), [seconds], outs)
    as_black.click(lambda s: new_game("black", s), [seconds], outs)
    demo.load(lambda s: new_game("white", s), [seconds], outs)

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=4).launch()
