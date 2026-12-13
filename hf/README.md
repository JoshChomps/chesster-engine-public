# Hugging Face pages

- `model/README.md`: the model card for the net and engine downloads.
- `space/`: the "Play Chesster" Space (Gradio). It needs the Linux engine at `space/engine/chesster` before upload:

```
RUSTFLAGS="-C target-cpu=x86-64" cargo build --release --target x86_64-unknown-linux-gnu
mkdir -p hf/space/engine && cp target/x86_64-unknown-linux-gnu/release/chesster hf/space/engine/
```

Upload with the `hf` CLI (logged in with `hf auth login`):

```
hf upload USER/chesster hf/model . --repo-type model
hf upload USER/chesster nets/chesster-run5d.chnet chesster-run5d.chnet --repo-type model
hf upload USER/chesster paper/main.pdf chesster-report.pdf --repo-type model
hf upload USER/chesster-play hf/space . --repo-type space
```
