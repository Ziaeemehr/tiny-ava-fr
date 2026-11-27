# French voice (tiny-ava-fr)

Fork of [tiny-voca](https://github.com/n4ze3m/tiny-voca) (Apache-2.0) that adds French
for the Zabankhan app. Select the language for every step with `TINY_VOCA_LANG=fr`.

What changes with `fr`:
- eSpeak NG voice `fr-fr` instead of `en-us`.
- 14 French phones appended to the inventory (90 symbols); English ids unchanged.
- Whisper `small` with `language=fr` for screening and evaluation.

The French model is trained from scratch (vocab differs from the English checkpoint).

## Remote machine (RTX 5070) steps
1. `sudo apt install espeak-ng`; `pip install -e .[prepare,annotate,evaluate]`
   (RTX 50xx needs a PyTorch build with CUDA 12.8+).
2. Data: one single-speaker French corpus, ~10-20 h, 24 kHz-capable, permissive licence.
   Candidate: SIWIS French Speech Synthesis DB (CC BY 4.0). Convert to the JSONL
   format read by `tiny_voca.prepare` (see `src/tiny_voca/prepare.py`).
3. `TINY_VOCA_LANG=fr TINY_VOCA_FRONTEND=espeak python -m tiny_voca.prepare ...`, then
   `annotate`, `train`, `evaluate` as in README.md.
4. `python -m tiny_voca.export --checkpoint ... --output tiny-ava-fr.onnx --optimized`.
5. Publish the ONNX as a GitHub release asset; Zabankhan downloads it as a voice pack.

Licence note: eSpeak NG is GPL-3.0. The app must not ship eSpeak itself; a French G2P
for the app is a separate step.
