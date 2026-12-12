"""Working demo: type Egyptian Arabizi, get Arabic script (project deliverable 4).

Owner: Member 4.

    python demo/app.py --checkpoint checkpoints/<run_name>
    python demo/app.py --checkpoint checkpoints/<run_name> --share     # public link (e.g. from Kaggle)

Opens a web page (Gradio) with a text box. A short sentence or a whole
paragraph with line breaks both work: the same Predictor as test day does
clean -> chunk -> decode -> join.
"""

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.inference.predictor import Predictor

EXAMPLES = [
    "ana 3ayza aroo7 el gam3a",
    "enta 3amel eh?",
    "ana mesh fahma el mawdoo3",
    "momken tes3edny?",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True, help="checkpoint folder of a trained model")
    parser.add_argument("--greedy", action="store_true", help="greedy decoding (faster, slightly less accurate)")
    parser.add_argument("--share", action="store_true", help="make a public link")
    args = parser.parse_args()

    import gradio as gr

    predictor = Predictor.load(args.checkpoint, decode="greedy" if args.greedy else None)

    def transliterate(text):
        """What happens when the user presses Submit."""
        if not text.strip():
            return "", ""
        start = time.time()
        arabic = predictor.predict([text])[0]
        return arabic, f"{predictor.name} · {time.time() - start:.2f} s"

    demo = gr.Interface(
        fn=transliterate,
        inputs=gr.Textbox(lines=5, label="Egyptian Arabizi (Franco)", placeholder="ana 3ayza aroo7 el gam3a"),
        outputs=[gr.Textbox(lines=5, label="Egyptian Arabic", rtl=True), gr.Textbox(label="Model · time")],
        examples=EXAMPLES,
        title="Egyptian Arabizi → Arabic Script",
        description="Type Franco-Arabic (3 = ع, 7 = ح, 2 = ء ...). Line breaks are kept.",
    )
    demo.launch(share=args.share)


if __name__ == "__main__":
    main()
