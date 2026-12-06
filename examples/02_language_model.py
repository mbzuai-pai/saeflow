"""Train autoencoders on two layers of a small language model.

    pip install "saeflow[transformers]"
    python examples/02_language_model.py --model EleutherAI/pythia-70m --steps 200

Downloads a model and a slice of a corpus, so it needs network access.
"""

from __future__ import annotations

import argparse

import saeflow as sf


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="EleutherAI/pythia-70m")
    parser.add_argument("--dataset", default="NeelNanda/pile-10k")
    parser.add_argument("--layers", type=int, nargs="+", default=[3, 5])
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--expansion", type=int, default=8)
    parser.add_argument("--k", type=int, default=32)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    sf.configure_logging()
    sf.seed_everything(0)

    backbone = sf.CausalLMBackbone.from_pretrained(
        args.model, layers=args.layers, device=args.device
    )
    source = sf.TokenizedTextSource(
        args.dataset,
        args.model,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        split="train",
    )
    widths = backbone.probe(next(iter(source)))
    print(f"hooks: {widths}")

    trainers = [
        sf.SAETrainer(
            f"topk_{hook}",
            hook,
            sf.TopKSAE(width, width * args.expansion, k=args.k),
            # Drop the BOS token: its activation norm is a large outlier that
            # would otherwise dominate the reconstruction objective.
            transform=[{"name": "select_valid_tokens", "drop_first": 1}],
            batch_size=1024,
            lr=3e-4,
            evaluators=[{"name": "metrics", "every": 50}],
            device=args.device if args.device != "auto" else None,
        )
        for hook, width in widths.items()
    ]

    with sf.Experiment(backbone=backbone, source=source, trainers=trainers) as run:
        summary = run.fit(max_steps=args.steps)
    print(summary.summary())


if __name__ == "__main__":
    main()
