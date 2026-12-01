"""
Fine-tunes Laya on labelled rows: synth_moves.py or label_moves.py output for direction mode, label_decisions.py
output for step mode.

  python -m ddvla.decision.finetune --data results/train/moves_synth.jsonl --eval results/train/moves_synth_test.jsonl \\
      --out checkpoints/laya-moves-1 --epochs 1 --micro_batch 1 --grad_accum 16  # 8 GB GPU, about 50 minutes
  python -m ddvla.decision.finetune --base checkpoints/laya-moves-1 --data results/train/moves_synth.jsonl \\
      --eval results/train/moves_synth_test.jsonl --out checkpoints/laya-moves --epochs 1 --micro_batch 1 --grad_accum 16
  python -m ddvla.decision.finetune --data results/train/moves_synth.jsonl --eval results/train/moves_synth_test.jsonl \\
      --out checkpoints/laya-moves --epochs 3                                   # 16 GB or larger GPU

One pass from the published model is not reliable at the laptop settings: two runs on similar rows reached 96% and
89%. The second command above continues from the first with --base, which also adapts an existing checkpoint when
the states it reads change (log.md Challenge 60).

Then run setup C with  --laya_checkpoint checkpoints/laya-moves  and score it with evaluation/score_laya.py.

Laya is ModernBERT-large, 395M parameters. A full fine-tune keeps weights, gradients and optimizer state for all
of them, about 6.3 GB before any activations, so on the 8 GB laptop GPU only micro_batch 1 fits, at about 7.9 GB.
At micro_batch 4 the memory spilled into system RAM and the run stalled for hours. --freeze_encoder trains only
the decision head and fits easily, but it was no better than guessing after 300 steps. log.md Challenge 59 has
the runs.

Option order is shuffled during training, so the model cannot learn an option's position instead of its meaning.
"""
import argparse
import json


def main():
    ap = argparse.ArgumentParser(description="Fine-tune Laya on labelled decision rows.")
    ap.add_argument("--data", required=True, help="Training JSONL of {state, questions, expected} rows")
    ap.add_argument("--out", required=True, help="Output checkpoint directory (gitignored under checkpoints/)")
    ap.add_argument("--eval", default=None, help="Held-out JSONL scored after training")
    ap.add_argument("--base", default="english", help="Starting checkpoint: a Laya alias, Hub id or local directory")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--micro_batch", type=int, default=8)
    ap.add_argument("--grad_accum", type=int, default=8, help="Effective batch = micro_batch x grad_accum")
    ap.add_argument("--freeze_encoder", action="store_true",
                    help="Train only the decision head; fits any GPU but learned poorly on direction rows")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from laya.train import TrainConfig, finetune, resolve_checkpoint_dir

    config = TrainConfig(epochs=args.epochs, micro_batch=args.micro_batch, grad_accum=args.grad_accum,
                         shuffle_options=("choice",), freeze_encoder=args.freeze_encoder, eval_data=args.eval,
                         seed=args.seed)
    summary = finetune(args.data, resolve_checkpoint_dir(args.base), args.out, config, device=args.device)
    print(json.dumps(summary, indent=2, default=str))
    print(f"\nCheckpoint written to {args.out}. Use it with --laya_checkpoint {args.out}")


if __name__ == "__main__":
    main()
