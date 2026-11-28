"""Fine-tune GLiNER on a Colab GPU (no evaluation there: the held-out real
documents never leave the local machine; test the downloaded model locally).

    python colab_train.py --train train.colab.json --output gliner-uk-names --steps 1500
"""

import argparse
import json
import shutil
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--base", default="urchade/gliner_multi_pii-v1")
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--accumulate", type=int, default=2)
    args = parser.parse_args()

    import torch
    from gliner import GLiNER

    train = json.loads(Path(args.train).read_text(encoding="utf-8"))
    train = [{"tokenized_text": e["tokenized_text"], "ner": e["ner"]} for e in train]
    print(f"train windows {len(train)} · cuda {torch.cuda.is_available()}", flush=True)
    model = GLiNER.from_pretrained(args.base)
    if torch.cuda.is_available():
        model = model.to("cuda")
    training_args = model.create_training_args(
        output_dir=str(Path(args.output) / "checkpoints"),
        learning_rate=1e-5,
        others_lr=5e-5,
        per_device_train_batch_size=args.batch,
        gradient_accumulation_steps=args.accumulate,
        max_steps=args.steps,
        save_steps=args.steps,
        save_total_limit=1,
        logging_steps=50,
        dataloader_num_workers=2,
        fp16=False,  # GLiNER's trainer breaks with the AMP grad scaler
    )
    model.train_model(train_dataset=train, eval_dataset=None, training_args=training_args)
    shutil.rmtree(Path(args.output) / "checkpoints", ignore_errors=True)
    model.save_pretrained(args.output)
    shutil.make_archive(args.output, "zip", args.output)
    print("saved", args.output + ".zip", flush=True)


if __name__ == "__main__":
    main()
