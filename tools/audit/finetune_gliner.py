"""Fine-tune a GLiNER model on audit training data (names replaced) and
measure it on held-out DOCUMENTS against the untrained model.

Run with an environment that has `gliner` installed (it pulls in PyTorch;
kept out of the app's own dependencies):

    python tools/audit/finetune_gliner.py --train train.json --output models/gliner-uk-names
"""

import argparse
import json
import random
from pathlib import Path

LABEL = "person"


def split_by_document(examples, test_share=0.15, seed=7):
    docs = sorted({e["doc"] for e in examples})
    random.Random(seed).shuffle(docs)
    test_docs = set(docs[: max(1, int(len(docs) * test_share))])
    clean = lambda e: {"tokenized_text": e["tokenized_text"], "ner": e["ner"]}  # noqa: E731
    train = [clean(e) for e in examples if e["doc"] not in test_docs]
    test = [clean(e) for e in examples if e["doc"] in test_docs]
    return train, test


def evaluate(model, examples, threshold=0.5):
    """Span-level recall/precision; a prediction counts when it overlaps a label."""
    found = labelled = predicted = correct = 0
    for example in examples:
        text = " ".join(example["tokenized_text"])
        starts, position = [], 0
        for token in example["tokenized_text"]:
            starts.append(position)
            position += len(token) + 1
        gold = [
            (starts[i], starts[j] + len(example["tokenized_text"][j])) for i, j, _ in example["ner"]
        ]
        preds = [
            (p["start"], p["end"])
            for p in model.predict_entities(text, [LABEL], threshold=threshold)
        ]
        labelled += len(gold)
        predicted += len(preds)
        found += sum(any(a < pe and pa < b for pa, pe in preds) for a, b in gold)
        correct += sum(any(a < pe and pa < b for a, b in gold) for pa, pe in preds)
    return {
        "recall": round(found / labelled, 3) if labelled else None,
        "precision": round(correct / predicted, 3) if predicted else None,
        "labelled": labelled,
        "predicted": predicted,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--train", required=True)
    parser.add_argument("--test", help="held-out documents (from build_training --test-output)")
    parser.add_argument("--output", required=True)
    parser.add_argument("--base", default="urchade/gliner_multi_pii-v1")
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--batch", type=int, default=4)
    args = parser.parse_args()

    from gliner import GLiNER

    examples = json.loads(Path(args.train).read_text(encoding="utf-8"))
    clean = lambda e: {"tokenized_text": e["tokenized_text"], "ner": e["ner"]}  # noqa: E731
    if args.test:
        train = [clean(e) for e in examples]
        test = [clean(e) for e in json.loads(Path(args.test).read_text(encoding="utf-8"))]
    else:
        train, test = split_by_document(examples)
    print(f"train windows {len(train)}, held-out windows {len(test)}", flush=True)

    model = GLiNER.from_pretrained(args.base)
    before = evaluate(model, test)
    print("before:", before, flush=True)

    training_args = model.create_training_args(
        output_dir=str(Path(args.output) / "checkpoints"),
        learning_rate=1e-5,
        others_lr=5e-5,
        per_device_train_batch_size=args.batch,
        max_steps=args.steps,
        save_steps=args.steps,
        save_total_limit=1,
        logging_steps=25,
        dataloader_num_workers=0,
    )
    model.train_model(train_dataset=train, eval_dataset=test or None, training_args=training_args)
    after = evaluate(model, test)
    print("after:", after, flush=True)
    model.save_pretrained(args.output)
    (Path(args.output) / "evaluation.json").write_text(
        json.dumps(
            {"before": before, "after": after, "train": len(train), "test": len(test)}, indent=1
        )
    )


if __name__ == "__main__":
    main()
