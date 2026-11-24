"""Evaluate care label reading (vision model) on labelled label images.

uv run python eval/make_label_images.py                 # synthetic set, once
uv run python eval/run_label_eval.py                    # model from VISION_MODEL
uv run python eval/run_label_eval.py --model qwen2.5vl:7b
"""

import argparse
import base64
import sys
import time
from pathlib import Path

import httpx

from caremind.config import get_settings
from caremind.evaluation.labels import (
    LabelResult,
    label_summary_table,
    load_label_cases,
    score_label,
    summarize_labels,
    write_label_results,
)
from caremind.vision.labels import LabelReading
from caremind.vision.reader import LabelReader, get_label_reader, get_text_label_reader


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=Path("eval/labels/labels.jsonl"))
    parser.add_argument("--model", help="override VISION_MODEL")
    parser.add_argument("--prompt-version", help="override VISION_PROMPT_VERSION")
    parser.add_argument("--out", type=Path, default=Path("eval/results"))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--detector", type=Path, help="YOLO weights: symbols from the detector")
    parser.add_argument("--min-confidence", type=float, help="detector confidence threshold")
    parser.add_argument(
        "--detector-only", action="store_true", help="no vision LLM (symbols only, no composition)"
    )
    args = parser.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]

    overrides: dict[str, str] = {}
    if args.model:
        overrides["vision_model"] = args.model
    if args.prompt_version:
        overrides["vision_prompt_version"] = args.prompt_version
    settings = get_settings().model_copy(update=overrides)
    reader: LabelReader
    model_label = settings.vision_model
    if args.detector:
        from caremind.vision.detector import HybridLabelReader, YoloSymbolDetector

        text_reader = get_text_label_reader(settings)
        reader = HybridLabelReader(
            YoloSymbolDetector(args.detector, imgsz=settings.vision_detector_imgsz),
            text_reader.symbols,
            text_reader=None if args.detector_only else text_reader,
            min_confidence=args.min_confidence or settings.vision_detector_min_confidence,
            model_name=args.detector.parent.parent.name,
        )
        model_label = args.detector.parent.parent.name
        if not args.detector_only:
            model_label = f"{settings.vision_model}+{model_label}"
    else:
        reader = get_label_reader(settings)
    cases = load_label_cases(args.cases)[: args.limit]

    results: list[LabelResult] = []
    for i, case in enumerate(cases, start=1):
        image = base64.b64encode((args.cases.parent / case.image).read_bytes()).decode()
        start = time.perf_counter()
        try:
            read = reader.read(image)
            reading, tokens = read.reading, (read.input_tokens, read.output_tokens)
            error = None
        except httpx.HTTPError as exc:
            reading, tokens, error = LabelReading(), (0, 0), str(exc)
        latency = (time.perf_counter() - start) * 1000
        result = score_label(case, reading, latency, *tokens)
        result.error = error
        results.append(result)
        print(
            f"[{i}/{len(cases)}] {case.id} materials={reading.materials} "
            f"symbols={reading.symbols} expected={case.symbols} {latency / 1000:.1f}s"
        )

    summary = summarize_labels(model_label, results)
    path = write_label_results(args.out, summary, results)
    print(f"\n{label_summary_table([summary])}\n\nWritten to {path}")


if __name__ == "__main__":
    main()
