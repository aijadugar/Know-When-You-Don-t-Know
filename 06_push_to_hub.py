"""06_push_to_hub.py — push model and card to Hugging Face Hub."""
from __future__ import annotations
import argparse
import json
import os
import sys
from pathlib import Path
from huggingface_hub import CommitOperationAdd, HfApi

sys.path.insert(0, str(Path(__file__).parent))
from config import C_VALUES, MODEL_ID, MODELS_DIR, RESULTS_DIR

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry_run", action="store_true", help="Write card to file, don't upload")
    parser.add_argument("--private", action="store_true",
                        help="Create the repo as private (only applies if the repo does not exist yet)")
    parser.add_argument("--license", type=str, default=None,
                        help="Value for the card's `license:` field (check the base model's license first)")
    return parser.parse_args()

def generate_model_card(
    metrics: dict, meta: dict, repo_id: str = "YOUR_REPO_ID", license_id: str | None = None
) -> str:
    """Generate the model card from metrics.json — no numbers typed by hand."""
    def find(split: str, scorer: str) -> dict:
        for m in metrics.get("results", []):
            if m.get("split") == split and m.get("scorer") == scorer:
                return m
        return {}

    def num(split: str, scorer: str, key: str, nd: int = 3) -> str:
        v = find(split, scorer).get(key)
        return f"{v:.{nd}f}" if isinstance(v, (int, float)) else "N/A"

    def auroc(split: str, scorer: str) -> str:
        m = find(split, scorer)
        ci = m.get("auroc_ci") or []
        if "auroc" not in m or len(ci) != 2:
            return "N/A"
        return f"{m['auroc']:.3f} ({ci[0]:.3f}, {ci[1]:.3f})"

    def delta(split: str, other: str) -> str:
        p_, o_ = find(split, "probe").get("auroc"), find(split, other).get("auroc")
        if isinstance(p_, (int, float)) and isinstance(o_, (int, float)):
            return f"{p_ - o_:+.3f}"
        return "N/A"

    def table(split: str) -> str:
        names = [("probe", "Probe"), ("baseline_a", "−mean log-prob"), ("baseline_b", "1 − max prob")]
        lines = [
            "| Scorer | AUROC (95% CI) | Base acc | Acc@70% | Realised cov | Wrong caught |",
            "|--------|----------------|----------|---------|--------------|--------------|",
        ]
        for key, label in names:
            lines.append(
                f"| {label} | {auroc(split, key)} | {num(split, key, 'base_accuracy')} | "
                f"{num(split, key, 'acc_at_70')} | {num(split, key, 'realised_coverage')} | "
                f"{num(split, key, 'share_of_wrong_caught')} |"
            )
        return "\n".join(lines)

    verdict = metrics.get("verdict", {})
    ood_degradation = verdict.get("ood_degradation", 0.0)
    beats_test = verdict.get("probe_beats_both_baselines_auroc_test", False)
    beats_ood = verdict.get("probe_beats_both_baselines_auroc_ood", False)
    target_cov = int(meta.get("target_coverage", 0.7) * 100)
    n_test = find("test", "probe").get("n", "?")
    n_ood = find("ood", "probe").get("n", "?")
    val_auroc = meta.get("val_auroc")
    val_auroc_s = f"{val_auroc:.3f}" if isinstance(val_auroc, (int, float)) else "N/A"

    license_line = f"license: {license_id}\n" if license_id else ""

    card = f"""---
{license_line}base_model: {MODEL_ID}
library_name: scikit-learn
tags:
- know-when-you-dont-know
- calibration
- linear-probe
- hallucination-detection
- qwen
---

# Know-When-You-Don't-Know

A linear probe on the last-prompt-token hidden state of {MODEL_ID} that predicts, *before any answer is generated*, whether the model's greedy answer to a factual question will be wrong. When the risk score exceeds a frozen threshold, the system abstains.

## Method

- **Probe input:** hidden state at the last prompt token, hidden-state index {meta.get('hidden_state_index', '?')} (of {meta.get('n_layers', '?')}; index 0 is the embedding output), dimension {meta.get('d_model', '?')}.
- **Label:** y=1 if the greedy answer does not match any gold answer alias (wrong); y=0 if it does.
- **Model:** standardization followed by logistic regression (C={meta.get('C', '?')}).
- **Selection:** layer and C were chosen by validation AUROC over {meta.get('n_layers', '?')} hidden-state indices × {len(C_VALUES)} values of C. Validation AUROC ({val_auroc_s}) is therefore optimistic; the test and OOD numbers below are held out.
- **Threshold:** the {target_cov}th percentile of validation risk (targeting {target_cov}% coverage), frozen before evaluating held-out data.
- **Evaluation sets:** TriviaQA test (n={n_test}) and NQ-Open out-of-distribution (n={n_ood}).

## Results

95% confidence intervals for AUROC come from a bootstrap.

### TriviaQA test

{table('test')}

### NQ-Open (out of distribution)

{table('ood')}

**How to read the columns.** *Base acc* is accuracy with no abstention. *Acc@70%* is accuracy on the {target_cov}% of questions the scorer ranks as lowest risk (rank-based, exactly {target_cov}% coverage). *Realised cov* and *Wrong caught* use the threshold frozen on TriviaQA validation data: the share of questions answered, and the share of wrong answers that were abstained on.

## Summary

On TriviaQA test the probe's AUROC differs from the −mean log-prob baseline by {delta('test', 'baseline_a')} and from the 1 − max prob baseline by {delta('test', 'baseline_b')}. On NQ-Open the differences are {delta('ood', 'baseline_a')} and {delta('ood', 'baseline_b')}. Does the probe beat both baselines with a paired-bootstrap interval that excludes zero? TriviaQA test: **{"yes" if beats_test else "no"}**; NQ-Open: **{"yes" if beats_ood else "no"}**.

The probe's practical advantage is timing, not accuracy: it needs only the question, so abstention can happen before spending any generation. If the answer is generated anyway, mean log-prob ranks questions about as well.

## Label heuristic

Labels come from string matching against gold aliases:

- Answers and aliases are normalized (lowercase, strip articles, remove punctuation).
- An answer is correct if it equals an alias, if an alias contains the answer as a whole-word span, or if the answer contains an alias as a whole-word span.
- Aliases shorter than 2 characters after normalization are ignored.

**Label noise runs in both directions.** Valid paraphrases can be labelled wrong, and short answers can be labelled correct through partial matches with long aliases (for example, "Australia" matching an alias "Philosophy in Australia"). NQ-Open has far fewer gold aliases per question than TriviaQA, which inflates its wrong rate. The probe inherits all of this noise.

## Usage

The probe expects the activation produced by the same prompt template used in training. This snippet is a sketch and has not been run in every environment; check it against your versions.

```python
import json, joblib, torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO = "{repo_id}"
probe = joblib.load(hf_hub_download(REPO, "probe.joblib"))
meta = json.load(open(hf_hub_download(REPO, "probe_meta.json")))

tok = AutoTokenizer.from_pretrained(meta["model_id"])
model = AutoModelForCausalLM.from_pretrained(
    meta["model_id"], torch_dtype=torch.float16, device_map="auto"
).eval()

question = "Who wrote the novel The Da Vinci Code?"
prompt = tok.apply_chat_template(
    [{{"role": "system", "content": meta["system_prompt"]}},
     {{"role": "user", "content": question}}],
    tokenize=False, add_generation_prompt=True,
)
inputs = tok(prompt, return_tensors="pt").to(model.device)
with torch.no_grad():
    hidden = model(**inputs, output_hidden_states=True).hidden_states
h = hidden[meta["hidden_state_index"]][0, -1].float().cpu().numpy()

risk = probe.predict_proba(h.reshape(1, -1))[0, 1]
print("abstain" if risk > meta["threshold"] else "answer", round(float(risk), 3))
```

`probe.joblib` is a pickled scikit-learn pipeline. Load it only from a source you trust, and use a compatible scikit-learn version.

## Limitations

- Trained and evaluated on short-answer factual QA only (TriviaQA, NQ-Open).
- One base model ({MODEL_ID}) and one prompt template; a different prompt changes the activations.
- The threshold was frozen on TriviaQA validation data and does not transfer: on NQ-Open the realised coverage was {num('ood', 'probe', 'realised_coverage')} against a {target_cov}% target (OOD AUROC gap to TriviaQA test: {ood_degradation:+.3f}).
- Label noise from the matching heuristic, in both directions (see above).
- Layer and C were selected on one validation set from a single training run; no variance across seeds or data splits was measured.
- The base model's license applies to use of its activations; check the {MODEL_ID} model page.
"""
    return card

def main():
    args = parse_args()

    print("=" * 70)
    print("P7: PUBLISH TO HUB")
    print("=" * 70)

    # Check environment
    token = os.environ.get("HF_TOKEN")
    repo_id = os.environ.get("HF_REPO_ID")

    if not token:
        print("ERROR: HF_TOKEN environment variable not set.")
        print("  Set it with: export HF_TOKEN=your_token")
        sys.exit(1)

    if not repo_id:
        print("ERROR: HF_REPO_ID environment variable not set.")
        print("  Set it with: export HF_REPO_ID=your_username/your-repo-name")
        sys.exit(1)

    print(f"Token: {'set' if token else 'MISSING'}")
    print(f"Repo ID: {repo_id}")

    import huggingface_hub
    print(f"huggingface_hub version: {huggingface_hub.__version__}")

    # Load metrics and meta
    with open(RESULTS_DIR / "metrics.json") as f:
        metrics = json.load(f)

    with open(MODELS_DIR / "probe_meta.json") as f:
        meta = json.load(f)

    # A probe without a frozen threshold cannot be used, so never publish one
    if meta.get("threshold") is None:
        print("ERROR: probe_meta.json has no threshold. Run 05_evaluate.py first.")
        sys.exit(1)

    # Generate card
    card = generate_model_card(metrics, meta, repo_id, args.license)

    if args.dry_run:
        card_path = RESULTS_DIR / "MODEL_CARD_preview.md"
        with open(card_path, "w") as f:
            f.write(card)
        print(f"\n[Dry run] Card written to {card_path}")
        print("\n" + "=" * 70)
        print("P7 GATE: dry run complete — card preview generated")
        print("=" * 70)
        return

    # Files to publish: the probe, its metadata, the evidence, and the card
    required = [
        (MODELS_DIR / "probe.joblib", "probe.joblib"),
        (MODELS_DIR / "probe_meta.json", "probe_meta.json"),
        (RESULTS_DIR / "metrics.json", "metrics.json"),
    ]
    optional = [
        (RESULTS_DIR / "accuracy_vs_coverage.png", "accuracy_vs_coverage.png"),
        (RESULTS_DIR / "layer_auroc.png", "layer_auroc.png"),
    ]
    missing = [str(path) for path, _ in required if not path.exists()]
    if missing:
        print("ERROR: required files are missing:")
        for m in missing:
            print(f"  {m}")
        sys.exit(1)

    readme_path = RESULTS_DIR / "README.md"
    with open(readme_path, "w") as f:
        f.write(card)

    to_upload = list(required)
    for path, hub_path in optional:
        if path.exists():
            to_upload.append((path, hub_path))
        else:
            print(f"  SKIPPED (not found): {path}")
    to_upload.append((readme_path, "README.md"))

    api = HfApi(token=token)
    try:
        api.create_repo(
            repo_id=repo_id, repo_type="model", private=bool(args.private), exist_ok=True
        )
        print(f"Repo created/exists: {repo_id}")
    except Exception as e:
        print(f"ERROR creating repo: {e}")
        sys.exit(1)

    print("\n## Uploading files in a single commit...")
    operations = [
        CommitOperationAdd(path_in_repo=hub_path, path_or_fileobj=str(path))
        for path, hub_path in to_upload
    ]
    try:
        info = api.create_commit(
            repo_id=repo_id,
            repo_type="model",
            operations=operations,
            commit_message="Upload probe, metrics and model card",
        )
    except Exception as e:
        print(f"ERROR uploading: {e}")
        sys.exit(1)

    for _, hub_path in to_upload:
        print(f"  Uploaded: {hub_path}")
    print(f"\nCommit: {getattr(info, 'commit_url', '(url unavailable)')}")
    print(f"Repo URL: https://huggingface.co/{repo_id}")
    print("\n" + "=" * 70)
    print(f"P7 DONE: {len(to_upload)} files uploaded in one commit")
    print("=" * 70)

if __name__ == "__main__":
    main()