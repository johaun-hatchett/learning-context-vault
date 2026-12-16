# Learning Context Vault (LCV)

Toolkit for building synthetic learner contexts and measuring whether (and how) LLM instructional strategy selection changes under learner-context personalization.

Packaged evolution of the **Personalization Policy Probe (PPP)** reproduction repository.

## Install

```bash
pip install -e ".[dev]"   # from this directory (lcv/)
```

## Pipeline

```text
sample learners  →  build LCs  →  estimate policies  →  analyze policies
```

### 1. Sample learners (MSLQ profiles)

```python
from lcv.profiles import mslq

learner = mslq.sample_learner(name="Learner 0")
# batch: mslq.sample(...) then mslq.learner_from_latent(z, name)
```

### 2. Build learning contexts

```python
from lcv import LearningContext

objective = "The learner wants to practice using the Fundamental Theorem of Calculus."
context = LearningContext.from_learner(
    learner,
    objective,
    select=lambda z: mslq.select_top_k(z, k=5),
    construct_order=mslq.construct_names(),
)
```

### 3. Estimate policies

Returns `(baseline, targeted)` as `CountTensor` (raw counts) or `PolicyTensor`
(probabilities) when `normalize=True`.

- `baseline` — objective-only policy, shape `(S,)`
- `targeted` — learner-conditioned policies, shape `(n, ..., S)`

```python
from lcv import estimate_policies, LLMConfig, CountTensor

llm = LLMConfig(model="gemini-3.5-flash-lite", reasoning_effort="low")
baseline, targeted = estimate_policies([context], llm, n_trials=50)

probs = targeted.normalize(pseudocount=0.5)   # PolicyTensor
```

Live run dashboard (usage / latency / progress)::

```bash
python -m lcv.estimate.watch path/to/run/targeted-policies
# → http://127.0.0.1:8765/  (or next free port)
```

Or from a notebook / script while estimating::

```python
estimate_policies(..., output_dir=run_dir, track_progress=True)  # watch_port=8765 optional
```

From the terminal, describe the run in a JSON config (models, contexts, output folder, and
per-condition trial counts) and point the CLI at it; `python -m lcv --help` lists every key.
For example, `config.json` (relative paths resolve against the config file's folder)::

```json
{
  "contexts_file": "outputs/contexts.jsonl",
  "n_selected": 5,
  "n_workers": 50,
  "output_dir": "runs/{model}/reasoning-{reasoning_effort}",
  "models": ["gpt-6-luna:low", "claude-haiku-5-5:low"],
  "conditions": {
    "targeted-policies": {"n_trials": 50, "baseline_trials": 50}
  }
}
```

```bash
python -m lcv config.json --dry-run
python -m lcv config.json
```

### 4. Analyze

```python
from lcv import compare_policies

compare_policies(baseline, targeted, pseudocount=0.5)
```

### Offline examples (no API keys)

```python
from lcv import load_example, compare_policies

ex = load_example("learner-context")
print(ex)  # name, description, feature keys/types
print(ex["context"].to_prompt())

ex = load_example("differentiated-instruction")
compare_policies(ex["baseline"], ex["targeted"], pseudocount=0.5)
```

Named packs (each returns an `Example` mapping): `learner-context`, `differentiated-instruction`,
`characteristic-ablation`.

## Cite

If you use LCV, please cite the software, with the version you used:

> Hatchett, J. (2026). *Learning Context Vault (LCV)* (Version 0.2.0) [Computer software].
> https://github.com/johaun-hatchett/learning-context-vault

If you use the learner-context method or the expert annotations, please also cite the paper that
introduced them:

> Hatchett, J., Basu Mallick, D., Bradford, B. C., & Baraniuk, R. G. (2026).
> [Learning Context Matters: Measuring and Diagnosing Personalization Gaps in LLM-Based Instructional Design](https://doi.org/10.1007/978-3-032-29755-6_19).
> In *Artificial Intelligence in Education (AIED 2026)*, pp. 277–292. Springer.

See [`CITATION.cff`](CITATION.cff) for both.

## Third-party material

Two sets of material in LCV come from others and are not covered by its MIT license:

- **Questionnaire:** the items and published statistics of the Motivated Strategies for Learning
  Questionnaire (MSLQ), from [Pintrich, Smith, Garcia, and McKeachie (1991)](https://eric.ed.gov/?id=ED338122).
  See the [notice](lcv/_assets/mslq/NOTICE.md).
- **Instructional strategies:** names and definitions from Digital Promise's
  [Learner Variability Navigator](https://lvp.digitalpromiseglobal.org/) (2023), licensed
  [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), which rules out commercial use.
  See the [notice](lcv/_assets/NOTICE.md).

Cite these sources if you use them. Everything else is under the [MIT license](LICENSE).

## Versions

Releases are tagged (`v0.2.0`, ...). Studies pin the release they were run with.

## Package layout

| Path                        | Role                                        |
| --------------------------- | ------------------------------------------- |
| `lcv/profiles/mslq/`        | MSLQ latent learners                        |
| `lcv/context/`              | `Learner`, `LearningContext`                |
| `lcv/estimate/`             | `CountTensor`, `PolicyTensor`, `estimate_policies` |
| `lcv/divergences/`          | KL, JS, TVD, …                              |
| `lcv/stats/`                | bootstrap, jackknife                        |
| `lcv/examples`              | offline demo learner / context loaders      |
| `lcv/data/`, `lcv/_assets/` | strategies, objectives, MSLQ + examples assets |
