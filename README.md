# EpiSpectra

> *"Three spectral lenses (wavelet · Fourier · graph-Laplacian) decode the epigenome around any non-coding variant; conformal prediction certifies the uncertainty; FastMCP and PydanticAI deliver it to the user — all on CPU."*

EpiSpectra is a CPU-deployable bioinformatics tool for non-coding variant interpretation. It composes AlphaGenome predictions with three classical spectral decompositions — wavelet (fSuSiE), Fourier (DFT, 8 features), graph-Laplacian (heat kernel) — wraps the result with Mondrian split conformal prediction, and ships a typed CLI + Python API + FastMCP server.

**Status:** under active development. Currently at phase **M0 (repository bootstrap)** of the roadmap in `docs/implementation_roadmap.md`.

---

## Quickstart for biologists (6 steps)

EpiSpectra is designed for researchers who are comfortable on the command line but are not Python experts. The path from a fresh machine to your first variant score:

### Step 1 — Install `uv` (one time, per machine)

`uv` is a fast Python package manager that handles the whole environment in one command.

- **macOS / Linux:**
  ```bash
  curl -LsSf https://astral.sh/uv/install.sh | sh
  ```
- **Windows (PowerShell):**
  ```powershell
  powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
  ```
- **Windows (winget):**
  ```powershell
  winget install --id=astral-sh.uv -e
  ```

Open a new terminal and verify with `uv --version`.

### Step 2 — Clone EpiSpectra

```bash
git clone https://github.com/epispectra/epispectra.git
cd epispectra
```

### Step 3 — Install the environment

```bash
uv sync
```

This downloads Python 3.11, all pinned dependencies (`polars`, `lightgbm`, `mapie`, etc.), and the EpiSpectra package itself in one shot. **Never run `pip install`** — `uv` manages everything.

### Step 4 — Set your AlphaGenome API key

EpiSpectra calls Google DeepMind's AlphaGenome model. Get an API key from the AlphaGenome site, then:

- **macOS / Linux:**
  ```bash
  export ALPHAGENOME_API_KEY="your-key-here"
  ```
- **Windows (PowerShell):**
  ```powershell
  $env:ALPHAGENOME_API_KEY = "your-key-here"
  ```

(For permanent setup, add this to your shell profile or a `.env` file — never commit the key.)

### Step 5 — Collect raw data files (manual)

EpiSpectra **does not auto-download** raw data. You collect the files yourself per the inventory in [docs/v2_03_data_sources.md](docs/v2_03_data_sources.md) and place them under `epispectra_data/raw/`. The Week-1 starter set (~17 GB) is listed in §13 of that document.

Then check what's present:

```bash
uv run epispectra validate-data
```

This prints a list of present + missing files with the download URL for each missing one. No file is overwritten or downloaded automatically.

### Step 6 — Score a variant

Once your raw data is in place and the AlphaGenome cache is populated (see [docs/implementation_roadmap.md](docs/implementation_roadmap.md) §2.6 for the precompute script):

```bash
# Command line
uv run epispectra score chr1_12345_A_G --tissue cortex --disease AD

# Python notebook / script
uv run python -c "
from epispectra import EpiSpectra
es = EpiSpectra()
result = es.score('chr1_12345_A_G', tissue='cortex', disease='AD')
print(result.model_dump_json(indent=2))
"
```

Output is a strictly-typed `PredictionSet` object: pathogenicity probability, conformal prediction set, per-tissue empirical coverage, and SHAP-attributed contributions per feature group.

---

## Documentation

| Document | Contents |
|----------|----------|
| [docs/v2_00_README.md](docs/v2_00_README.md) | Pitch, document map, what's in/out (frozen blueprint entry point) |
| [docs/v2_01_spectral_framework.md](docs/v2_01_spectral_framework.md) | Theoretical core: the three spectral lenses |
| [docs/v2_02_mathematical_notation.md](docs/v2_02_mathematical_notation.md) | Authoritative symbols, formulas, DFT feature table |
| [docs/v2_03_data_sources.md](docs/v2_03_data_sources.md) | Open-source database catalog + raw-data directory schema |
| [docs/v2_04_statistical_protocols.md](docs/v2_04_statistical_protocols.md) | Statistical pitfalls (P1–P5), hyperparameter defaults, splitting protocol |
| [docs/v2_05_system_architecture.md](docs/v2_05_system_architecture.md) | Scientific core (L1–L6) + usability shell |
| [docs/v2_06_validation_plan.md](docs/v2_06_validation_plan.md) | Ablation matrix, risk matrix, decision criteria |
| [docs/v2_07_reproducibility_and_execution.md](docs/v2_07_reproducibility_and_execution.md) | Software pins, seeds, hardware, timeline |
| [docs/implementation_roadmap.md](docs/implementation_roadmap.md) | Phase-by-phase build plan (M0 → publication) |

The `docs/v2_*.md` files are **frozen**; everything else is mutable.

---

## License

Apache-2.0. See `LICENSE`.

## Citation

A bioRxiv preprint will accompany the M6 milestone. Until then, please cite the GitHub commit hash.
