# Reproducing the paper

Two paths:

1. **From the shipped data (CPU only, under a minute once set up).** Every data figure and every value the paper prints
   is rebuilt from `data/paper/`, the measured data of the paper's runs.
2. **Fresh GPU runs.** The cells of `configs/cells/` rerun the paper's measurements on 2 nodes x 4 GPUs. The scorer
   turns the fresh runs into the same tables, and `scripts/paper/compare_runs.py` puts each fresh cell beside the
   paper's value.

## 1. Paper outputs from the shipped data

### Setup (once)

```bash
python3.11 -m venv .venv-fig
.venv-fig/bin/pip install -r env/requirements-figures.txt   # exact pins (matplotlib, pymupdf, ...)
env/fonts.sh fonts/                                        # URW base35 fonts (Nimbus Roman), sha256 checked, needs curl and zstd
source .venv-fig/bin/activate
```

Every command below runs from the repository root with this environment active.

### Everything in one command

```bash
scripts/paper/make_paper.sh --out paper_out --fonts fonts/ [--reference DIR] [--breakdown]
```

It runs `values.py`, renders the five data figures (Figures 1 and 4 to 7) into `paper_out/` and checks each PDF against
`data/paper/figures.sha256`, the sha256 of each submitted figure without the random `/ID` that PyMuPDF writes on every
save. With `--reference DIR` (a folder with the paper's figure PDFs) it compares each PDF with the PDF of the same name
instead. The script sets `SOURCE_DATE_EPOCH` to the time stamp that the submitted figures embed in their converted
fonts. The exit status is 0 only when every value matches and every figure is equal.

### Each paper item

| Paper item | Command (after the setup) | Output |
|---|---|---|
| Every number printed in the text, abstract to conclusion | `python scripts/paper/values.py` | stdout (`paper_out/values.txt` from `make_paper.sh`): key, printed, recomputed, raw, match, and the last line `values N, matched N, mismatched 0` |
| Figure 1, KV a reroute rebuilds against the KV lost | `python scripts/paper/figures/fig_motivation.py --out paper_out --fonts fonts/` | `paper_out/fig_motivation.pdf` |
| Figure 4, host memory of parity against replication | `python scripts/paper/figures/fig_parity.py --out paper_out --fonts fonts/` | `paper_out/fig_parity.pdf` |
| Figure 5, median stall time after detection | `python scripts/paper/figures/fig_pause.py --out paper_out --fonts fonts/` | `paper_out/fig_pause.pdf` |
| Figure 6, work Mendset keeps that the baselines redo (panels a to d) | `python scripts/paper/figures/fig_wins.py --out paper_out --fonts fonts/` | `paper_out/fig_wins.pdf` |
| Figure 7, failure-free cost of protection | `python scripts/paper/figures/fig_overhead.py --out paper_out --fonts fonts/` | `paper_out/fig_overhead.pdf` |
| Stall by recovery step (not in the paper, optional) | `python scripts/paper/figures/fig_breakdown.py --out paper_out --fonts fonts/` | `paper_out/fig_breakdown.pdf` |
| Compare two PDFs | `python scripts/paper/pdfcmp.py a.pdf b.pdf` | `EQUAL (ignoring /ID)` and exit 0, or `DIFF` and exit 1 |
| The sha256 of a PDF without its `/ID` | `python scripts/paper/pdfcmp.py --sha a.pdf` | the form of `data/paper/figures.sha256` |

Every figure script also takes `--data DIR` (default `data/paper`) and reads the font folder from `MENDSET_FONT_DIR`
when `--fonts` is absent. Each prints its plotted values (`VALUE` lines) and its layout checks (`CHECK` lines).
Table 1 is qualitative and Algorithm 1 is text, so neither has data. Figures 2 and 3 are diagrams with no data and are
not part of this repository.

`values.py` reads four code constants (the death poll interval, the heartbeat period, the 256th-token rule and the
streams per rank) from the shipped code when it finds them, and from `data/paper/code/code_fragments.csv` otherwise.
Its last lines say which source each constant came from.

## 2. Fresh GPU runs

`README.md` (section Run) gives the steps: the allocation, `scripts/run_cells.sh --mode smoke|full`, resume, shards and
the measured times. Each cell of `configs/cells/full.tsv` reruns one draw behind the paper with the same build, launch
configuration, workload, load and stop placement. The fresh draw takes the `draw_id` of its row, so the scorer files it
under the same cell (model, dataset, load, context, stop case, method) as the paper's draw.

### Which cells feed which paper item

The scorer writes its tables under `runs/scored/` (`pkg/results/` for the main campaign, `pkg14/results/` for the
follow-up campaign). The shipped data in `data/paper/` holds the same tables of the paper's runs, with fewer columns.
The kinds are the `kind` column of `configs/cells/full.tsv`. The 8 main configurations are V4 Flash on AgentX and
LongBench v2 at high, medium and low load, and Qwen3-30B on AgentX and LongBench v2, all at 1M context.

| Paper item | Cells (kind) | Fresh table under `runs/scored/` | Shipped data |
|---|---|---|---|
| Figure 1 and the motivation values (KV a reroute rebuilds) | `mendset_decode`, `baseline_b4f`, `baseline_b4`, `baseline_b4k`, `baseline_rb` of the 8 main configurations | `pkg/results/*_table.csv` | `results/main_table.csv` |
| Figure 5 (stall time after detection) and the stall values of Section 5.2 | the same cells | `pkg/results/*_table.csv`, `*_pause_breakdown.csv` | `results/main_table.csv`, `results/pause_breakdown.csv` |
| Figure 6(a) (tokens kept and recomputed) | the same cells | `pkg/results/*_kept_lost.csv` | `results/kept_lost.csv` |
| Figure 6(b) and failure during prefill (the long request's TTFT) | `mendset_prefill`, `baseline_*_prefill` | `pkg/results/*_table.csv` (mixed stop), `*_mixed_requests.csv` | `results/main_table.csv`, `results/mixed_requests.csv` |
| Figure 6(c), survivor keep | `survivor_keep_prefill` | `pkg14/results/*_table.csv` | `results/followup_table.csv` |
| Figure 6(d), keep prefix with idle sessions (next-turn TTFT) | `keep_prefix_idle`, `keep_prefix_idle_off`, `baseline_b4f_idle` | the draw folders under `runs/drills/` and `runs/baseline/`, read by `scripts/paper/fresh_data.py` | `drills/next_turn.csv` |
| Keep prefix under load (Section 5.3) | `keep_prefix` | `pkg14/results/*_grid.csv` | `results/followup_grid.csv` |
| Correctness: the strict digest gate on every rebuild, and the planted byte flip that must park | every Mendset cell, `byte_flip_control` | `pkg/results/*_correctness.csv` | `results/correctness_main.csv`, `results/planted_controls.csv` |
| Serving after the recovery | the 8 main configurations | `pkg/results/*_service.csv` | `results/service.csv` |
| Figure 7 and Section 5.4 (failure-free cost of protection) | `nofault_pair` | `runs/nf/` (one receipt per pair), `pkg14/results/*_cost.csv` | `nofault/`, `results/cost.csv`, `results/followup_cost.csv` |
| Communicator build and two-node transfer values (Section 3) | `mbench_two`, `mbench_e23` | `runs/mbench/` | `results/microbench.csv`, `results/bw_probe_two_nodes.txt` |
| gpt-oss-120b (not in the paper) | every `gptoss` cell | per-draw scores, the correctness, setup and cost tables | none |

Figure 4 (host memory of parity against replication) and the fleet sizing values come
from the shipped data only (`drills/mirror_mem.out`, `sim/`). The V4 Pro values come from the shipped data only: the
V4 Pro is not part of the run grid.

### Compare with the paper

At the end of a run, `scripts/run_cells.sh` runs both scorers and then:

```bash
python scripts/paper/compare_runs.py runs/scored --out runs/scored/compare_runs.csv
```

For each fresh cell (model, dataset, load, context, stop case, method) it prints the stall time (the measured pause
minus that method's own detection time, the paper's rule), the tokens recomputed, and under the mixed stop the long
request's TTFT, each beside the paper's value of the same cell and the ratio fresh / paper. Run it on any scored
folder, for example the scorer's output of a partial run.

### Figures from your runs

```bash
scripts/paper/make_paper.sh --runs runs --out paper_out/fresh --fonts fonts/
```

It draws Figures 1, 5, 6 and 7 from the scored runs and Figure 4 from the shipped data (`drills/mirror_mem.out`, copied
into `paper_out/fresh/data`). `values.py` does not run, and the figures are not compared with the paper.
`scripts/paper/fresh_data.py` copies the score tables under the shipped names, writes the two failure-free receipts of
Figure 7 and reads the next-turn TTFT of the three idle draws of Figure 6(d) with the same checks as the paper's reader.

A figure is drawn only when every cell it reads (the table above, the `-d2` cells that add a second draw included) has
ended DONE and its draw is in the score tables. The one exception is `flash-longbench-1m-low-mendset-decode-d2`, which
the paper's figures do not use: no figure waits for it, but once it is DONE and scored the scorer counts it into its row
of Figures 1 and 5. Otherwise `paper_out/fresh/data/<figure>.missing` names each missing
cell, to run with `scripts/run_cells.sh --mode full --only <cell>`, and the exit status is 1. A cell that is DONE but not
in the tables (a run stopped before its scoring step) needs the runs scored again:
`$MENDSET_PY harness/score/score_runs.py runs runs/scored --rescore`. Figure 6 is also refused when a next-turn reading
fails its checks.

In `runs/scored/pkg14/results/*_table.csv` the follow-up Mendset rows of Figure 6(c) also count the plain Mendset
prefill draw of the same configuration, which runs another build and does not keep the survivors' partial prefills.
`fresh_data.py` therefore takes the Mendset value of Figure 6(c) from the survivor-keep draws only, as the median over
those draws of each draw's median time from the failure to the 256th new token
(`pkg14/results/*_mixed_requests.csv`, `stop_to_256th_token_s`). `fig_breakdown` (`--breakdown`) is never drawn from
fresh runs, because its reroute step split is fixed to the paper's draws.

### Limits

- One draw per cell, as in the paper. A fresh draw varies with the load, the node pair and the network, so a ratio
  near 1 is expected for the order of the values, not for every digit.
- A retried cell keeps only its last try in the scored set. The earlier tries stay in `runs.retired/`.
- The gpt-oss-120b cells are scored per draw. The paper's main tables have no gpt-oss rows.
- The two microbenchmark cells always end as DONE: read each step's status in `runs/mbench/steps.tsv`.
