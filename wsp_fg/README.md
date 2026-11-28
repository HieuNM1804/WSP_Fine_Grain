# WSP-FG: an LLM edits CLIP ViT-B/32's weights for fine-grained ZS-SBIR

A harness in the style of *Sparks of Weight Space Programming*,
[Experiment 8](https://github.com/RikiyaT/lm_understand-logs/tree/main/exp8_math), ported from
[HieuNM1804/WSP](https://github.com/HieuNM1804/WSP) (category-level ZS-SBIR) to the **fine-grained** task and to
**Kaggle**. An editor LLM (Claude Opus 5.5, effort `xhigh`, through Claude Code with every tool switched off) reads
the weights of CLIP's image encoder and edits them directly, with no training and no gradients. Its only actions are
one ```python block per reply (a persistent CPU kernel) or one ```forward block (a GPU forward pass, counted against
the budget).

| | Exp 8 (logs) | WSP (category) | This harness |
|---|---|---|---|
| Editor | `gpt-6-astra` via Codex, tools off | `gpt-6.2-astra` max via Codex | `claude-opus-5-5` at `xhigh` via Claude Code, tools off, audited per turn |
| Network | Qwen3.5-0.8B | CLIP ViT-B/32 | CLIP ViT-B/32 (`ViT-B-32.pt`), every tensor editable, checks: shape and finite values |
| Practice data | GSM8K / MATH train | seen Sketchy-Ext categories | the 104 **seen** Sketchy Basic categories: 10,400 photos (100 per category) and 57,587 sketches, each tied to its own photo |
| Forward pass | `generate` / `teacher_forced` | `retrieve` (mAP@200) / `read` / `stats` | `retrieve` (rank of each sketch's own photo among the photos of its category: acc@1, acc@5, mrr, paired SE over queries and categories) / `read` / `stats` |
| Evaluation | MATH-500, GSM8K... | Sketchy-Ext split 2, mAP@200 | the 21 unseen categories of `src/data_config.py` (12,694 sketches, 2,100 photos): **Acc@1 / Acc@5**, each sketch ranked against the 100 photos of its category, by `src/infer_raw_clip.py`; never shown to the editor |
| Machine | rented GPU node | Colab / WSL | Kaggle notebook (GPU), runs in the background, snapshots to `/kaggle/working` |

The task prompt is [tasks/sketchy_fg/message.txt](tasks/sketchy_fg/message.txt) (`fg-v1`). It keeps the structure and
rules of the WSP `sbir-v3` prompt (itself Exp 8's v3), with EXPLAIN EVERY STEP from turn 1, and replaces the goal,
background, data, metric and pass descriptions with instance-level ones.

## Run on Kaggle with Internet off (editor on your machine)

When the Kaggle session has no Internet, neither the code transfer nor the editor's API calls can start from Kaggle.
The VS Code notebook bridge (extension `local-datamate.colab-bridge`, a file queue in `.colab_bridge/`) still reaches
the kernel, so the work is split: **Kaggle** runs the driver (`--backend relay`), the sandbox kernel, the forward
passes, the evaluations and the snapshots; **your machine** runs only the editor. For every turn
`wsp_fg/local/relay.py` fetches the prompt, calls Claude Code here through `harness/backend_claude.py` (a new session
with its own state folder `wsp_fg/runs_local/<run>/claude_config`, tools off, the neutral system prompt) and sends the
reply and its raw event stream back, so the turn records and the tool-free audit on Kaggle are those of the real call.

Keep VS Code open with `kaggle.ipynb` connected to the Kaggle kernel and do not run long cells in it while a run is
served (the bridge needs an idle kernel; busy jobs are retried). Run the serving commands from your own terminal, not
from inside another Claude Code session. The token comes from `claude setup-token` (environment variable
`CLAUDE_CODE_OAUTH_TOKEN`, or a hidden prompt); it stays on your machine.

```bash
python wsp_fg/local/relay.py check        # bridge, kernel, GPUs, dataset, code version on Kaggle
python wsp_fg/local/relay.py push         # HEAD (git archive) -> /kaggle/working/WSP_Fine_Grain, SHA-256 checked
python wsp_fg/local/relay.py weights      # ViT-B-32.pt: a copy in /kaggle/input, else upload ~/.cache/clip/ViT-B-32.pt
python wsp_fg/local/relay.py deps         # only if setup reports missing packages (wheels downloaded here)
python wsp_fg/local/relay.py setup        # setup_kaggle.sh: practice split, tests
python wsp_fg/local/relay.py baseline     # unedited model on the unseen split
python wsp_fg/local/relay.py start --budget 50          # launch on Kaggle and serve the editor turns
python wsp_fg/local/relay.py status --run <name>
python wsp_fg/local/relay.py serve --run <name>         # re-attach after Ctrl+C or a lost connection
python wsp_fg/local/relay.py resume --run <name>        # restart the driver (from its snapshot in a new session)
python wsp_fg/local/relay.py fetch --run <name> [--snapshot]   # results to wsp_fg/runs_local/<name>/fetched/
```

While nobody serves, the driver simply waits for the reply; nothing is lost. Runs live in `/wsp/runs/` and
snapshots in `/kaggle/working/wsp_snapshots/`; `fetch --snapshot` brings a resumable copy to your machine.

## Run on Kaggle with Internet on

Open [`../kaggle.ipynb`](../kaggle.ipynb) in a Kaggle GPU notebook with Internet on and the dataset
`b20dccn616nguynhutun/sketchy-fg` attached (mounted at `/kaggle/input/datasets/b20dccn616nguynhutun/sketchy-fg`).
Add the Kaggle secret `CLAUDE_CODE_OAUTH_TOKEN` (create it locally with `claude setup-token`) or `ANTHROPIC_API_KEY`;
add `GITHUB_TOKEN` only to publish results. Then run the cells in order:

1. clone or update this repository in `/kaggle/working/WSP_Fine_Grain`;
2. `setup_kaggle.sh`: bubblewrap if the container allows it, the Claude Code CLI in `.kaggle-tools/`, `ViT-B-32.pt`
   (SHA-256 checked), `prepare.py` (exports `model/`, writes `tasks/sketchy_fg/practice/` and `task.json`, checks the
   official Sketchy Basic counts) and the unit tests;
3. one short tool-free call to check the editor;
4. the unedited baseline on the unseen split (`eval/unedited_sketchy_fg/result.json`);
5. a background run (`run_kaggle.sh`); 6. monitoring; 7. resume; 8. stop; 9. result bundle and publishing.

Equivalent shell commands from the repository root:

```bash
bash wsp_fg/setup_kaggle.sh /kaggle/input/datasets/b20dccn616nguynhutun/sketchy-fg
python wsp_fg/eval/evaluate_edit.py --original
bash wsp_fg/run_kaggle.sh --task wsp_fg/tasks/sketchy_fg --run wsp_fg/runs/<run> --budget 50
bash wsp_fg/run_kaggle.sh --run wsp_fg/runs/<run> --resume
```

**Session limits.** A Kaggle GPU session ends after at most 12 hours. After every forward pass and every 10 turns the
driver writes `/kaggle/working/wsp_snapshots/<run>.tar.gz` (the run folder without the `.npy` arrays of earlier passes).
In a new session, run cells 1 and 2, set `resume_name` in cell 7 and run it: the snapshot is restored, the conversation
restarts with the handoff message (task + the editor's `notes.md`), and the editor is told which arrays are gone.
Save a notebook version (Quick Save) to keep `/kaggle/working` between sessions.

**A fresh editor session.** The editor never sees the setup, the notebook or anything outside the protocol. Each
run creates a new Claude Code session with its own state folder (`<run>/claude_config`, so no history, auto-memory or
settings from any other use of Claude Code) and an empty working folder; its system prompt is the one line in
`harness/instructions.md`, and its first message is exactly `<run>/message.txt`. Every later message is only what the
protocol defines: the output of its own Python run or forward pass, the handoff message every 40 turns, and notes
from `notices/` (written only by the experimenters, or by `snapshot.py restore`). The check call in notebook cell 3
uses a separate temporary session that the run never resumes. `turns/tNNN/prompt.txt` records exactly what the
editor received in every turn.

**Sandbox.** With bubblewrap the kernel has no network and sees only `/model`, `/practice` (seen categories) and
`/work`. If the container refuses user namespaces, `--sandbox auto` falls back to `plain` mode: a subprocess with a
cleared environment, CUDA hidden and the same paths as symlinks; isolation of other paths and of the network is then
a rule of the prompt (as for Exp 8's rules that cannot be enforced technically), and the mode is recorded in
`config.json` and `loop.log`. Plain mode allows one run per machine at a time.

## Layout

```
prepare.py                 export model/ and tasks/sketchy_fg/{practice/,task.json} (seen categories only)
common.py                  paths, model building with edits (shared by the GPU side)
harness/driver.py          turn loop, rules, state, logs, handoffs, notices, checkpoints, snapshots, final export
harness/backend_claude.py  one tool-free Claude Code call per turn + audit
harness/kernel_client.py   sandboxed persistent kernel (bwrap or plain), timeouts, restarts, memory watchdog
harness/sandbox_lib/       kernel.py, prelude.py (NAMES, load, save_edit, ...), edit_rules.py (shared with GPU side)
harness/forward.py         GPU forward-pass tool: retrieve (FG ranks), read, stats
harness/snapshot.py        resumable run snapshots (save / restore)
harness/export_readable.py runs/<run>/readable/ in the format of the released p50c/readable
harness/resources.py       RAM / GPU / disk checks, watchdog floor, OOM-first and nice for our processes
eval/evaluate_edit.py      unseen-split score of an edit (src/infer_raw_clip.py, unchanged protocol)
publish_results.py         result.zip of a completed run, pushed to the branch results/<run>
setup_kaggle.sh, run_kaggle.sh
runs/<run>/                one run, same files as the released logs (see harness/driver.py docstring)
```

## Forward passes

`retrieve` selects photos and the sketches of those photos (`photos_per_category`, `sketches_per_photo`, fixed
subsets) or explicit id lists in which every sketch's own photo is present. With the default `"gallery": "category"`
each sketch is ranked against the photos of its own category in the pass, exactly as in the evaluation;
`"gallery": "all"` ranks it against every photo of the pass. With `"model": "both"` it returns the paired difference
edited - original in acc@1, acc@5 and mrr with standard errors over queries and categories. Every pass also writes the
embeddings, ln_post features, optional residual/MLP activations, `per_query.csv` (rank and top-1 photo per model) and
`per_category.csv`. `read` and `stats` are unchanged from WSP, with the FG selection keys.

**Checkpoints and scores.** The practice categories are split once by `prepare.py` into 83 diagnosis and 21 held-out
validation categories (`practice/split.json`, a fixed hash rule, given to the editor in the prompt). When pass 10, 20,
30 and 40 complete, the edit that pass measured is copied to `checkpoints/pass_0kk/` and scored with the evaluation
protocol on the **validation** split (21 seen categories, `eval/<run>/pass_0kk_val.json`) and on the **test** split (21
unseen categories, `eval/<run>/pass_0kk.json`); the submitted edit after pass 50 is scored as `final` and
`final_val`. `relay.py serve` prints each new pair of scores in your terminal, next to the unedited baselines. With each pair it prints
the editor's token use and cost up to that checkpoint (`harness/costs.py`: the CLI's `total_cost_usd` per call, and an
estimate from the token counts at list prices as a cross-check; also in `eval/<run>/<label>_cost.json`), and after every
turn the running total.

None of these scores reaches the editor: the evaluations run as separate GPU jobs, their results are written only to
`wsp_fg/eval/<run>/` (mode 0700, with `scores.log`), never to the run folder, its logs or the messages, and in plain
sandbox mode the kernel runs as an unprivileged user that cannot read root-only folders (the scores, the snapshots,
the logs under `/root`).

**Rules that cannot be enforced technically** (stated in the prompt, as in Exp 8): no training or iterative fitting
into weights; no simulating the encoder in the kernel, including scoring transformed embeddings in place of a forward
pass; no use of the evaluation categories. Read `explanations.md` and `tool_calls.jsonl` to audit them.
