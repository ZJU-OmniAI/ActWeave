<h1 align="center">
  <img src="media/omniai_logo.png" alt="OmniAI" width="44" align="absmiddle">&nbsp;
  <img src="media/logo.png" alt="ActWeave logo" width="64" height="64" align="absmiddle">&nbsp;
  ActWeave
</h1>

<p align="center"><strong>Effect-Threaded Programming for Embodied Control</strong></p>

<p align="center">
  <a href="docs/ActWeave_Technical_Report.pdf">Technical Report</a> &middot;
  <a href="#overview">Overview</a> &middot;
  <a href="#method">Method</a> &middot;
  <a href="#results">Results</a> &middot;
  <a href="#demonstration">Demo</a> &middot;
  <a href="#getting-started">Getting Started</a>
</p>

![A tower-building operation connects the intended bridge, its transport program, and evidence of support.](media/actweave_teaser.png)

## Overview

Robot manipulation aims to change relationships in the physical world: an object is securely grasped, a board gains support, or a bowl remains nested after release. These changes often span multiple programs, motions, and observations, while interfaces centered on individual tool calls scatter operation goals, geometric evidence, and effect feedback. This creates an **Intent-Effect Gap: program execution and its intended physical effects lack an explicit, sustained connection.**

**ActWeave makes physical operations a first-class abstraction for embodied programming.** We introduce **Effect-Threaded Programming**, weaving operation intent, executable programs, and effect evidence into an evolving **Effect Thread**. Each operation gains a unified representation across planning, execution, and revision: the goal specifies what should change, the program determines how to change it, and the observed effect informs the next decision.

## Method

ActWeave connects three stages to turn physical goals into executable operations that can be revised through effect feedback.

1. **Intent Grounding: give physical operations explicit, persistent intent.** Organize the objects, current evidence and assumptions, desired change, expected effect, and relations to preserve into an explicit operation intent. The operation retains a clear goal and basis for decisions across successive programs.
2. **Execution Binding: connect object goals to executable programs.** Establish object and functional-point geometry from current measurements, translate object goals into robot motion targets through hand-object bindings, and compose geometric computation, motion, and numerical branches. Link actual execution intervals, endpoints, and errors to the corresponding operation, bringing execution feedback back to the physical goal it serves.
3. **Effect Reconciliation: use observed effects to drive operation revision.** Compare geometric residuals, source images, and visual judgments with the operation's expectations within the same Effect Thread. This comparison informs whether to continue execution, refine parameters, or change the method. The operation's basis and expectations evolve with new evidence, grounding subsequent programs in the physical changes that have occurred.

![ActWeave Agent architecture: grounded intent and geometric binding drive persistent Python, while execution receipts and observations return to Astra for effect reconciliation.](media/actweave_architecture.png)

In ActWeave Agent, **an Effect Thread lets Astra reason about the same physical operation across turns**. Astra writes programs from the official task description and current observations. One program can advance several operations, while each operation's execution records and observations stay linked to its revision. When a new decision is needed, Astra uses that evidence to revise the next program. The bowl-stacking example follows one thread from grasping to placement and confirmation that the bowl is supported.

## Results

In a local RoboDojo evaluation covering **136 episodes across 34 non-Open tasks**, ActWeave achieves **71.88% SR** and **76.45 Score**, compared with **36.46% SR** and **43.91 Score** for Baseline.

| Dimension | Baseline SR (%) | ActWeave SR (%) | Baseline Score | ActWeave Score |
|:---|---:|---:|---:|---:|
| Generalization | 20.83 | 68.75 | 23.75 | 72.19 |
| Precision | 25.00 | 53.13 | 32.81 | 58.13 |
| Long-Horizon | 25.00 | 65.63 | 42.81 | 75.47 |
| Memory | 75.00 | 100.00 | 76.25 | 100.00 |
| **Overall** | **36.46** | **71.88** | **43.91** | **76.45** |

<img src="media/robodojo_results.svg" alt="Baseline and ActWeave SR and Score by RoboDojo dimension and overall." width="100%">

Both methods use the same four fixed seed-0 cases per task, including two standard and two randomized cases for Generalization. **We will report results on the full 1,700-case non-Open evaluation, covering 50 cases per task, in a future update.**

## Demonstration

| Baseline | ActWeave |
|:---:|:---:|
| ![Baseline on nesting-doll sorting.](media/nesting_dolls_baseline.gif) | ![ActWeave on nesting-doll sorting.](media/nesting_dolls_actweave.gif) |


## Getting Started

### 1. Install the runtime

The runtime requires Linux, Python **3.11.8+ in the 3.11 series**, Node.js **22.19+**, npm, Git, and bubblewrap. RoboDojo runs in its own simulation environment. SAM3 runs in a separate CUDA-enabled Python environment. Astra and Jev are accessed through their APIs.

Activate the policy Python environment and run:

```bash
git clone https://github.com/ZJU-OmniAI/ActWeave.git
cd ActWeave
export ACTWEAVE_ROOT="$PWD"
bash scripts/install.sh
```

Install [SAM3 and its weights](https://github.com/facebookresearch/sam3) in a perception environment with a compatible CUDA build of PyTorch, then run:

```bash
bash "$ACTWEAVE_ROOT/scripts/install_perception.sh"
```

### 2. Configure services and Python isolation

From the repository root, run:

```bash
cp configs/runtime_template.json configs/runtime.local.json
cp configs/sandbox_template.json configs/sandbox.local.json
export EVO_CONFIG="$ACTWEAVE_ROOT/configs/runtime.local.json"
export OPENAI_BASE_URL="https://your-astra-endpoint/v1"
export OPENAI_API_KEY="your-astra-key"
export JEV_API_KEY="your-jev-key"
```

Set the following in your local configuration:

- **Models:** Set `model` to the Astra model ID, `jev.model` to the Jev model ID, and `jev.endpoint` to the full System One URL.
- **Policy Python:** Set `policyPython` to the absolute path of the policy environment's Python interpreter.
- **Sandbox:** In `sandbox.local.json`, point `base` to the base Python 3.11 installation and `python` to its interpreter. Point `mounts` to the NumPy, SciPy, OpenCV, and Pillow packages and their shared-library directories in the policy environment.
- **Services and output:** Set `ports.bridge` for standalone bridge startup, `ports.perception` for SAM3, and `outputRoot` for episode records. Relative paths resolve against the repository root.

API credentials are read from environment variables. Git ignores machine-specific `*.local.json` files and downloaded runtime assets.

### 3. Start perception and the bridge

Set `ACTWEAVE_ROOT` and `EVO_CONFIG` in each terminal. In the SAM3 environment, choose an available GPU and start the perception service:

```bash
python "$ACTWEAVE_ROOT/python/perception/server.py" \
  --model /absolute/path/to/sam3.pt --gpu 0 --port 8002 \
  --backend sam3 --runtime-config "$EVO_CONFIG"
```

The service port must match `ports.perception`. To connect a standalone simulator client, start the bridge from the policy environment with the API variables set:

```bash
npm --prefix "$ACTWEAVE_ROOT" start
```

The standalone bridge listens on `127.0.0.1:8100` by default and serves one environment per instance. The client forwards RoboDojo's official `detailed_instruction`, along with RGB images and public robot state from the current episode.

For evaluation through [XPolicyLab](https://github.com/XPolicyLab/XPolicyLab), use the ActWeave adapter with `arx_x5 / joint` and `eval_batch: false`. The adapter starts a separate bridge for each policy server.

## License and Acknowledgements

ActWeave is released under the [MIT License](LICENSE). The [Python PTC components](packages/ptc-runtime-python/vendor/NOTICE) and [PyRUA-Lean / PyRUA-RSI](THIRD_PARTY_NOTICE) retain their original licenses and attribution notices.

We build on [DeepSeek Harness](https://github.com/deepseek-ai/deepseek-harness) for the online Agent runtime and [SAM3](https://github.com/facebookresearch/sam3) for segmentation. We thank [RoboDojo](https://robodojo-benchmark.com/) for the environment and reference data.

We thank the [PyRUA-RSI](https://github.com/DAGroup-PKU/PyRUA-Lean) contributors for the open-source manipulation code reused and adapted in ActWeave's tool layer.
