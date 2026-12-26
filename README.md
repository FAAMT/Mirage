# Mirage

**A transformer accelerator in VHDL. I designed about half of it by hand, then steered an AI agent through the rest.**

Mirage computes the matrix multiplications and the softmax of a transformer encoder on a Digilent Cora Z7-07S, a small
Zynq board. The model it is checked against translates English to Arabic.

| What | Result |
| :-- | :-- |
| **On the real chip** | 2,352 jobs replayed, 61,632 values compared, all equal to the model |
| **Timing** | met at 100 MHz, with 0.214 ns to spare |
| **Size** | 2,724 of 14,400 LUTs, 34 of 66 DSP slices, 36.5 of 50 block RAMs |
| **Who did what** | About 40% of the code is mine, written before any agent. The agent finished the design under tests and gates I wrote |

The full story, with video: **[fahadtajiki.com/projects/mirage.html](https://fahadtajiki.com/projects/mirage.html)**

## Where things are

| Folder | What is in it |
| :-- | :-- |
| `rtl_v2/` | the design that runs on the board |
| `rtl/` | the first version: my cores, and the agent's first ones |
| `model_ref/` | the bit-exact reference model, in Python |
| `sim/`, `tb/` | simulation and testbenches |
| `sw/` | the driver, the board bring-up and the [demo](sw/board/demo/README.md) |
| `tcl/`, `xdc/` | Vivado scripts and constraints |
| `runs/`, `reference/` | Vivado logs and reports, kept as evidence |

## Read next

- [V2_DESIGN.md](V2_DESIGN.md): why the first version did not fit, and what changed
- [PROVENANCE.md](PROVENANCE.md): every change, with its measurements
- [KNOWN_ISSUES.md](KNOWN_ISSUES.md): what is still open
- [docs/v1-sizing.md](docs/v1-sizing.md): how the first version was measured in Vivado (this page until December 2026)
