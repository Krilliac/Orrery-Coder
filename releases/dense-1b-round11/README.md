# Orrery dense 1B, round 11

This experimental checkpoint has **1,009,856,512 dense parameters**. It was widened from the 538M model and selected after full-parameter training. Its native checkpoint is round eleven's `full-training/step-1536`. The Windows kit includes the F16 GGUF and a scoped project-memory snapshot.

| Strict model check | Historical regression | Independent fresh test |
| --- | ---: | ---: |
| Correct answer after the model's source lookup | 14/14 | 13/14 |
| Missing fact investigated and reported unknown | 4/4 | 4/4 |
| Bug fixed by one model-generated edit | 1/4 | 0/4 |
| Working code preserved and marked complete | 4/4 | 4/4 |

The RTX 5070 Ti trained the selected full-weight checkpoint for 1,536 logical updates. A WASI test-worker timeout required replay from a saved optimizer and RNG state. Node1's RX 9060 XT trained the initial feed-forward update and completed a separate 256-step full-weight run. A subsequent 80/20 average tied the workstation checkpoint on the development checks.

The F16 GGUF loaded and generated four tokens in the pinned CPU runtime. Live Sonder HTTP generation and full numerical parity were unverified at the end of this training round. The kit contained 81 verified payload files.

| Artifact | Bytes | SHA256 |
| --- | ---: | --- |
| F16 GGUF | 2,121,659,136 | `7b8085fc3566db15dbd90e708cd8a1c569b714fcee6d78d846a0df55447bb498` |
| Windows kit | 2,141,334,787 | `b7a3a8f70c178f03ccbfcdf0807231dee798b7f5d1fbec014375fc26f41e673d` |

[Private GitHub release](https://github.com/Krilliac/Orrery-Coder/releases/tag/dense-1b-round11)

## Download a model

Use Python 3.12 or newer and a GitHub CLI login with read access to the private repository. From the checkout, run one of the following commands. The helper downloads the parts needed for that choice, verifies their SHA256 digests, and restores the original files under `restored`.

```powershell
# Ready-to-run Windows kit
python releases/dense-1b-round11/fetch.py --set final-kit --out restored

# Standalone F16 GGUF
python releases/dense-1b-round11/fetch.py --set final-gguf --out restored

# Native checkpoint and training configuration
python releases/dense-1b-round11/fetch.py --set selected-native --out restored
```

Use `--list` to see all available checkpoints and experiments. Use `--all --out restored` to recover the whole archive, including the original 538M base from its earlier private release. Each operation reuses verified downloads in `orrery-download-cache`. Add `--verify-only` to reconstruct and check each file without keeping the restored model. The [artifact manifest](artifacts.json) records the original paths, byte lengths, and SHA256 digests.

The archive covers 356 artifact paths in 20 sets, totaling 41,183,247,433 original bytes. They include six distinct 1B checkpoints, an earlier 538M base, adapters, optimizer states, the Node1 weight update, GGUF exports, Windows kits, and evaluation data. The private release stores 23,449,104,044 bytes in 417 shared parts. Some sets also read the previously published 538M base. The [restoration audit](FINAL-CATALOG-AUDIT.json) records which objects are required to reconstruct the final catalog.

## Repository layout

The canonical model implementation is in [orrery](../../orrery/). The experiment directories at the repository root preserve the workspace layout used by rounds four through eleven. The [round-eleven training report](../../orrery-round11/RESULTS.md), [checkpoint selection](../../orrery-round11/FINAL-SELECTION.json) and [fresh evaluation](../../orrery-round11/final-evaluation/RESULT.json) document the selected artifact. Historical desktop and AG variants are preserved under the repository's existing `sources/*` branches.

The [source manifest](source-manifest.json) records each staged file's path, byte length and SHA256. It also identifies withheld original provider inputs and changes to records containing private provider assertions. Source-specific licenses and attribution are in [notices](../../notices/) and the [round-eleven source notes](../../orrery-round11/release/SOURCES.md).

Historical launch scripts retain the filesystem conventions used by their training runs. Scripts that need the previous canonical source under `compute-publication05/checkout` can use a detached worktree at commit `e0e3f1cd90f5178e36218ce8b9dbe71bc4e8364c`. The Windows kit has its own [launch instructions](../../orrery-round11/release/README.md).
