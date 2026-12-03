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

## Restore from the local model archive

Round eleven's GitHub release was skipped. This branch contains the implementation, training and export scripts, evaluation records, and checksums. The trained weights and the complete archive remain on the training workstation. To run the same trained model on another machine, copy the F16 GGUF or Windows kit, or transfer the archive parts and restore them using Python 3.12 or newer.

With the transferred parts in a directory named `parts`, run the following from the repository root. Set `$set` to `final-kit`, `final-gguf`, or `selected-native` for the Windows kit, standalone export, or native training checkpoint respectively.

```powershell
$set = 'final-kit'
python releases/dense-1b-round11/restore.py --manifest releases/dense-1b-round11/artifacts.json --parts ./parts --set $set --out ./restored
```

The restore utility checks each part and each reconstructed file against the [artifact manifest](artifacts.json). Add `--verify-only` to check reconstruction without keeping the output. Replaying training requires the starting weights and training inputs. The source manifest identifies provider inputs that must be obtained separately. A clean-machine replay producing identical weights remains unverified.

The archive covers 356 artifact paths in 20 sets, totaling 41,183,247,433 original bytes. They include six distinct 1B checkpoints, an earlier 538M base, adapters, optimizer states, the Node1 weight update, GGUF exports, Windows kits, and evaluation data. The local archive stores 23,449,104,044 bytes in 417 shared parts. Some sets also read the previously published 538M base. The [restoration audit](FINAL-CATALOG-AUDIT.json) records which objects are required to reconstruct the final catalog.

## Repository layout

The canonical model implementation is in [orrery](../../orrery/). The experiment directories at the repository root preserve the workspace layout used by rounds four through eleven. The [round-eleven training report](../../orrery-round11/RESULTS.md), [checkpoint selection](../../orrery-round11/FINAL-SELECTION.json) and [fresh evaluation](../../orrery-round11/final-evaluation/RESULT.json) document the selected artifact. Historical desktop and AG variants are preserved under the repository's existing `sources/*` branches.

The [source manifest](source-manifest.json) records each staged file's path, byte length and SHA256. It also identifies withheld original provider inputs and changes to records containing private provider assertions. Source-specific licenses and attribution are in [notices](../../notices/) and the [round-eleven source notes](../../orrery-round11/release/SOURCES.md).

Historical launch scripts retain the filesystem conventions used by their training runs. Scripts that need the previous canonical source under `compute-publication05/checkout` can use a detached worktree at commit `e0e3f1cd90f5178e36218ce8b9dbe71bc4e8364c`. The Windows kit has its own [launch instructions](../../orrery-round11/release/README.md).
