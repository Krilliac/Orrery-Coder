# Assembly (26th language) and the provisional shader/GPU/config languages

Owner decision 2026-12-11: add **assembly** as a 26th language; fold in **HLSL, GLSL, CUDA, WGSL, XML and TOML** as
*provisional* (their yield is reported separately so any of them can be dropped). Status: code and tests committed, the
Stack v3 pass **not launched** (no VM was started; launch after review).

## What changed in the import pipeline

* `import_external/extra_langs.py` (new): `NEW_LANGS` (`assembly`, `hlsl`, `glsl`, `cuda`, `wgsl`, `xml`, `toml`), the go-enry
  label table, lower-case aliases and the path-extension fallback. `reuse.CANONICAL_LANGS` is **not** extended: the 25-language
  tuple, `GITHUB_LANG_MAP`, `STARCODER_FOLDER_MAP`, `multilang_quotas.json` and `canonical_minus_markdown` stay exactly as they were,
  so no existing source changes what it keeps.
* `langscope.py`: `canonical_from_label` / `canonical_from_path` take `extended=False`; the scope gate and the Stack v3 adapter pass
  `extra_langs.extended_for(spec.languages)`, so the new keys resolve only for a source whose spec lists one of them. An
  existing source still drops an "Assembly" file as `lang_scope:lang_outside_25`. `_FAMILY` gains the comment syntax of the seven
  (assembly `;` `#` `//` `@` and `/* */`; HLSL, GLSL, CUDA, WGSL `//` and `/* */`; XML `<!-- -->`; TOML `#`).
* `spec.py`: an explicit `languages` list may name the new keys; `canonical_minus_markdown` is still the 24 non-markdown of the 25.
* `ops/gcp/stackv3_prefilter_newlangs.py` and `stackv3_prefilter_newlangs_startup.sh` (new): the prefilter pass for the seven,
  writing only under `stackv3_prefilter_newlangs/`. The original two files are untouched.
* Tests: `tests/test_extra_langs.py` (differential check against the origin/main mapping functions, a digest of the 25
  comment-syntax entries, scope/adapter/comment/English gates, the prefilter pass on a synthetic shard).

## Deliberately not changed (decide when the gate has measured these languages)

* **Canary fixtures** (`canary.py`): they are tied to a source's languages and to Python; adding a fixture would change the canary
  set of every existing source. A source that lists a new language still gets the existing canaries (scope-gate drops included).
* **Training side**: `multilang_quotas.json`, `build_stage2_repo_4k_fim.py` per-language caps, `fetch_multilang_corpus` maps,
  the tokenizer (byte-level BPE with no language tags, nothing to add) and `decon._LANG_ALIASES` (eval record languages) stay on the 25.
* **Sampling strata** (`runner.sample_stratum`) put new-language rows in the `_` bucket; irrelevant to sharded full runs.
* **No source spec** for the new files is committed. A gate run needs one (languages = the seven, `prefilter_languages` false, inputs
  from the new prefix); write it after the owner picks the languages to keep.
* `.inc` counts as assembly only through an explicit "Assembly" label (PHP/Pascal/C use the extension too). `ShaderLab`, `Metal`,
  `LLVM`, `XSLT`, `WebAssembly` are not included.
* Comment-gate limits: `#` is a comment marker (GAS on x86/RISC-V/MIPS), so ARM `#imm` and `#include` lines count as comment text for
  the English gate (harmless, no code is removed); SPARC `!`, m68k `|` and column-0 `*` are not recognised.
* Licence scanning (`licence.py`) uses each new language's own comment syntax (`_FAMILY`) for the body-comment scan and the
  banner scan, so a copyleft notice in an assembly `;` or `@` comment is dropped like one in C. `leading_comment_block` takes
  `lang` and opens an assembly header with `@` too. The shared fallback (`_BODY_COMMENT_START`) is unchanged, so JSON, Markdown
  and unknown languages behave as before.

## Differences from the 25-language pass

* Size filter: the original pass has none. This one drops files over 1,000,000 bytes, the gate's own `too_large` limit
  (`intake.py` `MetaSizeGate`), so it is still lossless for the gate. On shard 0 nothing was over the limit; the all-licence XML
  of that shard had 3 such files holding a fifth of the XML bytes, so it matters for XML in general.
* Output also carries per-language `by_lang` counts in the stats line (`stats.jsonl`).

## Measured (CPU, local, 2026-12-11)

Stack v3 shard `part-00000` (the only one the one-shard dry run reads), plus six more shards at indices 1365, 2730, 4096,
5461, 6826 and 8000, each downloaded alone into its own empty directory, read with `python -I` and deleted. Bytes per token is
tok32k (`tok32k_ml_v2`) on the shard-0 files of each language, any licence, up to 1 MB each (samples are small for CUDA, WGSL and
HLSL). The 25-language average is 3.82.

Kept (permissive, non-vendored, at most 1 MB) per language, shard 0 and the 7-shard total:

| language | bytes/token | shard 0 files | shard 0 bytes | 7 shards files | 7 shards bytes |
|---|---|---|---|---|---|
| assembly | 2.23 | 2 | 2,923 | 48 | 1,181,031 |
| hlsl | 3.20 | 0 | 0 | 0 | 0 |
| glsl | 2.82 | 1 | 791 | 117 | 682,222 |
| cuda | 2.89 | 0 | 0 | 2 | 1,743 |
| wgsl | 3.55 | 0 | 0 | 0 | 0 |
| xml | 3.17 | 126 | 534,332 | 542 | 3,550,292 |
| toml | 3.02 | 19 | 11,044 | 151 | 107,785 |

Projection over 8,192 shards from the 7-shard mean (before the import gate's hygiene, dedup and date window, which are
unmeasured for these languages): assembly 1.4 GB / 56 k files / 0.62 B tokens; GLSL 0.8 GB / 0.28 B; XML 4.2 GB / 1.31 B;
TOML 0.13 GB / 0.04 B; CUDA about 1 M tokens; HLSL and WGSL none observed (in shard 0 with no licence filter: 42 HLSL files
47 KB and 9 WGSL files 25 KB, all `no_license`). Total about 2.3 B tokens. **The spread is huge**: the per-shard assembly
bytes were 1.5 KB to 953 KB (median 7.5 KB, which projects to about 61 MB, 0.03 B tokens), because one repository can hold most
of a shard's yield. Treat the means as an upper estimate; seven shards cannot pin the real total.

## Launch (owner, after review)

Quota: `CPUS_ALL_REGIONS` is 32 and the gate VM and the benchmark VM hold 16 each, so wait for one to finish (or use
`n2d-highcpu-8`, about twice as long). Do not run it while those VMs are the only free quota.

```bash
export PROJECT=<gcp-project-id> BUCKET=orrery-stage2-971622685722 ZONE=us-central1-a
P=gs://$BUCKET/stackv3_prefilter_newlangs
gcloud storage cp orrery-zero/ops/gcp/stackv3_prefilter_newlangs.py $P/job/prefilter.py
gcloud storage cp gs://$BUCKET/stackv3_prefilter/job/shards.txt $P/job/shards.txt   # read-only on the old prefix
gcloud compute instances create orrery-stackv3-prefilter-newlangs --project=$PROJECT --zone=$ZONE \
  --machine-type=n2d-highcpu-16 --provisioning-model=SPOT --instance-termination-action=STOP --no-restart-on-failure \
  --max-run-duration=12h --image-family=debian-13 --image-project=debian-cloud --boot-disk-size=50GB --boot-disk-type=pd-balanced \
  --scopes=https://www.googleapis.com/auth/devstorage.read_write,https://www.googleapis.com/auth/logging.write \
  --metadata=bucket=$BUCKET,parallel=16 --metadata-from-file=startup-script=orrery-zero/ops/gcp/stackv3_prefilter_newlangs_startup.sh
```

The startup script's `parallel` metadata read uses `curl -f`, so a missing key falls back to 16 workers (the original script
would have set `parallel` to the 404 page).

**Spot preemption:** a preempted VM is stopped (`--instance-termination-action=STOP`), not deleted, and nothing restarts it. Run
`gcloud compute instances start orrery-stackv3-prefilter-newlangs --zone=$ZONE`; the startup script re-runs and skips every shard
whose output already exists under `$P/out/`.

The VM powers itself off when `$P/out/` holds 8,192 files (`$P/job/DONE` is written); delete it afterwards with
`gcloud compute instances delete orrery-stackv3-prefilter-newlangs --zone=$ZONE`. The command is the 2026-12-10 run's (read from
the project's audit log: `n2d-highcpu-16`, Spot, 50 GB pd-balanced, debian-13, 12 h cap, storage read-write scope).

## Cost (estimate, UNVERIFIED prices)

The 12-10 pass took 3 h 59 min (`run.log` start 12:52:23Z, `DONE` 16:51:46Z) for the same 8,192 shards, which are
re-downloaded from Hugging Face in full; this pass does the same download with a smaller write, so plan about 4 h (3.5 to 5). At a Spot price
of roughly 0.05 to 0.15 USD per hour for `n2d-highcpu-16` (my recollection of the list price, not looked up): about 0.2 to 0.6 USD, plus
under 0.1 USD for the disk and a few GB of output. Worst case if billed at the on-demand rate (about 0.5 to 0.6 USD per hour): about 2.5 USD.
