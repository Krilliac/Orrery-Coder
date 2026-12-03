# Training Orrery to fix code it would previously leave unchanged

Preference training made Orrery more willing to edit broken code. It also moved one verified fix into the model's first answer. Across 24 fresh bugs the trained and parent models each solved one task when allowed four proposals. The two-GPU ensemble worked end to end and solved the same task. This result supports keeping the adapter available for experiments and retaining the parent as the default.

## What the models actually fixed

Each task supplied a small Python file, a read of its contents and a public test result. We froze public-test selections before independently checking them against hidden assertions in a WASI guest. The 24 broken files came from 24 separate task families. Six additional files already worked and were scored separately.

| Selection | Broken files repaired | Working files passing |
|---|---:|---:|
| Parent, first answer on RTX | 0/24 | 6/6 |
| Preference-trained, first answer on RTX | 1/24 | 6/6 |
| Parent, four proposals on RTX | 1/24 | 6/6 |
| Preference-trained, four proposals on RTX | 1/24 | 6/6 |
| Parent, four independently sampled proposals on Radeon | 0/24 | 6/6 |
| Two trained proposals plus two Radeon parent proposals | 1/24 | 6/6 |
| One proposal from each GPU plus two simple CPU-generated edits | 2/24 | 6/6 |

The tuned model's first answer fixed a graph in-degree counter. The parent had found the same fix among its samples. The CPU-generated edit also repaired an integer greatest-common-divisor function. All native greedy responses preserved the six working files before applying the harness's keep-original rule.

Among 96 matched-seed proposals on broken files, **69 parent responses and 48 tuned responses** left the source unchanged. Looking only at first answers, unchanged files fell from 16/24 to 12/24. More edits did not translate into broader coverage. Only one repair family had a correct proposal anywhere in either RTX pool. The Radeon pool contained zero correct repairs. Reranking those particular candidates could not have solved additional bugs.

## What was trained

The parent was the frozen dense 537,997,312-parameter checkpoint. We trained **2,170,880 parameters** in rank-eight adapters on its attention and feed-forward projections. The 8.7 MB adapter contains the learned updates. The base weights can be restored byte-for-byte from the private base release.

There were 203 training pairs and 24 development pairs across 125 underlying tasks. The preferred edit passed public and private tests. The rejected answer was either an unchanged response or an unsuccessful source-changing alternative. Twenty-three unchanged responses came directly from earlier model runs. The other negatives were authored. All 227 rejected answers failed the private checks, including six that passed the public checks. Development used three separate families. Training and evaluation used full tool dialogue histories.

The objective combined direct preference optimization against the frozen parent with a smaller penalty on the preferred answer's token loss. The selected development checkpoint was update 96 of 96. Development preference loss fell from 0.693 to 0.563, while preferred-answer token loss rose from 0.080 to 0.118. The model learned a wider relative preference partly by suppressing the rejected answer. The hidden repair outcomes are the practical measure of what that gained. [Training receipt](adapter/training.json) · [Preference dataset verification](data/audit.json) · [DPO paper](https://arxiv.org/abs/2305.18290)

## Running both GPUs together

The RTX 5070 Ti loaded the trained adapter. The RX 9060 XT on Node1 loaded the identical parent weights and used different sampling seeds. Both machines received the same public prompts. A CPU selector applied proposed edits and tested them. The evaluation compared candidate pools at a fixed four-proposal selection budget. For this comparison each machine produced four proposals, allowing both single-host controls to be scored. The complete concurrent 30-task generation and collection took 155.95 seconds.

A separate timing trial on six identical tasks generated exactly four proposals per task in both configurations. The two-host path produced one greedy and one sampled output on each machine. The single-host path produced one greedy and three samples on the trained RTX model.

| Six-task measurement | RTX alone | RTX + Radeon |
|---|---:|---:|
| Cold start through collected proposals, one controller clock | 39.78 s | 39.73 s |
| Generation within each worker after loading | 31.20 s | RTX 26.49 s, Radeon 24.92 s |
| Additional CPU public selection | 2.22 s | 2.23 s |
| Verified repairs on this six-task timing subset | 0/6 | 0/6 |

The 0.05-second wall-clock difference is too small to establish a speed advantage in this single trial. The second host spent 8.80 seconds loading and verifying the model. The controller spent a further 1.53 seconds fetching outputs. The Radeon and RTX system clocks differed by roughly 2.4–2.9 seconds, so end-to-end comparisons use one controller's monotonic clock. Node1 finished with both graphics adapters healthy and zero research workers.

The implementation runs separate model instances on separate machines. This experiment used the RTX for training and both devices for inference. A different question is whether persistent workers or splitting unrelated tasks between the machines improves sustained throughput.

## Reproduction

The private base release is named `dense-538m-round04-base`. Its restored weight file SHA-256 is `45a30f84a1ca9146c81aa566f9f41b0435487a283234157b8b8c5ddc51646d84`. The trained adapter SHA-256 is `21bfc956b3872c50f634a9d43c82f6a592ffe6d58a4c298a4d9cf8d2776dd1ba`. The package guide covers restoring the parent, loading the adapter, running separate workers, and selecting edits using only public tests. [Package guide](README.md) · [Four-proposal selector](ensemble/README.md) · [Aggregate measurements](RESULTS.json)
