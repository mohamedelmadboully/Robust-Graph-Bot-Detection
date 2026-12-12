# Phase 5: Label Poisoning

What happens to a bot detector if some of the labels it learned from are wrong? That's the question I tested in my part of the project.

> **Note:** these results are measured on the **validation** set (1,020 accounts). The final test results are still to come.

## The experiment

Our project detects bots on Twitter using the MGTAB dataset (10,199 accounts, "followers" relationship). Phase 3 built two detectors:

- **Logistic Regression (LR):** looks only at 13 graph features, such as how many followers an account has.
- **GCN:** looks at 788 account features and also learns from each account's neighbours.

I "poisoned" the training data by flipping some labels (bot becomes human, human becomes bot), then trained both models again on the wrong labels.

| Noise level | Labels flipped (out of 6,119) |
|---|---|
| 0% (baseline) | 0 |
| 5% | 306 |
| 10% | 612 |
| 20% | 1,224 |

## Method

- **Only the training labels change.** The graph, the account features and the labels used for scoring stay correct.
- **Flips are random.** Since about 73% of accounts are human, most flips turn a human into a "bot".
- **Same settings as Phase 3.** I didn't retune, so any change comes from the poisoning and not from new settings.
- **5 seeds per noise level.** One random run can be lucky, so every number here is an average of five.

## Results

### 1. The GCN drops more, but stays ahead

![F1, precision and recall as noise increases](outputs_val/metrics_vs_noise.png)

| Noise | LR bot F1 | GCN bot F1 |
|---|---|---|
| 0% | 0.589 | 0.755 |
| 5% | 0.584 | 0.746 |
| 10% | 0.578 | 0.737 |
| 20% | 0.584 | 0.714 |

- The **GCN** line goes down steadily. At 20% noise it lost 0.041 in F1, and it dropped in all five seeds.
- The **LR** line is almost flat (it lost about 0.005).
- Even with 20% wrong labels, the GCN (0.714) is still clearly better than LR with perfect labels (0.589).
- At 5% noise the GCN's drop is very small (0.009), about the same size as the normal variation between seeds. I wouldn't read much into it.

### 2. What kind of mistakes change

![Confusion matrices for both models at each noise level](outputs_val/confusion_matrices.png)

Each square counts accounts: rows are what the account really is, columns are what the model said. The numbers are averages over five seeds.

**LR (top row), from 0% to 20% noise**
- It catches **more** bots (227 → 237).
- But it also accuses **more** real humans (269 → 300).
- So F1 looks stable while the behaviour changes: the model just says "bot" more often.
- A likely reason is that at 20% noise about 40% of the "bot" training labels are really humans, so LR's idea of a bot becomes more human-like.

**GCN (bottom row), from 0% to 20% noise**
- It catches **fewer** bots (226 → 215).
- It also accuses more real humans (98 → 113).
- It gets worse in both directions.

### 3. Why the GCN is hurt more

I checked how often each model agreed with a label that I had flipped, and compared that with how often the clean model was already wrong on the same accounts.

| At 20% noise | Poisoned model agrees with the wrong label | Clean model wrong on the same accounts |
|---|---|---|
| LR | 31.8% | 29.5% |
| GCN | 19.8% | 10.7% |

LR barely moves. The GCN is more flexible, so it picks up some of the wrong labels.

The GCN also has a kind of protection: it stops training when the score on the validation set stops improving. With more noise it stopped much earlier (around epoch 77 at 0%, around epoch 26 at 20%), probably before it could memorise more mistakes.

## Limitations

- **Not tested on the test set yet.** The GCN also uses the validation set to decide when to stop, so its scores here are a bit optimistic.
- **The validation labels were kept clean.** In real life they could be poisoned too, and the damage might be bigger.
- **The noise is random.** An attacker who chooses which labels to flip could do more harm.
- **One dataset and one relationship type.** The results may not hold elsewhere.
- **"Bot" doesn't mean "malicious".** Every false positive is a real person wrongly flagged.

## My recommendations

1. **Use the GCN**, as it was the better model at every noise level.
2. **Keep a small set of carefully checked labels** for validation. It seems to help the GCN stop before learning the mistakes.
3. **Don't judge by F1 alone.** LR's F1 barely changed, but it wrongly flagged about 31 more humans.
4. **Check suspicious training labels before training.** This is what Phase 6 (defense) will try.
5. **Don't ban accounts automatically.** A person should review the flagged ones.

## How to run

Open `phase5_label_poisoning.ipynb` and choose **Run All**. It installs the libraries and downloads the data by itself. It took about 11 minutes on my computer.
