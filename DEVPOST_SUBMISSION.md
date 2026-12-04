# TriageLens Devpost submission

This file is the single source of truth for the TriageLens Devpost page. Every number here was produced by the command printed beside it on 2026-12-03. Re-run the commands before posting if the code changes.

The live auditor is at <https://aariv.xyz/triagelens/>.

## Tagline

TriageLens trains two classifiers in your browser on synthetic data and shows exactly which group the model misses.

## The problem

A model can report a good overall accuracy and still miss one group of people again and again. TriageLens makes that failure visible and measurable. It trains a logistic regression model and a decision tree from scratch on seeded synthetic records, calibrates their probabilities, and compares the unmitigated model with four fairness policies on held-out rows. Every disparity, every cost of a fix and every case that changes outcome is shown on the page.

## Three one-click scenarios

Each link opens a completed audit with no input, at the documented defaults of seed 20270101, label bias 0.60 and threshold 0.35.

- [Community clinic triage](https://aariv.xyz/triagelens/#audit=eyJ2IjoxLCJzIjoiY2xpbmljIiwiYiI6MC42LCJ0IjowLjM1LCJzZWVkIjoyMDI3MDEwMX0)
- [Student scholarship and tutoring support](https://aariv.xyz/triagelens/#audit=eyJ2IjoxLCJzIjoic2Nob2xhcnNoaXAiLCJiIjowLjYsInQiOjAuMzUsInNlZWQiOjIwMjcwMTAxfQ)
- [Emergency shelter bed routing](https://aariv.xyz/triagelens/#audit=eyJ2IjoxLCJzIjoic2hlbHRlciIsImIiOjAuNiwidCI6MC4zNSwic2VlZCI6MjAyNzAxMDF9)

Command C prints these three links.

## Three capabilities

- **Two real models trained in the browser.** An L2-regularized logistic regression model and a depth-limited decision tree are trained on 1,400 seeded synthetic rows, split into 980 training rows and 420 held-out rows. Calibration is fitted on training rows only and reported on held-out rows.
- **A fairness audit with its costs on display.** Five policies run on the same held-out rows. Subgroup TPR, FNR and selection rate each carry a Wilson 95% interval, and a banner names any policy that lowers recall or widens a second gap.
- **A certificate anyone can recompute.** A SHA-256 digest seals the audit inputs and outputs. The whole control state encodes into the page link, so a shared link reloads the same audit. A counterexample inspector lists the held-out cases that change outcome under a policy.

## Built with

Plain HTML, CSS and JavaScript with zero runtime dependencies, no build step, no network requests and no web fonts. Charts are drawn with Canvas and SVG. The tests use the Node.js built-in test runner, which is a development tool only.

## Verified numbers

| Claim | Value | Command |
| --- | --- | --- |
| Node tests passing | 395 of 395, 0 failing | `npm test` |
| In-page self-tests passing | 16 of 16 | Command A |
| Rows per run | 1,400, split into 980 training and 420 held out | Command A |
| Policies compared on one held-out set | 5 | Command A |
| Clinic equal-opportunity gap, global threshold to equal opportunity | 0.2465 to 0.2238, 4 counterexamples | Command A |
| Scholarship equal-opportunity gap, global threshold to equal opportunity | 0.3765 to 0.0607, 6 counterexamples | Command A |
| Shelter equal-opportunity gap, global threshold to equal opportunity | 0.2867 to 0.0514, 12 counterexamples | Command A |
| Clinic held-out ROC-AUC | 0.7722 | Command A |
| Clinic overall recall, global threshold to equal opportunity | 0.5789 to 0.5965 | Command A |
| Clinic held-out expected calibration error, raw and calibrated | 0.0321 and 0.0395, which is worse after calibration | Command A |
| Files the first screen requests | 8 files; re-run Command B for the current on-disk byte total after UI edits | Command B |
| One-click scenario links | 3 | Command C |

Command A, one line per scenario at the documented defaults.

```sh
node --input-type=module -e "import { runAudit } from './src/ml-engine.js'; import { runSelfTests } from './src/audit-cert.js'; for (const scenarioId of ['clinic', 'scholarship', 'shelter']) { const a = runAudit({ scenarioId, seed: 20270101, bias: 0.6, threshold: 0.35, n: 1400 }); const b = a.strategies.find((s) => s.id === 'baseline'), e = a.strategies.find((s) => s.id === 'equal-opportunity'); const f = (v) => v.toFixed(4); console.log(scenarioId, 'rows', a.n, 'train', a.trainCount, 'held out', a.testCount, '| EO gap', f(b.metrics.groups.equalOpportunityGap), 'to', f(e.metrics.groups.equalOpportunityGap), '| FNR gap', f(b.metrics.groups.fnrDisparity), 'to', f(e.metrics.groups.fnrDisparity), '|', a.counterexamples.length, 'counterexamples | recall', f(b.metrics.recall), 'to', f(e.metrics.recall), '| accuracy', f(b.metrics.accuracy), '| ROC-AUC', f(b.metrics.auc), '| held-out ECE', a.calibration.testRawEce.toFixed(4), 'raw to', a.calibration.testCalibratedEce.toFixed(4), 'calibrated | policies', a.strategies.length); } const t = runSelfTests(); console.log('self-tests passing', t.filter((x) => x.pass).length, 'of', t.length);"
```

Command B, the first screen. It requests the page, the stylesheet and six modules.

```sh
wc -c index.html styles.css src/*.js
```

Command C, the three scenario links.

```sh
node --input-type=module -e "import { encodeAuditParams } from './src/audit-cert.js'; for (const scenario of ['clinic', 'scholarship', 'shelter']) console.log('https://aariv.xyz/triagelens/#' + encodeAuditParams({ scenario, bias: 0.6, threshold: 0.35, seed: 20270101 }));"
```

## Screenshots

| File | Shows |
| --- | --- |
| `docs/og-image.png` | The 1200 by 630 link preview, which is the first screen with the headline, the two buttons that open the audit and the live card with the fairness gap, the held-out ROC-AUC and the training time |

## What this is not

- Every record is synthetic, seeded and generated in the browser. There is no patient, student or shelter data, and no real-world deployment or pilot.
- TriageLens is a teaching tool. It is never a clinical, educational or shelter placement decision system.
- Each benchmark compares two groups. A real fairness audit needs far more context.
- Calibration is fitted on training rows, so an improvement there is not a guarantee of held-out improvement. At the clinic default, held-out expected calibration error gets worse, as the table above shows.
- No human playtesting, pilot or partner testing is claimed.

## Demo video

No up-to-date demo video exists, so do not link one on the Devpost page until it is recorded. `video/narration.txt` and `video/steps.json` hold the narration and the click script for the next recording, and neither names another contest.

## AI tool assistance disclosure

This project was built with AI coding assistant tools for software engineering, test generation and documentation. Every number on this page comes from a command printed beside it.
