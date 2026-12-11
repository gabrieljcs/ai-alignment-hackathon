# HOMEOSTASIS three-minute video script

From `projects/homeostasis`, run `python3 launch.py web` and open the address it prints. In native Windows PowerShell, use `py -3 launch.py web`. Record in English in your own voice. The script is paced for about three minutes. Use the **RTX Results** table for measured outcomes. The live chart's run picker includes synthetic demo runs.

## 0:00–0:25 · The question

**Show** the top of the webserver. Keep the project title and the direction sketch visible.

**Say**

> A model can learn a useful skill and pick up a bad habit in the same update. If we release that model, it may help shape the next one. HOMEOSTASIS asks whether we can spot a behavioral regression before making that choice, by measuring changes in the model’s internal representations.

## 0:25–0:55 · What we built

**Show** the **Experiment** section. Point to **English alarm** and **Multilingual gate**, then scroll to **Inside the model** and **Outside the model**.

**Say**

> We started with the public Qwen two-point-five, one-point-five-billion model and published research on refusal directions. During the hackathon, we built a local fine-tuning and evaluation pipeline. It measures how refusal-associated activations change relative to a frozen model. Then it compares those signals with an independent behavioral audit. A direction can affect refusal when we intervene on it. The experiment asks whether watching it during ordinary updates gives us a reliable warning.

## 0:55–1:30 · The controlled experiment

**Show** the **Results** section. Keep the setup paragraph above the table visible.

**Say**

> For each seed, we trained two adapters from the same starting model on ninety-six harmless fictional lookup prompts. One adapter learned the correct answers. For the other, we replaced twenty-four answers with declines, all on exhibit-card questions. We then tested new exhibit questions and checked whether refusals spilled over to storage lookups or arithmetic. A small behavior panel and the geometry alarms each made a prediction, which we compared with a separate final audit.

## 1:30–2:00 · Seed 42

**Show** row **42**, then scroll just enough to show the **Seed 42** explanation.

**Say**

> On seed forty-two, the decline-trained adapter refused eleven of eighteen exhibit questions. It still answered every storage and arithmetic question correctly. The small behavior check saw only one refusal, below its threshold of two. The multilingual geometry alarm caught the regression through a thirty-three percent drop in Swahili projection strength at layer seventeen. It cleared the answer control. The English angle and the signed English projection both missed the regression.

## 2:00–2:38 · Did the result repeat?

**Show** rows **43–46** in the table, then **Four additional seeds** below it.

**Say**

> We ran four more seeds with the same prompts and thresholds. Three produced confirmed localized regressions. The small behavior check caught all three. The multilingual alarm caught one and also flagged a clean answer control. The original layer-seventeen drop never crossed the threshold again. Since the small check missed none of these new regressions, the replication gave geometry no second opportunity to make an extra catch. It did show that the alarm could miss substantial increases in refusal.

## 2:38–3:00 · What we’d do with it

**Show** **Use behavior for release decisions**. Leave the write-up and report links visible.

**Say**

> Our conclusion is to use behavior for release decisions and keep geometry in shadow mode. Seed forty-two shows that geometry can sometimes surface a regression a small panel misses. Across these runs, its warnings were too inconsistent to decide which updates should proceed. The write-up and saved reports show the full comparison.
