# Monte Carlo simulation of sensor-based approval of post-tensioning

Code and data for the Monte Carlo simulation reported in Section 4.4 of the paper
*Managing Post-Tensioning Approval with Embedded IoT Strength Sensors: Sensor-Timed Cube Testing and Sensor-Based
Approval*.

The simulation asks what happens when post-tensioning of a slab is approved from an in-place strength estimate
given by embedded sensors, instead of waiting for cube tests. The estimate has an error, so some pours are approved
while the concrete is still below the required strength. A safety margin reduces that share, but delays the
approval. The simulation gives, for a range of margins:

- the share of pours whose true strength is below the threshold at the notification and at post-tensioning;
- the delay of the notification caused by the margin;
- the working days gained against conventional approval after 4 or 5 days, gross and net of late pours.

## Files

| File | Content |
|---|---|
| `mc_model.py` | The model: data loading, working-day calendar, error model, simulation |
| `run_simulation.py` | Runs all the cases of the paper and writes the numbers |
| `plot_figure.py` | Draws the figure from the saved results |
| `data/lab_comparison.csv` | Laboratory comparison: 32 cube tests of four batches and the sensor estimate at the same age |
| `data/pours.csv` | The 23 pours of the building: casting date, date on which the estimate reached the threshold, and actual post-tensioning date |
| `results/` | Output of a run with the default settings (5,000 simulations, seed 7) |

## How to run

Python 3.9 or later.

```
pip install -r requirements.txt
python run_simulation.py        # about 3-5 minutes
python plot_figure.py
```

`python run_simulation.py --n 1000` gives a quick check. `--seed` changes the random seed.

Output, in `results/`:

- `summary.txt` – the numbers reported in the paper;
- `results.json` – the same numbers for every case, at margins of 0, 1.0, 1.3 and 1.645 σ;
- `curves.json` – the curves of the figure;
- `fig_montecarlo.png`, `fig_montecarlo.pdf` – the figure.

With the default settings the results are the same in every run.

## The model

One simulation goes over the 23 pours. For each pour it

1. draws the laboratory batch whose strength development the pour follows, the casting time, the time of day at
   which the estimate reaches the threshold *T*, and the error of the estimate;
2. scales the strength curve of the batch so that the estimate equals *T* at the drawn time on the date recorded
   for the pour;
3. reads the estimate every 30 minutes; the notification is the first reading that reaches *T* + *k*σ;
4. moves the approval to a working day (Sunday–Thursday; the 2022 public holidays are not worked, and Friday
   23.09.2022, when one pour was post-tensioned, counts as worked). Post-tensioning is on the actual date of the
   pour, or on the approval day if this is later. An approval later than the conventional date is replaced by cube
   tests on that date;
5. records the true strength at the notification and at post-tensioning, the delay, and the working days gained.

The error of the estimate has two parts: an offset that is constant for the pour (standard deviation τ) and a part
that varies in time (standard deviation σ_w, first-order autoregressive, correlation 0.5 over one day). Both come
from a one-way analysis of variance of the 32 laboratory errors by batch: σ = 4.29 MPa, τ = 2.66 MPa,
σ_w = 3.37 MPa.

## Cases

- **Base case:** *T* = 28 MPa (70% of the specified 40 MPa).
- **Nine alternative cases** (the shaded range in panel (a) of the figure): *T* = 24 and 35 MPa; errors 25% larger;
  correlation of 0.2 and 0.8 over one day; noise of 1 MPa in each reading; error depending on strength; strength
  curve of one batch only; no common offset.
- **Two stress cases**, outside the laboratory data: correlation time of 6 hours; constant over-estimation of 2 MPa.
- **Cut-off:** post-tensioning on the day of the notification only if it came before 14:00 or 10:00.
- **Accuracy sweep:** total error of 1.0 to 4.3 MPa, margin 1.3σ.
- **Calibration to the project mix:** offset known, or estimated from six cubes.
- **Split of the error:** share of the pour offset in the error variance from 0 to 100%, correlation of the
  time-varying part 0.2 to 0.8 over one day; total error and margin unchanged.

## Main results (base case, 5,000 simulations)

| | No margin | Margin 1.3σ |
|---|---|---|
| Strength below *T* at notification | 56.9% | 11.9% |
| Strength below *T* at post-tensioning | 29.3% | 8.7% |
| Working days gained, 4-day rule (median; net of late pours) | 7 (5) | 2 (0) |
| Working days gained, 5-day rule (median; net of late pours) | 15 (15) | 5 (5) |

Median delay of the notification with a margin of 1.3σ: 2.25 days.

With the margin of 1.3σ, varying the split of the error over its whole range gives 10–13% below *T* at notification
and 8–10% at post-tensioning, with a median delay of 1.8–3.0 days.

## Citation

The full reference will be added when the paper is published.
