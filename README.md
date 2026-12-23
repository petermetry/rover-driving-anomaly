# Finding rover faults from the way it drives

Worn bearings, weak motors and damaged wheels show up in motor currents, but so does every slope and rock. A small network, trained on healthy driving only, predicts each wheel's current, voltage and speed from the other three wheels and the body motion. What it cannot explain is the fault.

![A bearing wears out during a drive](figures/drive.gif)

## Results

24 simulated cases per fault, 0.16 to 0.35 false alarms per kilometre on 32 km of healthy driving:

![Detection](figures/detection.png)

- The network finds all bearing, magnet, winding, wheel and encoder faults, 96 % of damaged grousers and 71 % of seized suspensions, and names the right wheel in at least 96 % of the cases.
- Plain motor equations find magnet and winding faults sooner (21 m and 53 m instead of 82 m and 171 m) but miss most bearing and grouser faults. A rover should run both.
- An isolation forest, an autoencoder and a current limit are much worse at a similar false-alarm rate.
- Halfway through the life of a bearing the end is predicted with a median error of 10 % of its life; one run in ten is off by 28 % or more.

## How it works

The current of a healthy wheel follows from what the other three wheels do. With a worn bearing it leaves the predicted band, although the curve looks normal on its own:

![Prediction for one wheel](figures/prediction.png)

Each fault leaves its own pattern of residuals. A seized suspension is the odd one: it shows as a residual that is too small.

![Fingerprints of the faults](figures/fingerprints.png)

![A growing bearing fault](figures/example.png)

Details in [`report/report.pdf`](report/report.pdf).

## Run it

```bash
pip install -r requirements.txt
cd src
python run.py       # simulates about 100 h of driving, trains and tests all detectors; about 17 min
python figures.py   # needs results/monitors.pkl, which run.py writes
python explain.py   # prediction.png and fingerprints.png
python animate.py   # drive.gif; needs ffmpeg
```

| file | purpose |
|---|---|
| `src/rover_sim.py` | four-wheel rover, terrain, DC motors and seven faults |
| `src/detectors.py` | cross-wheel network, motor equations, isolation forest, autoencoder, current limit |
| `src/run.py` | calibration, detection, fault type and remaining life |

## Limits

Rover, terrain and faults come from one simulator, so the numbers compare methods and do not predict performance on a real rover. Only single faults are simulated.

The topic is one of the open challenges listed in the SPRING Lab lecture of the course Space Robotic Systems, Sapienza University of Rome.
