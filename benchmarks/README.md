# Benchmarks

Three scripts that reproduce the timing claims of the library:

| Script | Question it answers |
|---|---|
| `bench_transport.py` | How long does one protocol step take, with and without `TCP_NODELAY`? |
| `bench_decoupling.py` | Does the agent's control loop keep its rate while the learner computes? |
| `bench_nagle_lat.py` | Does `TCP_NODELAY` change the LAT in the loop of the TurtleBot3 example? |

They need only the standard library (the plot of `bench_decoupling.py` needs
Matplotlib, and its Stable-Baselines3 baseline runs only if that package is installed).
Both sides run on one machine over the loopback interface, and the whole set takes a
few minutes. Absolute numbers depend on the machine and the operating system; the shape
of the results does not. The numbers below were measured on Linux 6.18 (WSL2) with
Python 3.10.

None of the scripts moves a robot or trains a policy. Where a real agent would read its
sensors or apply an action, and a real learner would run its policy, the scripts send
dummy values or sleep; comments in the code mark those places.

From the repository root:

```bash
python benchmarks/bench_transport.py --csv benchmarks/results_transport.csv
python benchmarks/bench_decoupling.py --steps 20 --csv benchmarks/results_decoupling.csv \
    --plot benchmarks/decoupling.png
python benchmarks/bench_nagle_lat.py --csv benchmarks/results_nagle_lat.csv
python benchmarks/bench_nagle_lat.py --period-ms 1 --csv benchmarks/results_nagle_lat_1ms.csv
```

## Cost of a step (`bench_transport.py`)

A protocol step is what `RLSide.stepSendActGetObs()` does: the RL side sends the action,
and the agent answers with two small messages sent back to back, the LAT and then the
observation. The script times 300 steps from the RL side, from sending the action to
receiving the observation. The agent answers at once, so the time is the transport
alone. It runs twice: with `TCP_NODELAY` off, by replacing
`BaseCommPoint._disable_nagle` for that run, and with it on, as the library does.

| `TCP_NODELAY` | median | p95 | max |
|---|---|---|---|
| off | 44.000 ms | 44.116 ms | 48.073 ms |
| on | 0.138 ms | 0.204 ms | 0.351 ms |

Without the option, Nagle's algorithm holds the second message until the first is
acknowledged, and the receiver delays that acknowledgement (about 40 ms on Linux). Every
step pays that wait, and the agent's LAT includes it. See `socketcomms/README.md`.

## Does the control loop keep its rate? (`bench_decoupling.py`)

The agent runs a control loop with a period of 20 ms. Each action is applied for 100 ms;
then the agent sends the observation and needs the next action, which the learner takes
a given time to produce (0 to 200 ms; the learner only sleeps for that time). Three
agents are compared:

- **Coupled:** after sending the observation, the agent waits for the action and does
  not run its loop, as an environment driven by a synchronous `step()` does.
- **Decoupled:** the agent keeps running its loop and calls `readWhatToDo()` in every
  iteration. The call returns at once when no action has arrived, so the loop keeps its
  period and the current action stays applied.
- **SB3 `SubprocVecEnv`** (only if Stable-Baselines3 is installed): the same loop inside
  the `step()` of a Gymnasium environment that Stable-Baselines3 runs in its own process.

For each learner time, the script records when every iteration of the loop starts and
reports the longest gap between two consecutive iterations and the number of late
iterations (more than 1.5 periods, 30 ms, after the previous one), over 20 RL steps per
row (`results_decoupling.csv`).

| Learner time per decision | Coupled | Decoupled | SB3 `SubprocVecEnv` |
|---|---|---|---|
| 0 ms | 21.0 ms (0) | 20.3 ms (0) | 20.6 ms (0) |
| 20 ms | 40.9 ms (19) | 20.4 ms (0) | 40.7 ms (19) |
| 50 ms | 70.8 ms (19) | 20.2 ms (0) | 70.5 ms (19) |
| 100 ms | 121.2 ms (19) | 20.2 ms (0) | 120.6 ms (19) |
| 200 ms | 220.9 ms (19) | 20.2 ms (0) | 220.7 ms (19) |

Each cell is the longest gap, with the number of late iterations in brackets. The
coupled loop stops while it waits for the learner, so its longest gap is the period
plus the learner time, and each of the 19 waits between the 20 steps makes one
iteration late. That follows from how a coupled agent is written; the row is there as
the reference. What the benchmark measures is the other two columns:

- Polling costs almost nothing: the decoupled loop stays within 20.2 to 20.4 ms of its
  20 ms period whatever the learner does, which is what a real robot, or a simulator
  that advances in real time, needs.
- `SubprocVecEnv` behaves like the coupled agent. The environment has its own process,
  but it only runs inside `step()`, so the loop still stops while the learner computes.

The learner and the agent are two threads of one process, and the learner only sleeps,
so the results show the timing of the loop, not learning performance. `decoupling.png`
plots the same data.

## `TCP_NODELAY` and the LAT of a held action (`bench_nagle_lat.py`)

`bench_transport.py` sends the two replies of a step back to back, which is where
Nagle's algorithm costs a delayed acknowledgement. In the TurtleBot3 example the agent
instead applies each action for an RL step before it reports, so each side has at most
one message in flight and the delay should not occur. The script reproduces that loop:
the agent's loop runs every 50 ms, each action is applied for 300 ms, the learner answers
at once, and the LAT is reported as the skeleton agent does. It compares the LAT with
`TCP_NODELAY` off and on, over 40 RL steps per row (`results_nagle_lat.csv`).

| `TCP_NODELAY` | median LAT | p95 | max |
|---|---|---|---|
| off | 350.6 ms | 350.8 ms | 3287.4 ms |
| on | 350.6 ms | 350.7 ms | 350.9 ms |

The LAT is 350 ms rather than 300 ms because the agent sends the observation when the
300 ms end, and then sleeps one 50 ms iteration before it checks for the next action. The
learner has answered long before, so every action lasts one iteration more than the
nominal step. A real agent behaves the same way: its LAT is the hold, plus the learner's
reply, rounded up to the period of its loop.

That also means that with a 50 ms loop, a delay shorter than 50 ms in delivering the next
action would be hidden, and the delayed acknowledgement is about 40 ms. The second run
uses a 1 ms loop, fine enough to show it (`results_nagle_lat_1ms.csv`):

| `TCP_NODELAY` | median LAT | p95 | max |
|---|---|---|---|
| off | 301.4 ms | 302.2 ms | 3214.8 ms |
| on | 301.8 ms | 302.2 ms | 302.2 ms |

With either loop the median and p95 do not depend on the option: in this loop the
delayed acknowledgement does not enter the step. The single maxima of about 3 s are
stalls of the host (WSL2): repeated runs show them once in a while with either setting.
