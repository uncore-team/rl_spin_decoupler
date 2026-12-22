# RL Spin Decoupler

[![Version](https://img.shields.io/github/v/release/uncore-team/rl_spin_decoupler?label=version)](https://github.com/uncore-team/rl_spin_decoupler/releases)
[![License](https://img.shields.io/github/license/uncore-team/rl_spin_decoupler)](https://github.com/uncore-team/rl_spin_decoupler/blob/main/LICENSE)
[![CI](https://github.com/uncore-team/rl_spin_decoupler/actions/workflows/ci.yml/badge.svg)](https://github.com/uncore-team/rl_spin_decoupler/actions/workflows/ci.yml)
[![Docs](https://github.com/uncore-team/rl_spin_decoupler/actions/workflows/docs.yml/badge.svg)](https://github.com/uncore-team/rl_spin_decoupler/actions/workflows/docs.yml)
[![codecov](https://codecov.io/gh/uncore-team/rl_spin_decoupler/branch/main/graph/badge.svg?token=ENURQ2GN3T)](https://codecov.io/gh/uncore-team/rl_spin_decoupler)

Documentation: https://uncore-team.github.io/rl_spin_decoupler/

RL Spin Decoupler synchronizes a reinforcement-learning algorithm (for instance, one
from [Stable-Baselines3](https://stable-baselines3.readthedocs.io/en/master/)) with
an agent, real or simulated, that observes and acts in a different process.

Most of the time none of this is needed: the environment class can hold both the
learner's side and the agent. It becomes necessary when the agent has to run its own
spin loop, for example a controller that must command a robot at a fixed rate, and
that loop is hard to keep in step with the `reset()` and `step()` calls of the
learner. The library puts the two in separate processes and joins them with a TCP
socket. The RL process uses the `RLSide` class and the agent process uses
`AgentSide`.

It is also useful when timing matters. With every step the agent reports how long the
previous action really lasted (`LAT`) and when the observation was taken (`ATO`),
both measured with its own clock, so the learner can work with the actual timing
instead of assuming one.

The library was developed with Stable-Baselines3 in mind, but it only assumes a
`reset()` at the start of each episode and a `step()` for each RL step, with the usual
Gymnasium arguments and results, so it can be used with other RL libraries.

## Requirements

Python 3.8 or newer. The core library uses only the standard library. Stable-Baselines3
and Gymnasium are needed only by the training scripts that you write on top of it.

## Installation

```bash
git clone https://github.com/uncore-team/rl_spin_decoupler.git
cd rl_spin_decoupler
pip install -e .
```

Without git, download the ZIP from the GitHub page (Code, then Download ZIP) and extract
it. To install the optional RL packages listed in `requirements.txt`, run
`pip install -r requirements.txt`.

## Quick start

The process always runs the RL side first, and then the agent side. These code snippets sketch a simple setup with a RL environment wrapper in one process and the control loop of a robot or simulator in another. The RL process owns the server socket and blocks until the agent connects. The agent polls the socket on every iteration and carries on with its own work when the
RL side has sent nothing.

```python
# RL process
from spindecoupler import RLSide

rl = RLSide(port=49054, verbose=True)   # waits 60 s for the agent (accept_timeout)
obs, ato = rl.resetGetObs()
# RL side gets the LAT (last time observation), the next observation, the reward and the ATO (agent's time observation)
lat, obs, rew, ato = rl.stepSendActGetObs({"move": "left"})
rl.stepExpFinished()
```

```python
# agent process
from spindecoupler import AgentSide, BaseCommPoint

agent = AgentSide(BaseCommPoint.get_ip(), 49054, verbose=True)
while True:
    command = agent.readWhatToDo()      # None when the RL side sent nothing
    if command is None:
        continue
    what, payload = command
    if what == AgentSide.WhatToDo.RESET_SEND_OBS:
        agent.resetSendObs({"state": "reset"}, agenttime=0.0)
    elif what == AgentSide.WhatToDo.REC_ACTION_SEND_OBS:
        agent.stepSendLastActDur(lat=0.1)
        agent.stepSendObs({"state": payload}, agenttime=0.1)
    elif what == AgentSide.WhatToDo.FINISH:
        break
```
### Order of execution

1. Start the RL process, so the server socket exists.
2. Start the agent process, which connects to it.
3. Call ``resetGetObs()`` on the RL side.
4. Call ``stepSendActGetObs(action)`` for each RL step.
5. Call ``stepExpFinished()`` once, when learning is over.

### Why the timing values matter

The two processes do not share a notion of time, and the library keeps their clocks
apart. ``LAT`` is how long the previous action really lasted on the agent, ``ATO`` is
when the agent sampled the observation, and ``t_wall`` is something the RL code can add
to record when the answer arrived locally.

### Templates
We provide two python templates ([`skeleton_rl_side.py`](skeleton_rl_side.py) and
[`skeleton_agent_side.py`](skeleton_agent_side.py)) of a complete
integration: a Gym-style environment on the RL side, and a control loop with its state
machine on the agent side. 

## Examples

The [examples](examples/README.md) run end to end, each with a script that starts
everything:

- [First-order plant](examples/first_order_plant_control/README.md): the smallest
  example, with no dependencies besides the package.
- [LunarLander](examples/lunar_lander/README.md) trained with Stable-Baselines3 PPO.
  [`lunar_lander_remote`](examples/lunar_lander_remote/README.md) and
  [`lunar_lander_container`](examples/lunar_lander_container/README.md) split it
  across two hosts, the second with the RL side in a GPU container.
- [CoppeliaSim Burger](examples/burger_coppeliasim/README.md): SAC training of a
  navigation policy for a simulated TurtleBot3, with the same two split variants
  ([remote](examples/burger_coppeliasim_remote/README.md),
  [container](examples/burger_coppeliasim_container/README.md)).
- [Real Burger](examples/burger_real/README.md): the trained policy driving a real
  robot through ROS2, and [the same agent against a simulated
  robot](examples/burger_real_sim/README.md), which needs no hardware.

In the LunarLander and Burger examples the agent only transports observations and
timing, while reward and the task-level end of the episode are computed on the RL side.

All the examples run on Ubuntu 22.04 and Windows WSL with Ubuntu 22.04.

## Gymnasium environment

Each example wraps `RLSide` in a Gymnasium environment. `spindecoupler_gym.DecoupledEnv`
is that wrapper (it needs `pip install gymnasium`; the core module does not). A task
subclasses it and overrides `compute_reward()`, and optionally `parse_payload()`,
`is_terminated()` and `is_truncated()`. `step()` returns the timing values of the
protocol in `info`. The [LunarLander example](examples/lunar_lander/rl_side_lunarlander.py)
shows a full run. With `reconnect=True` the environment survives a lost connection (see
below).

## Connection loss

If the connection drops, the protocol calls raise `ConnectionLost` (a `RuntimeError`).
The agent stops acting and calls `AgentSide.reconnect()`, and the RL side calls
`RLSide.reconnect()` and resets. The episode in progress is truncated, since the agent
kept acting during the outage. `DecoupledEnv(reconnect=True)` does it for you, and TCP
keepalive detects a silent network drop in about 8 s. See
[How It Works](docs/how-it-works.rst).

## Benchmarks

[`benchmarks/`](benchmarks/README.md) offers three scripts regarding the timing claims of the library: how long does one protocol step take (`bench_transport.py`), how the agent's control loop keep its rate while the learner computes (`bench_decoupling.py`), and how TCP_NODELAY change the LAT in the loop of the TurtleBot3 example (`bench_nagle_lat.py`). See also the [related work](docs/related-work.rst).

## Development
Thank you for improving RL Spin Decoupler. Here you have some hints for cloning, testing, linting and documenting your contribution.
```bash
pip install -e ".[dev]"
pytest                                    # tests, with a 95 % coverage gate
python -m ruff check . && python -m ruff format --check .

pip install -e ".[docs]"
python -m sphinx -b html docs docs/_build/html
```

The documentation home page is then `docs/_build/html/index.html`. See
[CONTRIBUTING.md](CONTRIBUTING.md) for the workflow and the writing style, and
[CHANGELOG.md](CHANGELOG.md) for the release history.

## License

GNU General Public License v3.0. See [LICENSE](LICENSE).
