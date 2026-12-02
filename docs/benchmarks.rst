Benchmarks
==========

Three scripts in ``benchmarks/`` reproduce the timing claims. They use only the standard
library (the Stable-Baselines3 baseline runs only if it is installed) and run over the
loopback interface. The numbers below were measured on Linux
6.18 (WSL2) with Python 3.10; absolute values depend on the machine, the shape does not.

Cost of a step
--------------

A step is what ``RLSide.stepSendActGetObs()`` does: the learner sends the action and the
agent answers with two small messages sent back to back, the LAT and the observation.
Without ``TCP_NODELAY`` the second message waits for the delayed acknowledgement of the
first.

============== ========= ========= =========
TCP_NODELAY    median    p95       max
============== ========= ========= =========
off            44.000 ms 44.116 ms 48.073 ms
on             0.138 ms  0.204 ms  0.351 ms
============== ========= ========= =========

What decoupling buys
--------------------

An agent runs a control loop with a period of 20 ms and reports to the learner every
100 ms. A coupled agent waits for the next action without running its loop. A decoupled
agent calls ``readWhatToDo()`` in every iteration of its loop, which returns at once when
nothing has arrived. As a baseline from a widely used library, the same loop also runs
inside a Gymnasium environment under Stable-Baselines3's ``SubprocVecEnv``: the
environment has its own process, but it runs only inside ``step()``. The figure gives
the longest gap between two consecutive iterations of the loop as the learner needs more
time per decision.

.. image:: _static/decoupling.png
   :alt: Longest gap between iterations of the control loop against learner time per decision.
   :width: 70%

The gap of the coupled agent, and of the ``SubprocVecEnv`` baseline, grows with the
learner time, because the loop stops while the learner computes. The decoupled loop keeps
its period whatever the learner does, so polling costs almost nothing. The benchmark
measures the control loop, not learning performance, so it does not depend on the
algorithm.

TCP_NODELAY and the LAT of a held action
----------------------------------------

The cost of Nagle's algorithm above appears when the two replies of a step leave back to
back. When the agent holds each action for an RL step before reporting, as in the
TurtleBot3 example, each side has at most one message in flight. With a 300 ms hold and a
50 ms agent loop, the median LAT is 350.6 ms with and without ``TCP_NODELAY``. With a
1 ms loop, fine enough to reveal a delay of the order of the acknowledgement (about
40 ms), it is 301.4 and 301.8 ms: the delayed acknowledgement does not enter the step.
The LAT exceeds the 300 ms hold by up to one loop period, because the agent picks up the
next action only at its following iteration.

To reproduce them, run ``python benchmarks/bench_transport.py``,
``python benchmarks/bench_decoupling.py`` and ``python benchmarks/bench_nagle_lat.py``
(add ``--period-ms 1`` for the 1 ms loop) from the repository root.
