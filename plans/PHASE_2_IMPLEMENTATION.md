# Phase 2 Implementation Plan: Headless Agents and Learning

## Headless Match Runner

Create a simulation runner that owns:

- seeded `EnvironmentAdapter`;
- one `GeneralAgent` per player;
- configurable decision interval, feature interval, maximum ticks, and replay interval;
- validated command application;
- event/metric tracking and deterministic result persistence.

Victory is all-city control. A match that reaches its tick limit is decided by a documented
score combining city ownership, surviving force, and control; exact component metrics are
still saved regardless of the winner.

## Agent and Command APIs

Commands:

- `MoveCommand`: exact owned unit IDs and a bounded target.
- `ProduceCommand`: exact owned city ID plus rally target and intended role. The base game
  auto-produces a single troop type, so this command controls the real production rally
  path rather than inventing an unsupported queue.
- `HoldCommand`: exact unit IDs whose paths should be cleared.

Validation rejects unknown ownership, out-of-bounds or mountain targets, unsupported
production types, and malformed commands. Agents never mutate the environment.

Agents:

- `RandomLegalAgent`: random legal unit/objective movement and city rally orders.
- `GreedyObjectiveAgent`: sends units to the nearest high-value non-owned objective.
- `FrontReinforcerAgent`: ranks weak/front-opportunity segments, uses ETA and projected
  force, commits useful reserves, avoids stripping defended objectives, and directs
  production rallies.

## Scoring and Artifacts

Per-match results will include:

- winner, tick/time duration, termination reason;
- objectives/cities captured and final ownership;
- final force, control score, units destroyed/lost/produced;
- force efficiency, average front stability, breakthrough depth;
- total/invalid command counts and doctrine metadata.

Replay JSONL:

- header with scenario, terrain, colors, and timing;
- sampled state frames and applied commands;
- final result record.

Snapshot/replay state is intentionally raw. The current feature builder recomputes overlays
when viewing a replay, so feature improvements remain inspectable on old trajectories.

## Tournament Runner

Run every configured agent pairing in both player positions over one or more scenarios.
Persist:

- every match result;
- selected replay files;
- aggregate JSON and CSV with games, wins, draws, win rate, duration, control, losses,
  captures, and invalid commands.

## Learning Prototype

### Doctrine

The front-reinforcer agent will consume saved doctrine values:

- aggression
- loss tolerance
- reserve commitment threshold
- preferred attack concentration
- flanking preference
- supply caution
- retreat threshold
- objective obsession

### Offline Evolution

`run_learning.py` will:

1. initialize or load a doctrine population;
2. evaluate doctrines through real headless matches against rotating baselines;
3. rank by outcome plus rich metric score;
4. retain elites and generate bounded mutations/crossovers;
5. persist each generation and the current best doctrine.

Small defaults make the workflow immediately runnable; command flags support larger runs.

### Interactive Online Toggle

The live viewer's `L` toggle enables a transparent hill-climbing learner for the
front-reinforcer doctrine. At evaluation intervals it:

- measures city/force/control performance;
- keeps mutations that improve performance;
- reverts poor mutations and tries another;
- logs every decision in the scrolling console.

This is for validating that behavior responds to learning controls, not for claiming a
robust final policy.

## Verification

- Tests assert all baseline agents emit only legal grounded commands.
- A short headless match writes readable result and replay artifacts.
- A short tournament writes valid aggregate JSON/CSV.
- A small one-generation evolution run writes a best doctrine that can be loaded by an
  agent and replayed.
- Replay viewer smoke test uses dummy SDL and recomputes overlays from recorded states.
