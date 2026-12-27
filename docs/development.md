# Developing QUBASIC

```
pip install -e ".[charts]"
python -m pytest tests/                     the test suite
ruff check qubasic_core tests tools         lint
mypy qubasic_core                           types (strict)
python tools/generate.py                    regenerate host.py's stubs and docs/reference.md
```

The interpreter is one object, `QubasicTerminal` (`terminal.py`), assembled
from a state container and 60 mixins, one per concern, in six layers. Its state
is the program, its variables and the run settings, plus one state object per
concern, each a dataclass beside the mixin that owns it: `files`, `screen` (the
text screen), `graphics`, `sound`, `events` (event traps), `errors` (ON ERROR),
`debug`, `data` (DATA and READ), `procs` (SUB and FUNCTION), `symbols`
(declarations and types), `editor`, `noise`, `aer` (Aer's tuning options),
`machine` (the memory map and profiler), `qudit` and `bosons`. A module imports
only from its own layer or the layers below it, and the same holds for calls
through `self`: each layer has a host class in `host.py` declaring what its
mixins may use, the attributes and methods of its own layer and the ones below,
and each mixin derives from its layer's host, so mypy rejects a call into a
higher layer. The few places where a lower layer must reach up, such as LOAD
entering lines as if typed or PEEK reading the memory map, are hooks: a method
declared with a docstring at the lowest layer that calls it and implemented
only above it. RUN is a presentation command: the simulation layer opens and
runs the program and returns a `RunReport` saying what is left to show (the
histogram, a note, DISPLAY's view, the logical-qubit trailer), and the RUN
command shows it. `tools/generate.py` writes the method stubs and places each
attribute at the lowest layer that uses it.

| Layer | Modules |
|---|---|
| core | `host` (the layer table and hosts), `engine` (limits, result codes, errors, the I/O protocol, output and path services) |
| language | `parser` (statement parser, compiler, catalog), `expression` (expressions, variables, formatting), `interpreter` (control flow, procedures, statements), `devices` (graphics, sound, screen, files), `editing` |
| simulation | `simtools` (capacity, the numpy statevector and stabilizer engines, backends), `circuits` (circuit build, quantum statements), `simulator` (results and how they print, RUN, live runs), `noise`, `locc`, `physics` (dynamics, chemistry, qudits, bosonic modes), `machine` (settings, memory map, profiler, demos) |
| applications | `algorithms`, `benchmarking` (benchmarks, resources, IBM hardware), `qec` (codes, decoders, circuit-level noise), `logical` (logical qubits, lattice surgery) |
| presentation | `display`, `analysis` |
| composition | `terminal`, `api`, `cli` (with the browser REPL), `jupyter_kernel` |

`process(line)` stores a numbered line, parsing it once into a typed
statement, and passes anything else to `dispatch`, which calls the matching
`cmd_*` method or runs the line as an immediate statement. RUN compiles the
program, resolving labels and matching blocks, and reports a missing target or
an unmatched block before anything runs. It then executes the program as a
Qiskit circuit on the Aer method the memory allows, live and shot by shot on
the numpy engine when the program reads a measured bit, as LOCC registers, or
encoded on logical qubits.

A command is a method `cmd_<name>(self, rest)` on the mixin of its concern
whose docstring opens with its syntax, registered in `_CMD_WITH_ARG` or
`_CMD_NO_ARG` (`terminal.py`) and placed under a topic in `COMMAND_TOPICS`
(`parser.py`), after which `tools/generate.py` declares it in its layer's host
and lists it in the reference. A statement is a handler in its layer's table
(`_LANGUAGE_STATEMENTS` in `interpreter.py`, `_QUANTUM_STATEMENTS` in
`circuits.py`, `_CIRCUIT_STATEMENTS` in `algorithms.py`), which the terminal
merges into `_STMT_KEYWORDS`, with its line in the catalog's `STATEMENTS`.
`tests/test_project.py` checks the layering of imports and of calls, the hooks,
the stubs, the docstrings, the catalog's coverage of every dispatched keyword
and the generated reference. `tests/test_programs.py` holds short programs with
the output QUBASIC prints for them. In `tests/test_simulation.py`,
`TestCombinations` runs every kind of program (measured, measure-free, live,
feed-forward, channels, resets, state preparation, delays) under every
topology, noise and method setting, comparing each noiseless result with the
plain one, and `TestCommandsRunTheProgramAsRunDoes` compares each command that
works from the program with `RUN`. In `simulator.py`, `_compile_all` prepares
circuits for the backend and the device, and `_transpile_routed` under it is
the one place that lays a program's circuit out on a device and routes it;
`_ready`, the last step, fits Aer's options to the circuits. A live run keeps
its random draws as a tree (`_Paths`), so shots that draw the same outcomes
share one execution where `_shots_repeat` finds nothing else that could differ.
Continuous integration runs the suite on Python 3.10 to 3.13 across Linux,
Windows and macOS with coverage, the lint and type checks,
`tools/generate.py --check`, and a build of the wheel that installs it and runs
a program.
