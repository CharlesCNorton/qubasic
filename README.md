# QUBASIC

Quantum computing in BASIC. Type a few numbered lines, `RUN` them, and see what
a quantum computer would do. This program teleports a qubit:

```qubasic
10 RY 1.2, 0                     ' the state Alice wants to send
20 H 1: CX 1, 2                  ' an entangled pair: qubit 1 is hers, qubit 2 Bob's
30 CX 0, 1: H 0
40 MEAS 0 -> a: MEAS 1 -> b      ' she measures, and tells Bob the two bits
50 IF b THEN X 2
60 IF a THEN Z 2                 ' he uses them to put his qubit right
70 MEASURE 2
RUN
```

```output
 State  Count       %  Distribution
   |0⟩    699   68.3%  ███████████████████████████████████
   |1⟩    325   31.7%  ████████████████
```

Bob's qubit reads 0 as often as Alice's would have, cos²(0.6) = 68% of the
time, though the qubit itself never moved. Two more lines find the energy of a
molecule, here lithium hydride, with a quantum algorithm:

```qubasic
HAMILTONIAN H = MOLECULE LIH FREEZE
VQE H ANSATZ UCCSD
```

```output
HAMILTONIAN H: 276 term(s), 10 qubits
  LIH at R = 1.5949 A, STO-3G: 2 electrons in 5 orbitals, 1 core orbital(s) frozen
  Hartree-Fock -7.862027 Ha, CASCI -7.882176 Ha
    VQE energy   = -7.882176
    Hartree-Fock = -7.862027   (correlation energy recovered 100.00%)
```

## Install

```
pip install qubasic
```

QUBASIC needs Python 3.10 or newer. `qubasic` starts the prompt, `qubasic
program.qb` runs a file, and `qubasic --web` opens the prompt in a browser.

## First steps

Numbered lines are the program, and anything else happens at once. Two gates
entangle two qubits, and measuring them gives the same answer on both:

```qubasic
NEW
QUBITS 2
10 H 0
20 CX 0, 1
30 MEASURE
RUN
```

```output
 State  Count       %  Distribution
  |11⟩    521   50.9%  ███████████████████████████████████
  |00⟩    503   49.1%  █████████████████████████████████
```

From there, `STATE` shows the quantum state, `CIRCUIT` draws the circuit, `LIST`
shows the program and `DEMO LIST` names programs to try. `HELP` lists the
commands and `HELP CX` explains one. The [tutorial](https://github.com/CharlesCNorton/qubasic/blob/master/docs/tutorial.md) goes on
from here, one idea at a time.

## Things to try

| | |
|---|---|
| Make the qubits imperfect | `NOISE depolarizing 0.01` |
| Search 32 items in 4 steps | `GROVER 10110` |
| Factor a number | `SHOR 15` |
| Cut a graph in two | `QAOA MAXCUT 0-1, 1-2, 2-3, 3-0` |
| Test an error-correcting code | `LOGICAL_ERROR_RATE SURFACE 5 0.002 CIRCUIT` |
| Imitate a real IBM device | `DEVICE IBM ibm_fez` |
| Run on it | `QPU ibm_fez SHOTS 4000` |

The BASIC is a full one: `SUB` and `FUNCTION`, records, arrays, files,
`PRINT USING`, graphics in the terminal with `SCREEN 13`, music with `PLAY`, and
`.bas` files that load and run. A program can use a measured bit as it would any
number, in a loop, a sum or a `PRINT`.

## From Python

```python
from qubasic_core import run

result = run('''
10 H 0
20 CX 0, 1
30 MEASURE
''', shots=1000, seed=7)
print(result['counts'])
```

`qubasic --install-kernel` adds QUBASIC to Jupyter.

## Documentation

The [tutorial](https://github.com/CharlesCNorton/qubasic/blob/master/docs/tutorial.md) goes from a first circuit to error correction.
The [guide](https://github.com/CharlesCNorton/qubasic/blob/master/docs/guide.md) covers each part in depth: the language, simulation,
noise, hardware, algorithms and error correction. The
[reference](https://github.com/CharlesCNorton/qubasic/blob/master/docs/reference.md) lists every command, statement, function and
gate, and [development](https://github.com/CharlesCNorton/qubasic/blob/master/docs/development.md) describes how the interpreter is
built.

## License

MIT
