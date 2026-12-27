# QUBASIC guide

What each part of QUBASIC does, in depth. The [tutorial](tutorial.md) is the
place to start, and the [reference](reference.md) has the syntax of every
command, statement, function and gate.

[Running it](#running-it) · [The language](#the-language) ·
[Quantum programs](#quantum-programs) · [Simulation](#simulation) ·
[Noise and error mitigation](#noise-and-error-mitigation) ·
[IBM quantum hardware](#ibm-quantum-hardware) · [Algorithms](#algorithms) ·
[Error correction](#error-correction) · [More models](#more-models)

## Optional extras

Qiskit, Qiskit Aer, NumPy, SciPy and rustworkx come with QUBASIC.
`pip install "qubasic[qec]"` adds stim and pymatching, for the `STIM` and `MWPM`
paths of the error-correction commands, `qubasic[jupyter]` the notebook kernel,
`qubasic[qasm3]` OpenQASM 3 import, `qubasic[charts]` sweep charts and
`qubasic[ibm]` Qiskit Runtime, for IBM quantum hardware.

## Running it

```
qubasic                       interactive REPL
qubasic program.qb            run a QUBASIC script (numbered lines plus commands)
qubasic program.bas           run BASIC source; unnumbered lines are numbered as loaded
qubasic --quiet program.qb    results only, no banner
qubasic --json program.qb     the result as JSON (counts, variables, state, method)
qubasic --seed 7 program.qb   reproducible sampling
qubasic --spec                a JSON description of every command, statement and function
qubasic --web [port]          browser REPL on localhost, token-gated
qubasic --install-kernel      install the Jupyter kernelspec (then pick "QUBASIC")
python -m qubasic_core        the same without the console script
```

From Python, `run` executes a program and returns its result, and a `Session`
keeps one interpreter across calls:

```python
from qubasic_core import Session, run

result = run('''
10 H 0
20 CX 0, 1
30 MEASURE
''', qubits=2, shots=1000, seed=7)
result['counts']      # {'00': 503, '11': 497}
result['output']      # what the program printed
result['errors']      # the ?... lines, if any

s = Session(qubits=1, seed=3)
s.execute('10 RY theta, 0')
s.execute('20 SAVE_EXPECT Z 0 -> z')
s.execute('theta = 0.5')
s.run()['variables']['z']     # cos(0.5)
```

`run` and `Session` take `qubits`, `shots`, `seed`, `method`, `precision`,
`noise` (a NOISE specification) and `inputs` (answers for INPUT). Source with
no numbered line is numbered first, as `LOAD` numbers a `.bas` file.

## The language

Numbered lines form the program; anything else runs at once. Gates typed at the
prompt build on each other from |0…0⟩ and show the state they make, `MEAS q -> b`
there measures it, and `MEASURE` shows a histogram of it; `QUBITS n`, `NEW` or a
`RUN` starts again. `LIST` (or `LIST 20`, `LIST 10-50`), `EDIT`,
`DELETE`, `RENUM` (which rewrites every line reference), `UNDO`, `SAVE` and
`LOAD` manage it, and `LOAD` reads `.bas` files as BASIC source: unnumbered
lines are numbered around the numbered ones, and where a source's own numbers
leave no room or run out of order, all its lines are numbered afresh with the
references to them. A file is loaded for its program and its settings and
definitions (`QUBITS`, `NOISE`, `DEF`, `DIM` and their like): `LOAD`, `MERGE`,
`INCLUDE` and `RUN "file"` leave out any other command in it, naming its line,
and refuse a file that is not a program, keeping the one in memory. `UNDO` also
brings back a program that `NEW`, `LOAD`, `DELETE` or `RENUM` took away, and
`SAVE` asks before it replaces a file that holds another program.

`RUN` starts a program from what the prompt has set: `theta = 0.5` typed there
is seen by every run, as are the results the last run recorded, while the
variables a program assigns are gone when it runs again. `RUN 100`, `RUN label`
and `RUN "file"` start at a line or load a program first, and inside a program
`CHAIN file$` goes on with another one, keeping the variables and open files,
and `RUN file$` without them.

`STOP` and a `BREAK`point hold the program: the prompt shows and changes its
variables, and `CONT` goes on from there. A program that runs shot by shot, or
that stopped inside a `SUB`, is run again up to that point with its output held
back, so a change made at the prompt does not reach it. Changing the program
ends the possibility to continue.

```
10 TYPE Planet
20   name AS STRING * 8
30   moons AS INTEGER
40 END TYPE
50 DIM p(1 TO 3) AS Planet
60 FOR i = 1 TO 3: READ p(i).name, p(i).moons: NEXT i
70 FOR i = 1 TO 3
80   PRINT USING "\      \ ##"; p(i).name; p(i).moons
90 NEXT i
100 DATA Earth, 1, Mars, 2, Jupiter, 95
```

Types come from `%` `&` `!` `#` `$` suffixes, `DEFINT`-style letter ranges and
`DIM ... AS`, with OVERFLOW and TYPE MISMATCH errors on assignment. There are
records (nested up to 16 deep), fixed-length strings, and arrays with lower
bounds and `LBOUND`/`UBOUND`; `SUB` and `FUNCTION` with local variables,
`STATIC`, `SHARED`, by-reference arguments and typed or whole-array parameters;
labels as jump targets; block `IF`/`ELSEIF`, `SELECT CASE`, `DO`/`LOOP`,
`WHILE`/`WEND`, and `FOR`, which makes no pass when it starts past its end;
`ON ERROR GOTO` and `RESUME`, with the error's number in `ERR` and its line in
`ERL`; `INPUT` and `LINE INPUT`, `PRINT USING` with the full field set, and the
string, math and conversion functions. An unassigned variable reads as 0 inside
a program. Expressions go through QUBASIC's own parser, not Python's `eval`.

A name is the same in any case, and with or without a suffix that repeats its
type (`x` and `x!`). The built-in constants (`PI`, `E`, `SQRT2` and the others)
give way to a program's own variables of those names. True is -1 and false is
0: `NOT` turns 0 into -1 and any other number into 0, and a measured bit into
the other bit, while `AND`, `OR` and `XOR` combine the bits of integers.
`PRINT` shows a SINGLE to seven digits and a DOUBLE to sixteen. A SINGLE
variable holds its number at double precision, which keeps angles exact, and is
compared to single precision, so `.1 + .2 = .3` is true.
`FOR x = 0 TO 1 STEP .1` reaches 1. `RND` gives new numbers at each `RUN`, and
the same ones every time after `SEED n` or `RANDOMIZE n`.

Files: `OPEN` for INPUT, OUTPUT, APPEND, RANDOM and BINARY, with `PRINT #`,
`WRITE #`, `INPUT #`, `LINE INPUT #`, `FIELD`, `LSET`/`RSET`, `GET #`/`PUT #`
of records, `SEEK`, `LOF`, `LOC`, `EOF`, `INPUT$`, `MKI$`/`CVI` and their
relatives, and `KILL`, `NAME`, `MKDIR`, `RMDIR`, `CHDIR` and `FILES`. Text
files are UTF-8; one that is not is read, and added to, in code page 437, and
`ENCODING` at the end of an `OPEN` names another encoding, or `binary` for a
byte a character. `LOF` and `SEEK` count bytes, and `INPUT$` characters. Paths
stay inside the working directory and take `\` or `/`, and `SCRN:`, `CONS:`,
`KYBD:`, `LPT1:` and `NUL` open as devices.

Graphics: `SCREEN` 1, 2 and 7 to 13 open the graphics modes (`SCREEN 13` is 320
x 200 in 256 colours), with `PSET`, `LINE` (boxes, styles), `CIRCLE` (arcs,
ellipses), `PAINT` (colours and tile patterns), `DRAW`, `VIEW`, `WINDOW`,
`PALETTE`, `GET`/`PUT` of images in arrays, `POINT` and `PMAP`, and `PRINT`,
`LOCATE`, `COLOR`, `CLS` and `INPUT` put text on the screen in character cells
(40 or 80 columns, 25 or 30 rows, scrolling at the bottom). The picture is
drawn in the terminal in colour cells, or as shading off a terminal. At a
terminal it is redrawn in place while the program runs, from the first `SLEEP`,
`INKEY$`, `GET` or `INPUT` or after half a second, so animations and games show
as they run; otherwise it appears when the program ends. `SHOW` redraws it and
`SAVEPNG file.png SCREEN` saves it. At an interactive terminal a program runs
until it ends or Ctrl+C stops it; off a terminal and in agent mode a run stops
after 100,000 statements (`POKE $D006` changes the limit), and a circuit build
stops at a million instructions everywhere.

Sound: `PLAY` takes a string of music, its tempo, octave, note lengths and
notes (`PLAY "T120 O3 L8 C D E"`), and `SOUND` a frequency and duration. At an
interactive terminal they play through the speaker, foreground music holding
the program until it ends and `MB` music queueing in the background;
`AUDIO OFF` keeps them silent, and `SAVEWAV file.wav` writes everything played.
Events: `ON TIMER(n)`, `ON KEY(n)` (F1 to F12, the arrow keys and keys a
program defines with `KEY 15-25`), `ON PLAY(n)` (the background music queue
running low) and `ON MEASURE` call their handlers with `GOSUB`, each armed,
disarmed or held by `TIMER`, `KEY(n)` or `PLAY` with `ON`, `OFF` or `STOP`;
`INKEY$` reads a key without a character as `CHR$(0)` and its scan code.

PC memory and ports: after `DEF SEG = &HA000`, `PEEK` and `POKE` reach SCREEN
13's pixels, after `DEF SEG = &HB800` the text screen's characters and colours,
and after `DEF SEG = VARSEG(a(0))` an array's bytes, each element at its
`VARPTR`; `BSAVE` and `BLOAD` save and load those bytes; `OUT` and `INP` drive
the VGA palette ports (`&H3C7` to `&H3C9`) and read the vertical retrace at
`&H3DA`, which `WAIT &H3DA, 8` paces animation by at 70 Hz. Without `DEF SEG`,
`PEEK` and `POKE` address QUBASIC's own memory map (see [More models](#more-models)). A program may also
use `RUN` and `CLEAR`, `CSRLIN`, `SCREEN(row, col)`, `VIEW PRINT`, `FILEATTR`,
`LPOS`, `ENVIRON$`, `SHELL` (off in agent mode) and `VARPTR$` in `DRAW` and
`PLAY` strings. `CALL ABSOLUTE` stops with an error, since QUBASIC runs no
machine code.

## Quantum programs

| Gates | |
|---|---|
| one qubit | `H X Y Z S T SDG TDG SX SXDG ID` |
| one qubit, angles | `RX RY RZ P` (one angle), `U` (three) |
| two qubits | `CX CZ CY CH SWAP DCX ISWAP ECR CS CSDG CSX`, `CRX CRY CRZ CP RXX RYY RZZ RZX` (one angle) |
| three qubits | `CCX CSWAP CCZ` |

Angles come first: `RX PI/4, 0`, `CRZ theta, 0, 1`. Every operand is an
expression (`X i + 1`, `CX q(k), q(k + 1)`) or an element of a register named
by `REG` (`H data[2]`), and a gate given more or fewer than it takes is an
error. `CTRL` and `INV` modify any gate, `UNITARY NAME = [[...]]` defines one
from a matrix, whose rows and columns count the first qubit named as the lowest
bit, `DEF NAME = gates` defines a macro, and `QFT`, `IQFT`,
`DIFFUSE`, `MCX`, `MCZ`, `MCP`, `QADD`, `QPE`, `GRAPHSTATE`, `FEATUREMAP` and
`EVOLVE` (Trotterized time evolution) are statements that expand into gates.
Bitstrings put qubit 0 on the right, as Qiskit does; `OPTION ENDIAN BIG`
reverses every displayed bitstring.

`MEASURE` measures every qubit into the histogram, or the qubits, ranges
(`0-3`, `a TO b`) and registers it names, one `MEASURE` after another adding
to them; a `MEASURE` the program does not get to measures nothing.
`MEAS q -> bit` (or `-> b(i)`) measures in the middle of the program: an `IF`
on the bit that applies gates compiles to a dynamic circuit, and a program that
uses a measured bit any other way (prints it, computes with it, loops on it)
runs live, with every statement seeing the real outcome in each shot:

```
10 H 0
20 MEAS 0 -> m
30 IF m = 0 THEN RESET 0: GOTO 10     ' repeat until the qubit reads 1
40 MEASURE
```

Shots that draw the same outcomes do the same from then on, so a live program
runs once for each way it turns out rather than once a shot. A program whose
shots can differ otherwise, through `RND`, files, the clock or the screen, runs
every one.

`MEASURE` measures its qubits, or all of them, where it is written: what acts on
a qubit afterwards acts on the measured state, and the histogram holds the
outcome of each qubit's last `MEASURE`. `MEAS q -> b` also puts the outcome into
a variable the program can use. Registers under `LOCC` and logical qubits under
`LQUBITS` are measured once, after their last gate. `MEASURE 2, 0` gives a
histogram of those two qubits, the first named at the right, with a heading that
names them.

`SAVE_EXPECT`, `SAVE_PROBS` and `SAVE_AMPS` record values into variables when
RUN finishes; `STATE`, `PROBS`, `BLOCH`, `DENSITY`, `CIRCUIT`, `EXPECT`,
`ENTROPY`, `FIDELITY` and `HEATMAP` inspect the last state; `STEP` runs a
program a line at a time and `REWIND`/`FORWARD` move through the states it
passed. Noise, channels, defects and `RESET` leave a mixed state, which those
commands read as its density matrix (up to 12 qubits); after a `MEAS` they
read the state one shot left. `SAMPLE`, `ESTIMATE`, `EXPECT`, `SWEEP`,
`MINIMIZE`, `ZNE` and the others that work from the program run the same
circuit as `RUN`, under the same noise, device and layout.

## Simulation

`METHOD automatic` (the default) runs noiseless Clifford circuits (ECR, SXDG
and RZ at multiples of π/2 included) on the stabilizer simulator at any
width, other circuits on a statevector while one fits in the memory available
(at double precision, then single), and wider ones as matrix product states;
the summary line names the method used.
`METHOD` also selects `statevector`, `density_matrix`, `stabilizer`,
`matrix_product_state`, `extended_stabilizer`, `unitary` or `superop`, and
`PRECISION SINGLE` halves statevector memory. (On Windows a single-precision
program with noise, a device's gates, `RESET` or a measurement inside it runs in
double precision, which Aer's Windows build needs there.) Each run is sized against the
memory free at that moment, and one that cannot fit is refused with what it
needs and what to change; `RAM` reports what fits. `QUBASIC_MEMORY_LIMIT=4GB`
caps what QUBASIC treats as available. `COUPLING`, `BASIS` and `DEVICE`
constrain transpilation to a hardware topology and native gates, and `LAYOUT
q0, q1, ...` puts program qubit i on device qubit q_i there. A `BASIS` keeps
the instructions that are not gates (channels, saves, resets, delays), and a
`SET_STATE` becomes gates wherever the method or the device cannot load a
statevector directly.

A live run holds a statevector per shot while one fits. Past that, or under
`METHOD stabilizer`, each shot holds a stabilizer tableau (Aaronson and
Gottesman's, bit-packed), so a Clifford program that loops and branches on
its measurements runs at hundreds or thousands of qubits: 500 qubits take
about 50 ms a shot. Pauli noise channels, `NOISE depolarizing` and
`phase_flip` among them, run on the tableau as sampled Paulis; `SAVE_EXPECT`
and `SAVE_PROBS` read it exactly; `STATE` lists the stabilizer generators of
the first shot and `BLOCH` reads one qubit from them. A non-Clifford gate,
a non-Pauli channel, `SAVE_AMPS` or a `DELAY` that a device model or a defect
acts on stops such a run with the reason it holds a tableau. On the
statevector a `DELAY` relaxes the qubit under a device model and each shot
draws its defects' switching, as a compiled run does.

## Noise and error mitigation

```
NOISE depolarizing 0.001 0.01; readout 0.02 0.03     channels joined with ;
NOISE thermal 50e-6 70e-6 50e-9                       T1, T2 and gate time
NOISE phase_flip 0.01                                 Z with that probability after each gate
NOISE ADD amplitude_damping 0.01                      extend the active model
NOISE lindblad X 0.001 ZZ 0.0005                      Pauli-Lindblad generators and rates
NOISE DEFECT 0 80 25 0.5                              a switching two-level defect on qubit 0
MITIGATE READOUT ON                                   invert readout error on every RUN
ZNE 1.0 ZZ 0 1 SCALES 1 3 5 FIT EXP                   zero-noise extrapolation
```

A gate channel acts once on every gate of up to three qubits, `UNITARY` matrices
and the gates `CTRL` and `INV` make included, and `MCX`, `QFT` and other
statements of many gates take it once for each gate they expand into. Under a
`BASIS` or a `DEVICE` it acts on the native gates the program compiles to.

`MITIGATE READOUT` calibrates each qubit's flip probabilities and shows every
following histogram with them inverted; on a `QPU` run the calibration
circuits go in the same job. `ZNE` measures an observable with the
gate noise amplified by folding and extrapolates to zero noise with a linear,
quadratic, Richardson or exponential fit, printing the noiseless value beside
it.

`NOISE DEFECT q kHz tau [p]` attaches a two-level defect to a qubit: while
the qubit idles in a `DELAY` its frequency is `kHz` higher whenever the
defect is excited, the defect switching with time constant `tau`
microseconds and excited a fraction `p` of the time. The defect keeps its
state from one `DELAY` to the next, so a Ramsey experiment beats and an echo
undoes what the defect did unless it switched in between, which no Markov
channel reproduces. Aer carries each defect as one extra qubit, applying the
exact joint channel of the qubit and its defect over each `DELAY`; the defect
follows its qubit through routing and composes with a device model. The
qubit's state is then mixed, and `STATE` shows its density matrix.

## IBM quantum hardware

```
pip install "qubasic[ibm]"
QPU LIST                                              devices, queues and status
DEVICE IBM ibm_fez                                    simulate that device as calibrated now
QPU ibm_fez SHOTS 4000                                run the program on the device
QPU ibm_fez SWEEP T 0 40 21                           the program at 21 values of T, in one job
LAYOUT 127                                            program qubit 0 on device qubit 127
QPU ibm_fez DD TWIRL                                  with dynamical decoupling and twirling
QPU JOB <id>                                          collect a job after an interrupted wait
```

`QPU` and `DEVICE IBM` use the account that `qiskit-ibm-runtime` saved with
`QiskitRuntimeService.save_account`. `DEVICE IBM` builds Aer's noise model from
the device's current calibration (gate and readout errors, and T1 and T2
relaxation during gates and idle time), working out the errors of the qubits a
program uses when it runs, and routes the program's circuit onto
its coupling map and native gates; a run that goes shot by shot is not routed,
and each of its gates takes the errors of the native gates it compiles to.
`QPU` compiles the circuit the same way, runs it through the Sampler primitive
and shows the histogram with the QPU time it spent. Both put a program on the
qubits the calibration favours and name them, the points of a sweep all on the
same ones; `LAYOUT` chooses the qubits instead, so a program can study a
particular one. `DD` flips idle qubits back and forth to cancel slow drifts,
which helps some qubits and hurts others that hold their phase well, so compare
a run with it against one without. `QPU ... SWEEP`
builds the program at each value of a variable, as `SWEEP` does on the
simulator, and sends every point in one job (up to 300), since each job carries
a fixed overhead beyond its shots; under `MITIGATE READOUT` the job also
carries the readout calibration for the qubits the program used. A program that
reads measured bits as numbers runs shot by shot and stays on the simulator.
`DELAY q, microseconds` leaves qubits idle: an ideal simulation ignores it,
while a device model, a defect or a QPU run decoheres them.

## Algorithms

`GROVER`, `SIMON`, `DJ` (Deutsch-Jozsa), `BV` (Bernstein-Vazirani), `QPE`
(energy of a Hamiltonian by phase estimation), `QCOUNT` (quantum counting),
`IQPE`, `AMPEST` (maximum-likelihood amplitude estimation), `SHOR`
(Beauregard's circuit for N < 256), `HHL` (any size), `QAOA` (MaxCut graphs or
a diagonal Hamiltonian), `VQE` (with `EXCITED k` for excited states),
`QWALK` and `QKERNEL`. `MINIMIZE` and `GRADIENT` optimize a program's own
parameters (Nelder-Mead, SPSA or parameter-shift gradient descent), compiling
the circuit once with bound parameters when the program allows.
`HAMILTONIAN H = MOLECULE LIH FREEZE` builds a molecule's qubit Hamiltonian
with no chemistry package: STO-3G integrals over s and p Gaussians
(McMurchie-Davidson), restricted Hartree-Fock, a frozen core or `ACTIVE`
space, and the Jordan-Wigner transform, for H2, HeH+, LiH, BeH2, H2O, NH3,
N2 and H4 by name or any geometry of atoms from H to Ne, reporting the
Hartree-Fock and exact energies. `VQE H ANSATZ UCCSD` then runs unitary
coupled cluster from the Hartree-Fock state and `PROGRAM` writes its circuit.
`ISING`, `HEISENBERG`, `HUBBARD` and `RYDBERG` build model Hamiltonians;
`LINDBLAD` evolves open systems. Benchmarks: `RB`, `RBINT`, `XEB`, `QVOLUME`, `MIRROR`, `GST`,
`TOMOGRAPHY` and `PTOMOGRAPHY`.

## Error correction

```
QEC SURFACE 5                                        a code and its stabilizers
LOGICAL_ERROR_RATE SURFACE 7 0.05 MATCH              code capacity, matching decoder
LOGICAL_ERROR_RATE SURFACE 5 0.002 CIRCUIT           circuit-level noise
LOGICAL_ERROR_RATE BB 0.01                           bivariate-bicycle code, BP+OSD
THRESHOLD SURFACE 0.002 0.012 5 CIRCUIT              threshold from crossing curves
LQUBITS 2 CODE STEANE PHYS 0.001                     run the program encoded
LATTICE CNOT 0 1                                     lattice-surgery CNOT
```

Codes: repetition, Steane, Shor, rotated surface and bivariate-bicycle qLDPC.
Decoders: minimum-weight lookup, exact minimum-weight matching, union-find
(Delfosse and Nickerson, weighted on space-time graphs), pymatching and
BP+OSD. `PHENOM` adds measurement errors over d rounds, and `CIRCUIT` makes
every gate, measurement and reset of the syndrome circuit noisy, building the
detector error model itself (`CIRCUIT STIM` uses stim instead). `LQUBITS`
runs a program on logical qubits, simulated encoded or on a modeled logical
channel, and `DISTILL` and `RESOURCES` estimate magic-state distillation and
fault-tolerant costs.

## More models

`LOCC 4 4` splits the machine into registers that share only classical bits
(`SEND`) or Bell pairs (`SHARE`, in `LOCC JOINT`). `QUDIT` simulates d-level
systems and `BOSONIC` Fock-space modes with displacement, squeezing, cat
states and beamsplitters. A memory map (`PEEK`, `POKE`, `SYS`, `MAP`,
`MONITOR`) exposes qubit state, simulator settings and per-qubit noise as
addresses.
