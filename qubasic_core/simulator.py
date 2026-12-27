"""QUBASIC runs: the last run's results and how they print, Aer options and
method selection, the RUN pipeline, and live (shot-by-shot) execution for
programs that read measurement results.
"""

from __future__ import annotations

import copy
import functools
import re
import sys
import time
from bisect import bisect_right
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import Gate
from qiskit_aer import AerSimulator

from qubasic_core.circuits import _feedforward_test
from qubasic_core.engine import (
    _RICH,
    AMPLITUDE_THRESHOLD,
    HISTOGRAM_BAR_WIDTH,
    MAX_DISPLAY_AMPLITUDES,
    MAX_HISTOGRAM_STATES,
    ExecResult,
    ProgramEnd,
    QubasicBuildError,
    QubasicRangeError,
    RunReport,
    _RichTable,
    explain,
)
from qubasic_core.expression import Bit, NameSet, Scope, snapshot
from qubasic_core.host import SimulationHost
from qubasic_core.noise import (
    _1Q,
    _2Q,
    NOISY_GATES,
    Defect,
    DeviceNoise,
    attach_defects,
    delay_us,
    fold_circuit,
    for_qubits,
    mark_defects,
    measured_qubits,
    noise_name,
    on_clock,
)
from qubasic_core.parser import (
    GATE_ALIASES,
    AssertStmt,
    BarrierStmt,
    CallStmt,
    CaseStmt,
    DataStmt,
    DefFnBlockStmt,
    DefFnStmt,
    DimStmt,
    DoStmt,
    ElseStmt,
    EndDefStmt,
    EndFunctionStmt,
    EndIfStmt,
    EndSelectStmt,
    EndStmt,
    EndSubStmt,
    EraseStmt,
    ExitStmt,
    ForStmt,
    FunctionStmt,
    GateStmt,
    GosubStmt,
    GotoStmt,
    IfJumpStmt,
    JumpStmt,
    LetArrayStmt,
    LetStmt,
    LetStrStmt,
    LocalStmt,
    LoopStmt,
    MeasStmt,
    MeasureBasisStmt,
    MeasureStmt,
    MidAssignStmt,
    NextStmt,
    OnGosubStmt,
    OnGotoStmt,
    OptionBaseStmt,
    PrintStmt,
    PrintUsingStmt,
    RawStmt,
    ReadStmt,
    RedimStmt,
    RemStmt,
    ResetStmt,
    RestoreStmt,
    ReturnStmt,
    SelectCaseStmt,
    SharedStmt,
    SubStmt,
    SwapStmt,
    SyndromeStmt,
    UnitaryStmt,
    WendStmt,
    WhileStmt,
)
from qubasic_core.simtools import (
    _CHUNK_AMPS,
    _GATE_BUILDERS,
    Tableau,
    _apply_gate_inplace,
    _measure_inplace,
    _np_gate_matrix,
    _sample_counts,
    clifford_table,
    is_mixed,
    pauli_mixture,
    tableau_bytes,
    written_out,
)

if TYPE_CHECKING:

    from qiskit.result import Result
    from qiskit_aer.noise import NoiseModel

    from qubasic_core.engine import ExecContext


# ---------------------------------------------------------------------------
# The last run's results and how to read them: the statevector (computed on
# first read when a run deferred it), the active state under LOCC, the
# bitstring order, the run summary's complexity note, and the printed forms
# every layer shows results in (the histogram, the statevector table, the
# one-line state and the LOCC registers).
# ---------------------------------------------------------------------------

class RunStateMixin(SimulationHost):
    """The last run's state, the conventions for reading it and the printed
    forms of results."""

    @property
    def last_sv(self) -> Any:
        """The last run's statevector, computed on first read when the run
        deferred it (a deferred source runs at most once)."""
        if self._last_sv is None and self._state_source is not None:
            source, self._state_source = self._state_source, None
            self._last_sv = source()
        return self._last_sv

    @last_sv.setter
    def last_sv(self, value: Any) -> None:
        self._last_sv = value
        self._state_source = None
        self._last_tableau = None
        self._last_density = self._last_density_qc = None

    def _defer_state(self, source: Any) -> None:
        """Record a zero-argument callable that produces the state on demand."""
        self._last_sv = None
        self._state_source = source
        self._last_tableau = None
        self._last_density = self._last_density_qc = None

    def _invalidate_run_state(self) -> None:
        """Drop cached results that describe a now-stale configuration.

        Called when the qubit count changes: last_sv, last_counts,
        last_circuit, and the transpile cache all assume the previous
        num_qubits, so reading them afterwards would mislabel (or, for
        the reshape in _peek_qubit/_bloch_vector, crash) the state.
        """
        self.last_counts = None
        self.last_sv = None
        self.last_circuit = None
        self._circuit_cache_key = None
        self._circuit_cache = None
        self._restart_prompt()

    @property
    def _active_sv(self) -> 'np.ndarray | None':
        """Return the current authoritative statevector.

        In LOCC JOINT mode, returns the joint statevector.
        In LOCC SPLIT mode, returns None (use STATE A / STATE B instead,
        since split registers have independent states).
        In standard mode, returns last_sv.
        """
        if self.locc_mode and self.locc:
            if self.locc.joint:
                return np.ascontiguousarray(self.locc.sv).ravel()
            return None  # split: no single SV; use per-register commands
        return self.last_sv

    def _active_sv_for_reg(self, reg: str) -> 'tuple[np.ndarray, int] | tuple[None, int]':
        """Return (statevector, n_qubits) for a specific LOCC register."""
        if not self.locc:
            return None, 0
        if self.locc.joint:
            return np.ascontiguousarray(self.locc.sv).ravel(), self.locc.n_total
        sv = self.locc.svs.get(reg)
        if sv is None:
            return None, 0
        return np.ascontiguousarray(sv).ravel(), self.locc.get_size(reg)

    @property
    def _active_nqubits(self) -> int:
        """Return the qubit count matching _active_sv."""
        if self.locc_mode and self.locc:
            if self.locc.joint:
                return self.locc.n_total
            return 0  # split: no single qubit count
        return self.num_qubits

    def _no_state(self) -> None:
        """Say why there is no state to read."""
        if self._last_density_qc is not None:
            self.io.writeln("?the last run left a mixed state, and its density matrix cannot be computed")
        else:
            self.io.writeln("?NO STATE — RUN first")

    @property
    def _active_state(self) -> np.ndarray | None:
        """The current state as the commands that read it take it: the
        statevector, or the density matrix of a run that left a mixed state
        (computed on first use)."""
        if self._last_density_qc is None or self.locc_mode:
            return self._active_sv
        if self._last_density is None:
            rho = self._density_from_qc(self._last_density_qc)
            if rho is not None and float(np.real(np.sum(rho.T * rho))) > 1 - 1e-9:
                k = int(np.argmax(np.real(np.diagonal(rho))))     # pure after all: a RESET of |0>, say
                self.last_sv = rho[:, k] / np.sqrt(rho[k, k].real)
                return self.last_sv
            self._last_density = rho
        return self._last_density

    def _bits(self, s: str) -> str:
        """A bitstring in the active display convention.

        Little-endian (qubit 0 rightmost, the qiskit order) unless
        OPTION ENDIAN BIG reversed it. LOCC joint keys ('0|01|1') reverse
        per register segment, keeping the A|B|C register order.
        """
        if not getattr(self, '_endian_big', False):
            return s
        if '|' in s:
            return '|'.join(seg[::-1] for seg in s.split('|'))
        return s[::-1]

    def _circuit_complexity(self) -> str:
        """Return a complexity summary string for the last circuit."""
        if not self.last_circuit:
            return ''
        qc = self.last_circuit
        ops = qc.count_ops()
        t_count = ops.get('t', 0) + ops.get('tdg', 0)
        cx_count = ops.get('cx', 0) + ops.get('cnot', 0)
        parts = []
        if t_count:
            parts.append(f"T-count={t_count}")
        if cx_count:
            parts.append(f"CNOT={cx_count}")
        return ', '.join(parts)

    def _rich_print(self, *renderables: Any) -> None:
        """Render rich content to a string and emit it through the IOPort.

        Routing rich output through self.io (instead of straight to stdout)
        means headless/agent callers with a custom IOPort capture tables and
        statevectors too, and the IOPort's encoding fallback applies uniformly.
        ANSI colour is kept only when stdout is a real terminal.
        """
        import io as _io

        from rich.console import Console
        buf = _io.StringIO()
        force = bool(sys.stdout and sys.stdout.isatty())
        Console(file=buf, highlight=False, force_terminal=force).print(*renderables)
        self.io.write(buf.getvalue())

    def _bit_order_note(self, display: list, qubits: Sequence[int] | None = None) -> str | None:
        """Human-facing reminder of which bit is which qubit.

        Bitstrings are little-endian (qubit 0 is the rightmost character), the
        most common source of off-by-reverse mistakes when reading a histogram,
        unless OPTION ENDIAN BIG flipped the display order. When the result
        covers the whole register or the `qubits` measured are given, the
        positions are labelled per qubit; otherwise the convention is shown.
        """
        if not display:
            return None
        big = getattr(self, '_endian_big', False)
        nbits = len(display[0][0])
        if qubits is not None and len(qubits) == nbits <= 16:
            return "  bit order  " + ' '.join(f'q{q}' for q in (qubits if big else reversed(qubits)))
        nq = getattr(self, 'num_qubits', nbits)
        if nbits == nq and nbits <= 16:
            order = range(nbits) if big else range(nbits - 1, -1, -1)
            labels = ' '.join(f'q{i}' for i in order)
            return f"  bit order  {labels}   (qubit 0 = {'leftmost' if big else 'rightmost'})"
        return f"  bit order  qubit 0 = {'leftmost' if big else 'rightmost'} bit"

    def _sweep_row(self, var: str, val: float, counts: dict[str, int]) -> float:
        """Print one sweep point (the top state, its share of the shots with a
        bar, the runner-up and how many states appeared); return P(top)."""
        shots = sum(counts.values())
        ranked = sorted(counts.items(), key=lambda x: -x[1])
        top = ranked[0]
        bar = '█' * int(30 * top[1] / shots)
        top2 = f" |{self._bits(ranked[1][0])}⟩={ranked[1][1]}" if len(ranked) > 1 else ""
        self.io.writeln(f"  {var}={val:8.4f}  |{self._bits(top[0])}⟩ {top[1]:>5}/{shots} "
                        f"{bar}{top2}  ({len(ranked)} states)")
        return top[1] / shots

    def _sweep_chart(self, var: str, xs: Sequence[float], ys: Sequence[float]) -> None:
        """A braille chart of P(top) against the swept variable, when plotille is installed."""
        try:
            import plotille
        except ImportError:
            return
        if len(xs) >= 2:
            self.io.writeln('')
            self.io.writeln(plotille.plot(list(xs), list(ys), width=60, height=15, X_label=var,
                                          Y_label='P(top)', y_min=0.0, y_max=1.0, lc='cyan'))

    def print_histogram(self, counts: dict[str, int], qubits: Sequence[int] | None = None) -> None:
        """Measurement histogram with optional rich-table formatting. `qubits`
        are the ones a MEASURE named, in its order."""
        total = sum(counts.values())
        sorted_counts = sorted(counts.items(), key=lambda x: -x[1])
        display = sorted_counts[:MAX_HISTOGRAM_STATES]

        note = self._bit_order_note(display, qubits)
        if note:
            self.io.writeln(note)

        if _RICH:
            self._print_histogram_rich(display, sorted_counts, total)
        else:
            self._print_histogram_plain(display, sorted_counts, total)

    def _print_histogram_rich(self, display: list, sorted_counts: list,
                              total: int) -> None:
        """Rich-formatted histogram with colored bars."""
        table = _RichTable(show_header=True, header_style="bold cyan",
                           box=None, padding=(0, 1))
        table.add_column("State", justify="right", style="bold")
        table.add_column("Count", justify="right")
        table.add_column("%", justify="right")
        table.add_column("Distribution", min_width=HISTOGRAM_BAR_WIDTH)

        max_count = max(c for _, c in display) if display else 1
        if len(sorted_counts) > MAX_HISTOGRAM_STATES:
            self._rich_print(
                f"\n  [dim]Showing top {MAX_HISTOGRAM_STATES} of "
                f"{len(sorted_counts)} outcomes:[/dim]\n")
        else:
            self._rich_print()

        for state, count in display:
            pct = 100 * count / total
            bar_len = int(HISTOGRAM_BAR_WIDTH * count / max_count)
            bar = '\u2588' * bar_len
            color = "green" if pct > 40 else "yellow" if pct > 10 else "dim"
            table.add_row(
                f"|{self._bits(state)}\u27E9",
                str(count),
                f"{pct:5.1f}%",
                f"[{color}]{bar}[/{color}]")

        if len(sorted_counts) > MAX_HISTOGRAM_STATES:
            rest_count = sum(c for _, c in sorted_counts[MAX_HISTOGRAM_STATES:])
            table.add_row(
                "...", str(rest_count),
                f"{100*rest_count/total:5.1f}%", "[dim](remaining)[/dim]")

        try:
            self._rich_print(table)
            self._rich_print()
        except UnicodeEncodeError:
            self._print_histogram_plain(display, sorted_counts, total)

    def _print_histogram_plain(self, display: list, sorted_counts: list,
                               total: int) -> None:
        """Plain-text histogram (fallback when rich is not available)."""
        if len(sorted_counts) > MAX_HISTOGRAM_STATES:
            self.io.writeln(f"\n  Showing top {MAX_HISTOGRAM_STATES} of {len(sorted_counts)} outcomes:\n")
        else:
            self.io.writeln('')

        max_count = max(c for _, c in display) if display else 1
        max_label = max(len(k) for k, _ in display) if display else 1

        _theme = getattr(self, '_theme', {})
        for state, count in display:
            pct = 100 * count / total
            bar_len = int(HISTOGRAM_BAR_WIDTH * count / max_count)
            bar = '\u2588' * bar_len
            ket = f"|{self._bits(state)}\u27E9"
            # Colorize bar by probability
            if _theme and sys.stdout.isatty():
                rst = _theme.get('reset', '')
                if pct > 40:
                    bar = f"{_theme.get('bar_hi', '')}{bar}{rst}"
                elif pct > 10:
                    bar = f"{_theme.get('bar_mid', '')}{bar}{rst}"
                else:
                    bar = f"{_theme.get('bar_lo', '')}{bar}{rst}"
            self.io.writeln(f"  {ket:>{max_label+3}}  {count:>6}  ({pct:5.1f}%)  {bar}")

        if len(sorted_counts) > MAX_HISTOGRAM_STATES:
            rest_count = sum(c for _, c in sorted_counts[MAX_HISTOGRAM_STATES:])
            self.io.writeln(f"  {'...':>{max_label+3}}  {rest_count:>6}  "
                            f"({100*rest_count/total:5.1f}%)  (remaining)")
        self.io.writeln('')

    def _print_statevector(self, sv: np.ndarray, n_qubits: int | None = None) -> None:
        """Print the first non-zero amplitudes of the statevector (index order).

        Only the shown amplitudes are formatted; the rest are counted in one
        vectorized pass, so a large state prints in seconds.
        """
        from qubasic_core.simtools import nonzero_indices
        sv = np.asarray(sv).reshape(-1)
        n = n_qubits if n_qubits is not None else self.num_qubits
        idx, total = nonzero_indices(sv, AMPLITUDE_THRESHOLD, MAX_DISPLAY_AMPLITUDES)
        rows = []
        for i in idx:
            amp = complex(sv[int(i)])
            rows.append((f"|{self._bits(format(int(i), f'0{n}b'))}\u27E9",
                         f"{amp.real:+.4f}{amp.imag:+.4f}j", abs(amp) ** 2))
        remaining = total - len(rows)

        if _RICH:
            table = _RichTable(show_header=True, header_style="bold cyan",
                               box=None, padding=(0, 1))
            table.add_column("State", justify="right", style="bold")
            table.add_column("Amplitude", justify="right")
            table.add_column("P", justify="right")
            self._rich_print(f"\n  [bold]Statevector ({n} qubits):[/bold]")
            for ket, amp_s, prob in rows:
                table.add_row(ket, amp_s, f"{prob:.4f}")
            if remaining > 0:
                table.add_row("...", "", f"+{remaining} more")
            try:
                self._rich_print(table)
                self._rich_print()
                return
            except UnicodeEncodeError:
                pass  # fall through to plain-text path below

        self.io.writeln(f"\n  Statevector ({n} qubits):")
        for ket, amp_s, prob in rows:
            self.io.writeln(f"  {ket}  {amp_s}  (P={prob:.4f})")
        if remaining > 0:
            self.io.writeln(f"  ... and {remaining} more non-zero amplitudes")
        self.io.writeln('')

    def _print_sv_compact(self, sv: np.ndarray) -> None:
        """Compact statevector display for step mode (first 8 non-zero terms)."""
        from qubasic_core.simtools import nonzero_indices
        sv = np.asarray(sv).reshape(-1)
        n = self.num_qubits
        idx, _ = nonzero_indices(sv, AMPLITUDE_THRESHOLD, 9, count=False)
        parts = []
        for i in idx[:8]:
            amp = complex(sv[int(i)])
            state = self._bits(format(int(i), f'0{n}b'))
            if abs(amp.imag) < AMPLITUDE_THRESHOLD:
                parts.append(f"{amp.real:+.3f}|{state}\u27E9")
            else:
                parts.append(f"({amp.real:.2f}{amp.imag:+.2f}j)|{state}\u27E9")
        if len(idx) > 8:
            parts.append("...")
        self.io.writeln(f"   |\u03C8\u27E9 = {' '.join(parts)}")

    def _locc_state(self, rest: str = '') -> None:
        reg = rest.strip().upper() if rest else ''
        if self._locc_engine.joint:
            if not reg or reg in self._locc_engine.names:
                sizes = '+'.join(str(s) for s in self._locc_engine.sizes)
                self.io.writeln(f"\n  Joint statevector ({sizes} qubits):")
                self._print_statevector(self._locc_engine.sv, self._locc_engine.n_total)
        else:
            show = [reg] if reg and reg in self._locc_engine.names else self._locc_engine.names
            for name in show:
                size = self._locc_engine.get_size(name)
                self.io.writeln(f"\n  Register {name} ({size} qubits):")
                self._print_statevector(self._locc_engine.svs[name], size)


# ---------------------------------------------------------------------------
# QUBASIC run pipeline: backend options, method selection, RUN, SAMPLE,
# ESTIMATE, STEP and its REWIND and FORWARD.
# ---------------------------------------------------------------------------

def _has_channel(qc: QuantumCircuit) -> bool:
    """Whether a circuit applies a non-unitary channel (APPLYCHANNEL)."""
    return any(inst.operation.name in ('kraus', 'superop', 'quantum_channel')
               for inst in qc.data)


# Qiskit refuses three-qubit gates in the basis of a custom coupling map, so a
# coupled run without BASIS keeps the backend's instructions except those, the
# multi-controlled gates and the n-qubit matrix and preparation instructions,
# which the transpiler then decomposes into gates it can route.
_UNROUTABLE = frozenset({'ccx', 'ccz', 'cswap', 'rccx', 'c3x', 'c3sx', 'rc3x',
                         'unitary', 'diagonal', 'multiplexer', 'initialize'})


# ── What the simulator's builds need ──
#
# Gates Aer applies as a diagonal matrix. In single precision its Windows
# builds (0.17 and 0.18) corrupt memory doing that, whether for one of these
# gates, for several gates fused into a diagonal one, for a circuit's global
# phase, or for what follows a RESET, a channel or a measurement inside the
# circuit. A single-precision circuit there takes phase gates in their place
# and no fusion, and one that cannot do without runs in double precision
# (_single_holds).
_DIAGONAL_GATES = frozenset({'s', 'sdg', 't', 'tdg', 'rz', 'rzz', 'diagonal'})
_FRAGILE_SINGLE = sys.platform == 'win32'
_BREAK_SINGLE = frozenset({'initialize', 'if_else', 'while_loop', 'for_loop', 'switch_case'})
_CHANNELS = frozenset({'reset', 'kraus', 'superop', 'quantum_channel', 'roerror'})
_AER_TARGETS: dict[tuple, Any] = {}


@functools.lru_cache(maxsize=None)
def _plain_gates() -> list[str]:
    """The gates of the language Aer has, and matrices."""
    return ['unitary', *NOISY_GATES.intersection(AerSimulator().operation_names)]


def _aer_target(backend: AerSimulator) -> Any:
    """backend.target, kept from one circuit to the next: Aer makes it anew
    at each read, and the transpiler reads it some eighty times a circuit."""
    safe = _FRAGILE_SINGLE and getattr(backend.options, 'precision', '') == 'single'
    key = (backend.options.method, safe, tuple(backend.operation_names))
    if key not in _AER_TARGETS:
        target = backend.target
        if safe:
            from qiskit.transpiler import Target
            whole, target = target, Target(num_qubits=target.num_qubits)
            for name in whole.operation_names:
                if name not in _DIAGONAL_GATES:
                    op = whole.operation_from_name(name)
                    target.add_instruction(op, None if isinstance(op, type) else whole[name], name=name)
        _AER_TARGETS[key] = target
    return _AER_TARGETS[key]


def _routed_target(backend: AerSimulator, names: Sequence[str], coupling: Sequence[Sequence[int]] | None) -> Any:
    """The transpiler's target for these gates of the simulator, the two-qubit
    ones on the coupling map's edges, kept like _aer_target's."""
    edges = tuple((int(a), int(b)) for a, b in coupling) if coupling else None
    key = (backend.options.method, tuple(names), edges)
    if key not in _AER_TARGETS:
        from qiskit.circuit.library import get_standard_gate_name_mapping
        from qiskit.transpiler import Target
        whole, standard = _aer_target(backend), get_standard_gate_name_mapping()
        wires = sorted({q for edge in edges for q in edge}) if edges else []
        target = Target(num_qubits=wires[-1] + 1 if wires else None)
        for name in dict.fromkeys(names):
            op = whole.operation_from_name(name) if name in whole.operation_names else standard.get(name)
            if op is None:
                raise ValueError(f"BASIS: Qiskit has no gate named '{name}'")
            width = None if isinstance(op, type) or edges is None else op.num_qubits
            if width in (1, 2) and not name.startswith(('save_', 'set_')) and name != 'barrier':
                target.add_instruction(op, {(q,): None for q in wires} if width == 1 else dict.fromkeys(edges or ()), name=name)
            else:
                target.add_instruction(op, None if isinstance(op, type) else {None: None}, name=name)
        _AER_TARGETS[key] = target
    return _AER_TARGETS[key]


def _device_with_reads(backend: AerSimulator, device: Any) -> Any:
    """An IBM device's target with the simulator's instructions that are not
    gates (saves, channels and the like), which the transpiler would refuse
    on the device itself. Kept like _aer_target's, with the device it is for."""
    key = ('device', id(device), backend.options.method)
    if key not in _AER_TARGETS or _AER_TARGETS[key][0] is not device:
        whole, target = _aer_target(backend), copy.deepcopy(device)
        for name in _with_non_gates((), backend):
            if name in whole.operation_names and name not in target.operation_names:
                op = whole.operation_from_name(name)
                target.add_instruction(op, None if isinstance(op, type) else {None: None}, name=name)
        _AER_TARGETS[key] = device, target
    return _AER_TARGETS[key][1]


def _single_holds(qc: QuantumCircuit, method: str) -> bool:
    """Whether a Windows build can run the circuit in single precision."""
    measured = False
    for inst in qc.data:
        name = inst.operation.name
        if name == 'measure':
            measured = True
        elif measured and name != 'barrier' or name in _BREAK_SINGLE:
            return False
        elif name in _CHANNELS and method != 'density_matrix':
            return False
        elif name == 'unitary':
            m = np.asarray(inst.operation.params[0])
            if np.allclose(m, np.diag(np.diagonal(m))):
                return False
    return True


def _keep_conditioned(qc: QuantumCircuit) -> QuantumCircuit:
    """qc with a value read at its end from the qubits its IFs act on. Aer
    leaves out qubits that nothing read depends on, and then fails on an IF
    that acts on one."""
    on = sorted({qc.find_bit(q).index for inst in qc.data if getattr(inst.operation, 'blocks', ())
                 for q in inst.qubits})
    if not on:
        return qc
    from qiskit.quantum_info import SparsePauliOp
    out = qc.copy()
    out.save_expectation_value(SparsePauliOp('Z' * len(on)), on, label='qb_keep')
    return out


def _without_saves(qc: QuantumCircuit) -> QuantumCircuit:
    """qc without its SAVE_ statements, for a command that reads the state itself."""
    out = qc.copy_empty_like()
    for inst in qc.data:
        if not inst.operation.name.startswith('save_'):
            out.append(inst)
    return out


def _phase_in_gates(qc: QuantumCircuit) -> QuantumCircuit:
    """qc with its global phase as gates: P on a qubit's |1>, then on its |0>."""
    phase = float(qc.global_phase)
    if not phase:
        return qc
    out = qc.copy_empty_like()
    out.global_phase = 0
    for _ in range(2):
        out.p(phase, 0)
        out.x(0)
    for inst in qc.data:
        out.append(inst)
    return out


def _in_aer_gates(qc: QuantumCircuit, names: Collection[str]) -> QuantumCircuit:
    """qc with each gate Aer lacks (CH, CS, DCX, ISWAP and others) written out
    in gates it has, when a matrix gate stands beside them: Qiskit 2.2 to 2.4
    abort on translating such a circuit."""
    def used(circuit: QuantumCircuit) -> set[str]:
        return {name for inst in circuit.data for name in (
            {inst.operation.name}.union(*(used(block) for block in getattr(inst.operation, 'blocks', ()))))}

    def write(circuit: QuantumCircuit) -> QuantumCircuit:
        out = circuit.copy_empty_like()
        for op, qubits, clbits, phase in written_out(circuit, lambda op: op.name in names or op.name in _NON_GATES):
            out.global_phase += phase
            if op is not None:
                if getattr(op, 'blocks', ()):
                    op = op.replace_blocks([write(block) for block in op.blocks])
                out.append(op, qubits, clbits)
        return out
    present = used(qc)
    return write(qc) if 'unitary' in present and not present <= {*names, *_NON_GATES} else qc


def _takes_one_error(op: Any) -> bool:
    """Whether noise acts on an operation once: a gate of up to three qubits
    that the noise channels name, or a matrix. A larger one (MCX, a
    controlled UNITARY) is as noisy as the gates that define it."""
    return (op.name.removesuffix('_dg') in NOISY_GATES or op.name in ('unitary', 'barrier') or op.name in _NON_GATES
            or op.name.startswith(('save_', 'set_')))


def _for_noise(qc: QuantumCircuit, names: Collection[str]) -> QuantumCircuit:
    """qc in gates that take one error each, those Aer lacks (CH, ISWAP and
    others) and the matrices under the names its noise models go by. Written
    out by the transpiler, a gate would take an error for every part."""
    from qiskit.circuit.library import UnitaryGate
    from qiskit.quantum_info import Operator
    out = qc.copy_empty_like()
    for op, qubits, clbits, phase in written_out(qc, _takes_one_error):
        out.global_phase += phase
        if op is None:
            continue
        name = op.name.removesuffix('_dg')
        if getattr(op, 'blocks', ()):
            op = op.replace_blocks([_for_noise(block, names) for block in op.blocks])
        elif name == 'unitary' or name in NOISY_GATES and op.name not in names and _numeric(op.params):
            op = UnitaryGate(Operator(op).data, label=noise_name(name, len(qubits)), check_input=False)
        out.append(op, qubits, clbits)
    return out


def _transpile(circuits: Any, backend: AerSimulator | None = None, **kw: Any) -> Any:
    """transpile(), whose panics become errors a program can report."""
    try:
        return transpile(circuits, backend, **kw)
    except BaseException as e:
        if type(e).__name__ != 'PanicException':
            raise
        raise RuntimeError(f"Qiskit could not compile this circuit ({e})") from None


def placement(circuits: Sequence[QuantumCircuit], target: Any) -> list[int]:
    """The device qubit for each program qubit: where Qiskit puts the circuit
    with the most two-qubit gates, going by the errors the device last
    measured. Circuits of the same gates get the same qubits, whatever their
    angles, so the points of a sweep compare."""
    from qiskit.transpiler import generate_preset_pass_manager

    def outline(qc: QuantumCircuit) -> tuple[int, QuantumCircuit]:
        """qc's gates as ones that never cancel, and how many act on two qubits."""
        flat, pairs = QuantumCircuit(qc.num_qubits, qc.num_qubits), 0

        def add(part: QuantumCircuit, wires: Sequence[int]) -> None:
            nonlocal pairs
            for op, qubits, _, _ in written_out(part, lambda op: op.num_qubits <= 2 or op.name == 'barrier'):
                on = [wires[part.find_bit(q).index] for q in qubits]
                if op is None or op.name == 'barrier':
                    continue
                if getattr(op, 'blocks', ()):
                    for block in op.blocks:
                        add(block, on)
                elif op.name == 'measure':
                    flat.measure(on[0], on[0])
                elif isinstance(op, Gate) and len(on) == 2:
                    pairs += 1
                    flat.rxx(0.1 + pairs * 0.618 % 1, *on)      # not diagonal, so it counts before a measurement
                elif isinstance(op, Gate):
                    flat.sx(on[0])
        add(qc, range(qc.num_qubits))
        return pairs, flat
    _, busiest = max((outline(qc) for qc in circuits), key=lambda found: found[0])
    placed = generate_preset_pass_manager(target=target, optimization_level=2, seed_transpiler=0).run(busiest)
    return list(placed.layout.initial_index_layout(filter_ancillas=True))


def placed_on(qc: QuantumCircuit, compiled: QuantumCircuit) -> str:
    """The device qubits the qubits a circuit uses start on, in its order."""
    used = {qc.find_bit(q).index for inst in qc.data if inst.operation.name != 'barrier' for q in inst.qubits}
    layout = compiled.layout.initial_index_layout(filter_ancillas=True)
    wires = [str(wire) for q, wire in enumerate(layout) if q in used]
    return f"device qubit{'' if len(wires) == 1 else 's'} {', '.join(wires)}"


def _coupled_basis(backend: AerSimulator) -> list[str]:
    """The basis for routing onto a COUPLING map when BASIS is unset."""
    return [name for name in backend.operation_names
            if name not in _UNROUTABLE and not name.startswith('mc')]


# The backend options _ready adjusts to the circuits it returns.
_SET_BY_COMPILING = ('noise_model', 'precision', 'fusion_enable')

# Instructions a BASIS leaves as they are: Aer's saves, state setters and
# channels, and the non-gate operations, which no gate set can express.
_NON_GATES = frozenset({'measure', 'reset', 'delay', 'barrier', 'kraus', 'superop', 'quantum_channel',
                        'roerror', 'qerror_loc', 'store', 'if_else', 'while_loop', 'for_loop',
                        'switch_case', 'break_loop', 'continue_loop'})


def _with_non_gates(basis: Sequence[str], backend: AerSimulator) -> list[str]:
    """A BASIS widened by the backend's instructions that are not gates."""
    return list(basis) + [name for name in backend.operation_names
                          if name in _NON_GATES or name.startswith(('save_', 'set_'))]


# The widest mixed state kept as a density matrix (4^12 numbers, 256 MB).
MAX_DENSITY_QUBITS = 12

# Operations whose outcome differs from shot to shot, so that only an average
# over shots says what a circuit does; a density matrix averages RESET itself.
_OUTCOMES = frozenset({'measure', 'if_else', 'while_loop', 'for_loop', 'switch_case'})


def _expectation(val: Any) -> float:
    """An expectation value as a float, with rounding residue under 1e-12 read as 0."""
    v = float(np.real(val))
    return 0.0 if abs(v) < 1e-12 else v


def _circuit_fingerprint(qc: QuantumCircuit) -> str:
    """Stable digest of a circuit's registers and instructions.

    Covers operation names, parameters (arrays by content), qubit and clbit
    indices, nested control-flow blocks, if_test conditions, and the operator
    and step count of Hamiltonian evolution gates.
    """
    import hashlib

    from qiskit import QuantumCircuit as _QC
    h = hashlib.blake2b(digest_size=16)

    def feed(obj: Any) -> None:
        if isinstance(obj, np.ndarray):
            h.update(obj.tobytes())
        elif isinstance(obj, _QC):
            h.update(_circuit_fingerprint(obj).encode())
        elif hasattr(obj, 'data') and isinstance(getattr(obj, 'data', None), np.ndarray):
            h.update(obj.data.tobytes())
        elif isinstance(obj, (list, tuple)):
            h.update(b'[')
            for x in obj:
                feed(x)
            h.update(b']')
        else:
            h.update(repr(obj).encode())

    h.update(repr([(r.name, r.size) for r in qc.qregs]).encode())
    h.update(repr([(r.name, r.size) for r in qc.cregs]).encode())
    for inst in qc.data:
        op = inst.operation
        h.update(op.name.encode())
        feed(list(op.params))
        h.update(repr([qc.find_bit(q).index for q in inst.qubits]).encode())
        h.update(repr([qc.find_bit(c).index for c in inst.clbits]).encode())
        cond = getattr(op, 'condition', None)
        if cond is not None:
            target, value = cond
            h.update(repr((getattr(target, 'name', target), value)).encode())
        oper = getattr(op, 'operator', None)
        if oper is not None:
            h.update(repr(oper).encode())
            synth = getattr(op, 'synthesis', None)
            h.update(repr((type(synth).__name__, getattr(synth, 'reps', None),
                           getattr(synth, 'order', None))).encode())
    return h.hexdigest()


class RunPipelineMixin(SimulationHost):
    """Running programs for the terminal: Aer backend options, memory-aware
    method selection, the RUN pipeline (circuit build, live fallback, shots,
    state capture, result display), SAMPLE, ESTIMATE and STEP."""

    _PRECISION_METHODS = ('automatic', 'statevector', 'density_matrix', 'unitary', 'superop')

    def _aer_options(self, method: str = 'statevector', *, include_noise: bool = True,
                     precision: str | None = None) -> dict:
        """AerSimulator options for one run: method, device, precision, noise,
        and the tuning knobs set through the memory map ($D008-$D00B)."""
        opts: dict = {'method': method}
        if self.sim_device == 'GPU':
            opts['device'] = 'GPU'
        prec = precision or self.sim_precision
        if prec == 'single' and method in self._PRECISION_METHODS:
            opts['precision'] = 'single'
        if include_noise:
            noise = self.noise.model
            if not noise and self.noise.per_qubit:
                noise = self._build_qubit_noise()
            if noise:
                if not isinstance(noise, DeviceNoise):          # whose gates are the device's own
                    noise.add_basis_gates(_plain_gates())       # or Aer runs only those the noise names
                opts['noise_model'] = noise
        opts.update(self.aer.options())
        return opts

    def _make_backend(self, method: str = 'statevector', *,
                      include_noise: bool = False,
                      precision: str | None = None) -> 'AerSimulator':
        """Build an AerSimulator respecting device, precision, tuning and
        (optionally) noise, so every execution path is configured alike."""
        return AerSimulator(**self._aer_options(method, include_noise=include_noise,
                                                precision=precision))

    def _build_qubit_noise(self) -> NoiseModel | None:
        """Build a NoiseModel from per-qubit memory-mapped noise settings."""
        try:
            from qiskit_aer.noise import (
                NoiseModel,
                amplitude_damping_error,
                depolarizing_error,
                pauli_error,
            )
            nm = NoiseModel()
            _type_map = {1: depolarizing_error, 2: amplitude_damping_error,
                         3: lambda p: pauli_error([('Z', p), ('I', 1 - p)])}
            id1 = depolarizing_error(0.0, 1)  # identity channel for tensoring
            for q, (ntype, nparam) in self.noise.per_qubit.items():
                if ntype in _type_map and nparam > 0 and q < self.num_qubits:
                    if ntype == 1:
                        err = _type_map[ntype](nparam, 1)
                    else:
                        err = _type_map[ntype](nparam)
                    nm.add_quantum_error(err, _1Q, [q])
                    # Also fire the per-qubit error after any 2-qubit gate that
                    # touches q (identity on the partner qubit).
                    e_first = id1.tensor(err)   # err on qubit 0 of the pair
                    e_second = err.tensor(id1)  # err on qubit 1 of the pair
                    for j in range(self.num_qubits):
                        if j == q:
                            continue
                        nm.add_quantum_error(e_first, _2Q, [q, j])
                        nm.add_quantum_error(e_second, _2Q, [j, q])
            return nm
        except ImportError:
            return None

    @property
    def _transpile_opt_level(self) -> int:
        """Optimization level for transpilation.

        When a noise model is active, use level 0 so the transpiler does not
        collapse gate sequences (e.g. H-H -> identity) before noise channels
        can attach to them.  Without noise, use default (1) for performance.
        """
        if self.noise.model is not None:
            return 0
        if self.noise.per_qubit:
            return 0
        return 1

    def _transpile_kwargs(self, n: int, layout: Sequence[int] | None = None) -> dict:
        """The device model's transpile() kwargs for an n-qubit circuit:
        DEVICE IBM's target or the coupling map and basis, and the placement
        on either, `layout` or else LAYOUT's."""
        kw: dict = {}
        if self._device_target is not None:
            kw['target'] = self._device_target            # DEVICE IBM: the real device's target
        else:
            if self._coupling_map:
                kw['coupling_map'] = self._coupling_map
            if self._basis_gates:
                kw['basis_gates'] = self._basis_gates
        if (layout is not None or self._layout is not None) and ('target' in kw or 'coupling_map' in kw):
            kw['initial_layout'] = list(layout) if layout is not None else self._layout_for(n)
        return kw

    def _layout_for(self, n: int) -> list[int]:
        """LAYOUT for an n-qubit program, which must name one device qubit per program qubit."""
        if self._layout is None or len(self._layout) != n:
            have = len(self._layout) if self._layout else 0
            raise QubasicRangeError(f"LAYOUT names {have} device qubit(s) for a {n}-qubit program")
        return list(self._layout)

    def _transpile_routed(self, circuits: Any, backend: AerSimulator, level: int | None = None,
                          layout: Sequence[int] | None = None) -> Any:
        """transpile() honoring the device model, on one circuit or a list of
        them. Without LAYOUT, DEVICE IBM takes the program to the qubits its
        calibration favours (placement), and its DELAYs keep the device's
        clock (on_clock). A coupling map without BASIS routes onto the
        backend's gates of at most two qubits (_coupled_basis), and a BASIS
        keeps the instructions that are not gates (_with_non_gates).
        The router's choices follow SEED (or a fixed seed), so a program is
        routed the same way every time."""
        import warnings
        first = circuits[0] if isinstance(circuits, list) else circuits
        kw = self._transpile_kwargs(first.num_qubits, layout)
        if 'basis_gates' in kw:
            kw['basis_gates'] = _with_non_gates(kw['basis_gates'], backend)
        elif 'coupling_map' in kw:
            kw['basis_gates'] = _coupled_basis(backend)
        if _FRAGILE_SINGLE and getattr(backend.options, 'precision', '') == 'single' and 'coupling_map' in kw:
            kw['basis_gates'] = [name for name in kw['basis_gates'] if name not in _DIAGONAL_GATES]
        if not kw:
            level = self._transpile_opt_level if level is None else level
            free = self._transpile_free(circuits if isinstance(circuits, list) else [circuits], backend, level)
            return free if isinstance(circuits, list) else free[0]
        if self._device_target is not None:
            if 'initial_layout' not in kw:
                kw['initial_layout'] = placement(circuits if isinstance(circuits, list) else [circuits], self._device_target)
            circuits = ([on_clock(qc, self._device_target) for qc in circuits] if isinstance(circuits, list)
                        else on_clock(circuits, self._device_target))
            kw['target'] = _device_with_reads(backend, self._device_target)
        else:
            kw['target'] = _routed_target(backend, kw.pop('basis_gates'), kw.pop('coupling_map', None))
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', message=r'Duration is rounded', category=UserWarning)
            return _transpile(
                circuits,
                optimization_level=self._transpile_opt_level if level is None else level,
                seed_transpiler=0 if self._seed is None else self._seed, **kw)

    @staticmethod
    def _transpile_free(circuits: Sequence[QuantumCircuit], backend: AerSimulator, level: int) -> list[QuantumCircuit]:
        """The circuits in the simulator's own gates, on no device."""
        target = _aer_target(backend)
        names = target.operation_names
        if backend.options.noise_model is not None and 'unitary' in names:
            circuits = [_for_noise(qc, names) for qc in circuits]
        return _transpile([_in_aer_gates(qc, names) for qc in circuits], target=target, optimization_level=level)

    def _compile(self, qc: QuantumCircuit, backend: AerSimulator, *, route: bool = False,
                 level: int | None = None, noise: bool = True, layout: Sequence[int] | None = None) -> QuantumCircuit:
        """The circuit Aer runs for `qc` (_compile_all)."""
        return self._compile_all([qc], backend, route=route, level=level, noise=noise, layout=layout)[0]

    def _compile_all(self, circuits: Sequence[QuantumCircuit], backend: AerSimulator, *, route: bool = False,
                     level: int | None = None, noise: bool = True,
                     layout: Sequence[int] | None = None) -> list[QuantumCircuit]:
        """The circuits Aer runs, built here for every command: SET_STATE
        made runnable on the backend (_portable_prep), each DELAY of a
        defect's qubit marked, transpiled (onto the device model and LAYOUT,
        or `layout`, when `route`), and the defects attached (unless `noise`
        is off). The backend is left the noise of the qubits the circuits
        use, and a routed compile records the last transpiled circuit."""
        if level is None:
            level = self._transpile_opt_level if noise else 1
        marked = [self._portable_prep(qc, backend, route) for qc in circuits]
        if noise:
            marked = [self._mark_defects(qc) for qc in marked]
        if route:
            compiled = self._transpile_routed(marked, backend, level, layout)
            self._last_transpiled = compiled[-1]
        else:
            compiled = self._transpile_free(marked, backend, level)
        return self._ready(compiled, backend, noise)

    def _ready(self, compiled: list[QuantumCircuit], backend: AerSimulator, noise: bool = True) -> list[QuantumCircuit]:
        """The last step of every compile: transpiled circuits with the
        session's defects attached (unless `noise` is off), and the backend's
        options (_SET_BY_COMPILING) set for them."""
        if self.noise.model is not None and backend.options.noise_model is not None:
            used = {qc.find_bit(q).index for qc in compiled for inst in qc.data
                    if inst.operation.name != 'barrier' for q in inst.qubits}
            backend.set_options(noise_model=for_qubits(self.noise.model, used))
        compiled = [self._attach_defects(qc) for qc in compiled] if noise else compiled
        if 'save_expval' in backend.operation_names:
            compiled = [_keep_conditioned(qc) for qc in compiled]
        if _FRAGILE_SINGLE and getattr(backend.options, 'precision', '') == 'single':
            if (backend.options.noise_model is None or backend.options.method == 'density_matrix') and all(
                    _single_holds(qc, backend.options.method)
                    and _DIAGONAL_GATES.isdisjoint(inst.operation.name for inst in qc.data) for qc in compiled):
                backend.set_options(fusion_enable=False)
                compiled = [_phase_in_gates(qc) for qc in compiled]
            else:
                backend.set_options(precision='double')
        return compiled

    def _aer(self, circuits: QuantumCircuit | Sequence[QuantumCircuit], shots: int | None = None, *,
             noise: bool = True, route: bool = False, level: int | None = None, seed: int | None = None,
             layout: Sequence[int] | None = None) -> Result:
        """Run one circuit, or several as one job, the way RUN runs a
        program's: on the session's METHOD, precision, tuning, noise, defects
        and SEED, and with `route` on its device model. `noise` False leaves
        the noise and the defects out."""
        from qiskit import QuantumCircuit
        batch = [circuits] if isinstance(circuits, QuantumCircuit) else list(circuits)
        chosen = {self._select_method(qc, noise=noise) for qc in batch}
        method, precision = chosen.pop() if len(chosen) == 1 else ('automatic', self.sim_precision)
        if method in ('unitary', 'superop'):           # these return a matrix, not shots
            method = 'automatic'
        backend = self._make_backend(method, include_noise=noise, precision=precision)
        kw: dict = {'shots': self.shots if shots is None else shots}
        if seed is None:
            seed = self._seed
        if seed is not None:
            kw['seed_simulator'] = seed
        return backend.run(self._compile_all(batch, backend, route=route, level=level, noise=noise, layout=layout),
                           **kw).result()

    def _program_circuit(self) -> tuple[QuantumCircuit, bool]:
        """The circuit RUN builds from the program and whether it ends in a
        measurement, for the commands that work on that circuit."""
        if self.locc_mode:
            raise ValueError("a LOCC program is not one circuit: use RUN")
        if self._needs_live(sorted(self.program)):
            raise ValueError("the program reads its measurement results, so it runs shot by shot "
                             "and is not one circuit: use RUN")
        return self.build_circuit()

    def _portable_prep(self, qc: QuantumCircuit, backend: AerSimulator, route: bool) -> QuantumCircuit:
        """qc with SET_STATE as an Initialize the transpiler decomposes into
        gates where Aer's set_statevector cannot run: methods without it
        (density_matrix, matrix_product_state), circuits with qubits it does
        not set, and routing onto a coupling map, basis or device."""
        setters = [inst for inst in qc.data if inst.operation.name == 'set_statevector']
        if not setters:
            return qc
        constrained = route and bool(self._coupling_map or self._basis_gates or self._device_target is not None)
        whole = all(len(inst.qubits) == qc.num_qubits for inst in setters)
        if 'set_statevector' in backend.operation_names and whole and not constrained:
            return qc
        from qiskit.circuit.library import Initialize
        out = qc.copy_empty_like()
        for inst in qc.data:
            if inst.operation.name == 'set_statevector':
                out.append(Initialize(np.asarray(inst.operation.params[0], dtype=complex)), inst.qubits)
            else:
                out.append(inst)
        return out

    def _defects_idle(self, qc: QuantumCircuit) -> bool:
        """Whether a DELAY of the circuit idles a qubit that carries a NOISE DEFECT."""
        qubits = {d.qubit for d in self.noise.defects}
        return bool(qubits) and any(inst.operation.name == 'delay' and qc.find_bit(inst.qubits[0]).index in qubits
                                    for inst in qc.data)

    def _mark_defects(self, qc: QuantumCircuit) -> QuantumCircuit:
        """The circuit to transpile: each DELAY of a defect's qubit marked (noise.mark_defects)."""
        return mark_defects(qc, {d.qubit for d in self.noise.defects}) if self.noise.defects else qc

    def _attach_defects(self, qc: QuantumCircuit) -> QuantumCircuit:
        """The transpiled circuit to run: the marks replaced by the defects (noise.attach_defects)."""
        return attach_defects(qc, self.noise.defects) if self.noise.defects else qc

    def _run_kwargs(self) -> dict:
        """Build keyword args for backend.run() with optional seed."""
        kw: dict = {'shots': self.shots}
        if self._seed is not None:
            kw['seed_simulator'] = self._seed
        return kw

    def _select_method(self, qc: QuantumCircuit, *, noise: bool = True) -> tuple[str, str]:
        """Choose (method, precision) for a run.

        Under METHOD automatic: noiseless Clifford circuits use the stabilizer
        simulator at any width; otherwise the statevector family runs while it
        fits in available memory, at double precision when that fits and at
        single precision when only that fits; past that, matrix_product_state.
        Other methods run as set, but METHOD stabilizer takes the statevector
        for a circuit that is not Clifford.
        """
        from qubasic_core import simtools as cap
        method, prec = self.sim_method, self.sim_precision
        if _FRAGILE_SINGLE and prec == 'single' and (
                self._basis_gates or self._device_target is not None or not _single_holds(qc, method)
                or noise and method != 'density_matrix' and (self.noise.model or self.noise.per_qubit)):
            prec = 'double'
        if method == 'stabilizer' and not self._is_clifford(qc):
            return 'statevector', prec
        if method != 'automatic':
            return method, prec
        noisy = noise and (self.noise.model or self.noise.per_qubit or self._defects_idle(qc))
        if not noisy and self._is_clifford(qc):
            return 'stabilizer', prec
        n = qc.num_qubits
        if cap.fits(cap.aer_peak_bytes(n, 'statevector', prec)):
            return 'automatic', prec
        if prec == 'double' and cap.fits(cap.aer_peak_bytes(n, 'statevector', 'single')) and not (
                _FRAGILE_SINGLE and (noisy or not _single_holds(qc, 'statevector'))):
            return 'statevector', 'single'
        return 'matrix_product_state', prec

    def _build_backend_opts(self, method: str, precision: str | None = None) -> dict:
        """AerSimulator options for a measured RUN (noise included)."""
        return self._aer_options(method, include_noise=True, precision=precision)

    def _check_fits(self, method: str, precision: str) -> None:
        """Refuse a width-bound run that cannot fit in available memory."""
        from qubasic_core import simtools as cap
        n = self.num_qubits
        peak = cap.aer_peak_bytes(n, 'statevector' if method == 'automatic' else method, precision)
        if cap.fits(peak):
            return
        hint = []
        if precision == 'double' and method in self._PRECISION_METHODS:
            hint.append("PRECISION SINGLE")
        if method in ('statevector', 'automatic'):
            hint.append("METHOD matrix_product_state")
        tail = f"; try {' or '.join(hint)}" if hint else ""
        raise QubasicRangeError(
            f"MEMORY: METHOD {method} at {n} qubits needs ~{cap.fmt_gb(peak)}, "
            f"{cap.fmt_gb(cap.available_bytes())} available{tail}")

    def _capture_mode(self, method: str, precision: str) -> str:
        """How a measured run keeps its final state for STATE, BLOCH and the
        other inspection commands: 'mid' saves it inside the run (no second
        simulation; needs a copy's worth of memory), 'lazy' recomputes it with
        a measure-free run on first use (1.04x the state), 'none' when even
        that cannot fit."""
        from qubasic_core import simtools as cap
        n = self.num_qubits
        if method in ('automatic', 'statevector') and not self._coupling_map and self._device_target is None:
            if cap.fits(cap.aer_peak_bytes(n, 'statevector', precision, 'mid')):
                return 'mid'
        if cap.fits(cap.aer_peak_bytes(n, 'statevector', precision, 'end')):
            return 'lazy'
        return 'none'

    def _defer_state_extraction(self, qc_sv: QuantumCircuit, precision: str) -> None:
        """Leave a source that computes the measure-free circuit's state on
        first read of last_sv (one noisy trajectory when noise is active)."""
        seed = self._seed
        self._defer_state(lambda: self._extract_state_now(qc_sv, precision, seed))

    def _extract_state_now(self, qc_sv: QuantumCircuit, precision: str, seed: int | None = None) -> np.ndarray | None:
        """Simulate the measure-free circuit and return its final state, or
        None (with a note) when it cannot fit in available memory."""
        from qubasic_core import simtools as cap
        n = qc_sv.num_qubits
        peak = cap.aer_peak_bytes(n, 'statevector', precision, 'end')
        if not cap.fits(peak):
            hint = " (PRECISION SINGLE halves it)" if precision == 'double' else ""
            self.io.writeln(f"  (no statevector: {n} qubits needs ~{cap.fmt_gb(peak)}, "
                            f"{cap.fmt_gb(cap.available_bytes())} available{hint})")
            return None
        if peak is not None and peak > 1e9:
            self.io.writeln(f"  (computing the {n}-qubit state, ~{cap.fmt_gb(peak)})")
        try:
            q2 = qc_sv.copy()
            q2.save_statevector(label='qb_state')
            backend = self._make_backend('statevector', include_noise=True, precision=precision)
            kw: dict = {'shots': 1}
            if seed is not None:
                kw['seed_simulator'] = seed
            res = backend.run(self._compile(q2, backend), **kw).result()
            return np.asarray(res.data()['qb_state'].data)
        except Exception as e:
            self.io.writeln(f"  (statevector unavailable: {e})")
            return None

    def _extract_save_results(self, result: Result) -> None:
        """Extract SAVE_EXPECT/SAVE_PROBS/SAVE_AMPS into BASIC variables."""
        data = result.data()
        for key, val in data.items():
            if key.startswith('exp_'):
                self.variables[key[4:]] = _expectation(val)
            elif key.startswith('prob_'):
                var = key[5:]
                self.variables[var] = val
                if isinstance(val, np.ndarray):
                    self.arrays[var] = val.tolist()
            elif key.startswith('amp_'):
                var = key[4:]
                if isinstance(val, np.ndarray):
                    self.arrays[var] = [complex(v) for v in val]
                self.variables[var] = val

    def _density_from_qc(self, qc_sv: QuantumCircuit) -> np.ndarray | None:
        """The density matrix a measure-free circuit leaves, on the device
        model a run of it takes. Computed when a command first reads it."""
        q2 = _without_saves(qc_sv)
        q2.save_density_matrix(list(range(q2.num_qubits)), label='rho')
        backend = self._make_backend('density_matrix', include_noise=True)
        kw = {} if self._seed is None else {'seed_simulator': self._seed}
        try:
            return np.asarray(backend.run(self._compile(q2, backend, route=True), **kw).result().data(0)['rho'])
        except Exception:
            return None

    def _finalize_run(self, qc: QuantumCircuit, method: str, t0: float, precision: str | None = None) -> None:
        """Update status, manifest, metrics after a successful run."""
        dt = time.time() - t0
        depth = qc.depth()
        n_gates = qc.size()
        self._update_status(gate_count=n_gates, circuit_depth=depth,
                           run_time_ms=dt * 1000)
        self.variables['_DEPTH'] = depth
        self.variables['_GATES'] = n_gates
        self.variables['_TIME'] = dt
        self._run_manifest = {
            'program': dict(self.program),
            'num_qubits': self.num_qubits,
            'shots': self.shots,
            'method': method,
            'precision': precision or self.sim_precision,
            'device': self.sim_device,
            'seed': self._seed,
            'noise_depol_p': self.noise.depol_p,
            'depth': depth,
            'gates': n_gates,
            'time_s': dt,
        }

    def _run_no_measure(self, qc: QuantumCircuit, qc_sv: QuantumCircuit, t0: float, precision: str | None = None) -> None:
        """Execute the no-MEASURE path: one measure-free statevector run that
        keeps the final state (1.04x the state; Aer hands the buffer over), or
        the lazily solved density matrix for a SET_DENSITY state."""
        from qubasic_core import simtools as cap
        prec = precision or self.sim_precision
        n = self.num_qubits
        peak = cap.aer_peak_bytes(n, 'statevector', prec, 'end')
        fits = cap.fits(peak)
        self._one_shot = self._ensemble(qc_sv, prec) is not None
        if self._mixes(qc_sv):
            # A mixed state has no statevector: its density matrix is solved
            # on demand from the measure-free circuit, and the SAVE_* values
            # come from the ensemble.
            self.last_sv = None
            self._last_density = None
            self._last_density_qc = qc_sv
            ensemble = self._ensemble_saves(qc_sv, prec)
            if ensemble is not None:
                self._extract_save_results(ensemble)
        elif not qc_sv.data:
            # Nothing to simulate (size() would also skip SET_STATE and SAVE_*
            # directives): the state is |0...0>, built when first read.
            dtype = np.complex64 if prec == 'single' else np.complex128

            def _zero_state(_n: int = n, _dtype: Any = dtype) -> np.ndarray:
                sv = np.zeros(1 << _n, dtype=_dtype)
                sv[0] = 1.0
                return sv
            self._defer_state(_zero_state)
        elif not fits:
            self.last_sv = None
        else:
            try:
                q2 = qc_sv.copy()
                q2.save_statevector(label='qb_state')
                sv_backend = self._make_backend('statevector', include_noise=True, precision=prec)
                kw: dict = {'shots': 1}
                if self._seed is not None:
                    kw['seed_simulator'] = self._seed
                sv_result = sv_backend.run(self._compile(q2, sv_backend), **kw).result()
                self.last_sv = np.asarray(sv_result.data()['qb_state'].data)
                ensemble = self._ensemble_saves(qc_sv, prec)
                self._extract_save_results(ensemble if ensemble is not None else sv_result)
            except (RuntimeError, ValueError, TypeError, KeyError):
                self.last_sv = None
        self.last_counts = None
        self._finalize_run(qc, 'statevector', t0, prec)
        depth = qc.depth()
        n_gates = qc.size()
        if not qc.data:
            return      # a classical program: its own output is the result
        dt = time.time() - t0
        tag = ", precision=single" if prec == 'single' else ""
        self.io.writeln(f"\nRAN {len(self.program)} lines, {n} qubits "
                        f"in {dt:.2f}s  [depth={depth}, gates={n_gates}{tag}]")
        state = self._active_state if n <= 8 and self._last_density_qc is not None else None
        if self._last_density_qc is not None and (state is None or is_mixed(state)):
            self.io.writeln("(no MEASURE; the state is mixed — use DENSITY, PROBS, or BLOCH to inspect)")
        elif not fits:
            hint = "; PRECISION SINGLE halves it" if prec == 'double' else ""
            self.io.writeln(f"(no MEASURE; a {n}-qubit statevector needs ~{cap.fmt_gb(peak)}, "
                            f"{cap.fmt_gb(cap.available_bytes())} available{hint})")
        else:
            self.io.writeln("(no MEASURE — use STATE, PROBS, or BLOCH to inspect)")

    def _ensemble(self, qc: QuantumCircuit, precision: str) -> tuple[str, int] | None:
        """How to average a circuit over what differs from shot to shot, as
        (method, shots): exactly, on the density matrix, for noise, defects,
        channels and RESET where it fits, else over SHOTS trajectories, as
        mid-circuit measurements need. None when every shot ends in one pure
        state."""
        from qubasic_core import simtools as cap
        names = {inst.operation.name for inst in qc.data}
        if names & _OUTCOMES:
            return 'statevector', self.shots
        defects = self._defects_idle(qc)
        if not (self._noisy_gates() or defects or _has_channel(qc) or names & {'reset', 'set_density_matrix'}):
            return None
        n = qc.num_qubits + (len(self.noise.defects) if defects else 0)
        if 'set_density_matrix' in names or cap.fits(cap.aer_peak_bytes(n, 'density_matrix', precision)):
            return 'density_matrix', 1
        return 'statevector', self.shots

    def _ensemble_saves(self, qc: QuantumCircuit, precision: str) -> Result | None:
        """The SAVE_* values of a measure-free circuit over the ensemble
        (_ensemble) rather than one trajectory. None when the run is pure,
        saves nothing, or the ensemble run fails."""
        if not any(inst.operation.name.startswith('save_') for inst in qc.data):
            return None
        how = self._ensemble(qc, precision)
        if how is None:
            return None
        method, shots = how
        backend = self._make_backend(method, include_noise=True, precision=precision)
        kw: dict = {'shots': shots}
        if self._seed is not None:
            kw['seed_simulator'] = self._seed
        try:
            return backend.run(self._compile(qc, backend, route=True), **kw).result()
        except Exception:
            return None

    def _estimate(self, qc: QuantumCircuit, op: Any, *, noise: bool = True, scale: int = 1) -> float:
        """<op> at the end of a circuit without a final measurement, as
        SAVE_EXPECT there would record it: over the ensemble under noise, on
        the device model. `scale` folds the routed circuit's gates (ZNE), and
        `noise` False leaves the noise and the defects out."""
        precision = self.sim_precision
        method, shots = (self._ensemble(qc, precision) if noise else None) or ('statevector', 1)
        backend = self._make_backend(method, include_noise=noise, precision=precision)
        routed = self._portable_prep(_without_saves(qc), backend, True)
        if noise:
            routed = self._mark_defects(routed)
        tail = list(range(qc.num_qubits))
        if scale == 1:
            routed.save_expectation_value(op, tail, label='exp')
            run = self._transpile_routed(routed, backend)
        else:                                      # fold what the device runs, not what was written
            run = self._transpile_routed(routed, backend)
            where = run.layout.final_index_layout() if run.layout is not None else tail
            run = fold_circuit(run, scale)
            run.save_expectation_value(op, where, label='exp')
        run = self._ready([run], backend, noise)[0]
        kw: dict = {'shots': shots}
        if self._seed is not None:
            kw['seed_simulator'] = self._seed
        return _expectation(backend.run(run, **kw).result().data(0)['exp'])

    def _add_final_measurement(self, qc: QuantumCircuit) -> None:
        """Append the program's final measurement: its MEASURE subset into a
        'sub' register, or every qubit into 'meas'. A qubit measured for the
        last time inside the circuit (_mid_bits) keeps that outcome."""
        subset = self._measure_subset
        if not subset and not self._mid_bits:
            qc.measure_all()
            return
        from qiskit.circuit import ClassicalRegister
        qubits = subset or range(qc.num_qubits)
        cr = ClassicalRegister(len(qubits), 'sub' if subset else 'meas')
        qc.add_register(cr)
        mid = next((r for r in qc.cregs if r.name == 'mid'), None)
        for i, q in enumerate(qubits):
            if mid is None or q not in self._mid_bits:
                qc.measure(q, cr[i])
                continue
            bit = mid[self._mid_bits[q]]
            at = max(k for k, inst in enumerate(qc.data) if inst.operation.name == 'measure' and inst.clbits[0] == bit)
            qc.data[at] = qc.data[at].replace(clbits=(cr[i],))

    def _keep_state(self, result: Result, qc_sv: QuantumCircuit, method: str, precision: str, capture: str) -> None:
        """Keep the final state of a measured run: from the run itself when it
        saved one, otherwise as a deferred extraction from the measure-free
        circuit (computed on first use)."""
        self._one_shot = self._ensemble(qc_sv, precision) is not None
        if method in ('unitary', 'superop'):
            self.last_sv = None
            return
        if self._mixes(qc_sv):
            # Mixed state: its density matrix is solved on demand.
            self.last_sv = None
            self._last_density = None
            self._last_density_qc = qc_sv
            return
        if capture == 'mid':
            try:
                data = result.data()
                if 'qb_state' in data:
                    self.last_sv = np.asarray(data['qb_state'].data)
                    return
            except Exception:
                pass
        self._defer_state_extraction(qc_sv, precision)

    def _run_with_fallback(self, qc: QuantumCircuit, backend_opts: dict, method: str,
                           capture: str = 'none') -> 'Any':
        """Run the circuit with shots, handling GPU and stabilizer fallbacks."""
        # The built circuit itself is the key: every input that shapes it
        # (program text, DEF/UNITARY/HAMILTONIAN/CHANNEL definitions, variable
        # and array values, SET_STATE, POKE state prep) lands in its
        # instructions, so a fingerprint of the instructions cannot go stale.
        _dev_key = (
            tuple(map(tuple, self._coupling_map)) if self._coupling_map else None,
            tuple(self._basis_gates) if self._basis_gates else None,
            tuple(self._layout) if self._layout else None,
            id(self._device_target) if self._device_target is not None else None,
        )
        cache_key = (
            _circuit_fingerprint(qc),
            method, self.sim_device,
            backend_opts.get('precision', 'double'), capture,
            self.noise.key(), _dev_key,
            tuple(sorted(self.aer.options().items())),
        )
        if self._circuit_cache_key == cache_key and self._circuit_cache is not None:
            run_t, backend, self._last_transpiled = self._circuit_cache
        else:
            backend = AerSimulator(**backend_opts)
            run_t = self._compile(qc, backend, route=True)
            self._circuit_cache_key = cache_key
            self._circuit_cache = (run_t, backend, self._last_transpiled)
        size = (len(run_t.data) << min(run_t.num_qubits, 60)) * (self.shots if self._last_mixes_shots(run_t) else 1)
        if size > 5e9 and method in ('automatic', 'statevector', 'density_matrix') and self._on_terminal():
            self.io.writeln(f"  (a long simulation: {run_t.num_qubits} qubits, {len(run_t.data)} operations; "
                            "Ctrl-C acts once the simulator is done)")
        try:
            return backend.run(run_t, **self._run_kwargs()).result()
        except KeyboardInterrupt:
            self.io.writeln("\n?INTERRUPTED")
            raise
        except Exception as _sim_err:
            _err_msg = str(_sim_err).lower()
            if 'gpu' in _err_msg and 'not supported' in _err_msg:
                self.io.writeln("?GPU EXECUTION FAILED — falling back to CPU")
                self.sim_device = 'CPU'
                self._circuit_cache_key = None
                self._circuit_cache = None
                backend_opts.pop('device', None)
                backend = AerSimulator(**backend_opts)
                return backend.run(self._compile(qc, backend, route=True), **self._run_kwargs()).result()
            elif 'stabilizer' in _err_msg or 'invalid parameters' in _err_msg:
                self._circuit_cache_key = None
                self._circuit_cache = None
                sv_opts = {k: v for k, v in backend_opts.items() if k != 'method'}
                sv_opts['method'] = 'statevector'
                self.io.writeln("  (stabilizer failed — falling back to statevector)")
                backend = AerSimulator(**sv_opts)
                return backend.run(self._compile(qc, backend, route=True), **self._run_kwargs()).result()
            raise

    def _last_mixes_shots(self, qc: QuantumCircuit) -> bool:
        """Whether the simulator goes through qc once for each shot."""
        seen = False
        for inst in qc.data:
            seen = seen or inst.operation.name in _OUTCOMES
            if seen and inst.operation.name not in ('measure', 'barrier'):
                return True
        return self._noisy_gates()

    def _start_run(self) -> tuple[float, list[int]] | None:
        """Open a RUN of the stored program: (start time, sorted line
        numbers) once the method can run it and the program compiles (block
        structure and GOTO/GOSUB targets checked up front), or None after
        saying why it cannot run."""
        if not self.program:
            self.io.writeln("NOTHING TO RUN")
            return None
        _unsupported_gpu = {'stabilizer', 'extended_stabilizer', 'unitary', 'superop'}
        if self.sim_device == 'GPU' and self.sim_method in _unsupported_gpu:
            self.io.writeln(f"?METHOD '{self.sim_method}' does not support GPU — "
                           f"use METHOD statevector or density_matrix")
            return None
        t0 = time.time()
        if self.debug.paused is None or not self.debug.resuming:
            self._open_program()
        return t0, sorted(self.program)

    def _open_program(self) -> None:
        """What every RUN starts from, on any engine: the variables and arrays
        as the prompt set them and what the last run recorded (SAVE_EXPECT and
        its relatives), while what the program itself assigned is gone; an
        empty GOSUB stack, READ at the first DATA item, RND at SEED's first
        number when it is set, and the program's procedures."""
        again = self.variables.written is None               # the run now going starts over
        for table, before in zip((self.variables, self.arrays), self._inputs):
            table.assign(table.since(before))
            table.written = None
        self._inputs = snapshot(self.variables), snapshot(self.arrays)
        self._gosub_stack = []
        self._collect_data()
        self._restart_rnd(again)
        self._scan_subs(self._compiled())

    def _close_program(self) -> None:
        """The program has ended: what is assigned from here on, results the
        run records and then what the prompt sets, is there for the next RUN."""
        for table in (self.variables, self.arrays):
            if table.written is None:
                table.written = set()

    def _simulate(self, t0: float, sorted_lines: list[int]) -> RunReport | None:
        """Run the opened program, as one circuit on Aer or live shot by shot,
        printing its output and summary line, and report what is left to show;
        None when the run failed or printed everything itself."""
        # A program that reads measurement results as numbers runs live.
        self._live_needed = False
        again = self.debug.replay                  # CONT by running again, the output so far held back
        if self._needs_live(sorted_lines):
            return self._run_live(t0, sorted_lines, carry=again)

        # Build circuit; its output is held so a build that turns out to need
        # a live run prints nothing twice.
        held = BufferedIO(ShotIO(self.io, again[1], again[0]) if again is not None else self.io)
        real_io, self.io = self.io, held
        try:
            qc, has_measure = self.build_circuit()
        except KeyboardInterrupt:
            self.io = real_io
            held.flush()
            self.io.writeln("\n?INTERRUPTED")
            return None
        except Exception as e:
            if not self._live_needed:
                self.io = real_io
                held.flush()
                self.last_circuit = None
                # ON ERROR traps errors inside the build loop (ExecutorMixin
                # ._build_lines); an error that reaches here is untrapped.
                self.io.writeln(f"?BUILD ERROR: {explain(e)}")
                return None
        finally:
            self.io = real_io
        if self._live_needed:                      # start over
            held.discard()
            self._open_program()
            return self._run_live(t0, sorted_lines, carry=again or (held.shown, held.answers))
        held.flush()

        qc_sv = qc.copy()
        method, precision = self._select_method(qc_sv)
        if self.sim_method == 'stabilizer' and method != 'stabilizer':
            self.io.writeln("  (METHOD stabilizer runs Clifford circuits only: this one runs on the statevector)")
        try:
            self._check_fits(method, precision)
        except QubasicRangeError as e:
            self.io.writeln(f"?{e.message}")
            return None

        capture = 'none'
        run_qc = qc
        if self.sim_method in ('unitary', 'superop'):
            if any(inst.operation.name == 'measure' or inst.operation.name in _CONTROL_FLOW_OPS for inst in qc.data):
                raise ValueError(f"METHOD {self.sim_method} works out the matrix of a program that measures only at its "
                                 "end, and this one measures earlier; METHOD automatic runs it")
            qc.save_unitary(label='unitary') if self.sim_method == 'unitary' else qc.save_superop(label='superop')
        elif has_measure:
            capture = 'none' if self._mixes(qc_sv) else self._capture_mode(method, precision)
            if capture == 'mid':
                run_qc = qc.copy()
                run_qc.save_statevector(label='qb_state')
                self._add_final_measurement(run_qc)
            self._add_final_measurement(qc)

        self.last_circuit = qc
        self._last_transpiled = None

        # No-MEASURE path
        if not has_measure and self.sim_method not in ('unitary', 'superop'):
            self._run_no_measure(qc, qc_sv, t0, precision)
            return None

        # Run with shots
        backend_opts = self._build_backend_opts(method, precision)
        try:
            result = self._run_with_fallback(run_qc, backend_opts, method, capture)
        except KeyboardInterrupt:
            return None
        except QubasicRangeError as e:
            self.io.writeln(f"?{e.message}")
            return None
        except Exception as e:
            _err = str(e).lower()
            if 'gpu' in _err:
                subsys = 'device/GPU'
            elif 'noise' in _err or 'kraus' in _err:
                subsys = 'noise'
            elif 'stabilizer' in _err:
                subsys = 'backend/stabilizer'
            elif 'mps' in _err or 'matrix_product' in _err:
                subsys = 'backend/MPS'
            else:
                subsys = f'backend/{method}'
            self.io.writeln(f"?RUNTIME ERROR [{subsys}]: {explain(e)}")
            return None

        # Extract results
        if method in ('unitary', 'superop'):
            self.last_counts = None
            data = result.data()
            label = method
            mat = data.get(label)
            if mat is not None:
                mat_np = np.asarray(mat)
                self.variables[label] = mat_np
                dim = mat_np.shape[0]
                self.io.writeln(f"\n  {label.upper()} ({dim}x{dim}):")
                if dim <= 16:
                    for i in range(dim):
                        row = '  '.join(f"{v.real:+.3f}{v.imag:+.3f}j" for v in mat_np[i])
                        self.io.writeln(f"    {row}")
                else:
                    self.io.writeln(f"    (too large — stored in variable '{label}')")
        else:
            try:
                self.last_counts = dict(result.get_counts())
            except Exception:
                self.io.writeln(f"  (method '{method}' produced no counts: running on the statevector)")
                method = 'statevector'
                self._circuit_cache_key = None
                sv_opts = {k: v for k, v in backend_opts.items() if k != 'method'}
                sv_opts['method'] = 'statevector'
                sv_backend = AerSimulator(**sv_opts)
                result = sv_backend.run(self._compile(qc, sv_backend, route=True), **self._run_kwargs()).result()
                self.last_counts = dict(result.get_counts())
            # Dynamic-circuit runs carry extra mid-circuit MEAS registers, so
            # get_counts returns space-separated per-register keys. The final
            # MEASURE register is added last (leftmost token); keep only it so
            # the reported histogram is the actual end-of-circuit outcome.
            if (self._bit_targets or self._mid_bits or 'mid' in {r.name for r in run_qc.cregs}) and self.last_counts:
                if self._bit_targets:
                    self._keep_bits(run_qc, self.last_counts)
                collapsed: dict[str, int] = {}
                for key, cnt in self.last_counts.items():
                    outcome = key.split()[0]
                    collapsed[outcome] = collapsed.get(outcome, 0) + cnt
                self.last_counts = collapsed

        if has_measure and self._last_transpiled is not None:
            self._measured_wires = measured_qubits(self._last_transpiled)
        self._extract_save_results(result)
        self._keep_state(result, qc_sv, method, precision, capture)
        self._finalize_run(qc, method, t0, precision)

        # Display results with execution metadata
        m = self._run_manifest
        assert m is not None     # _finalize_run records it
        _meta_parts = [f"method={m['method']}"]
        if m.get('precision') == 'single':
            _meta_parts.append("precision=single")
        if m['device'] != 'CPU':
            _meta_parts.append(f"device={m['device']}")
        if self.noise.model is not None:
            _noise_tag = f"noise=depol({m['noise_depol_p']})" if m['noise_depol_p'] > 0 else "noise=on"
            _meta_parts.append(_noise_tag)
        if self._defects_idle(qc_sv):
            _meta_parts.append(f"defects={len(self.noise.defects)}")
        _meta = ', '.join(_meta_parts)
        _throughput = f", {m['gates']/m['time_s']:.0f} gates/s" if m['time_s'] > 0.001 and m['gates'] >= 1000 else ""
        _complexity = self._circuit_complexity()
        _cx_str = f", {_complexity}" if _complexity else ""
        self.io.writeln(f"\nRAN {len(self.program)} lines, {self.num_qubits} qubits, "
                        f"{self.shots} shots in {m['time_s']:.2f}s  "
                        f"[depth={m['depth']}, gates={m['gates']}{_throughput}, {_meta}{_cx_str}]")
        qt = getattr(self, '_last_transpiled', None)
        if (self._coupling_map or self._basis_gates or self._device_target is not None) and qt is not None:
            swaps = qt.count_ops().get('swap', 0)
            _basis = f", basis={'+'.join(self._basis_gates)}" if self._basis_gates else ""
            _topo = f", swaps={swaps}" if self._coupling_map else ""
            _where = f", {placed_on(qc_sv, qt)}" if self._device_target is not None and qt.layout is not None else ""
            self.io.writeln(f"  routed onto device: depth={qt.depth()}, gates={qt.size()}{_topo}{_basis}{_where}")
        report = RunReport(logical=bool(self._logical_mode),
                           bell=m['time_s'] > 2.0 and sys.stdout.isatty())
        if method in ('unitary', 'superop'):
            return report                           # the matrix is shown above
        if has_measure and self.last_counts:
            report.counts, report.display = self.last_counts, True
        else:
            report.note = "(no MEASURE \u2014 use STATE or PROBS to inspect)"
        return report

    def _keep_bits(self, qc: QuantumCircuit, counts: dict[str, int]) -> None:
        """Give the variables the circuit measured into the bits one of its
        shots recorded, as a live run leaves its variables."""
        keys = list(counts)
        weights = np.array([counts[k] for k in keys], dtype=float)
        shot = np.random.default_rng(self._seed).choice(len(keys), p=weights / weights.sum())
        fields = dict(zip((creg.name for creg in reversed(qc.cregs)), keys[shot].split()))
        targets = self._bit_targets
        self._forget_bits()
        written = self.variables.written, self.arrays.written
        self.variables.written = self.arrays.written = None      # the program's own, not for the next run
        for target, creg in targets:
            self._write_lvalue(target, Bit(int(fields[creg.name])))
        self.variables.written, self.arrays.written = written

    def result(self) -> dict:
        """Structured result of the last run, for headless/agent/JSON callers.

        JSON-serializable: counts, qubit/shot config, user variables, the
        statevector (when small enough), and key run-manifest fields.
        """
        _big = getattr(self, '_endian_big', False)
        _counts = self.last_counts or {}
        if _big and _counts:
            _counts = {k[::-1]: v for k, v in _counts.items()}
        out: dict = {
            'counts': _counts,
            'num_qubits': self.num_qubits,
            # Bitstring keys follow the active OPTION ENDIAN convention; the
            # bit_order field is the self-describing record of which one.
            'shots': self.shots,
            'bit_order': ('big-endian (qubit 0 = leftmost bit)' if _big
                          else 'little-endian (qubit 0 = rightmost bit)'),
        }
        uvars = {k: v for k, v in self.variables.items()
                 if not k.startswith('_') and isinstance(v, (int, float, str, bool))}
        if uvars:
            out['variables'] = uvars
        # Only small states go into JSON; reading a deferred state that would
        # be dropped anyway would cost a simulation for nothing.
        sv = self.last_sv if self.num_qubits <= 8 else None
        if sv is not None:
            svf = np.ascontiguousarray(sv).ravel()
            if svf.size <= 256:  # keep JSON output bounded
                out['statevector'] = [[float(a.real), float(a.imag)] for a in svf]
        manifest = getattr(self, '_run_manifest', None)
        if manifest:
            out['method'] = manifest.get('method')
            if manifest.get('engine'):
                out['engine'] = manifest['engine']
            out['depth'] = manifest.get('depth')
            out['gates'] = manifest.get('gates')
        return out

    def cmd_sample(self, rest: str = '') -> None:
        """SAMPLE [shots] — sample the program through Aer's SamplerV2 primitive:
        the program's MEASURE subset (or every qubit), under every setting RUN
        applies. A program RUN does not run as one circuit is sampled by RUN's
        own engine."""
        if not self.program:
            self.io.writeln("NOTHING TO SAMPLE")
            return
        shots = int(rest.strip()) if rest.strip() else self.shots
        try:
            encoded = bool(self._logical_mode and self._logical_mode.get('encoded'))
            if self.locc_mode or encoded or self._needs_live(sorted(self.program)):
                counts = self._counts_of_run(shots)
            else:
                qc, _ = self.build_circuit()
                method, precision = self._select_method(qc)
                self._add_final_measurement(qc)
                opts = self._aer_options(method, include_noise=True, precision=precision)
                backend = AerSimulator(**opts)
                qc_t = self._compile(qc, backend, route=True)
                opts.update({name: getattr(backend.options, name) for name in _SET_BY_COMPILING})
                from qiskit_aer.primitives import SamplerV2
                sampler = SamplerV2(default_shots=shots, seed=self._seed,
                                    options={'backend_options': opts})
                pub_result = sampler.run([qc_t]).result()[0]
                register = 'sub' if self._measure_subset else 'meas'
                counts = dict(getattr(pub_result.data, register).get_counts())
            self.last_counts = counts
            self.io.writeln(f"SAMPLED {shots} shots ({len(counts)} unique outcomes)")
            if counts:
                self.print_histogram(counts)
        except Exception as e:
            self.io.writeln(f"?SAMPLE ERROR: {explain(e)}")

    def _counts_of_run(self, shots: int | None = None) -> dict[str, int]:
        """The histogram of a RUN whose output is discarded; what stopped it
        is raised."""
        kept = self.shots
        self.shots = kept if shots is None else shots
        self.last_counts = None
        try:
            with self._silenced() as quiet:
                self.cmd_run()
        finally:
            self.shots = kept
        if not self.last_counts:
            raise ValueError(quiet.error or "the program has no MEASURE")
        return dict(self.last_counts)

    def cmd_estimate(self, rest: str) -> None:
        """ESTIMATE <pauli | HAMILTONIAN> [qubits] — the observable's expectation value at the end of the program, exact, over the noise's ensemble when noise is active."""
        words = rest.strip().split(None, 1)
        if not words:
            self.io.writeln("?USAGE: ESTIMATE <Z|ZZ|XY|HAMILTONIAN> [qubits]")
            return
        name, listed = words[0].upper(), words[1] if len(words) > 1 else ''
        try:
            op = self._saved_observable(name, listed, self.variables)
            qc, _ = self._program_circuit()
            val = self._estimate(qc, op)
            if name in self._hamiltonians and not listed:
                self.io.writeln(f"  <{name}> = {val:.6f}")
                return
            qubits = self._qubit_list(listed) if listed else list(range(len(name)))
            self.io.writeln(f"  <{name}> on qubits {qubits} = {val:.6f}")
        except Exception as e:
            self.io.writeln(f"?ESTIMATE ERROR: {explain(e)}")

    def cmd_step(self) -> None:
        """STEP — step through the program a line at a time, showing the state after each.

        It runs as one live shot: MEAS collapses the state and IF, PRINT and
        LET see the outcome."""
        if not self.program:
            self.io.writeln("NOTHING TO STEP")
            return

        from qubasic_core import simtools as cap
        from qubasic_core.engine import ExecContext
        peak = cap.numpy_peak_bytes(self.num_qubits, self.sim_precision)
        if not cap.fits(peak):
            self.io.writeln(f"?STEP: a {self.num_qubits}-qubit state needs ~{cap.fmt_gb(peak)}, "
                            f"{cap.fmt_gb(cap.available_bytes())} available")
            return
        prog = self._compiled()
        self._open_program()
        if self._seed is not None:
            np.random.seed(self._seed)
        state = LiveState(self.num_qubits, self.sim_precision, self._live_noise(), self.noise.defects)
        self._prepare_run(state.qc)
        ctx = ExecContext(
            sorted_lines=prog, ip=0,
            run_vars=Scope(self.variables),
            max_iterations=self._loop_limit(), qc=state.qc,
            backend=LiveBackend(state, self._custom_gates),
        )
        self._live = state
        prev_strict, self._strict_names = self._strict_names, False
        try:
            self._step_lines(ctx, state)
        finally:
            self._live = None
            self._strict_names = prev_strict
            self._step_auto = False
            self._leave_procedures()
            self._close_program()

    def _step_lines(self, ctx: ExecContext, state: LiveState) -> None:
        prog = sorted_lines = ctx.sorted_lines

        self.io.writeln(f"STEP MODE \u2014 {len(self.program)} lines, {self.num_qubits} qubits")
        self.io.writeln("Press ENTER to advance, A for auto-play, Q to quit\n")

        while ctx.ip < len(sorted_lines):
            ctx.iteration_count += 1
            if ctx.iteration_count > ctx.max_iterations:
                raise RuntimeError(f"LOOP LIMIT ({ctx.max_iterations}) — possible infinite loop")
            line_num = prog.lines[ctx.ip]
            stmt = prog.texts[ctx.ip]
            parsed = prog.stmts[ctx.ip]

            # Display current statement
            self.io.writeln(f">> {line_num:5d}  {stmt}")

            # Execute it, then show the state it leaves.
            try:
                if isinstance(parsed, MeasureStmt):
                    result = self._measure_statement(parsed, ctx)
                else:
                    result = self._exec_line(stmt, parsed=parsed, ctx=ctx)
                sv = state.sv
            except ProgramEnd:
                break
            except Exception as e:
                handler = self._handle_error(e, line_num, prog, ctx.ip)
                if handler is None:
                    self.io.writeln(f"?LINE {line_num}: {explain(e)}")
                    return
                ctx.ip = handler
                continue
            self.last_sv = sv
            self._checkpoint_sv(line_num)
            self._print_sv_compact(sv)

            # Wait for input (or auto-advance)
            if not getattr(self, '_step_auto', False):
                try:
                    user = self.io.read_line("   [ENTER/A/Q] ").strip().upper()
                    if user == 'Q':
                        self.io.writeln("STOPPED")
                        return
                    if user == 'A' or user.startswith('A'):
                        self._step_auto = True
                        delay = 0.5
                        if len(user) > 1:
                            try:
                                delay = float(user[1:]) / 1000
                            except ValueError:
                                pass
                        self._step_delay = delay
                except (KeyboardInterrupt, EOFError):
                    self.io.writeln("\nSTOPPED")
                    return
            if getattr(self, '_step_auto', False):
                import time as _time
                _time.sleep(getattr(self, '_step_delay', 0.5))

            if result is ExecResult.END:
                break
            self._advance(ctx, result)

        self.io.writeln("DONE")

    def _noisy_gates(self) -> bool:
        """Whether the active noise acts on gates (a readout error leaves the
        state alone)."""
        model = self.noise.model
        return bool(self.noise.per_qubit) or isinstance(model, DeviceNoise) or model is not None and bool(
            getattr(model, '_default_quantum_errors', True) or getattr(model, '_local_quantum_errors', True)
            or getattr(model, '_custom_noise_passes', ()))

    def _mixes(self, qc: QuantumCircuit) -> bool:
        """Whether the state a circuit leaves is kept as a density matrix:
        noise, a channel, a defect or RESET made it mixed. After MEAS it is
        one shot's state, as a live run's is, and so is one too wide for its
        density matrix."""
        from qubasic_core import simtools as cap
        names = {inst.operation.name for inst in qc.data}
        if 'set_density_matrix' in names:
            return True
        n = qc.num_qubits
        if names & _OUTCOMES or n > MAX_DENSITY_QUBITS or not cap.fits(
                cap.aer_peak_bytes(n, 'density_matrix', self.sim_precision)):
            return False
        return bool(names - {'barrier'}) and (self._noisy_gates() or _has_channel(qc) or 'reset' in names
                                              or self._defects_idle(qc))

    def _is_clifford(self, qc: 'QuantumCircuit') -> bool:
        """Check if circuit contains only Clifford gates.

        Custom/unitary gates are conservatively treated as non-Clifford.
        Verifying that an arbitrary unitary normalizes the Pauli group is
        expensive, and the consequence of a false positive (stabilizer sim
        producing wrong results) is worse than a false negative (falling
        back to statevector sim, which always works).
        """
        clifford_gates = {'h', 'x', 'y', 'z', 's', 'sdg', 'cx', 'cz', 'cy', 'ecr',
                          'swap', 'id', 'sx', 'sxdg', 'barrier', 'delay', 'measure', 'reset'}
        for inst in qc.data:
            name = inst.operation.name.lower()
            if name == 'rz':
                try:
                    turns = float(inst.operation.params[0]) / (np.pi / 2)
                except (TypeError, ValueError):
                    return False          # an unbound parameter
                if abs(turns - round(turns)) > 1e-9:
                    return False
                continue
            if name == 'unitary':
                return False  # custom gates: conservatively non-Clifford
            if name not in clifford_gates:
                return False
        return True

    def cmd_rewind(self, rest: str = '') -> None:
        """REWIND [N] — go back N steps in the statevector history."""
        if not self.debug.checkpoints:
            self.io.writeln("?NO CHECKPOINTS — use STEP mode to build history")
            return
        n = int(rest.strip()) if rest.strip() else 1
        new_pos = max(0, self.debug.position - n)
        self.debug.position = new_pos
        line_num, sv = self.debug.checkpoints[new_pos]
        self.last_sv = sv.copy()
        self.io.writeln(f"REWIND to step {new_pos} (line {line_num})")
        self._print_sv_compact(sv)

    def cmd_forward(self, rest: str = '') -> None:
        """FORWARD [N] — go forward N steps in the statevector history."""
        if not self.debug.checkpoints:
            self.io.writeln("?NO CHECKPOINTS")
            return
        n = int(rest.strip()) if rest.strip() else 1
        new_pos = min(len(self.debug.checkpoints) - 1, self.debug.position + n)
        self.debug.position = new_pos
        line_num, sv = self.debug.checkpoints[new_pos]
        self.last_sv = sv.copy()
        self.io.writeln(f"FORWARD to step {new_pos} (line {line_num})")
        self._print_sv_compact(sv)


# ---------------------------------------------------------------------------
# QUBASIC live execution: programs that read measurement results as numbers.
#
# A program whose classical code reads a mid-circuit measurement bit (PRINT m,
# LET y = m + 1, a GOTO or loop chosen by it) cannot be one Qiskit circuit,
# because the value differs from shot to shot. Such a program runs live: each
# shot executes the program from the top on a numpy statevector, MEAS
# collapses the state and returns its outcome, and IF, PRINT and LET see real
# bits. Gates the executor appends to the shot's circuit are applied to the
# state when a measurement or a state read needs them. An active noise model
# runs as quantum trajectories (gate errors as Kraus jumps, readout error as
# classical flips).
#
# Under METHOD stabilizer, or under METHOD automatic when the statevector does
# not fit in memory, each shot holds a stabilizer tableau instead, which costs
# O(n^2) bits at any width: Clifford gates and Pauli noise channels run on it,
# SAVE_EXPECT and SAVE_PROBS read it exactly, and any other operation stops
# the run with the reason the run holds a tableau.
#
# Only the first shot prints. Later shots replay the first shot's INPUT
# answers and skip file output, so a run reads as one execution of the
# program followed by the histogram over every shot.
# ---------------------------------------------------------------------------

# ── IO wrappers ─────────────────────────────────────────────────────────

class ShotIO:
    """IO for shot-by-shot execution. The first shot writes through and
    records every line read; after start_replay() output is dropped and the
    recorded lines are returned in order. `answers` and `skip` carry what an
    abandoned circuit build already read and showed."""

    def __init__(self, io: Any, answers: list[str] | None = None, skip: int = 0) -> None:
        self._io = io
        self.answers: list[str] = list(answers or [])
        self._pos = 0
        self._skip = skip
        self.emitted = 0                      # characters the first shot has printed, shown or skipped
        self.replay = False

    def start_replay(self) -> None:
        self.replay = True
        self._pos = 0

    def _emit(self, text: str, newline: bool) -> None:
        if self.replay:
            return
        self.emitted += len(text) + newline
        if self._skip:
            full = text + ('\n' if newline else '')
            if len(full) <= self._skip:
                self._skip -= len(full)
                return
            text, newline = full[self._skip:], False
            self._skip = 0
        if newline:
            self._io.writeln(text)
        else:
            self._io.write(text)

    def write(self, text: str) -> None:
        self._emit(text, False)

    def writeln(self, text: str) -> None:
        self._emit(text, True)

    def read_line(self, prompt: str) -> str:
        if self._pos < len(self.answers):
            self._pos += 1
            return self.answers[self._pos - 1]
        if self.replay:
            raise EOFError
        answer = self._io.read_line(prompt)
        self.record(answer)
        return answer

    def record(self, answer: str) -> None:
        """Record input read past this IO (a keypress from GET)."""
        self.answers.append(answer)
        self._pos += 1


class BufferedIO:
    """Holds a circuit build's output until the build finishes, so a build
    abandoned for a live run prints nothing twice. Reading input shows what
    is held first; `shown` and `answers` record what reached the user."""

    def __init__(self, io: Any) -> None:
        self._io = io
        self._held: list[tuple[str, bool]] = []
        self.shown = 0
        self.answers: list[str] = []

    def write(self, text: str) -> None:
        self._held.append((text, False))

    def writeln(self, text: str) -> None:
        self._held.append((text, True))

    @property
    def emitted(self) -> int:
        """Characters printed so far, held ones included."""
        return self.shown + sum(len(text) + newline for text, newline in self._held)

    def flush(self) -> None:
        for text, newline in self._held:
            if newline:
                self._io.writeln(text)
            else:
                self._io.write(text)
            self.shown += len(text) + newline
        self._held.clear()

    def discard(self) -> None:
        self._held.clear()

    def read_line(self, prompt: str) -> str:
        self.flush()
        answer = self._io.read_line(prompt)
        self.answers.append(answer)
        return answer

    def record(self, answer: str) -> None:
        self.flush()
        self.answers.append(answer)


# ── Noise as trajectories ───────────────────────────────────────────────

def _effects(ops: Sequence[np.ndarray]) -> np.ndarray:
    """K^dagger K of each Kraus operator as the row whose product with a
    flattened density matrix is the operator's probability."""
    return np.array([(k.conj().T @ k).T.ravel() for k in ops])


class _Channel:
    """A quantum channel ready for trajectory sampling. A mixed-unitary
    channel (Pauli, depolarizing) draws its branch with fixed probabilities;
    a general one weighs each Kraus operator by its probability on the
    current state. Operators are Qiskit-ordered over the channel's qubits."""

    def __init__(self, error: Any) -> None:
        from qiskit.quantum_info import Kraus
        ops = [np.asarray(k, dtype=complex) for k in Kraus(error).data]
        self.paulis = pauli_mixture(ops)          # what a stabilizer tableau samples
        self.n = int(round(np.log2(ops[0].shape[0])))
        d = ops[0].shape[0]
        eye = np.eye(d)
        weights, unitaries = [], []
        mixed = True
        for k in ops:
            g = k.conj().T @ k
            c = float(g[0, 0].real)
            if c < 1e-15:
                continue
            if not np.allclose(g, c * eye, atol=1e-10):
                mixed = False
                break
            weights.append(c)
            unitaries.append(k / np.sqrt(c))
        self.mixed = mixed
        if mixed:
            w = np.array(weights) / sum(weights)
            self.cum = np.cumsum(w).tolist()
            self.ops = unitaries
            self.trivial = [bool(np.allclose(u, u[0, 0] * eye)) for u in unitaries]
        else:
            self.ops = ops
            self.effects = _effects(ops)


class LiveNoise:
    """An Aer noise model as trajectory channels: per instruction name and
    qubits (qubit-specific errors override all-qubit ones, as in Aer), plus
    single-qubit readout errors and, under a device model, thermal
    relaxation over a DELAY. `layout` maps a program qubit to the device
    qubit whose errors it takes (LAYOUT); `idle` holds each device qubit's
    T1 and T2 in microseconds; `target` is DEVICE IBM's, whose own gates
    carry the errors (native)."""

    def __init__(self, model: Any, layout: Sequence[int] | None = None,
                 idle: tuple[tuple[float, ...], tuple[float, ...]] | None = None, target: Any = None) -> None:
        self._default = getattr(model, '_default_quantum_errors', {})
        self._local = getattr(model, '_local_quantum_errors', {})
        self._channels: dict[int, _Channel] = {}              # by error, made when first needed
        # The device's own gates, each with the qubits it can act on.
        self._own = {} if target is None else {g: set(target[g] or ()) for g in target.operation_names}
        self._compiled: dict[tuple, list[tuple[str, np.ndarray, list[int]]]] = {}
        self.uncoupled: set[tuple[int, int]] = set()          # device pairs a gate needed and has no coupler for
        self._ro_default = self._readout(getattr(model, '_default_readout_error', None))
        self._ro_local = {tuple(q): self._readout(e) for q, e in
                          getattr(model, '_local_readout_errors', {}).items()}
        self._layout = list(layout) if layout else None
        self._idle = idle
        self._idle_channels: dict[tuple[int, float], _Channel | None] = {}

    def _device(self, qubits: Sequence[int]) -> list[int]:
        return [self._layout[q] for q in qubits] if self._layout else list(qubits)

    def relaxes(self, qubit: int) -> bool:
        """Whether a DELAY relaxes this qubit."""
        return self._idle is not None and self._device([qubit])[0] < len(self._idle[0])

    def idle_channel(self, qubit: int, us: float) -> _Channel | None:
        """Thermal relaxation over `us` microseconds of idling, or None."""
        if not self.relaxes(qubit) or us <= 0:
            return None
        assert self._idle is not None
        q = self._device([qubit])[0]
        key = (q, us)
        if key not in self._idle_channels:
            from qiskit_aer.noise import thermal_relaxation_error
            t1, t2 = self._idle[0][q], self._idle[1][q]
            if not (np.isfinite(t1) or np.isfinite(t2)):
                self._idle_channels[key] = None
            else:
                t2 = min(t2, 2 * t1)
                self._idle_channels[key] = _Channel(thermal_relaxation_error(t1, t2, us))
        return self._idle_channels[key]

    @staticmethod
    def _readout(err: Any) -> np.ndarray | None:
        if err is None:
            return None
        p = np.asarray(err.probabilities, dtype=float)
        return p if p.shape == (2, 2) else None

    def channel(self, name: str, qubits: list[int]) -> _Channel | None:
        name = noise_name(name, len(qubits))
        error = self._local.get(name, {}).get(tuple(self._device(qubits)), self._default.get(name))
        if error is None:
            return None
        ch = self._channels.get(id(error))
        if ch is None:
            ch = self._channels[id(error)] = _Channel(error)
        return ch if ch.n == len(qubits) else None

    def native(self, name: str, params: tuple, qubits: Sequence[int],
               matrix: np.ndarray | None = None) -> list[tuple[str, np.ndarray, list[int]]] | None:
        """The device's own gates that a gate (or `matrix`) compiles to, as
        (name, matrix, qubits), a two-qubit one in the direction its coupler
        has; None where no IBM device is modelled or the gate is its own."""
        if not self._own or name in self._own:
            return None
        key = (name, params, None if matrix is None else matrix.tobytes())
        if key not in self._compiled:
            from qiskit import QuantumCircuit
            qc = QuantumCircuit(len(qubits))
            if matrix is None:
                getattr(qc, name)(*params, *qc.qubits)
            else:
                qc.unitary(matrix, qc.qubits)
            out = _transpile(qc, basis_gates=[g for g in self._own if g not in _NON_GATES], optimization_level=1)
            self._compiled[key] = [(inst.operation.name, inst.operation.to_matrix(),
                                    [out.find_bit(q).index for q in inst.qubits]) for inst in out.data]
        steps = []
        for gate, m, at in self._compiled[key]:
            on = [qubits[i] for i in at]
            if len(on) == 2:
                a, b = self._device(on)
                if (a, b) not in self._own[gate]:
                    if (b, a) in self._own[gate]:
                        on, m = on[::-1], m[np.ix_((0, 2, 1, 3), (0, 2, 1, 3))]
                    else:
                        self.uncoupled.add((min(a, b), max(a, b)))
            steps.append((gate, m, on))
        return steps

    def readout(self, qubit: int) -> np.ndarray | None:
        return self._ro_local.get((self._device([qubit])[0],), self._ro_default)


# ── The per-shot state ──────────────────────────────────────────────────

_CONTROL_FLOW_OPS = frozenset({'if_else', 'while_loop', 'for_loop', 'switch_case', 'box'})


def _pick(cum: Sequence[float], scale: float) -> int:
    """An index drawn from cumulative weights ending at `scale`, from numpy's
    global generator (so SEED reproduces runs)."""
    return min(bisect_right(cum, np.random.random() * scale), len(cum) - 1)


class _Draw:
    """A point where the shots of a run part: the cumulative weights of the
    outcomes, and what follows each one seen so far."""

    __slots__ = ('cum', 'scale', 'next')

    def __init__(self, cum: Sequence[float], scale: float) -> None:
        self.cum, self.scale = cum, scale
        self.next: dict[int, _Draw | _ShotEnd] = {}


@dataclass(slots=True)
class _ShotEnd:
    """What a shot comes to once its draws are made: its final MEASURE, which
    each shot samples for itself, and what its SAVE_ statements recorded."""

    sample: Callable[[], str] | None
    subset: list[int] | None
    measured: bool
    saves: list[tuple[str, str, Any]]


class _Paths:
    """The draws of the shots run so far, as a tree. A program whose shots
    differ in nothing but their draws runs once for each path through it, and
    a shot that takes a known path only samples its end. A shot that leaves
    the tree runs with its first draws given (`given`) and adds the rest."""

    MAX_DRAWS = 200_000

    def __init__(self, room: float) -> None:
        self.root: _Draw | _ShotEnd | None = None
        self.room = room                              # bytes left for the ends' data
        self.draws = 0
        self.given: list[int] = []
        self.used = 0
        self.at: tuple[_Draw, int] | None = None      # the last draw made and its outcome
        self.growing = True

    def walk(self) -> _ShotEnd | None:
        """Draw a shot as far as its path is known: its end, or None."""
        self.given, self.used, self.at, self.growing = [], 0, None, True
        node = self.root
        while isinstance(node, _Draw):
            i = _pick(node.cum, node.scale)
            self.given.append(i)
            self.at = node, i
            node = node.next.get(i)
        return node

    def draw(self, cum: Sequence[float], scale: float) -> int:
        """The next draw of a running shot."""
        if self.used < len(self.given):
            self.used += 1
            return self.given[self.used - 1]
        i = _pick(cum, scale)
        self.growing = self.growing and self.draws < self.MAX_DRAWS
        if self.growing:
            self.draws += 1
            node = _Draw(cum, scale)
            self._add(node)
            self.at = node, i
        return i

    def end(self, end: _ShotEnd, size: float) -> None:
        """The shot is over: keep its end where there is room for it."""
        if self.growing and size <= self.room:
            self.room -= size
            self._add(end)

    def _add(self, node: _Draw | _ShotEnd) -> None:
        if self.at is None:
            self.root = node
        else:
            self.at[0].next[self.at[1]] = node


def _numeric(params: Sequence[Any]) -> bool:
    try:
        for p in params:
            float(p)
        return True
    except (TypeError, ValueError):
        return False


class _ShotState:
    """What the two live states share: the circuit fragment the executor
    appends to, applied in order by flush(), and the NOISE DEFECT
    fluctuators, whose states each shot draws on first use and carries from
    one DELAY to the next."""

    qc: Any
    noise: LiveNoise | None
    ops: int
    defects: tuple[Defect, ...] = ()
    _defect_on: list[bool] | None = None
    defects_acted = False
    paths: _Paths | None = None
    measured: dict[int, int | None] = {}      # MEASUREd qubits: the outcome once something acts on one again

    def measure(self, qubit: int) -> int:
        """Collapse the qubit; its recorded outcome."""
        raise NotImplementedError

    def mark_measured(self, qubits: Sequence[int]) -> None:
        """MEASURE: each qubit's outcome is the one it has here. It is drawn
        when something next acts on the qubit, or at the end of the shot."""
        self.flush()
        self.measured = {**self.measured, **dict.fromkeys(qubits)}

    def _touch(self, qubits: Sequence[int]) -> None:
        """Something is about to act on these qubits."""
        for q in qubits:
            if self.measured and self.measured.get(q, 0) is None:
                self.measured[q] = 0                   # so that measuring it does not come back here
                self.measured[q] = self.measure(q)

    def _outcomes(self, sample: Callable[[], str], qubits: Sequence[int]) -> Callable[[], str]:
        """`sample` with the outcomes MEASURE has already drawn in their places."""
        known = [(len(qubits) - 1 - i, str(self.measured[q])) for i, q in enumerate(qubits)
                 if self.measured.get(q) is not None]
        if not known:
            return sample

        def with_known() -> str:
            key = list(sample())
            for place, bit in known:
                key[place] = bit
            return ''.join(key)
        return with_known

    def _draw(self, cum: Sequence[float], scale: float = 1.0) -> int:
        """An outcome drawn from cumulative weights ending at `scale`."""
        return _pick(cum, scale) if self.paths is None else self.paths.draw(cum, scale)

    def _recorded(self, qubit: int, bit: int) -> int:
        """A measured bit as the readout reports it."""
        p = self.noise.readout(qubit) if self.noise is not None else None
        return bit if p is None or self._draw((float(p[bit][1 - bit]), 1.0)) else 1 - bit

    def final(self, subset: list[int] | None) -> tuple[Callable[[], str], float]:
        """The final MEASURE over `subset` (or every qubit): what samples it,
        as a bitstring with the last measured qubit leftmost, and the bytes
        that keeps."""
        raise NotImplementedError

    def _flips(self, qubits: list[int]) -> list[Any]:
        """The readout error of each of `qubits` at the final MEASURE, after
        the noise of measuring them."""
        if self.noise is None:
            return []
        for q in qubits:
            self._noise_after('measure', [q])
        flips = [self.noise.readout(q) for q in qubits]
        return flips if any(p is not None for p in flips) else []

    def _noise_after(self, name: str, qubits: list[int]) -> None:
        raise NotImplementedError

    def apply_operation(self, op: Any, qubits: list[int]) -> None:
        raise NotImplementedError

    def apply_matrix(self, matrix: np.ndarray, qubits: list[int], name: str = 'unitary',
                     label: str | None = None) -> None:
        raise NotImplementedError

    def _on_device(self, name: str, params: tuple, qubits: list[int], matrix: np.ndarray | None = None) -> bool:
        """Apply a gate as the gates of the modelled IBM device, each with its
        error; False where there is none or the gate is one of them."""
        steps = self.noise.native(name, params, qubits, matrix) if self.noise is not None else None
        if steps is None:
            return False
        ops = self.ops
        for gate, m, on in steps:
            self.apply_matrix(m, on, gate)
        self.ops = ops + 1
        return True

    def _defect_phase(self, qubit: int, us: float) -> float:
        """The phase the defects on `qubit` give it over `us` microseconds
        of idling: 2 pi kHz times the time each spends excited, switching at
        random from the state it was left in."""
        if not any(d.qubit == qubit for d in self.defects):
            return 0.0
        if self._defect_on is None:
            self._defect_on = [bool(np.random.random() < d.p) for d in self.defects]
        self.defects_acted = True
        phase = 0.0
        for i, d in enumerate(self.defects):
            if d.qubit != qubit:
                continue
            on, now, excited = self._defect_on[i], 0.0, 0.0
            rate_up, rate_down = d.p / d.tau_us, (1 - d.p) / d.tau_us
            while True:
                wait = float(np.random.exponential(1.0 / (rate_down if on else rate_up)))
                if now + wait >= us:
                    excited += (us - now) if on else 0.0
                    break
                excited += wait if on else 0.0
                now += wait
                on = not on
            self._defect_on[i] = on
            phase += 2 * np.pi * d.khz * 1e-3 * excited
        return phase

    def flush(self) -> None:
        """Apply the instructions queued in qc, in order, and clear it."""
        qc = self.qc
        if len(qc.data) == 0:
            return
        index = {bit: i for i, bit in enumerate(qc.qubits)}
        queued = list(qc.data)
        qc.clear()                            # applying one can flush again (_touch)
        for inst in queued:
            self.apply_operation(inst.operation, [index[q] for q in inst.qubits])


class LiveState(_ShotState):
    """The statevector of one live shot plus the circuit fragment the
    executor is appending to. Built-in gates apply at once; everything else
    queues in `qc` until flush(). Qubit q is bit q of the amplitude index."""

    engine = 'statevector'

    def __init__(self, n: int, precision: str = 'double', noise: LiveNoise | None = None,
                 defects: Sequence[Defect] = ()) -> None:
        from qiskit import QuantumCircuit
        self.n = n
        self.dtype = np.complex64 if precision == 'single' else np.complex128
        self._sv: np.ndarray = np.zeros(1 << n, dtype=self.dtype)
        self._sv[0] = 1.0
        self.qc = QuantumCircuit(n)
        self.noise = noise
        self.defects = tuple(defects)
        self.ops = 0

    def reset_state(self, init: Any = None) -> None:
        if init is None:
            self._sv[...] = 0
            self._sv[0] = 1.0
        else:
            np.copyto(self._sv, init)
        self.qc.clear()
        self._defect_on = None
        self.measured = {}

    def idle(self, qubit: int, us: float) -> None:
        """A DELAY: the qubit relaxes under a device model and takes the
        phase of each defect on it."""
        self._touch([qubit])
        if self.noise is not None:
            ch = self.noise.idle_channel(qubit, us)
            if ch is not None:
                self._apply_channel(ch, [qubit])
        phase = self._defect_phase(qubit, us)
        if phase:
            _apply_gate_inplace(self._sv, np.diag([1.0, np.exp(1j * phase)]), [qubit], self.n)

    def snapshot(self) -> np.ndarray:
        return self.sv.copy()

    @property
    def sv(self) -> np.ndarray:
        self.flush()
        return self._sv

    # Reading the state (SAVE_EXPECT, SAVE_PROBS, SAVE_AMPS)

    def expectation(self, op: Any) -> float:
        from qiskit.quantum_info import Statevector
        return float(np.real(Statevector(self.sv).expectation_value(op)))

    def probabilities(self, qubits: list[int]) -> np.ndarray:
        from qiskit.quantum_info import Statevector
        return Statevector(self.sv).probabilities(qubits)

    def amplitudes(self, indices: list[int]) -> np.ndarray:
        return np.array(self.sv[indices], dtype=complex)

    # Gates

    def apply_named(self, name: str, params: tuple, qubits: list[int]) -> None:
        """A built-in gate (GATE_TABLE name), MSB-first over `qubits`."""
        self._touch(qubits)
        canonical = GATE_ALIASES.get(name, name)
        if self._on_device(canonical.lower(), tuple(params), list(qubits)):
            return
        _apply_gate_inplace(self._sv, _np_gate_matrix(canonical, tuple(params)),
                            list(qubits), self.n)
        self.ops += 1
        self._noise_after(canonical.lower(), qubits)

    def apply_matrix(self, matrix: np.ndarray, qubits: list[int], name: str = 'unitary',
                     label: str | None = None) -> None:
        """A unitary in Qiskit order over `qubits` (qubits[0] least significant)."""
        self._touch(qubits)
        if self._on_device(name, (), list(qubits), np.asarray(matrix, dtype=complex)):
            return
        _apply_gate_inplace(self._sv, np.asarray(matrix, dtype=complex), list(qubits)[::-1], self.n)
        self.ops += 1
        self._noise_after(name, qubits)

    def apply_operation(self, op: Any, qubits: list[int]) -> None:
        name = op.name
        if name == 'barrier':
            return
        if name == 'delay':
            self.idle(qubits[0], delay_us(op))
            return
        if name == 'measure':
            self.measure(qubits[0])
            return
        if name == 'reset':
            self.reset(qubits[0])
            return
        if name == 'set_statevector':
            if list(qubits) != list(range(self.n)):
                raise ValueError("SET_STATE in a live run must cover every qubit")
            self._touch(qubits)
            np.copyto(self._sv, np.asarray(op.params[0], dtype=complex).reshape(-1))
            return
        if name == 'kraus':
            ops = [np.asarray(k, dtype=complex) for k in op.params]
            self._touch(qubits)
            self._kraus(ops, _effects(ops), qubits)
            return
        if name in _CONTROL_FLOW_OPS or name.startswith('save_') or name == 'set_density_matrix':
            raise ValueError(f"'{name}' is not available in a live run")
        upper = name.upper()
        if upper in _GATE_BUILDERS and _numeric(op.params):
            self.apply_named(upper, tuple(float(p) for p in op.params), qubits)
            return
        if self.noise is not None and op.definition is not None:
            if _takes_one_error(op):
                from qiskit.quantum_info import Operator
                self.apply_matrix(Operator(op).data, qubits, name)
                return
            for sub, on, _, _ in written_out(op.definition, _takes_one_error):
                if sub is not None:
                    self.apply_operation(sub, [qubits[op.definition.find_bit(q).index] for q in on])
            return
        if name == 'unitary' or (op.num_qubits <= 6 and hasattr(op, '__array__')):
            try:
                self.apply_matrix(op.to_matrix(), qubits, name)
                return
            except Exception:
                pass
        definition = getattr(op, 'definition', None)
        if definition is not None:
            sub = {bit: i for i, bit in enumerate(definition.qubits)}
            for inst in definition.data:
                self.apply_operation(inst.operation, [qubits[sub[q]] for q in inst.qubits])
            return
        from qiskit.quantum_info import Operator
        self.apply_matrix(Operator(op).data, qubits, name)

    # Non-unitary steps

    def _noise_after(self, name: str, qubits: list[int]) -> None:
        if self.noise is not None:
            ch = self.noise.channel(name, list(qubits))
            if ch is not None:
                self._apply_channel(ch, list(qubits))

    def _apply_channel(self, ch: _Channel, qubits: list[int]) -> None:
        if ch.mixed:
            i = self._draw(ch.cum)
            if not ch.trivial[i]:
                _apply_gate_inplace(self._sv, ch.ops[i], qubits[::-1], self.n)
        else:
            self._kraus(ch.ops, ch.effects, qubits)

    def _kraus(self, ops: list[np.ndarray], effects: np.ndarray, qubits: list[int]) -> None:
        """One trajectory step: pick K_i with probability ||K_i psi||^2."""
        from qubasic_core.simtools import subsystem_rdm
        msb = list(qubits)[::-1]
        if len(ops) == 1:
            pick = 0
        else:
            reach = np.cumsum(np.maximum((effects @ subsystem_rdm(self._sv, msb, self.n).ravel()).real, 0.0))
            pick = self._draw(reach.tolist(), float(reach[-1]))
        _apply_gate_inplace(self._sv, ops[pick], msb, self.n)
        norm = float(np.sqrt(np.vdot(self._sv, self._sv).real))
        if norm > 0:
            self._sv *= 1.0 / norm

    def measure(self, qubit: int) -> int:
        """Projective Z measurement; returns the recorded bit (readout error
        included)."""
        self.flush()
        self._noise_after('measure', [qubit])
        return self._recorded(qubit, _measure_inplace(self._sv, qubit, self.n, self._draw))

    def reset(self, qubit: int) -> None:
        self.flush()
        self._touch([qubit])
        if _measure_inplace(self._sv, qubit, self.n, self._draw):
            _apply_gate_inplace(self._sv, _np_gate_matrix('X'), [qubit], self.n)
        self._noise_after('reset', [qubit])

    def final(self, subset: list[int] | None) -> tuple[Callable[[], str], float]:
        self.flush()
        n, sv = self.n, self._sv
        qubits = list(subset) if subset else list(range(n))
        flips = self._flips(qubits)
        size = 8.0 * sv.size
        cdf: np.ndarray | None = None
        if sv.size <= _CHUNK_AMPS or self.paths is not None and size <= self.paths.room:
            probs = np.abs(sv) ** 2
            probs /= probs.sum()
            reach = np.cumsum(probs, dtype=float)
            cdf = reach / reach[-1]
        else:                                         # a chunk at a time, while the state lasts
            size = np.inf

        def sample() -> str:
            if cdf is not None:
                key = format(int(cdf.searchsorted(np.random.random(), side='right')), f'0{n}b')
            else:
                key = next(iter(_sample_counts(sv, n, 1)))
            if flips:
                bits = [int(key[n - 1 - q]) for q in qubits]
                return ''.join(str(b ^ (p is not None and np.random.random() < p[b][1 - b]))
                               for b, p in zip(bits, flips))[::-1]
            return key if not subset else ''.join([key[n - 1 - q] for q in reversed(qubits)])
        return self._outcomes(sample, qubits), size


_TABLEAU_GATES: dict[str, Callable[..., None]] = {
    'H': Tableau.h, 'S': Tableau.s, 'SDG': Tableau.sdg, 'X': Tableau.pauli_x,
    'Y': Tableau.pauli_y, 'Z': Tableau.pauli_z, 'CX': Tableau.cx, 'CZ': Tableau.cz,
    'SWAP': Tableau.swap,
}


class TableauState(_ShotState):
    """One live shot on a stabilizer tableau, for a Clifford program wider
    than a statevector fits or run under METHOD stabilizer. Clifford gates
    and Pauli noise update the tableau; anything else stops the run with
    `why`, the reason it holds one. Operations queue in `qc` as in LiveState."""

    engine = 'stabilizer tableau'

    def __init__(self, n: int, noise: LiveNoise | None, why: str, defects: Sequence[Defect] = ()) -> None:
        from qiskit import QuantumCircuit
        self.n = n
        self.tab = Tableau(n)
        self.qc = QuantumCircuit(n)
        self.noise = noise
        self.defects = tuple(defects)
        self.ops = 0
        self.why = why

    def _refuse(self, what: str) -> ValueError:
        return ValueError(f"{what}, and this live run holds a stabilizer tableau ({self.why})")

    def reset_state(self, init: Any = None) -> None:
        if init is None:
            self.tab = Tableau(self.n)
        else:
            self.tab.assign(init)
        self.qc.clear()
        self.measured = {}

    def snapshot(self) -> Tableau:
        self.flush()
        return self.tab.copy()

    @property
    def sv(self) -> np.ndarray:
        raise self._refuse("the statevector is not held")

    # Gates

    def _clifford(self, matrix: np.ndarray, qubits: list[int], label: str) -> None:
        """A unitary in Qiskit order over `qubits` (qubits[0] least significant)."""
        table = clifford_table(matrix) if len(qubits) <= 4 else None
        if table is None:
            raise self._refuse(f"{label} is not a Clifford gate")
        self.tab.apply_table(table, qubits)

    def apply_named(self, name: str, params: tuple, qubits: list[int]) -> None:
        """A built-in gate (GATE_TABLE name), MSB-first over `qubits`."""
        self._touch(qubits)
        canonical = GATE_ALIASES.get(name, name)
        if self._on_device(canonical.lower(), tuple(params), list(qubits)):
            return
        fast = None if params else _TABLEAU_GATES.get(canonical)
        if fast is not None:
            fast(self.tab, *qubits)
        elif canonical != 'ID':
            label = f"{canonical}({', '.join(f'{float(p):g}' for p in params)})" if params else canonical
            self._clifford(_np_gate_matrix(canonical, tuple(params)), list(qubits)[::-1], label)
        self.ops += 1
        self._noise_after(canonical.lower(), qubits)

    def apply_matrix(self, matrix: np.ndarray, qubits: list[int], name: str = 'unitary',
                     label: str | None = None) -> None:
        """A unitary in Qiskit order over `qubits` (qubits[0] least
        significant); `label` names it in a refusal."""
        self._touch(qubits)
        if self._on_device(name, (), list(qubits), np.asarray(matrix, dtype=complex)):
            return
        self._clifford(np.asarray(matrix, dtype=complex), list(qubits), label or name.upper())
        self.ops += 1
        self._noise_after(name, qubits)

    def apply_operation(self, op: Any, qubits: list[int]) -> None:
        name = op.name
        if name in ('barrier', 'id'):
            return
        if name == 'delay':
            q = qubits[0]
            if (self.noise is not None and self.noise.relaxes(q)) or any(d.qubit == q for d in self.defects):
                raise self._refuse("a DELAY under a device model or NOISE DEFECT needs the statevector")
            return
        if name == 'measure':
            self.measure(qubits[0])
            return
        if name == 'reset':
            self.reset(qubits[0])
            return
        if name == 'kraus':
            mix = pauli_mixture([np.asarray(k, dtype=complex) for k in op.params])
            if mix is None:
                raise self._refuse("the channel is not a Pauli channel")
            self._touch(qubits)
            self._sample_pauli(mix, qubits)
            return
        if name in ('set_statevector', 'set_density_matrix'):
            raise self._refuse("SET_STATE needs the statevector")
        if name in _CONTROL_FLOW_OPS or name.startswith('save_'):
            raise ValueError(f"'{name}' is not available in a live run")
        upper = name.upper()
        if upper in _GATE_BUILDERS and _numeric(op.params):
            self.apply_named(upper, tuple(float(p) for p in op.params), qubits)
            return
        matrix = None
        if op.num_qubits <= 4:
            try:
                matrix = op.to_matrix()
            except Exception:
                matrix = None
        if matrix is not None:
            self.apply_matrix(matrix, qubits, name)
            return
        definition = getattr(op, 'definition', None)
        if definition is None:
            raise self._refuse(f"{upper} has no Clifford form")
        sub = {bit: i for i, bit in enumerate(definition.qubits)}
        for inst in definition.data:
            self.apply_operation(inst.operation, [qubits[sub[q]] for q in inst.qubits])

    # Noise: Pauli channels sampled per gate, readout error on recorded bits

    def _sample_pauli(self, mix: tuple[list[float], np.ndarray], qubits: list[int]) -> None:
        cum, codes = mix
        self.tab.apply_pauli(int(codes[self._draw(cum)]), qubits)

    def _noise_after(self, name: str, qubits: list[int]) -> None:
        if self.noise is None:
            return
        ch = self.noise.channel(name, list(qubits))
        if ch is None:
            return
        if ch.paulis is None:
            raise self._refuse(f"the noise on {name.upper()} is not a Pauli channel")
        self._sample_pauli(ch.paulis, list(qubits))

    def _measured(self, qubit: int) -> int:
        """Qubit's outcome, drawn where the tableau leaves it open."""
        if self.tab.is_random(qubit):
            return self.tab.measure(qubit, force=1 - self._draw((0.5, 1.0)))
        return self.tab.measure(qubit)

    def measure(self, qubit: int) -> int:
        self.flush()
        self._noise_after('measure', [qubit])
        return self._recorded(qubit, self._measured(qubit))

    def reset(self, qubit: int) -> None:
        self.flush()
        self._touch([qubit])
        if self._measured(qubit):
            self.tab.pauli_x(qubit)
        self._noise_after('reset', [qubit])

    def final(self, subset: list[int] | None) -> tuple[Callable[[], str], float]:
        """As in _ShotState.final, measuring a copy of the tableau for each
        sample, so the shot's state stays as the program left it."""
        self.flush()
        qubits = list(subset) if subset else list(range(self.n))
        flips = self._flips(qubits) or [None] * len(qubits)
        held = self.tab.copy()

        def sample() -> str:
            tab = held.copy()
            bits = [tab.measure(q) for q in qubits]
            return ''.join(str(b ^ (p is not None and np.random.random() < p[b][1 - b]))
                           for b, p in zip(bits, flips))[::-1]
        return self._outcomes(sample, qubits), tableau_bytes(self.n)

    # Reading the state

    def expectation(self, op: Any) -> float:
        """<op> for a SparsePauliOp: each Pauli term is 0 or +-1 on a
        stabilizer state."""
        self.flush()
        total = 0.0
        for pauli, coeff in zip(op.paulis, op.coeffs):
            value = self.tab.expectation(np.asarray(pauli.x), np.asarray(pauli.z))
            total += float(np.real(coeff * (-1j) ** int(pauli.phase))) * value
        return total

    def probabilities(self, qubits: list[int]) -> np.ndarray:
        if len(qubits) > 20:
            raise self._refuse(f"SAVE_PROBS over {len(qubits)} qubits lists 2^{len(qubits)} outcomes")
        self.flush()
        return self.tab.probabilities(qubits)

    def amplitudes(self, indices: list[int]) -> np.ndarray:
        raise self._refuse("SAVE_AMPS reads amplitudes")


class LiveBackend:
    """Executor backend for a live shot: built-in gates go straight to the
    state, custom gates as their matrices, and other circuit operations
    queue in the shot's circuit."""

    def __init__(self, state: LiveState | TableauState, custom_gates: dict[str, np.ndarray]) -> None:
        self.state = state
        self._custom = custom_gates

    @property
    def qc(self) -> Any:
        return self.state.qc

    def apply_gate(self, gate_name: str, params: tuple, qubits: list[int]) -> None:
        if len(set(qubits)) != len(qubits):
            raise QubasicBuildError(f"duplicate qubit arguments in {gate_name}")
        self.state.flush()
        canonical = GATE_ALIASES.get(gate_name, gate_name)
        if canonical in self._custom:
            self.state.apply_matrix(self._custom[canonical], list(qubits), label=canonical)
        else:
            self.state.apply_named(canonical, tuple(params), list(qubits))

    def barrier(self) -> None:
        pass

    def reset(self, qubit: int) -> None:
        self.state.reset(qubit)

    def measure(self, qubit: int, classical_bit: Any = None) -> int:
        return self.state.measure(qubit)

    def h(self, qubit: int) -> None:
        self.apply_gate('H', (), [qubit])

    def append_inverse(self, sub_qc: Any, qubits: list[int]) -> None:
        self.state.qc.append(sub_qc.inverse(), qubits)

    def append_controlled(self, gate: Any, qubits: list[int]) -> None:
        self.state.qc.append(gate, qubits)


# ── Deciding when a program needs to run live ───────────────────────────

_RE_BIT_TARGET = re.compile(r'\b(?:MEAS|SYNDROME)\b[^:]*?->\s*(\w+)', re.IGNORECASE)
_RE_IDENT = re.compile(r'[A-Za-z_]\w*')
_RE_BASIS_BIT = re.compile(r'm[xyz]_\d+$')
_QUANTUM_CLAUSE_WORDS = frozenset({'CTRL', 'INV', 'RESET', 'BARRIER'})


# What a program can do and still have two shots with the same draws alike
# (LiveMixin._shots_repeat): statement kinds, and the words of statements the
# parser leaves whole.
_PATH_STATEMENTS = frozenset({
    RemStmt, MeasureStmt, EndStmt, ReturnStmt, BarrierStmt, WendStmt, RestoreStmt, EndSelectStmt, ElseStmt,
    EndIfStmt, EndSubStmt, EndFunctionStmt, GotoStmt, GosubStmt, ForStmt, NextStmt, WhileStmt, DoStmt, LoopStmt,
    ExitStmt, OnGotoStmt, OnGosubStmt, SelectCaseStmt, CaseStmt, CallStmt, SubStmt, FunctionStmt, AssertStmt,
    SwapStmt, DefFnStmt, DefFnBlockStmt, EndDefStmt, OptionBaseStmt, DataStmt, ReadStmt, LocalStmt, SharedStmt,
    LetStmt, LetArrayStmt, LetStrStmt, MidAssignStmt, PrintStmt, PrintUsingStmt, DimStmt, RedimStmt, EraseStmt,
    UnitaryStmt, MeasStmt, ResetStmt, MeasureBasisStmt, SyndromeStmt, IfJumpStmt, JumpStmt, GateStmt})
_PATH_WORDS = frozenset({
    'CTRL', 'INV', 'SET_STATE', 'QFT', 'IQFT', 'DIFFUSE', 'DIFFUSION', 'MCX', 'MCZ', 'MCP', 'QADD', 'QADDC', 'QPE',
    'AMPLIFY', 'GRAPHSTATE', 'FEATUREMAP', 'EVOLVE', 'APPLYCHANNEL', 'DELAY', 'SAVE_EXPECT', 'SAVE_PROBS',
    'SAVE_AMPS', 'CONST', 'LSET', 'RSET', 'DECLARE'})
_RE_WORD = re.compile(r'[A-Za-z_]\w*\$?')


def _identifiers(text: str) -> set[str]:
    """Identifiers outside string literals, in lower case and without type
    suffixes or MEAS and SYNDROME targets."""
    text = _RE_BIT_TARGET.sub('', text)
    out: set[str] = set()
    for i, seg in enumerate(text.split('"')):
        if i % 2 == 0:
            out.update(name.lower() for name in _RE_IDENT.findall(seg))
    return out


class LiveMixin(SimulationHost):
    """Live (shot-by-shot) execution for the terminal."""

    def _init_live(self) -> None:
        self._live: LiveState | TableauState | None = None
        self._live_needed = False
        self._live_saves: dict[str, tuple[str, Any, int]] = {}
        self._shot_saves: list[tuple[str, str, Any]] = []
        self._last_tableau: Tableau | None = None
        # The device qubit behind each bit of the last histogram (MITIGATE).
        self._measured_wires: list[int] = []
        self._restart_prompt()
        # What the last state came from: 'run', 'live' (a run shot by shot) or
        # 'prompt'; whether it is one shot's, others ending in other states;
        # and the program as the last RUN ran it.
        self._state_from = ''
        self._one_shot = False
        self._ran = None
        # The last histogram RUN showed, with the qubits its MEASURE named (HIST).
        self._hist_of: tuple[dict[str, int] | None, list[int] | None] = (None, None)
        self._saw_measure_before = False           # a MEASURE before the STOP that CONT goes on from

    # Static check

    def _bit_names(self, texts: list[str]) -> tuple[set[str], bool]:
        names: set[str] = set()
        basis = False
        for t in texts:
            names.update(m.group(1).lower() for m in _RE_BIT_TARGET.finditer(t))
            if re.search(r'\bMEASURE_[XYZ]\b', t, re.IGNORECASE):
                basis = True
        return names, basis

    def _needs_live(self, sorted_lines: Sequence[int]) -> bool:
        """Whether the program reads a measurement bit anywhere a compiled
        dynamic circuit cannot: anything but IF <bit> THEN <gates> [ELSE
        <gates>] on one bit."""
        from qubasic_core.parser import CompoundStmt, IfThenStmt, parse_stmt, strip_comment
        texts = [re.split(r':\s*REM\b', strip_comment(self.program[ln]), flags=re.IGNORECASE)[0]
                 for ln in sorted_lines]
        texts = [t for t in texts if not isinstance(parse_stmt(t), (RemStmt, DataStmt))]
        names, basis = self._bit_names(texts)
        if not names and not basis:
            return False

        def is_bit(ident: str) -> bool:
            return ident in names or (basis and bool(_RE_BASIS_BIT.match(ident)))

        def reads(text: str) -> bool:
            return any(is_bit(i) for i in _identifiers(text))

        def quantum_only(clause: str | None) -> bool:
            if not clause:
                return True
            for part in self._split_colon_stmts(clause):
                word = part.split(None, 1)[0].upper().split('(')[0] if part.strip() else ''
                if not (word in _QUANTUM_CLAUSE_WORDS or self._gate_info(word) is not None
                        or word in self.subroutines):
                    return False
            return not reads(clause)

        def check(text: str) -> bool:
            p = parse_stmt(text)
            if isinstance(p, CompoundStmt):
                return any(check(part) for part in p.parts)
            if isinstance(p, IfThenStmt):
                if not reads(p.condition):
                    return (bool(p.then_clause) and check(p.then_clause)) or (
                        p.else_clause is not None and check(p.else_clause))
                bit_names = NameSet(i for i in _identifiers(p.condition) if is_bit(i))
                return not (p.then_clause and _feedforward_test(p.condition, bit_names)
                            and quantum_only(p.then_clause)
                            and quantum_only(p.else_clause))
            return reads(text)

        return any(check(t) for t in texts)

    # Running

    def _live_noise(self) -> LiveNoise | None:
        model = self.noise.model
        if model is None and self.noise.per_qubit:
            model = self._build_qubit_noise()
        if model is None:
            return None
        wires = self._live_wires()
        return LiveNoise(for_qubits(model, set(wires)), wires, self.noise.idle, self._device_target)

    def _live_wires(self) -> list[int]:
        """The device qubit each program qubit of a live run sits on."""
        on_device = self._device_target is not None or bool(self._coupling_map)
        return self._layout_for(self.num_qubits) if on_device and self._layout else list(range(self.num_qubits))

    def _live_prefix(self, sorted_lines: Any = None) -> int:
        """Number of leading statements that run the same in every shot:
        plain gates, assignments and PRINTs with no jumps, input, randomness
        or measurement. They run once and each shot starts after them."""
        from qubasic_core.parser import BarrierStmt, GateStmt, LetStmt, PrintStmt, RemStmt
        prog = self._compiled()
        k = 0
        for p, text in zip(prog.stmts, prog.texts):
            if not isinstance(p, (GateStmt, LetStmt, PrintStmt, RemStmt, BarrierStmt)):
                break
            if not isinstance(p, RemStmt) and re.search(r'\b(RND|TIMER|INKEY|PEEK|INPUT|FN)\b', text, re.IGNORECASE):
                break
            k += 1
        return k

    def _shots_repeat(self) -> bool:
        """Whether two shots with the same draws do the same: the program and
        the routines it can call keep to the variables and the qubits, with
        nothing read from or left in files, the screen, the clock, memory or
        RND, and nothing counts the lines run."""
        if (self.noise.defects or self.machine.profiling or self.debug.breakpoints or self.debug.watches
                or self.graphics.canvas is not None or self._compiled().static_routines):
            return False
        prog = self._compiled()

        def known(p: Any, text: str) -> bool:
            if type(p) is RawStmt:
                word = re.match(r'\s*(\w+)', text)
                name = word[1].upper() if word else ''
                return name in _PATH_WORDS or name in self.subroutines or self._gate_info(name) is not None
            return type(p) in _PATH_STATEMENTS
        if not all(map(known, prog.stmts, prog.texts)):
            return False
        bodies = [str(sub.get('body')) for sub in self.subroutines.values()]
        bodies += [str(fn) for fn in self.symbols.fns.values()]
        texts = [text for p, text in zip(prog.stmts, prog.texts) if not isinstance(p, (RemStmt, DataStmt))]
        words = {w.upper() for text in [*texts, *bodies] for part in text.split('"')[::2]
                 for w in _RE_WORD.findall(part)}
        return not any(self._impure_function(w) for w in words)

    def _record_save(self, kind: str, var: str, value: Any) -> None:
        self._shot_saves.append((kind, var, value))

    def _keep_saves(self, saves: list[tuple[str, str, Any]]) -> None:
        """Add a shot's SAVE_ values to the run's: their sum and number, or
        for SAVE_AMPS the first."""
        for kind, var, value in saves:
            held = self._live_saves.get(var)
            if held is None:
                self._live_saves[var] = kind, value if kind == 'amp' else np.asarray(value), 1
            elif kind != 'amp':
                self._live_saves[var] = kind, held[1] + value, held[2] + 1

    def _run_live(self, t0: float, sorted_lines: Sequence[int],
                  carry: tuple[int, list[str]] | None = None) -> RunReport | None:
        """Run the program shot by shot (see the module docstring) and report
        its histogram, or the note for a run without MEASURE."""
        from qubasic_core import simtools as cap
        n = self.num_qubits
        prec = self.sim_precision
        if self._pending_set_density is not None:
            self.io.writeln("?A program that reads measurement results runs shot by shot "
                            "on a pure state; use SET_STATE rather than SET_DENSITY")
            return None
        peak = cap.numpy_peak_bytes(n, prec)
        why = None                        # why the run holds a stabilizer tableau
        if self.sim_method == 'stabilizer':
            why = "METHOD stabilizer"
        elif not cap.fits(peak):
            if self.sim_method != 'automatic':
                self.io.writeln(f"?MEMORY: a live run at {n} qubits needs ~{cap.fmt_gb(peak)}, "
                                f"{cap.fmt_gb(cap.available_bytes())} available")
                return None
            why = f"a {n}-qubit statevector needs ~{cap.fmt_gb(peak)}"
        if why is not None and not cap.fits(cap.tableau_bytes(n)):
            self.io.writeln(f"?MEMORY: a live run at {n} qubits needs ~{cap.fmt_gb(cap.tableau_bytes(n))} "
                            f"on the stabilizer tableau, {cap.fmt_gb(cap.available_bytes())} available")
            return None
        has_measure = self._program_has_measure(sorted_lines)
        measured = False                  # whether a shot got to a MEASURE
        shots = self.shots if has_measure else 1
        noise = self._live_noise()
        state: LiveState | TableauState = (LiveState(n, prec, noise, self.noise.defects) if why is None
                                           else TableauState(n, noise, why, self.noise.defects))
        backend = LiveBackend(state, self._custom_gates)
        shown, answers = carry or (0, None)
        shot_io = ShotIO(self.io, answers, shown)
        real_io = self.io
        base_vars, base_arrays = snapshot(self.variables), snapshot(self.arrays)
        keep_copy = shots > 1 and (why is not None or cap.fits(cap.numpy_peak_bytes(n, prec, True)))
        if self._seed is not None:
            np.random.seed(self._seed)
        self._live_saves = {}
        counts: dict[str, int] = {}
        first_vars, first_arrays = base_vars, base_arrays
        first_sv = None
        first_tab = None
        first_ops = 0
        start, start_state, start_vars, start_arrays = 0, None, base_vars, base_arrays
        prefix_ops = 0
        progress = shots > 50 and sys.stdout.isatty()
        room = min((cap.available_bytes() or 1 << 32) / 4, 1 << 30)
        paths = _Paths(room) if shots > 1 and self._shots_repeat() else None
        self._live = state
        self.io = shot_io
        try:
            prefix = self._live_prefix(sorted_lines) if noise is None and keep_copy else 0
            if prefix:
                self._gosub_stack = []
                measured = self.build_circuit(backend=backend, stop_ip=prefix)[1]
                start_state = state.snapshot()
                prefix_ops = state.ops
                start, start_vars, start_arrays = prefix, snapshot(self.variables), snapshot(self.arrays)
            state.paths = paths
            for shot in range(shots):
                end = paths.walk() if paths is not None else None
                if end is not None:
                    self._measure_subset = end.subset
                else:
                    self.debug.seen = float('-inf') if shot else 0       # a STOP holds the first shot alone
                    if shot:
                        shot_io.start_replay()
                    if shot or start_state is None:
                        state.reset_state(start_state)
                        self.variables.assign(snapshot(start_vars))
                        self.arrays.assign(snapshot(start_arrays))
                    state.ops = 0
                    self._gosub_stack = []
                    self.data.ptr = 0
                    self._shot_saves = []
                    saw = self.build_circuit(backend=backend, start_ip=start)[1]
                    sample, size = state.final(self._measure_subset) if has_measure else (None, 0.0)
                    end = _ShotEnd(sample, self._measure_subset, saw, self._shot_saves)
                    if paths is not None:
                        paths.end(end, size)
                measured |= end.measured
                self._keep_saves(end.saves)
                if end.sample is not None:
                    key = end.sample()
                    counts[key] = counts.get(key, 0) + 1
                if shot == 0:
                    first_vars, first_arrays = snapshot(self.variables), snapshot(self.arrays)
                    first_ops = prefix_ops + state.ops
                    if isinstance(state, TableauState):
                        first_tab = state.snapshot()
                    elif shots == 1:
                        first_sv = state.sv
                    elif keep_copy:
                        first_sv = state.sv.copy()
                    if self.debug.stopped_ip is not None:      # as far as that shot got
                        shots, measured, counts, has_measure = 1, False, {}, False
                        break
                if progress and (shot + 1) % max(1, shots // 10) == 0:
                    real_io.write(f"  {100 * (shot + 1) // shots}% ({shot + 1}/{shots} shots)\r")
        except KeyboardInterrupt:
            self.io = real_io
            self.io.writeln("\n?INTERRUPTED")
            return None
        except Exception as e:
            self.io = real_io
            self.io.writeln(f"?RUNTIME ERROR: {explain(e)}")
            return None
        finally:
            self.io = real_io
            self._live = None
        if progress:
            real_io.write(" " * 40 + "\r")

        note = ("(no MEASURE — one shot; use STATE, PROBS, or BLOCH to inspect)" if not has_measure else
                "(no shot got to a MEASURE; STATE, PROBS and BLOCH show the first one)")
        has_measure = measured
        self.variables.assign(first_vars)
        self.arrays.assign(first_arrays)
        self._close_program()
        self._finish_live_saves()
        wires = self._live_wires()
        self._measured_wires = [wires[q] for q in self._measure_subset or range(n)]
        self.last_sv = first_sv
        self._last_tableau = first_tab
        self.last_counts = counts if has_measure else None
        self.last_circuit = None
        self._state_from, self._one_shot = 'live', shots > 1
        dt = time.time() - t0
        self._update_status(gate_count=first_ops, circuit_depth=0, run_time_ms=dt * 1000)
        self.variables['_TIME'] = dt
        self._run_manifest = {
            'program': dict(self.program), 'num_qubits': n, 'shots': shots,
            'method': 'live', 'engine': state.engine, 'precision': prec, 'device': 'CPU',
            'seed': self._seed, 'noise_depol_p': self.noise.depol_p, 'depth': 0,
            'gates': first_ops, 'time_s': dt,
        }
        tags = ["method=live"]
        if first_tab is not None:
            tags.append("stabilizer tableau")
        elif prec == 'single':
            tags.append("precision=single")
        if noise is not None:
            tags.append("noise=trajectories")
        if state.defects_acted:
            tags.append(f"defects={len(self.noise.defects)}")
        shot_word = f"{shots} shot{'s' if shots != 1 else ''}"
        self.io.writeln(f"\nRAN {len(self.program)} lines, {n} qubits, {shot_word} in {dt:.2f}s  "
                        f"[{first_ops} gates/shot, {', '.join(tags)}]")
        if noise is not None and noise.uncoupled:
            pairs = ', '.join(f'{a}-{b}' for a, b in sorted(noise.uncoupled))
            self.io.writeln(f"  (the device has no coupler for {pairs}, and a shot-by-shot run is not routed: "
                            "gates on them ran without error; LAYOUT chooses the qubits)")
        if has_measure and counts:
            return RunReport(counts=counts)
        if first_tab is not None:
            return RunReport(note="(no MEASURE — one shot; STATE lists the stabilizers, BLOCH reads a qubit)")
        return RunReport(note=None if has_measure else note)

    def _finish_live_saves(self) -> None:
        """SAVE_EXPECT / SAVE_PROBS hold their mean over the shots after a
        live run; SAVE_AMPS holds the first shot's amplitudes."""
        for var, (kind, total, shots) in self._live_saves.items():
            if kind == 'amp':
                val = total
                self.arrays[var] = [complex(v) for v in val]
            else:
                val = total / shots
                if kind == 'prob':
                    self.arrays[var] = list(np.asarray(val, dtype=float))
                else:
                    val = _expectation(val)
            self.variables[var] = val
