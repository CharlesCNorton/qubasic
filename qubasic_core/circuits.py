"""QUBASIC circuit building: the executor that turns a program into a Qiskit
circuit a line at a time (or applies it to a live shot's state through the
backend it is given), and the quantum statements it runs: mid-circuit and
basis measurements, RESET, SYNDROME, the SAVE_* recorders, SET_STATE and
SET_DENSITY, APPLY_CIRCUIT, POKE and SYS, EVOLVE and APPLYCHANNEL.
"""

from __future__ import annotations

import functools
import re
from collections.abc import MutableMapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from difflib import get_close_matches
from typing import TYPE_CHECKING, Any

import numpy as np
from qiskit import QuantumCircuit

from qubasic_core.engine import (
    MAX_CIRCUIT_INSTRUCTIONS,
    ExecResult,
    MidCircuitRead,
    ProgramEnd,
    QubasicBuildError,
    QubasicRangeError,
    Transfer,
    explain,
)
from qubasic_core.expression import Bit, LValue, NameTable, Scope, round_half_even
from qubasic_core.host import SimulationHost
from qubasic_core.parser import (
    BASIC_STATEMENTS,
    GATE_ALIASES,
    GATE_HELP,
    GATE_TABLE,
    RE_AT_REG_LINE,
    RE_CTRL,
    RE_INV,
    RE_MEAS,
    RE_MEASURE_BASIS,
    RE_RESET,
    RE_SYNDROME,
    AtRegStmt,
    BarrierStmt,
    CompiledProgram,
    EndStmt,
    GateStmt,
    IfJumpStmt,
    MeasureStmt,
    RemStmt,
    ReturnStmt,
    parse_stmt,
    split_operands,
)

if TYPE_CHECKING:
    from collections.abc import Container, Iterable, Iterator

    from qiskit import ClassicalRegister
    from qiskit.circuit import Gate

    from qubasic_core.engine import CircuitBackend, ExecContext, ExecOutcome
    from qubasic_core.parser import Stmt


# ---------------------------------------------------------------------------
# QUBASIC executor mixin — circuit building and line execution.
# ---------------------------------------------------------------------------

# The name a gate statement begins with, after CTRL or INV.
_RE_GATE_HEAD = re.compile(r'\s*((?:(?:CTRL|INV)\s+)?([\w.]+))\s*(.*)$', re.IGNORECASE | re.DOTALL)
# data[i]: an element of a register.
_RE_ELEMENT = re.compile(r'([A-Za-z_]\w*)\s*\[(.+)\]$')
_RE_QUBIT_RANGE = re.compile(r'(\d+)\s*-\s*(\d+)$|(.+?)\s+TO\s+(.+)$', re.IGNORECASE)
# An operand that reads the same wherever it is put: a number, a name, an element.
_RE_SIMPLE_OPERAND = re.compile(r'[\w.]+[$%!#&]?(?:\[[^\[\]]*\])?$')


def _feedforward_test(condition: str, names: Container[str]) -> tuple[str, int] | None:
    """(bit name, value it must read) when an IF condition tests one
    measurement bit in a form a dynamic circuit can branch on, else None."""
    s = condition.strip()
    m = re.match(r'NOT\s+(\w+)$', s, re.IGNORECASE)
    if m and m.group(1) in names:
        return m.group(1), 0
    if re.match(r'\w+$', s) and s in names:
        return s, 1
    m = re.match(r'(\w+)\s*(==|=|!=|<>)\s*([01])$', s)
    if m and m.group(1) in names:
        val = int(m.group(3))
        return m.group(1), (val if m.group(2) in ('==', '=') else 1 - val)
    return None


@dataclass
class PausedBuild:
    """A circuit build a STOP or a breakpoint holds, for CONT to go on with."""

    qc: QuantumCircuit
    ip: int
    loop_stack: list[dict[str, Any]]
    gosub_stack: list[Any]
    data_ptr: int
    saw_measure: bool
    measured: tuple[list[int] | None, list[tuple[int, tuple[int, ...]]]]
    bits: tuple[Any, list[Any]]
    starts_on_breakpoint: bool

    @classmethod
    def of(cls, t: Any, ctx: ExecContext, qc: QuantumCircuit) -> PausedBuild:
        d = t.debug
        return cls(qc.copy(), d.stopped_ip + d.stopped_step, ctx.loop_stack, list(t._gosub_stack), t.data.ptr,
                   t._build_saw_measure, (t._measure_subset, list(t._measure_marks)),
                   (t._classical_bits, list(t._bit_targets)), d.stopped_step == 0)

    def resume(self, t: Any) -> QuantumCircuit:
        """Put the build's state back; the circuit so far."""
        t._gosub_stack, t.data.ptr = list(self.gosub_stack), self.data_ptr
        t._measure_subset, t._measure_marks = self.measured[0], list(self.measured[1])
        t._classical_bits, t._bit_targets = self.bits[0], list(self.bits[1])
        t._mid_bits = {}
        t.debug.skip_once = self.ip if self.starts_on_breakpoint else None
        return self.qc.copy()


class ExecutorMixin(SimulationHost):
    """Circuit building and per-line execution for the terminal.

    Provides the core execution pipeline: circuit compilation from stored
    programs, single-line execution, gate tokenization, qubit resolution,
    subroutine expansion, and immediate-mode gate application.

    All methods access shared terminal state (variables, arrays, subroutines,
    registers, etc.) through ``self``.
    """

    # Gate dispatch: name -> (method_name, arg_pattern)
    # arg_pattern: 'q' = qubits only, 'pq' = params then qubits, 'ppq' = 3-param then qubit
    _GATE_DISPATCH = {
        'H': 'h', 'X': 'x', 'Y': 'y', 'Z': 'z',
        'S': 's', 'T': 't', 'SDG': 'sdg', 'TDG': 'tdg',
        'SX': 'sx', 'SXDG': 'sxdg', 'ID': 'id',
        'CX': 'cx', 'CZ': 'cz', 'CY': 'cy', 'CH': 'ch',
        'SWAP': 'swap', 'DCX': 'dcx', 'ISWAP': 'iswap',
        'ECR': 'ecr', 'CS': 'cs', 'CSDG': 'csdg', 'CSX': 'csx',
        'CCX': 'ccx', 'CSWAP': 'cswap', 'CCZ': 'ccz',
        'RX': 'rx', 'RY': 'ry', 'RZ': 'rz', 'P': 'p',
        'CRX': 'crx', 'CRY': 'cry', 'CRZ': 'crz', 'CP': 'cp',
        'RXX': 'rxx', 'RYY': 'ryy', 'RZZ': 'rzz', 'RZX': 'rzx',
        'U': 'u',
    }

    # ── Circuit Building ──────────────────────────────────────────────

    def _program_has_measure(self, sorted_lines: Iterable[int]) -> bool:
        """True if any reachable statement measures.

        The plain per-line scan misses a MEASURE that only appears inside a DEF
        subroutine body or an IF/THEN-ELSE clause, which left the run on the
        no-measure path with no counts. This recursion-guarded walk follows
        colon compounds, IF clauses, and subroutine bodies so the shots path
        fires whenever a measurement is actually reachable.
        """
        from qubasic_core.parser import CompoundStmt, IfThenStmt, MeasureStmt, parse_stmt

        def scan(text: str, seen: frozenset) -> bool:
            p = parse_stmt(text)
            if isinstance(p, MeasureStmt):
                return True
            if isinstance(p, CompoundStmt):
                return any(scan(part, seen) for part in p.parts)
            if isinstance(p, IfThenStmt):
                if p.then_clause and scan(p.then_clause, seen):
                    return True
                if p.else_clause and scan(p.else_clause, seen):
                    return True
                return False
            words = text.strip().split()
            if words:
                word = words[0].upper().split('(')[0]
                if word in self.subroutines and word not in seen:
                    sub = self.subroutines[word]
                    body = sub['body'] if isinstance(sub, dict) else sub
                    return any(scan(b, seen | {word}) for b in body)
            return False

        return any(scan(self.program[ln], frozenset()) for ln in sorted_lines)

    def _prepare_run(self, qc: QuantumCircuit) -> None:
        """Reset per-run state and emit pending state preparation into qc."""
        self._forget_bits()
        # Partial-measurement subset (None = measure all at the end).
        self._measure_subset: list[int] | None = None
        # MEASURE statements as (operations before it, qubits), and the bit of
        # the register `mid` that holds a qubit's last one (_place_measures).
        self._measure_marks: list[tuple[int, tuple[int, ...]]] = []
        self._mid_bits: dict[int, int] = {}
        # Apply any qubit state preparation requested via POKE to $0100.
        if getattr(self, '_poke_state_prep', None):
            self._emit_poke_state_prep(qc)
        # Apply a pending immediate SET_STATE so it persists into this RUN.
        _pend = getattr(self, '_pending_set_state', None)
        if _pend is not None and len(_pend) == 2 ** self.num_qubits:
            from qiskit.quantum_info import Statevector
            from qiskit_aer.library import SetStatevector
            qc.append(SetStatevector(Statevector(_pend)), list(range(self.num_qubits)))
        # Inject a pending mixed state (density matrix) — needs density_matrix method.
        _pend_d = getattr(self, '_pending_set_density', None)
        if _pend_d is not None and _pend_d.shape[0] == 2 ** self.num_qubits:
            from qiskit.quantum_info import DensityMatrix
            from qiskit_aer.library import SetDensityMatrix
            qc.append(SetDensityMatrix(DensityMatrix(_pend_d)), list(range(self.num_qubits)))
        self._reset_run()

    def _reset_run(self) -> None:
        """What every run starts without: a previous run's ON ERROR and event
        traps, which arm when this one executes them, its DEF SEG, and its
        declarations (DIM AS, CONST, DIM SHARED), while DEFtype ranges apply
        to the whole program."""
        self.events.measure_fired = False
        self.errors.target = None
        self.errors.handling = False
        self._def_seg = None
        self._array_segments = {}
        self._reset_events()
        self._reset_declarations(self._compiled())

    def _forget_bits(self) -> None:
        """No mid-circuit measurement bits: _classical_bits maps each one's
        name (`name(` for an array of them) to the classical register it was
        last measured into, and _bit_targets lists where each register goes."""
        self._classical_bits: NameTable = NameTable(fold=self.symbols.fold)
        self._bit_targets: list[tuple[LValue, ClassicalRegister]] = []

    def build_circuit(self, backend: CircuitBackend | None = None, *, start_ip: int = 0,
                      stop_ip: int | None = None) -> tuple['QuantumCircuit', bool]:
        """Compile program lines into a QuantumCircuit. Returns (circuit, has_measure).

        With a live backend (see qubasic_core.simulator) the lines execute against
        its per-shot state instead, from line index start_ip up to stop_ip."""
        from qubasic_core.engine import ExecContext
        from qubasic_core.simtools import QiskitBackend

        live = backend is not None
        paused = self.debug.paused if self.debug.resuming and not live else None
        self.debug.paused = None
        self._saw_measure_before = paused is not None and paused.saw_measure
        assigned = self.variables.written, self.arrays.written
        if paused is not None:                     # CONT: the circuit so far, and on from there
            qc = paused.resume(self)
            self.variables.written = self.arrays.written = None
        else:
            qc = backend.qc if backend is not None else QuantumCircuit(self.num_qubits)
        opens = start_ip == 0 and not live         # a live run opens the program once for all its shots
        if opens and paused is None:
            self._open_program()
        if start_ip == 0 and paused is None:
            self._prepare_run(qc)
        if backend is None:
            backend = QiskitBackend(qc, self._apply_gate)
        prog = self._compiled()
        ctx = ExecContext(
            sorted_lines=prog,
            ip=start_ip,
            run_vars=Scope(self.variables),
            max_iterations=self._loop_limit(),
            qc=qc,
            backend=backend,
        )
        if paused is not None:
            ctx.ip, ctx.loop_stack = paused.ip, paused.loop_stack
        # The circuit under construction, so PRINT STATE / QUBIT(q) inside a
        # program can read the state at that line (a live run reads its own).
        self._build_qc = None if live else qc
        try:
            self._build_loop(ctx, qc, stop_ip)
        finally:
            self._build_qc = None
            if opens:
                self._close_program()
            if paused is not None:                 # what the prompt set at the STOP stays for the next RUN
                for table, names in zip((self.variables, self.arrays), assigned):
                    table.written = (table.written or set()) | (names or set())
        return qc if live else self._place_measures(qc), bool(self._build_saw_measure)

    def _build_loop(self, ctx: ExecContext, qc: QuantumCircuit, stop_ip: int | None = None) -> None:
        """Execute program lines into qc (the body of build_circuit)."""
        prev, self._strict_names = self._strict_names, False
        try:
            self._build_lines(ctx, qc, stop_ip)
            if self.debug.stopped_ip is not None and self._live is None and not self.procs.scopes:
                self.debug.paused = PausedBuild.of(self, ctx, qc)
        finally:
            self._strict_names = prev
            self._leave_procedures()

    def _build_lines(self, ctx: ExecContext, qc: QuantumCircuit, stop_ip: int | None) -> None:
        handler_lines_run = 0
        self._build_saw_measure = self._saw_measure_before
        prog = ctx.sorted_lines
        end = len(prog) if stop_ip is None else stop_ip
        while ctx.ip < end:
            ctx.iteration_count += 1
            if ctx.iteration_count > ctx.max_iterations:
                raise RuntimeError(f"LOOP LIMIT ({ctx.max_iterations}) — possible infinite loop")
            line_num = prog.lines[ctx.ip]
            stmt = prog.texts[ctx.ip]
            parsed = prog.stmts[ctx.ip]
            first = prog.first[ctx.ip]

            # Per-activation budget for ON ERROR handlers (RESUME resets it via
            # _in_error_handler), so a handler that never resumes cannot spin.
            if self.errors.handling:
                handler_lines_run += 1
                if handler_lines_run > 200:
                    self.io.writeln("?ERROR HANDLER LIMIT (200 lines)")
                    break
            else:
                handler_lines_run = 0

            # Debug instrumentation (line-level), each a no-op unless enabled.
            if first:
                if self.debug.trace:
                    self._trace_line(line_num)
                if self.debug.breakpoints and self._check_breakpoint(line_num, prog, ctx.ip):
                    break
            if self._events_armed():
                _event_tgt = self._check_events(prog, ctx.ip)
                if _event_tgt is not None:
                    ctx.ip = _event_tgt
                    continue

            if self.graphics.canvas is not None:
                self._gfx_frame()
            profiled = not isinstance(parsed, MeasureStmt)
            if profiled:
                self._profile_line_start(line_num)
            gates_before = len(qc.data)
            if gates_before > MAX_CIRCUIT_INSTRUCTIONS:
                raise RuntimeError(f"CIRCUIT LIMIT ({MAX_CIRCUIT_INSTRUCTIONS:,} instructions)")
            try:
                if isinstance(parsed, MeasureStmt):
                    result = self._measure_statement(parsed, ctx)
                else:
                    result = self._exec_line(stmt, parsed=parsed, ctx=ctx)
            except ProgramEnd:
                break
            except Transfer as t:
                ctx.ip = t.ip
                continue
            except QubasicBuildError as e:
                if self._live_needed:
                    raise
                _handler_ip = self._handle_error(e, line_num, ctx.sorted_lines, ctx.ip)
                if _handler_ip is None:
                    raise QubasicBuildError(
                        f"LINE {line_num}: {e}"
                    ) from None
                ctx.ip = _handler_ip
                continue
            except Exception as e:
                # A measurement bit read as a number makes the run go live;
                # no ON ERROR handler may take that.
                if self._live_needed:
                    raise
                _handler_ip = self._handle_error(e, line_num, ctx.sorted_lines, ctx.ip)
                if _handler_ip is None:
                    raise RuntimeError(f"LINE {line_num}: {explain(e)}") from None
                ctx.ip = _handler_ip
                continue
            finally:
                if profiled:
                    self._profile_line_end(line_num, len(qc.data) - gates_before)

            if result is ExecResult.END:
                break
            self._advance(ctx, result)

    def _measure(self, qubits: str, run_vars: MutableMapping[str, Any] | None = None) -> None:
        """MEASURE: these qubits go into the histogram beside those already
        named, all of them when a MEASURE names none. A qubit nothing acts on
        afterwards is measured at the end of the run, and one that something
        does at this point (_place_measures)."""
        first, self._build_saw_measure = not self._build_saw_measure, True
        new = list(dict.fromkeys(self._qubit_list(qubits, run_vars))) if qubits else list(range(self.num_qubits))
        if not qubits:
            self._measure_subset = None
        elif first or self._measure_subset is not None:
            measured = [] if first or self._measure_subset is None else self._measure_subset
            self._measure_subset = [*measured, *(q for q in new if q not in measured)]
        if self._live is not None:
            self._live.mark_measured(new)
        elif self._build_qc is not None:
            self._measure_marks.append((len(self._build_qc.data), tuple(new)))

    def _place_measures(self, qc: QuantumCircuit) -> QuantumCircuit:
        """qc with a measurement at each MEASURE whose qubit something acts on
        afterwards, into the register `mid`, a bit a qubit. _mid_bits then
        says which qubits' last MEASURE is one of these, whose bits the
        histogram takes as they are (_add_final_measurement)."""
        from bisect import bisect_left

        from qiskit.circuit import ClassicalRegister
        self._mid_bits = {}
        touched: dict[int, list[int]] = {}
        if any(at < len(qc.data) for at, _ in self._measure_marks):
            for k, inst in enumerate(qc.data):
                if inst.operation.name not in ('barrier', 'measure') and not inst.operation.name.startswith('save_'):
                    for q in inst.qubits:
                        touched.setdefault(qc.find_bit(q).index, []).append(k)
        before: dict[int, list[int]] = {}               # operation -> the qubits to measure first
        for at, qubits in self._measure_marks:
            for q in qubits:
                later = touched.get(q, [])
                k = bisect_left(later, at)
                self._mid_bits.pop(q, None)
                if k < len(later):
                    self._mid_bits[q] = 0
                    if q not in before.setdefault(later[k], []):
                        before[later[k]].append(q)
        if not before:
            return qc
        wires = sorted({q for qubits in before.values() for q in qubits})
        self._mid_bits = {q: wires.index(q) for q in self._mid_bits}
        creg = ClassicalRegister(len(wires), 'mid')
        out = qc.copy_empty_like()
        out.add_register(creg)
        for k, inst in enumerate(qc.data):
            for q in before.get(k, ()):
                out.measure(q, creg[wires.index(q)])
            out.append(inst)
        return out

    def _measure_statement(self, parsed: MeasureStmt, ctx: ExecContext) -> ExecOutcome:
        """MEASURE [qubits], and the ON MEASURE handler, which the run's first
        MEASURE calls."""
        self._measure(parsed.qubits, ctx.run_vars)
        target = self.events.measure_target
        if target is None or self.events.measure_fired:
            return ExecResult.ADVANCE
        self.events.measure_fired = True
        handler = self._jump_to_line(ctx.sorted_lines, target, 'ON MEASURE GOSUB')
        self._gosub_stack.append(ctx.ip + 1)
        return handler

    @staticmethod
    def _advance(ctx: ExecContext, result: ExecOutcome) -> None:
        """Move ctx to a jump target, or to the next statement."""
        if isinstance(result, int) and not isinstance(result, bool):
            ctx.ip = result
        else:
            ctx.ip += 1


    def _exec_line(self, stmt: str, qc: QuantumCircuit | None = None, loop_stack: list[dict[str, Any]] | None = None, sorted_lines: Sequence[int] | None = None,
                   ip: int = 0, run_vars: MutableMapping[str, Any] | None = None, parsed: Stmt | None = None, *, ctx: ExecContext | None = None) -> ExecOutcome:
        """Execute one statement of a compiled program (see parser.compile_program).

        Accepts either individual parameters or ctx (ExecContext). When ctx is
        provided, qc/loop_stack/sorted_lines/ip/run_vars are read from ctx and
        the individual params are ignored.

        Evaluation order (deterministic, first match wins):
          1. Typed fast-path (parsed Stmt): BARRIER, REM, MEASURE, END, RETURN, @REG
          2. Feedforward: an IF on a mid-circuit measurement bit
          3. Control flow: LET, PRINT, GOTO, GOSUB, FOR/NEXT, WHILE/WEND, IF,
             DATA/READ, ON GOTO/GOSUB, SELECT CASE, DO/LOOP, EXIT, SUB/FUNCTION,
             ON ERROR, ASSERT, STOP, SWAP, DEF FN, OPTION BASE
          4. Keyword statements: MEAS, RESET, MEASURE_X/Y/Z, SYNDROME, UNITARY,
             DIM, REDIM, ERASE, GET, INPUT, POKE, SYS, file I/O, PRINT USING, ...
          5. Gate application (subroutine expansion + gate dispatch)

        Returns: int (jump target ip), ExecResult.ADVANCE, or ExecResult.END.
        """
        if ctx is not None:
            qc = ctx.backend.qc if ctx.backend and hasattr(ctx.backend, 'qc') else ctx.qc
            loop_stack = ctx.loop_stack
            sorted_lines = ctx.sorted_lines
            ip = ctx.ip
            run_vars = ctx.run_vars
        if loop_stack is None or sorted_lines is None or run_vars is None:
            raise TypeError("_exec_line needs ctx, or loop_stack, sorted_lines and run_vars")

        # 1. Typed fast-path: terminals that don't need control-flow dispatch
        if parsed is None:
            parsed = parse_stmt(stmt)
        if isinstance(parsed, BarrierStmt):
            if qc is not None and hasattr(qc, 'barrier'):
                qc.barrier()
            return ExecResult.ADVANCE
        if isinstance(parsed, (RemStmt, MeasureStmt)):
            return ExecResult.ADVANCE
        if isinstance(parsed, EndStmt):
            return ExecResult.END
        if isinstance(parsed, ReturnStmt):
            return self._cf_return(sorted_lines, parsed)[1]
        if isinstance(parsed, AtRegStmt) and not self.locc_mode:
            raise ValueError("@register syntax requires LOCC mode (try: LOCC <n1> <n2>)")

        # 2. Dynamic circuit: an IF on a mid-circuit measurement bit (set by
        #    MEAS) compiles to a Qiskit if_test, so the conditional gates run at
        #    simulation time on the real measured value (feedforward).
        if (isinstance(parsed, IfJumpStmt) and parsed.then_end >= 0 and qc is not None
                and isinstance(sorted_lines, CompiledProgram)
                and hasattr(qc, 'if_test') and getattr(self, '_classical_bits', None)):
            tgt = self._classical_if_target(parsed.condition)
            if tgt is not None:
                self._feedforward_if(qc, tgt, parsed, loop_stack, sorted_lines, run_vars)
                return parsed.end

        # 3. Control-flow dispatch (GOTO, GOSUB, FOR/NEXT, WHILE/WEND, IF, LET,
        #    PRINT, DATA/READ, ON GOTO, SELECT CASE, DO/LOOP, EXIT, SUB/FUNCTION,
        #    ON ERROR, ...)
        handled, result = self._exec_control_flow(
            stmt, loop_stack, sorted_lines, ip, run_vars,
            lambda s, ls, sl, i, rv: self._exec_line(
                s, qc=qc, loop_stack=ls, sorted_lines=sl, ip=i, run_vars=rv),
            parsed=parsed)
        if handled:
            assert result is not None          # a handled statement has an outcome
            return result

        # 4. Keyword statements
        _backend = ctx.backend if ctx else None
        if self._try_stmt_handlers(stmt, qc, run_vars, backend=_backend):
            return ExecResult.ADVANCE

        # 5. Gate application

        # Fast path: GateStmt already parsed by the parser
        if isinstance(parsed, GateStmt):
            params, qubits = self._gate_operands(parsed.name, parsed.args, run_vars=run_vars)
            self._place_gate(qc, parsed.name, params, qubits, _backend)
            return ExecResult.ADVANCE

        # A REPL/config command (QUBITS, SHOTS, METHOD, LOCC, ...) used as a
        # numbered program line reaches here only because it is neither a gate
        # nor a statement. Explain it instead of failing with "UNKNOWN GATE".
        # SEND/SHARE are LOCC statements (handled on the LOCC path), so leave
        # them to their own error.
        _first = stmt.split(None, 1)[0].upper() if stmt.split() else ''
        if self._is_command(_first) and _first not in ('SEND', 'SHARE'):
            raise QubasicBuildError(
                f"{_first} is a configuration/session command, not a program "
                f"statement; run it without a line number (before RUN), e.g. "
                f"QUBITS 3 / SHOTS 1024 / METHOD statevector / LOCC 2 2")

        # Slow path: subroutine expansion + gate dispatch
        self._apply_gate_str(stmt, qc, backend=_backend)
        return ExecResult.ADVANCE

    def _classical_if_target(self, condition: str) -> tuple[ClassicalRegister, int] | None:
        """If `condition` tests a mid-circuit measurement bit, return
        (classical_register, target_value); else None.

        Handled forms: ``c``, ``NOT c``, ``c = 0|1``, ``c <> 0|1`` (and the
        ``==`` / ``!=`` spellings).
        """
        cb = getattr(self, '_classical_bits', None)
        if not cb:
            return None
        hit = _feedforward_test(condition, cb)
        if hit is None:
            return None
        name, val = hit
        return cb[name], val

    def _feedforward_if(self, qc: QuantumCircuit, tgt: tuple[ClassicalRegister, int], parsed: IfJumpStmt, loop_stack: list[dict[str, Any]], prog: CompiledProgram, run_vars: MutableMapping[str, Any]) -> None:
        """Emit a Qiskit if_test (with else) for an IF on a measured bit: the
        compiled THEN and ELSE statements run inside the conditional blocks,
        so their gates apply at simulation time on the real outcome."""
        creg, val = tgt

        def _run(start: int, end: int) -> None:
            for i in range(start, end):
                self._exec_line(prog.texts[i], qc=qc, loop_stack=loop_stack,
                                sorted_lines=prog, ip=i, run_vars=run_vars,
                                parsed=prog.stmts[i])

        if parsed.else_end > parsed.else_start:
            with qc.if_test((creg, val)) as else_block:
                _run(parsed.then_start, parsed.then_end)
            with else_block:
                _run(parsed.else_start, parsed.else_end)
        else:
            with qc.if_test((creg, val)):
                _run(parsed.then_start, parsed.then_end)

    def _parse_syndrome(self, stmt: str, run_vars: MutableMapping[str, Any],
                        limit: int | None = None) -> tuple[str, list[int], str] | None:
        """Parse SYNDROME statement. Returns (pauli_str, qubits, var) or None."""
        m = RE_SYNDROME.match(stmt)
        if not m:
            return None
        rest = m.group(1).strip()
        parts = rest.split('->')
        if len(parts) != 2:
            raise ValueError("SYNDROME syntax: SYNDROME <paulis> <qubits> -> <var>")
        var = parts[1].strip()
        paulis, *listed = parts[0].split(None, 1)
        if not listed:
            raise ValueError("SYNDROME needs a Pauli string and qubit list")
        pauli_str = paulis.upper()
        qubits = self._qubit_list(listed[0], run_vars, limit)
        if len(pauli_str) != len(qubits):
            raise ValueError(
                f"Pauli string length ({len(pauli_str)}) must match "
                f"qubit count ({len(qubits)})")
        for p in pauli_str:
            if p not in 'IXYZ':
                raise ValueError(f"Unknown Pauli: {p} (use I, X, Y, Z)")
        return pauli_str, qubits, var

    @staticmethod
    def _split_colon_stmts(stmt: str) -> list[str]:
        """Split colon-separated statements, inheriting @register prefixes."""
        from qubasic_core.parser import _split_colon_stmts
        return _split_colon_stmts(stmt)

    # ── DEF gate sequences ────────────────────────────────────────────

    def _macro_call(self, stmt: str) -> tuple[str, str, int] | None:
        """(name, argument text, qubit offset) of a call of a DEF gate
        sequence, NAME a, b @k or NAME(a, b) @k, or None for anything else."""
        from qubasic_core.parser import _balanced
        m = re.match(r'\s*([\w.]+)\s*(.*)$', stmt, re.DOTALL)
        name = m.group(1).upper() if m else ''
        if m is None or name not in self.subroutines:
            return None
        args, at, offset = m.group(2).partition('@')
        args = args.strip()
        if args.startswith('(') and args.endswith(')') and _balanced(args[1:-1]):
            args = args[1:-1]
        return name, args, round_half_even(self._eval_operand(offset)) if at else 0

    def _expand_statement(self, stmt: str) -> list[str]:
        """The statements a call of a DEF gate sequence stands for, one level
        deep, with its arguments in place of the parameters and its offset
        added to the qubits; [stmt] for any other statement."""
        call = self._macro_call(stmt)
        if call is None:
            return [stmt]
        name, arg_text, offset = call
        sub = self.subroutines[name]
        body, params = (sub['body'], sub['params']) if isinstance(sub, dict) else (sub, [])
        args = split_operands(arg_text, len(params))
        if len(args) != len(params):
            raise ValueError(f"ARGUMENT-COUNT MISMATCH: {name} takes {len(params)} argument(s), got {len(args)}")
        lines = list(body)
        if params:
            given = {p.lower(): a if _RE_SIMPLE_OPERAND.match(a) else f'({a})' for p, a in zip(params, args)}
            pattern = re.compile(rf"(?<![\w.])({'|'.join(map(re.escape, given))})(?![\w.])", re.IGNORECASE)
            for i, line in enumerate(lines):
                head = _RE_GATE_HEAD.match(line)
                at = head.start(3) if head else 0
                lines[i] = line[:at] + pattern.sub(lambda m: given[m.group(1).lower()], line[at:])
        return [self._offset_qubits(line, offset) for line in lines] if offset else lines

    def _offset_qubits(self, gate_str: str, offset: int) -> str:
        """A gate statement with `offset` added to its qubits, all but register
        elements, which place themselves; a call of another DEF gate sequence
        takes the offset itself."""
        head = _RE_GATE_HEAD.match(gate_str)
        if head is None:
            return gate_str
        name = head.group(2).upper()
        if name in self.subroutines:
            args, at, inner = head.group(3).partition('@')
            shift = f'({inner.strip()}) + {offset}' if at else str(offset)
            return f"{head.group(1)} {args.strip()}".rstrip() + f" @{shift}"
        info = self._gate_info(GATE_ALIASES.get(name, name))
        if info is None:
            return gate_str
        control = re.match(r'CTRL\s', head.group(1), re.IGNORECASE) is not None
        args = [arg if i < info[0] or _RE_ELEMENT.match(arg) else str(int(arg) + offset) if arg.isdigit()
                else f'({arg}) + {offset}'
                for i, arg in enumerate(split_operands(head.group(3), sum(info) + control))]
        return f"{head.group(1)} {', '.join(args)}".rstrip()

    def _gate_statements(self, stmt: str, _within: frozenset[str] = frozenset()) -> Iterator[str]:
        """The gate statements `stmt` stands for, every call of a DEF gate
        sequence expanded."""
        call = self._macro_call(stmt)
        if call is None:
            yield stmt.strip()
            return
        if call[0] in _within:
            raise QubasicBuildError(f"RECURSION: {call[0]} calls itself")
        for line in self._expand_statement(stmt):
            yield from self._gate_statements(line, _within | {call[0]})

    # ── Gate statements ───────────────────────────────────────────────

    def _apply_gate_str(self, stmt: str, qc: QuantumCircuit, *, backend: CircuitBackend | None = None) -> None:
        """Apply a gate statement, or a call of a DEF gate sequence, to the
        circuit, through `backend` when one is given."""
        for gate in self._gate_statements(stmt):
            upper = gate.upper()
            if not gate or upper.startswith(('REM', "'")):
                continue
            if re.match(r'MEASURE\b', upper):
                self._measure(gate[len('MEASURE'):].strip())
                continue
            if upper == 'BARRIER':
                (backend or qc).barrier()
                continue
            m = RE_CTRL.match(gate) or RE_INV.match(gate)
            if m is None:
                self._place_gate(qc, *self._gate_call(gate), backend)
                continue
            keyword = upper.split(None, 1)[0]
            canonical, params, qubits = self._modifier_operands(keyword, m.group(1), m.group(2))
            base = self._gate_object(canonical, params)
            op = base.inverse() if keyword == 'INV' else base.control(len(qubits) - base.num_qubits)
            if backend and hasattr(backend, 'append_controlled'):
                backend.append_controlled(op, qubits)
            else:
                qc.append(op, qubits)

    def _gate_call(self, stmt: str, limit: int | None = None) -> tuple[str, list, list[int]]:
        """(gate, parameters, qubits) of a statement that applies one gate."""
        head = _RE_GATE_HEAD.match(stmt)
        name = head.group(2).upper() if head else stmt.strip().upper()
        name = GATE_ALIASES.get(name, name)
        info = self._gate_info(name)
        if head is None or info is None:
            word = re.match(r'\s*([A-Za-z]+)', stmt)
            if word and word.group(1).upper() in BASIC_STATEMENTS:
                raise ValueError(f"SYNTAX ERROR: {stmt.strip()}")
            if name in self.subroutines:
                raise ValueError(f"{name} is a DEF, which is used by its name alone: CTRL and INV take a gate")
            near = get_close_matches(name, [*GATE_TABLE, *BASIC_STATEMENTS, *self.subroutines], n=1, cutoff=0.6)
            raise ValueError(f"UNKNOWN GATE: {name}" + (f" (did you mean {near[0]}?)" if near else ''))
        return name, *self._gate_operands(name, split_operands(head.group(3), sum(info)), limit=limit)

    def _gate_operands(self, name: str, args: Sequence[str], *, limit: int | None = None,
                       run_vars: MutableMapping[str, Any] | None = None) -> tuple[list, list[int]]:
        """(parameters, qubits) from the operands of a gate, which must be as
        many as it takes."""
        info = self._gate_info(name)
        assert info is not None                     # the caller looked the gate up
        n_params, n_qubits = info
        if len(args) != n_params + n_qubits:
            count = ' and '.join(f"{k} {what}{'s' * (k > 1)}" for k, what in ((n_params, 'angle'), (n_qubits, 'qubit')) if k)
            hint = ''
            if n_params + n_qubits == 1 and len(args) > 1:
                hint = f"; for several qubits, {' : '.join(f'{name} {a}' for a in args[:3])}"
            elif name in GATE_HELP:
                hint = f", as in {name} {', '.join([*('PI/2', 'PI/4', '0')[:n_params], *map(str, range(n_qubits))])}"
            raise ValueError(f"{name} takes {count}, and this has {len(args)} operand{'s' * (len(args) != 1)}{hint}")
        return ([self._eval_operand(a, run_vars) for a in args[:n_params]],
                [self._resolve_qubit(a, n_qubits=limit) for a in args[n_params:]])

    def _place_gate(self, qc: QuantumCircuit, name: str, params: list, qubits: list[int],
                    backend: CircuitBackend | None) -> None:
        try:
            if backend:
                backend.apply_gate(name, tuple(params), qubits)
            else:
                self._apply_gate(qc, name, params, qubits)
        except Exception as e:
            if 'duplicate' in str(e).lower():
                raise QubasicBuildError(f"duplicate qubit arguments in {name}") from None
            raise

    def _modifier_operands(self, keyword: str, gate_name: str, arg_text: str,
                           limit: int | None = None) -> tuple[str, list, list[int]]:
        """Operands of CTRL/INV: (gate, params, qubits). For CTRL the control
        qubits, one or more, come first in `qubits`, then the gate's own."""
        canonical = GATE_ALIASES.get(gate_name.upper(), gate_name.upper())
        info = self._gate_info(canonical)
        if info is None:
            raise ValueError(f"{keyword} {gate_name.upper()}: gate not found")
        n_params, n_q = info
        controlled = keyword == 'CTRL'
        args = split_operands(arg_text, n_params + n_q + controlled)
        if len(args) < n_params + n_q + 1 if controlled else len(args) != n_params + n_q:
            ctl = "1 or more controls and " if controlled else ""
            raise ValueError(
                f"{keyword} {canonical} needs {n_params} parameter(s), {ctl}"
                f"{n_q} target qubit(s); got {len(args)} argument(s)")
        params = [self._eval_operand(a) for a in args[:n_params]]
        qubits = [self._resolve_qubit(a, n_qubits=limit) for a in args[n_params:]]
        if len(set(qubits)) != len(qubits):
            raise QubasicBuildError(f"duplicate qubit arguments in {keyword} {canonical}")
        return canonical, params, qubits

    def _gate_object(self, canonical: str, params: list) -> Gate:
        """A Qiskit gate instance for a built-in or UNITARY-defined gate."""
        if canonical in self._custom_gates:
            from qiskit.circuit.library import UnitaryGate
            return UnitaryGate(self._custom_gates[canonical], label=canonical)
        from qiskit.circuit.library import get_standard_gate_name_mapping
        lib = get_standard_gate_name_mapping().get(canonical.lower())
        if lib is None:
            raise ValueError(f"GATE {canonical} NOT IMPLEMENTED")
        return type(lib)(*params)

    # ── Qubits ────────────────────────────────────────────────────────

    def _resolve_qubit(self, arg: str, *, n_qubits: int | None = None) -> int:
        """The qubit an operand names: an expression, rounded to an integer as
        a subscript is, or an element of a register, data[i]. It must be below
        n_qubits (QUBITS when not given)."""
        limit = n_qubits if n_qubits is not None else self.num_qubits
        try:
            m = _RE_ELEMENT.match(arg.strip())
            if m is None:
                value = self._eval_operand(arg)
                q = round_half_even(value)
                if abs(value - q) > 1e-6:
                    raise QubasicRangeError(f"QUBIT {arg.strip()} IS {value:.6g}, not a whole number "
                                            "(an angle comes before the qubits: RY PI/3, 0)")
            else:
                name = m.group(1).lower()
                if name not in self.registers:
                    raise QubasicRangeError(f"UNKNOWN REGISTER: {name}")
                start, size = self.registers[name]
                index = round_half_even(self._eval_operand(m.group(2)))
                if not 0 <= index < size:
                    raise QubasicRangeError(f"{name}[{index}] OUT OF RANGE (size={size})")
                q = start + index
        except (MidCircuitRead, QubasicRangeError):
            raise
        except Exception:
            raise ValueError(f"CANNOT RESOLVE QUBIT: {arg}") from None
        if q < 0 or q >= limit:
            raise QubasicRangeError(f"QUBIT {q} OUT OF RANGE (0-{limit-1})")
        return q

    def _qubit_list(self, text: str, run_vars: MutableMapping[str, Any] | None = None,
                    limit: int | None = None) -> list[int]:
        """The qubits a list names, in its order: every qubit when it is empty,
        else items separated by commas or, without one, by spaces. An item is
        a qubit (_resolve_qubit), a whole register, or a range, lo-hi between
        two numbers or a TO b between two expressions, either end first."""
        n = limit if limit is not None else self.num_qubits
        if '->' in text:
            qubit, _, name = text.partition('->')
            raise ValueError(f"MEASURE counts qubits into the histogram; MEAS {qubit.strip()} -> {name.strip()} "
                             "puts one into a variable")
        items = [part.strip() for part in split_operands(text, 1)]
        if len(items) > 1 and ',' not in text and _RE_QUBIT_RANGE.match(text.strip()):
            items = [text.strip()]
        if not items:
            return list(range(n))
        qubits: list[int] = []
        for item in items:
            span = _RE_QUBIT_RANGE.match(item)
            if span:
                a, b = (self._resolve_qubit(end, n_qubits=n) for end in span.groups() if end is not None)
                qubits.extend(range(a, b + 1) if a <= b else range(a, b - 1, -1))
            elif item.lower() in self.registers and item not in (self.variables if run_vars is None else run_vars):
                start, size = self.registers[item.lower()]
                qubits.extend(range(start, start + size))
            else:
                qubits.append(self._resolve_qubit(item, n_qubits=n))
        return qubits

    def _apply_gate(self, qc: QuantumCircuit, gate_name: str, params: list[float], qubits: list[int]) -> None:
        """Apply a gate to the quantum circuit."""
        n = qc.num_qubits
        for q in qubits:
            if q < 0 or q >= n:
                raise QubasicRangeError(
                    f"QUBIT {q} OUT OF RANGE (0-{n-1}) in {gate_name}"
                )
        method_name = self._GATE_DISPATCH.get(gate_name)
        if method_name:
            method = getattr(qc, method_name)
            method(*params, *qubits)
        elif gate_name in self._custom_gates:
            from qiskit.circuit.library import UnitaryGate
            qc.append(UnitaryGate(self._custom_gates[gate_name]), qubits)
        else:
            raise ValueError(f"GATE {gate_name} NOT IMPLEMENTED")

    def run_immediate(self, line: str) -> None:
        """Execute a single gate command immediately.

        Uses the same _exec_line pipeline as cmd_run for consistency.
        """
        # In LOCC mode, handle @register prefix via the numpy engine. Split
        # colon-compound @REG lines so each gate is applied (a single @REG line
        # is just the one-part case); a bare @REG line keeps prior behavior.
        if self.locc_mode and self.locc and line.strip().startswith('@'):
            parts = self._split_colon_stmts(line) if ':' in line else [line.strip()]
            for part in parts:
                m = RE_AT_REG_LINE.match(part)
                if not m:
                    self.io.writeln(f"?BAD @register statement: {part}")
                    continue
                reg = m.group(1).upper()
                gate_stmt = m.group(2).strip()
                if reg not in self.locc.names:
                    self.io.writeln(f"?UNKNOWN REGISTER: {reg} (have {', '.join(self.locc.names)})")
                    return
                self._locc_apply_gate(reg, gate_stmt)
            self._locc_state()
            return
        if line.strip().startswith('@'):
            self.io.writeln("?@register syntax requires LOCC mode (try: LOCC <n1> <n2>)")
            return
        # Compile the line as a one-line program and run it through the same
        # statement pipeline as RUN, on from where the prompt's last gate left off.
        from qubasic_core.engine import ExecContext
        from qubasic_core.parser import compile_program
        first = line.split(None, 1)[0].upper()
        if first in ('GOTO', 'GOSUB'):
            raise ValueError(f"{first} works inside a program; RUN n starts the program at line n")
        qc = self._prompt_qc.copy() if self._prompt_qc is not None else QuantumCircuit(self.num_qubits)
        before = done = len(qc.data)
        prog = compile_program({0: line})
        self._forget_bits()
        ctx = ExecContext(sorted_lines=prog, ip=0, run_vars=Scope(self.variables), qc=qc)
        measured: list[str] = []
        while ctx.ip < len(prog):
            ctx.iteration_count += 1
            if ctx.iteration_count > self._loop_limit():
                raise RuntimeError(f"LOOP LIMIT ({self._max_iterations}) — possible infinite loop")
            parsed = prog.stmts[ctx.ip]
            if isinstance(parsed, MeasureStmt):
                measured.append(parsed.qubits)
            try:
                result = self._exec_line(prog.texts[ctx.ip], parsed=parsed, ctx=ctx)
            except ProgramEnd:
                break
            if self._bit_targets:                  # what follows a MEAS on the line reads its outcome
                self._run_prompt(qc, done)
                done = len(qc.data)
            if result is ExecResult.END:
                break
            self._advance(ctx, result)
        if len(qc.data) > done:
            self._run_prompt(qc, done)
        # A classical statement typed at the prompt (PRINT, an IF whose clause
        # printed, ...) adds no operation and has written its own output.
        if any(inst.operation.name != 'barrier' for inst in qc.data[before:]):
            self._show_prompt()
        for qubits in measured:
            self._measure_now(qubits)

    def _restart_prompt(self) -> None:
        """The next gate typed at the prompt acts on |0...0>."""
        self._prompt_qc = None
        self._prompt_from = None
        self._prompt_steps = []

    def _run_prompt(self, qc: QuantumCircuit, start: int) -> None:
        """Take the prompt's state through the operations of qc from `start`
        on, the ones before having acted; a bit they measure keeps the
        outcome, and the state goes on from it. _prompt_from is the last
        state known (|0...0> when None) and _prompt_steps what has acted
        since: nothing, unless the state is mixed or too large to hold."""
        from qiskit.quantum_info import Statevector
        from qiskit_aer.library import SetStatevector

        from qubasic_core import simtools as cap
        from qubasic_core.simulator import _has_channel
        run = qc.copy_empty_like()
        if self._prompt_from is not None:
            run.append(SetStatevector(Statevector(self._prompt_from)), list(range(qc.num_qubits)))
        steps = [*self._prompt_steps, *qc.data[start:]]
        for inst in steps:
            run.append(inst)
        self._prompt_qc, self._prompt_steps = qc, steps
        self.last_circuit, self._state_from, self._one_shot = qc, 'prompt', False
        self.last_sv = self._last_density = self._last_density_qc = self._last_tableau = None
        if _has_channel(run) or self._defects_idle(run):
            self._last_density_qc = run
            return
        if not cap.fits(cap.aer_peak_bytes(self.num_qubits, 'statevector', self.sim_precision, 'end')):
            return
        run.save_statevector(label='qb_state')
        backend = self._make_backend('statevector')
        result = backend.run(self._compile(run, backend), **{**self._run_kwargs(), 'shots': 1}).result()
        if self._bit_targets:
            outcome = int(next(iter(result.data()['counts'])), 16)
            targets = self._bit_targets
            self._forget_bits()
            for target, creg in targets:
                self._write_lvalue(target, Bit(outcome >> qc.find_bit(creg[0]).index & 1))
        self.last_sv = np.asarray(result.data()['qb_state'].data)
        state = self.last_sv.astype(complex)
        self._prompt_from, self._prompt_steps = state / np.linalg.norm(state), []

    def _show_prompt(self) -> None:
        """Show the state the prompt's gates have made."""
        from qubasic_core import simtools as cap
        if self.last_sv is not None:
            self._print_sv_compact(self.last_sv)
        elif self._last_density_qc is not None:
            self.io.writeln("  (the state is mixed: DENSITY shows it)")
        else:
            peak = cap.aer_peak_bytes(self.num_qubits, 'statevector', self.sim_precision, 'end')
            self.io.writeln(f"  (applied; a {self.num_qubits}-qubit state needs "
                            f"~{cap.fmt_gb(peak)}, so it is not shown)")

    def _measure_now(self, text: str) -> None:
        """MEASURE at the prompt: a histogram of SHOTS measurements of the
        current state, which stays as it is."""
        from qubasic_core.simtools import _sample_counts, is_mixed, populations
        state = self._active_state
        if state is None:
            self.io.writeln("?NOTHING TO MEASURE YET: type a gate first, or give MEASURE a line number and RUN the program")
            return
        qubits = list(dict.fromkeys(self._qubit_list(text))) if text else None
        n = self.num_qubits
        counts: dict[str, int] = {}
        for key, count in _sample_counts(np.sqrt(populations(state)) if is_mixed(state) else state, n, self.shots).items():
            key = ''.join(key[n - 1 - q] for q in reversed(qubits)) if qubits else key
            counts[key] = counts.get(key, 0) + count
        self.last_counts = counts
        self._hist_of = (counts, qubits)
        self.print_histogram(counts, qubits)

    def _gate_info(self, name: str) -> tuple[int, int] | None:
        """Look up (n_params, n_qubits) for a gate name.

        Checks the global GATE_TABLE first, then instance-local custom gates.
        Returns None if the gate is unknown.
        """
        if name in GATE_TABLE:
            return GATE_TABLE[name]
        if name in self._custom_gates:
            matrix = self._custom_gates[name]
            n_qubits = int(np.log2(matrix.shape[0]))
            return (0, n_qubits)
        return None


# ---------------------------------------------------------------------------
# Quantum statements: mid-circuit and basis measurements, RESET, SYNDROME, the
# SAVE_* recorders, SET_STATE and SET_DENSITY, APPLY_CIRCUIT, and POKE and SYS
# with EVOLVE and APPLYCHANNEL, registered in _QUANTUM_STATEMENTS.
# ---------------------------------------------------------------------------

def _resolve_named_state(name: str, n_qubits: int) -> np.ndarray:
    dim = 2 ** n_qubits
    sv = np.zeros(dim, dtype=complex)
    if name == '|0>':
        sv[0] = 1.0
    elif name == '|1>':
        if dim < 2:
            raise ValueError(f"State |1> requires at least 1 qubit (dim >= 2), got dim={dim}")
        sv[1] = 1.0
    elif name == '|+>':
        if dim < 2:
            raise ValueError(f"State |+> requires at least 1 qubit (dim >= 2), got dim={dim}")
        sv[0] = 1.0 / np.sqrt(2)
        sv[1] = 1.0 / np.sqrt(2)
    elif name == '|->':
        if dim < 2:
            raise ValueError(f"State |-> requires at least 1 qubit (dim >= 2), got dim={dim}")
        sv[0] = 1.0 / np.sqrt(2)
        sv[1] = -1.0 / np.sqrt(2)
    elif name == '|BELL>':
        sv[0] = 1.0 / np.sqrt(2)
        sv[dim - 1] = 1.0 / np.sqrt(2)
    elif name == '|GHZ>':
        sv[0] = 1.0 / np.sqrt(2)
        sv[dim - 1] = 1.0 / np.sqrt(2)
    elif name == '|GHZ3>':
        if dim >= 8:
            sv[0] = 1.0 / np.sqrt(2)
            sv[7] = 1.0 / np.sqrt(2)
        else:
            sv[0] = 1.0  # fallback to |0>
    elif name == '|GHZ4>':
        if dim >= 16:
            sv[0] = 1.0 / np.sqrt(2)
            sv[15] = 1.0 / np.sqrt(2)
        else:
            sv[0] = 1.0  # fallback to |0>
    elif name in ('|W>', '|W3>'):
        if dim >= 8:
            sv[1] = 1.0 / np.sqrt(3)
            sv[2] = 1.0 / np.sqrt(3)
            sv[4] = 1.0 / np.sqrt(3)
        else:
            # fallback: equal superposition of available states
            sv[:] = 1.0 / np.sqrt(dim)
    else:
        sv[0] = 1.0
    return sv


def _named_state_fits(name: str, n_qubits: int) -> bool:
    """Whether a named SET_STATE target fits the current qubit count."""
    dim = 2 ** n_qubits
    need = {'|1>': 2, '|+>': 2, '|->': 2, '|GHZ3>': 8, '|GHZ4>': 16,
            '|W>': 8, '|W3>': 8}
    return dim >= need.get(name.upper(), 1)


class QuantumStatementMixin(SimulationHost):
    """The keyword statements that act on qubits."""

    # Mid-circuit measurement returns this value in Qiskit circuit-build mode.
    # Qiskit defers measurement to simulation time, so the variable cannot hold
    # the actual outcome during circuit construction. For classical feedforward,
    # use LOCC mode with SEND instead.
    MEAS_CIRCUIT_MODE_VALUE = 0

    def _try_exec_meas(self, stmt: str, qc: QuantumCircuit, run_vars: MutableMapping[str, Any], *, backend: CircuitBackend | None = None) -> bool:
        """Handle MEAS qubit -> var (mid-circuit measurement).

        In standard Aer mode this is a real dynamic-circuit measurement: the
        qubit is measured into a classical register recorded under `var`, which a
        later ``IF var THEN <gate>`` turns into a Qiskit if_test (feedforward) at
        build time. In LOCC mode it routes through the numpy engine as before.
        """
        m = RE_MEAS.match(stmt)
        if not m:
            # Bare MEAS (no "-> bit") is the classic confusion with MEASURE:
            # MEAS is a mid-circuit measurement that must name a classical bit,
            # MEASURE collapses qubits into the result histogram.
            if re.match(r'MEAS\b', stmt, re.IGNORECASE):
                raise ValueError(
                    "MEAS needs a target bit: MEAS <qubit> -> <bit> "
                    "(mid-circuit measurement used by IF). To collapse qubits "
                    "into the result histogram, use MEASURE <qubit>.")
            return False
        qubit = self._resolve_qubit(m.group(1))
        target = self._lvalue(m.group(2), run_vars)
        if self._live is not None:
            self._write_lvalue(target, Bit(self._live.measure(qubit)), run_vars)
        else:
            self._measure_into_bit(qc, qubit, target, 'mc', run_vars)
        return True

    def _measure_into_bit(self, qc: QuantumCircuit, qubit: int, target: LValue, prefix: str,
                          run_vars: MutableMapping[str, Any]) -> None:
        """Measure `qubit` into a fresh one-bit register for `target`, so
        IF bit THEN ... compiles to feedforward on this outcome. Measuring into
        the same name again (in a loop) gets a new register; IF reads the
        latest."""
        from qiskit.circuit import ClassicalRegister
        base = f"{prefix}_{target.name.rstrip('$%!#&')}"
        taken = {r.name for r in qc.cregs}
        name, k = base, 1
        while name in taken:
            name, k = f'{base}_{k}', k + 1
        creg = ClassicalRegister(1, name)
        self._write_lvalue(target, Bit(self.MEAS_CIRCUIT_MODE_VALUE), run_vars)
        qc.add_register(creg)
        qc.measure(qubit, creg[0])
        self._classical_bits[target.name if target.subs is None else f'{target.name}('] = creg
        self._bit_targets.append((target, creg))

    def _try_exec_reset(self, stmt: str, qc: QuantumCircuit, run_vars: MutableMapping[str, Any], *, backend: CircuitBackend | None = None) -> bool:
        """RESET q, ... returns qubits to |0>; RESET alone closes every file."""
        if stmt.strip().upper() == 'RESET':
            for handle in list(self.files.handles):
                self._close_file(handle)
            return True
        m = RE_RESET.match(stmt)
        if not m:
            return False
        for qubit in self._qubit_list(m.group(1), run_vars):
            if self._live is not None:
                self._live.reset(qubit)
            else:
                qc.reset(qubit)
        return True

    def _try_exec_measure_basis(self, stmt: str, qc: QuantumCircuit, run_vars: MutableMapping[str, Any],
                               *, backend: CircuitBackend | None = None) -> bool:
        """MEASURE_X/Y/Z q, ... — measurement in a non-computational basis,
        into mx_q, my_q or mz_q."""
        m = RE_MEASURE_BASIS.match(stmt)
        if not m:
            return False
        basis = m.group(1).upper()
        rotation = {'X': ['H'], 'Y': ['SDG', 'H'], 'Z': []}[basis]
        live = self._live
        for qubit in self._qubit_list(m.group(2), run_vars):
            target = LValue(f"m{basis.lower()}_{qubit}")
            if live is not None:
                live.flush()
                for g in rotation:
                    live.apply_named(g, (), [qubit])
                self._write_lvalue(target, Bit(live.measure(qubit)), run_vars)
                continue
            for g in rotation:
                self._apply_gate(qc, g, [], [qubit])
            self._measure_into_bit(qc, qubit, target, 'meas', run_vars)
        return True

    _PAULI_TO_CONTROLLED = {'X': 'CX', 'Y': 'CY', 'Z': 'CZ'}

    def _try_exec_syndrome(self, stmt: str, qc: QuantumCircuit, run_vars: MutableMapping[str, Any],
                           *, backend: CircuitBackend | None = None) -> bool:
        """Handle SYNDROME — non-destructive stabilizer measurement via ancilla."""
        parsed = self._parse_syndrome(stmt, run_vars)
        if parsed is None:
            return False
        pauli_str, qubits, var = parsed
        target = self._lvalue(var, run_vars)
        anc = self.num_qubits - 1
        if anc in qubits:
            raise ValueError(
                f"Qubit {anc} needed as ancilla but appears in stabilizer. "
                f"Increase QUBITS by 1.")
        gates = [('H', [anc])] + [(self._PAULI_TO_CONTROLLED[p], [anc, q])
                                  for p, q in zip(pauli_str, qubits) if p != 'I'] + [('H', [anc])]
        live = self._live
        if live is not None:
            live.flush()
            for g, qs in gates:
                live.apply_named(g, (), qs)
            self._write_lvalue(target, Bit(live.measure(anc)), run_vars)
            live.reset(anc)
            return True
        for g, qs in gates:
            self._apply_gate(qc, g, [], qs)
        self._measure_into_bit(qc, anc, target, 'synd', run_vars)
        qc.reset(anc)
        return True

    def _try_exec_delay(self, stmt: str, qc: QuantumCircuit, run_vars: MutableMapping[str, Any]) -> bool:
        """DELAY q[, q ...], microseconds: leave qubits idle. An ideal run is
        unchanged; a device model, a NOISE DEFECT and a QPU run decohere
        them, in a live run as in a circuit."""
        m = re.match(r'DELAY\s+(.+)$', stmt, re.IGNORECASE)
        if not m:
            return False
        parts = self._split_arg_list(m.group(1))
        if len(parts) < 2:
            raise ValueError("DELAY q[, q ...], microseconds")
        us = float(self._eval_with_vars(parts[-1], run_vars))
        if us < 0:
            raise ValueError(f"DELAY of {us:g} us is negative")
        for q in self._qubit_list(', '.join(parts[:-1]), run_vars):
            if us > 0:
                qc.delay(us, q, unit='us')
        return True

    def _try_exec_apply_circuit(self, stmt: str, qc: QuantumCircuit, *, backend: CircuitBackend | None = None) -> bool:
        """Handle APPLY_CIRCUIT name [@offset] inside program execution."""
        m = re.match(r'APPLY_CIRCUIT\s+([\w.]+)(.*)$', stmt, re.IGNORECASE)
        if not m:
            return False
        if m.group(1).upper() not in self.subroutines:
            raise ValueError(f"UNDEFINED CIRCUIT: {m.group(1).upper()}")
        self._apply_gate_str(m.group(1) + m.group(2), qc, backend=backend)
        return True

    def _try_exec_save_expect(self, stmt: str, qc: QuantumCircuit, run_vars: MutableMapping[str, Any]) -> bool:
        """SAVE_EXPECT <pauli> <qubits> -> <var> — inline expectation value.

        Also accepts a declared HAMILTONIAN name with no qubit list
        (SAVE_EXPECT HM -> e), recording <HM> for VQE cost functions."""
        from qubasic_core.parser import RE_SAVE_EXPECT
        m = RE_SAVE_EXPECT.match(stmt)
        if not m:
            return False
        pauli_str, var = m.group(1).upper(), m.group(3)
        with self._recording('SAVE_EXPECT'):
            op = self._saved_observable(pauli_str, m.group(2), run_vars)
            if self._live is not None:
                # Live run: the value at this point of this shot (mean over
                # shots once the run ends).
                val = self._live.expectation(op)
                self._record_save('exp', var, val)
                self._store_var(var, val, run_vars)
                return True
            qc.save_expectation_value(op, list(range(self.num_qubits)), label=f'exp_{var}')
            self._hold_place(var)
        return True

    @contextmanager
    def _recording(self, statement: str) -> Iterator[None]:
        """A SAVE_* statement that cannot record says why, and the run goes on."""
        try:
            yield
        except Exception as e:
            if self._live_needed:
                raise
            self.io.writeln(f"?{statement} ERROR: {explain(e)}")

    def _saved_observable(self, name: str, listed: str, run_vars: MutableMapping[str, Any]) -> Any:
        """The operator SAVE_EXPECT and ESTIMATE read, over every qubit: a
        HAMILTONIAN by name, or a Pauli string whose letters go with the
        qubits listed (with qubits 0, 1, ... when none is)."""
        from qiskit.quantum_info import SparsePauliOp
        n = self.num_qubits
        if not listed and name in getattr(self, '_hamiltonians', {}):
            op = self._hamiltonians[name]
            if op.num_qubits != n:
                raise ValueError(f"HAMILTONIAN {name} is {op.num_qubits}-qubit but QUBITS is {n}")
            return op
        if not set(name) <= set('IXYZ'):
            raise ValueError(f"{name} is not a Pauli string or a HAMILTONIAN")
        qubits = self._qubit_list(listed, run_vars) if listed else list(range(len(name)))
        if len(name) != len(qubits) or len(set(qubits)) != len(qubits):
            raise ValueError(f"{name} needs {len(name)} different qubit(s), got {len(qubits)}")
        if len(qubits) > n:
            raise ValueError(f"{name} needs {len(name)} qubits; QUBITS is {n}")
        letters = ['I'] * n
        for letter, q in zip(name, qubits):
            letters[n - 1 - q] = letter
        return SparsePauliOp(''.join(letters))

    def _hold_place(self, var: str) -> None:
        """A SAVE_* variable while the circuit is built: what it held before,
        so that a run again leaves the last results readable, or 0. The run
        fills in its value (_extract_save_results)."""
        self.variables.setdefault(var, 0)

    def _try_exec_save_probs(self, stmt: str, qc: QuantumCircuit, run_vars: MutableMapping[str, Any]) -> bool:
        """SAVE_PROBS <qubits> -> <var> — inline probability snapshot."""
        from qubasic_core.parser import RE_SAVE_PROBS
        m = RE_SAVE_PROBS.match(stmt)
        if not m:
            return False
        var = m.group(2)
        with self._recording('SAVE_PROBS'):
            qubits = self._qubit_list(m.group(1), run_vars)
            if len(set(qubits)) != len(qubits):
                raise ValueError("the same qubit twice")
            if self._live is not None:
                probs = self._live.probabilities(qubits)
                self._record_save('prob', var, probs)
                self.variables[var] = probs
                self.arrays[var] = probs.tolist()
                return True
            qc.save_probabilities(qubits, label=f'prob_{var}')
            self._hold_place(var)
        return True

    def _try_exec_save_amps(self, stmt: str, qc: QuantumCircuit, run_vars: MutableMapping[str, Any]) -> bool:
        """SAVE_AMPS <indices> -> <var> — save specific amplitudes by index."""
        from qubasic_core.parser import RE_SAVE_AMPS
        m = RE_SAVE_AMPS.match(stmt)
        if not m:
            return False
        var = m.group(2)
        with self._recording('SAVE_AMPS'):
            dim = 1 << self.num_qubits
            indices = [round_half_even(self._eval_operand(item, run_vars)) for item in split_operands(m.group(1), 1)]
            for index in indices:
                if not 0 <= index < dim:
                    raise ValueError(f"index {index} is outside 0-{dim - 1}")
            if self._live is not None:
                amps = self._live.amplitudes(indices)
                self._record_save('amp', var, amps)
                self.variables[var] = amps
                self.arrays[var] = [complex(a) for a in amps]
                return True
            qc.save_amplitudes(indices, label=f'amp_{var}')
            self._hold_place(var)
        return True

    def _state_from_spec(self, spec: str) -> np.ndarray:
        """The normalized statevector SET_STATE describes: a letter 0, 1, + or
        - for each qubit in the display's order (|01>), a named state (|0>,
        |1>, |+>, |->, |BELL>, |GHZ>, |GHZ3>, |GHZ4>, |W>, |W3>) or a list of
        amplitudes, rescaled to unit norm with a note when it is not."""
        dim = 2 ** self.num_qubits
        name = spec.strip().upper()
        if name in self._NAMED_STATES:
            if not _named_state_fits(name, self.num_qubits):
                raise ValueError(f"{name} needs more qubits than {self.num_qubits}")
            sv = _resolve_named_state(name, self.num_qubits)
        elif re.fullmatch(r'\|[01+-]+>', name):
            letters = name[1:-1]
            if len(letters) != self.num_qubits:
                raise ValueError(f"{spec.strip()} names {len(letters)} qubit(s) and there are {self.num_qubits}: write "
                                 "one of 0, 1, + and - for each")
            parts = {'0': [1, 0], '1': [0, 1], '+': [1, 1], '-': [1, -1]}
            order = letters[::-1] if getattr(self, '_endian_big', False) else letters
            sv = functools.reduce(np.kron, [np.array(parts[c], dtype=complex) for c in order])
            sv = sv / np.linalg.norm(sv)
        elif name[:1] == '|':
            raise ValueError(f"no state is called {spec.strip()}: use one of 0, 1, + and - for each qubit, as in |01>, "
                             f"or {', '.join(self._NAMED_STATES[4:])}")
        else:
            sv = np.array(self._parse_matrix(spec), dtype=complex).ravel()
        if len(sv) != dim:
            raise ValueError(f"State vector length {len(sv)} != 2^{self.num_qubits} = {dim}")
        norm = float(np.sum(np.abs(sv) ** 2))
        if norm < 1e-12:
            raise ValueError("the state vector is zero")
        if abs(norm - 1.0) > 1e-6:
            sv = sv / np.sqrt(norm)
            self.io.writeln(f"  (normalized: ||sv||={norm:.6f} -> 1.0)")
        return sv

    def _try_exec_set_state(self, stmt: str, qc: QuantumCircuit) -> bool:
        """SET_STATE |name> | [amplitudes] — inject a state at this point of
        the circuit (see _state_from_spec)."""
        from qubasic_core.parser import RE_SET_STATE
        m = RE_SET_STATE.match(stmt)
        if not m:
            return False
        from qiskit.quantum_info import Statevector
        from qiskit_aer.library import SetStatevector
        try:
            sv = self._state_from_spec(m.group(1))
        except Exception as e:
            raise ValueError(f"SET_STATE: {explain(e)}") from None
        qc.append(SetStatevector(Statevector(sv)), list(range(self.num_qubits)))
        return True

    def cmd_set_state(self, rest: str) -> None:
        """SET_STATE <state> — set the statevector immediately (stores for next RUN)."""
        if not rest.strip():
            self.io.writeln("?USAGE: SET_STATE |+> or SET_STATE [0.707, 0, 0, 0.707]")
            return
        try:
            sv = self._state_from_spec(rest)
            self.last_sv = sv
            # Persist so the next RUN starts from this state (prepended at build).
            self._pending_set_state = sv
            self._restart_prompt()
            self._prompt_from, self._state_from, self._one_shot = sv, 'prompt', False
            self.io.writeln(f"STATE SET ({self.num_qubits} qubits): RUN and the gates typed here start from it")
        except Exception as e:
            self.io.writeln(f"?SET_STATE ERROR: {explain(e)}")

    def cmd_set_density(self, rest: str) -> None:
        """SET_DENSITY [[...]] — inject a mixed state (density matrix) for the next RUN.

        Accepts a 2^n x 2^n Hermitian, unit-trace, positive-semidefinite matrix
        (e.g. [[0.5,0],[0,0.5]] for the maximally mixed qubit). Switches the
        method to density_matrix; STATE is unavailable for a mixed state, but
        DENSITY and the measurement histogram reflect it."""
        expr = rest.strip()
        if not expr:
            self.io.writeln("?USAGE: SET_DENSITY [[a,b],[c,d]]  (2^n x 2^n, Hermitian, trace 1)")
            return
        try:
            rho = np.array(self._parse_matrix(expr), dtype=complex)
            dim = 2 ** self.num_qubits
            if rho.shape != (dim, dim):
                raise ValueError(f"matrix is {rho.shape}, need ({dim}, {dim}) for {self.num_qubits} qubit(s)")
            if not np.allclose(rho, rho.conj().T, atol=1e-6):
                raise ValueError("matrix is not Hermitian")
            tr = complex(np.trace(rho))
            if abs(tr - 1.0) > 1e-6:
                if abs(tr) < 1e-12:
                    raise ValueError("matrix has zero trace")
                rho = rho / tr
                self.io.writeln(f"  (normalized: trace {tr.real:.4f} -> 1.0)")
            evals = np.linalg.eigvalsh(rho)
            if evals.min() < -1e-6:
                raise ValueError(f"matrix is not positive semidefinite (min eigenvalue {evals.min():.4f})")
            self._pending_set_density = rho
            self._pending_set_state = None
            self.last_sv = None
            self.sim_method = 'density_matrix'
            self._circuit_cache_key = None
            purity = float(np.real(np.trace(rho @ rho)))
            self.io.writeln(f"DENSITY MATRIX SET ({self.num_qubits} qubits, purity {purity:.4f}) "
                            f"— applied on next RUN (method=density_matrix)")
        except Exception as e:
            self.io.writeln(f"?SET_DENSITY ERROR: {explain(e)}")

    def cmd_apply_circuit(self, rest: str) -> None:
        """APPLY_CIRCUIT name [@offset] — apply a circuit macro."""
        name = re.match(r'[\w.]*', rest).group().upper()    # type: ignore[union-attr]
        if not name:
            self.io.writeln("?USAGE: APPLY_CIRCUIT <name> [@offset]")
            return
        if name not in self.subroutines:
            self.io.writeln(f"?UNDEFINED CIRCUIT: {name}")
            return
        self.run_immediate(rest)

    # Keyword statements on qubits, merged into _STMT_KEYWORDS by the terminal;
    # each handler is (self, stmt, qc, run_vars, backend) -> handled.
    _QUANTUM_STATEMENTS: dict[str, tuple[Any, ...]] = {
        'MEAS': (lambda s, st, qc, rv, b: s._try_exec_meas(st, qc, rv, backend=b),),
        'RESET': (lambda s, st, qc, rv, b: s._try_exec_reset(st, qc, rv, backend=b),),
        **dict.fromkeys(('MEASURE_X', 'MEASURE_Y', 'MEASURE_Z'), (
            lambda s, st, qc, rv, b: s._try_exec_measure_basis(st, qc, rv, backend=b),)),
        'SYNDROME': (lambda s, st, qc, rv, b: s._try_exec_syndrome(st, qc, rv, backend=b),),
        'EVOLVE': (lambda s, st, qc, rv, b: s._try_exec_evolve(st, qc, rv, backend=b),),
        'APPLYCHANNEL': (lambda s, st, qc, rv, b: s._try_exec_applychannel(st, qc, rv, backend=b),),
        'POKE': (lambda s, st, qc, rv, b: s._try_exec_poke(st, rv),),
        'WAIT': (lambda s, st, qc, rv, b: s._try_exec_wait(st, rv),),
        'SYS': (lambda s, st, qc, rv, b: s._try_exec_sys(st),),
        'SAVE_EXPECT': (lambda s, st, qc, rv, b: s._try_exec_save_expect(st, qc, rv),),
        'SAVE_PROBS': (lambda s, st, qc, rv, b: s._try_exec_save_probs(st, qc, rv),),
        'SAVE_AMPS': (lambda s, st, qc, rv, b: s._try_exec_save_amps(st, qc, rv),),
        'SET_STATE': (lambda s, st, qc, rv, b: s._try_exec_set_state(st, qc),),
        'APPLY_CIRCUIT': (lambda s, st, qc, rv, b: s._try_exec_apply_circuit(st, qc, backend=b),),
        'DELAY': (lambda s, st, qc, rv, b: s._try_exec_delay(st, qc, rv),),
    }

    _NAMED_STATES = ('|0>', '|1>', '|+>', '|->', '|BELL>', '|GHZ>', '|GHZ3>', '|GHZ4>', '|W>', '|W3>')
