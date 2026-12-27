"""QUBASIC terminal: Engine, which initializes every layer's state, and
the terminal, which composes Engine with every layer's mixins and keeps the
REPL, the command tables and the merged keyword-statement table.

RUN (RunCommandMixin.cmd_run) runs a program through one of four execution
paths, all driven by the statement list parser.compile_program produces, and
shows the RunReport the path returns:

    circuit build   RunPipelineMixin._simulate -> ExecutorMixin.build_circuit
                    -> a Qiskit circuit on Aer (dynamic IF on MEAS bits)
    live            LiveMixin: shot by shot on a numpy state, for programs
                    that read measurement results as numbers
    LOCC            LOCCExecutionMixin: numpy registers with SEND and SHARE
    encoded         EncodedMixin: LQUBITS logical qubits, simulated encoded
                    or on a modeled logical channel

Control flow, assignments and the keyword statements are shared by all four
(interpreter.py); gate application differs.
"""

from __future__ import annotations

import warnings as _warnings

# Quiet the third-party dependency-version notice (urllib3/chardet) that
# qiskit's transitive imports emit, so it doesn't precede the banner.
_warnings.filterwarnings('ignore', message=r".*match a supported version.*")

import re
import sys
import textwrap
import threading
import time
from collections import OrderedDict
from typing import TYPE_CHECKING, Any, Callable

import numpy as np
from qiskit import transpile
from qiskit_aer import AerSimulator

from qubasic_core.algorithms import (
    EstimationMixin,
    FactoringMixin,
    HHLMixin,
    OptimizeMixin,
    OracleMixin,
    PhaseMixin,
    PrimitivesMixin,
    QMLMixin,
    VariationalMixin,
)
from qubasic_core.analysis import AnalysisMixin, AssistMixin, ExportMixin, tip_of_the_day
from qubasic_core.benchmarking import BenchmarkingMixin, HardwareMixin, ResourceMixin
from qubasic_core.circuits import ExecutorMixin, QuantumStatementMixin
from qubasic_core.devices import FileIOMixin, GraphicsMixin, ScreenMixin, SoundMixin
from qubasic_core.display import (
    BANNER_ART,
    HELP_START,
    HELP_TEXT,
    DisplayMixin,
    RunCommandMixin,
    StateDisplayMixin,
    SweepMixin,
    VisualizeMixin,
)
from qubasic_core.editing import EditingMixin, EditorState, PersistenceMixin, ProgramMgmtMixin
from qubasic_core.engine import (
    DEFAULT_QUBITS,
    DEFAULT_SHOTS,
    MAX_LOOP_ITERATIONS,
    MAX_UNDO_STACK,
    IOPort,
    QubasicError,
    ServicesMixin,
    StdIOPort,
    explain,
)
from qubasic_core.expression import ExpressionMixin, NameTable, StringMixin, SymbolState, VariableMixin
from qubasic_core.host import HostState
from qubasic_core.interpreter import (
    ClassicMixin,
    ControlFlowMixin,
    DebugMixin,
    StatementMixin,
    SubroutineMixin,
    merge_statements,
)
from qubasic_core.locc import LOCCMixin
from qubasic_core.logical import EncodedMixin, LatticeMixin, LogicalMixin
from qubasic_core.machine import ConfigMixin, DemoMixin, MemoryMixin, ProfilerMixin
from qubasic_core.noise import MitigationMixin, NoiseMixin, NoiseState
from qubasic_core.parser import GATE_ALIASES, GATE_HELP, GATE_TABLE, RE_LINE_NUM, parse_stmt, strip_comment
from qubasic_core.physics import BosonicMixin, DynamicsMixin, PauliPropMixin, QuditMixin
from qubasic_core.qec import CodesMixin, DecodingMixin, RatesMixin
from qubasic_core.simtools import ram_gb
from qubasic_core.simulator import LiveMixin, RunPipelineMixin, RunStateMixin

if TYPE_CHECKING:
    from qiskit import QuantumCircuit

    from qubasic_core.locc import LOCCEngine


# ---------------------------------------------------------------------------
# QUBASIC engine state: the interpreter's state container.
#
# Engine initializes the program store, variables, arrays, run settings and
# caches. The terminal inherits it together with the mixins that run
# programs and commands, so programs run on a terminal (or through
# qubasic_core.api); Engine alone holds state.
# ---------------------------------------------------------------------------

class Engine(HostState):
    """The interpreter's state: program, variables, arrays, run settings
    and caches (the mixins' _init_* methods add their own)."""

    def __init__(self, *, io: IOPort | None = None) -> None:
        # Program
        self.program: dict[int, str] = {}
        self._parsed: dict[int, Any] = {}
        self.editor = EditorState()

        # Configuration
        self.num_qubits: int = DEFAULT_QUBITS
        self.shots: int = DEFAULT_SHOTS
        self.sim_method: str = 'automatic'
        self.sim_device: str = 'CPU'
        # Amplitude precision for Aer and the numpy engines: 'double'
        # (complex128) or 'single' (complex64, half the memory).
        self.sim_precision: str = 'double'
        self.noise = NoiseState()
        self._device_spec: str | None = None
        self._device_target: Any = None                   # DEVICE IBM: the real device's target
        self._layout: list[int] | None = None             # LAYOUT: the device qubit of each program qubit
        self._seed: int | None = None
        self._max_iterations: int = MAX_LOOP_ITERATIONS

        # Variables and arrays
        self.symbols = SymbolState()
        self.variables: NameTable = self.symbols.variable_table()
        self.arrays: NameTable = self.symbols.array_table()
        # What the next RUN starts from: the variables and arrays as the
        # prompt left them, and the names it has written since.
        self._inputs = self.variables.copy(), self.arrays.copy()
        self.variables.written, self.arrays.written = set(), set()
        self._run_from: int | None = None                 # RUN <line>: where this run starts
        self._next_program: tuple[str, bool] | None = None       # CHAIN or RUN file$: (path, keep the variables)
        # The density matrix of a run that left a mixed state, computed from
        # its measure-free circuit when a command first reads it.
        self._last_density: np.ndarray | None = None
        self._last_density_qc: QuantumCircuit | None = None

        # Subroutines and registers
        self.subroutines: dict[str, Any] = {}
        self.registers: OrderedDict[str, tuple[int, int]] = OrderedDict()

        # Custom gates
        self._custom_gates: dict[str, Any] = {}

        # Execution state
        self._gosub_stack: list[int] = []
        self.step_mode: bool = False
        self.last_counts: dict[str, int] | None = None
        # The last run's statevector. A run that does not keep the state in
        # memory leaves a zero-argument source that computes it on first read
        # (see the last_sv property).
        self._last_sv: Any = None
        self._state_source: Callable[[], Any] | None = None
        self.last_circuit: QuantumCircuit | None = None
        self._circuit_cache_key: Any = None
        self._circuit_cache: tuple[QuantumCircuit, AerSimulator, QuantumCircuit | None] | None = None
        self._pending_set_state: np.ndarray | None = None  # immediate SET_STATE for next RUN
        self._poke_state_prep: dict[Any, Any] = {}  # qubit prep from POKE $0100

        # LOCC
        self.locc: LOCCEngine | None = None
        self.locc_mode: bool = False

        # I/O
        self.io: IOPort = io or StdIOPort()

        # Security
        self.agent_mode: bool = False

        # Timing
        self._start_time: float = time.time()


    def _get_parsed(self, line_num: int) -> Any:
        """Get parsed Stmt for a line, lazily parsing if needed.

        Re-parses if the program text has changed since the last parse.
        """
        raw = self.program.get(line_num, '')
        p = self._parsed.get(line_num)
        if p is None or p.raw != raw:
            p = parse_stmt(raw)
            self._parsed[line_num] = p
        return p

    def clear(self) -> None:
        """Forget the program and everything it defined or left (NEW)."""
        self.program.clear()
        self._parsed.clear()
        self.subroutines.clear()
        self.registers.clear()
        self.variables.clear()
        self.arrays.clear()
        self._inputs = self.variables.copy(), self.arrays.copy()
        self.symbols.forget()
        self.symbols.fns.clear()
        self.symbols.types.clear()
        self.symbols.option_base = 0
        self._last_density = None
        self._last_density_qc = None
        self.last_counts = None
        self.last_sv = None
        self.last_circuit = None
        self._restart_prompt()
        self._state_from = ''
        self._ran = None
        self._circuit_cache_key = None
        self._circuit_cache = None
        self._pending_set_state = None
        self._pending_set_density: Any = None
        self._poke_state_prep = {}


# ═══════════════════════════════════════════════════════════════════════
# The Terminal
# ═══════════════════════════════════════════════════════════════════════

class QubasicTerminal(RunPipelineMixin, StatementMixin, VariableMixin, ConfigMixin, EditingMixin,
                      Engine, ExecutorMixin, ExpressionMixin, DisplayMixin, DemoMixin,
                      LOCCMixin, ControlFlowMixin, FileIOMixin, PersistenceMixin, ExportMixin, AnalysisMixin,
                      SweepMixin, MemoryMixin, StringMixin, ScreenMixin, GraphicsMixin, SoundMixin, ClassicMixin,
                      SubroutineMixin, DebugMixin, ProgramMgmtMixin, ProfilerMixin,
                      NoiseMixin, MitigationMixin, StateDisplayMixin, VisualizeMixin, AssistMixin,
                      PrimitivesMixin, OptimizeMixin, DynamicsMixin, CodesMixin, DecodingMixin, RatesMixin, LogicalMixin,
                      BenchmarkingMixin, EstimationMixin, PhaseMixin, QMLMixin, FactoringMixin, HHLMixin,
                      PauliPropMixin, QuditMixin, BosonicMixin, ResourceMixin, LiveMixin,
                      VariationalMixin, OracleMixin, LatticeMixin, EncodedMixin, RunStateMixin,
                      QuantumStatementMixin, ServicesMixin, RunCommandMixin, HardwareMixin):
    """The QUBASIC session: Engine's state with every layer's mixins.

    Mixins, by layer (each derives from its layer's host in host.py):

        core          ServicesMixin
        language      EditingMixin, ProgramMgmtMixin, PersistenceMixin,
                      VariableMixin, ExpressionMixin, StringMixin,
                      ControlFlowMixin, ClassicMixin, SubroutineMixin,
                      StatementMixin, DebugMixin, FileIOMixin, ScreenMixin,
                      GraphicsMixin, SoundMixin
        simulation    RunStateMixin, RunPipelineMixin, ExecutorMixin,
                      QuantumStatementMixin, LiveMixin, LOCCMixin, NoiseMixin,
                      MitigationMixin, ConfigMixin, MemoryMixin, ProfilerMixin,
                      DemoMixin, DynamicsMixin, PauliPropMixin, QuditMixin,
                      BosonicMixin
        applications  PrimitivesMixin, OptimizeMixin, EstimationMixin,
                      PhaseMixin, QMLMixin, OracleMixin, VariationalMixin,
                      FactoringMixin, HHLMixin, BenchmarkingMixin,
                      ResourceMixin, CodesMixin, DecodingMixin, RatesMixin,
                      LogicalMixin, LatticeMixin, EncodedMixin, HardwareMixin
        presentation  RunCommandMixin, DisplayMixin, StateDisplayMixin,
                      VisualizeMixin, SweepMixin, AnalysisMixin, ExportMixin,
                      AssistMixin

    This class keeps the REPL, the command tables, the merged statement
    table, the hooks only it can implement, HELP, PROBE and the banner.
    """


    def __init__(self) -> None:
        """Initialize the QUBASIC terminal with default configuration."""
        Engine.__init__(self)
        # Subsystem initialization (mixin state)
        self._init_memory()
        self._init_screen()
        self._init_graphics()
        self._init_sound()
        self._init_classic()
        self._init_subs()
        self._init_debug()
        self._init_file_handles()
        self._init_assist()
        self._init_dynamics()
        self._init_mitigation()
        self._init_qudits()
        self._init_bosonic()
        self._init_logical()
        self._init_live()
        self._init_hardware()
        # Device model for transpilation (None = unconstrained, all-to-all).
        self._coupling_map: list[list[int]] | None = None
        self._basis_gates: list[str] | None = None
        # Mid-circuit measurement bits for dynamic (feedforward) circuits,
        # recorded by MEAS and read by IF <bit> THEN ... via if_test.
        self._forget_bits()
        # Pending mixed-state injection (density matrix) for the next RUN.
        self._pending_set_density = None


    # ── REPL ──────────────────────────────────────────────────────────

    _FILE_COMMANDS = ('SAVE', 'LOAD', 'INCLUDE', 'IMPORT', 'CHAIN', 'MERGE', 'LOADQASM')

    def _completions(self, text: str, line: str = '') -> list[str]:
        """Tab completions for `text` on input `line`: .qb file names after a
        command that reads or writes one, otherwise the commands, gates,
        statement keywords, DEF names, variables and registers it begins."""
        words = line.split()
        naming_a_file = (bool(words) and words[0].upper() in self._FILE_COMMANDS
                         and (len(words) > 1 or line.endswith(' ')))
        if naming_a_file:
            import glob
            pattern = text + '*' if text.lower().endswith(('.qb', '.bas')) else text + '*.qb'
            return sorted(glob.glob(pattern))
        from qubasic_core.parser import STATEMENTS
        up = text.upper()
        keywords = set(self._CMD_WITH_ARG) | set(self._CMD_NO_ARG) | set(GATE_TABLE)
        keywords |= {kw.split()[0] for _, kw, _, _ in STATEMENTS if kw[:1].isalpha()}
        names = [k for k in sorted(keywords) if k.startswith(up)]
        names += sorted(s for s in self.subroutines if s.startswith(up))
        names += sorted(v for v in self.variables if v.upper().startswith(up) and not v.startswith('_'))
        names += sorted(r for r in self.registers if r.upper().startswith(up))
        return names

    def _setup_readline(self) -> None:
        """Set up command history and tab completion (readline, or pyreadline3
        on Windows); without either the REPL reads plain lines."""
        import importlib
        try:
            readline: Any = importlib.import_module('readline')
        except ImportError:
            return

        def completer(text: str, state: int) -> str | None:
            try:
                matches = self._completions(text, readline.get_line_buffer())
            except Exception:
                return None
            return matches[state] + ' ' if state < len(matches) else None

        readline.set_completer(completer)
        readline.parse_and_bind('tab: complete')
        readline.set_completer_delims(' \t\n')
        try:                                  # F1-F3 load demos, terminal permitting
            readline.parse_and_bind('"\\eOP": "DEMO BELL\\n"')
            readline.parse_and_bind('"\\eOQ": "DEMO GHZ\\n"')
            readline.parse_and_bind('"\\eOR": "DEMO GROVER\\n"')
        except Exception:
            pass

    @staticmethod
    def _warm_up() -> None:
        """Compile a circuit while the first program is typed: Qiskit loads
        its compiler's plugins, IBM's among them, on first use."""
        try:
            from qiskit import QuantumCircuit, transpile
            transpile(QuantumCircuit(1), basis_gates=['u', 'cx'], optimization_level=1)
        except Exception:
            pass                           # the program's own RUN reports what is wrong

    def repl(self) -> None:
        # Enable VT100 escape sequences on Windows console
        if sys.platform == 'win32':
            try:
                import ctypes
                kernel32 = ctypes.windll.kernel32
                kernel32.SetConsoleMode(kernel32.GetStdHandle(-11), 7)
            except Exception:
                pass
        self.print_banner()
        self.io.writeln(f"  Tip: {tip_of_the_day()}")
        self._setup_readline()
        if sys.stdin is not None and sys.stdin.isatty():
            threading.Thread(target=self._warm_up, daemon=True).start()
        while True:
            try:
                prompt = self._status_prompt() if self._prompt == '] ' else self._prompt
                line = self.io.read_line(prompt).strip()
                if line:
                    self.process(line)
            except KeyboardInterrupt:
                self.io.writeln('')
                continue
            except EOFError:
                self.io.writeln("\nBYE")
                break

    def _remember(self, program: dict[int, str]) -> None:
        """Keep a program for UNDO."""
        self.editor.undo.append(dict(program))
        if len(self.editor.undo) > MAX_UNDO_STACK:
            self.editor.undo.pop(0)

    def process(self, line: str, *, track_undo: bool = True) -> None:
        """Process a line of input (numbered line or immediate command)."""
        # Accumulate TYPE fields when a pending TYPE definition is active
        if self.symbols.pending_type is not None:
            self._accumulate_type_field(line)
            return
        # Line number -> store in program
        m = RE_LINE_NUM.match(line)
        if m:
            num = int(m.group(1))
            content = m.group(2).strip()
            # Save undo state (skip during script/file loading)
            if track_undo:
                self._remember(self.program)
            if content:
                self.program[num] = content
                self._parsed[num] = parse_stmt(content)
            else:
                if num in self.program:
                    del self.program[num]
                    self._parsed.pop(num, None)
                    self.io.writeln(f"DELETED {num}")
            return
        # Immediate command (a trailing ' comment is dropped, as in a program)
        before = dict(self.program)
        try:
            self.dispatch(strip_comment(line))
        finally:
            self._close_program()
            if track_undo and self.program != before and line.split()[:1] and line.split()[0].upper() != 'UNDO':
                self._remember(before)             # NEW, LOAD, DELETE, RENUM and the rest can be undone

    _CMD_NO_ARG = {
        'NEW': 'cmd_new', 'STEP': 'cmd_step',
        'HIST': 'cmd_hist', 'PROBS': 'cmd_probs', 'DEFS': 'cmd_defs',
        'REGS': 'cmd_regs', 'VARS': 'cmd_vars',
        'CIRCUIT': 'cmd_circuit', 'DECOMPOSE': 'cmd_decompose',
        'LOCCINFO': 'cmd_loccinfo',
        'UNDO': 'cmd_undo', 'RAM': 'cmd_ram',
        'BYE': '_quit', 'QUIT': '_quit', 'EXIT': '_quit',
        # Memory
        'MAP': 'cmd_map', 'CATALOG': 'cmd_catalog', 'MONITOR': 'cmd_monitor',
        # Screen
        'CLS': 'cmd_cls', 'PLAY': 'cmd_play',
        # Debug
        'TRON': 'cmd_tron', 'TROFF': 'cmd_troff', 'CONT': 'cmd_cont',
        'HISTORY': 'cmd_history',
        # Program management
        'CHECKSUM': 'cmd_checksum',
        'VERSION': 'cmd_version',
        'PROBE': 'cmd_probe',
        # Classic
        'RESTORE': 'cmd_restore',
        # Characterization
        'PTOMOGRAPHY': 'cmd_ptomography', 'GST': 'cmd_gst',
        'QSTATE': 'cmd_qstate',
    }
    _CMD_WITH_ARG = {
        'RUN': 'cmd_run', 'LIST': 'cmd_list', 'QUBITS': 'cmd_qubits', 'SHOTS': 'cmd_shots',
        'METHOD': 'cmd_method', 'DEF': 'cmd_def', 'REG': 'cmd_reg',
        'LET': 'cmd_let', 'STATE': 'cmd_state', 'BLOCH': 'cmd_bloch',
        'STATUS': 'cmd_status',
        'DEMO': 'cmd_demo', 'DELETE': 'cmd_delete', 'RENUM': 'cmd_renum',
        'SAVE': 'cmd_save', 'LOAD': 'cmd_load', 'SWEEP': 'cmd_sweep',
        'INCLUDE': 'cmd_include', 'EXPORT': 'cmd_export',
        'NOISE': 'cmd_noise', 'EXPECT': 'cmd_expect',
        'ENTROPY': 'cmd_entropy', 'DENSITY': 'cmd_density',
        'CSV': 'cmd_csv', 'LOCC': 'cmd_locc',
        'SEND': 'cmd_send', 'SHARE': 'cmd_share', 'DIR': 'cmd_dir',
        'CLEAR': 'cmd_clear',
        # Memory
        'PEEK': 'cmd_peek', 'POKE': 'cmd_poke', 'SYS': 'cmd_sys', 'DUMP': 'cmd_dump', 'WAIT': 'cmd_wait',
        # Screen
        'SCREEN': 'cmd_screen', 'COLOR': 'cmd_color', 'LOCATE': 'cmd_locate',
        'DISPLAY': 'cmd_display', 'SHOW': 'cmd_show', 'SAVEWAV': 'cmd_savewav', 'AUDIO': 'cmd_audio',
        'FILES': 'cmd_files',
        'PROMPT': 'cmd_prompt',
        # Debug
        'BREAK': 'cmd_breakpoint', 'WATCH': 'cmd_watch', 'PROFILE': 'cmd_profile',
        'REWIND': 'cmd_rewind', 'FORWARD': 'cmd_forward',
        'STATS': 'cmd_stats',
        # Program management
        'AUTO': 'cmd_auto', 'EDIT': 'cmd_edit', 'COPY': 'cmd_copy',
        'MOVE': 'cmd_move', 'FIND': 'cmd_find', 'REPLACE': 'cmd_replace',
        'BANK': 'cmd_bank', 'CHAIN': 'cmd_chain', 'MERGE': 'cmd_merge',
        # File handles
        'OPEN': 'cmd_open', 'CLOSE': 'cmd_close',
        # Module, types, primitives
        'IMPORT': 'cmd_import', 'TYPE': 'cmd_type',
        'SAMPLE': 'cmd_sample', 'ESTIMATE': 'cmd_estimate', 'BENCH': 'cmd_bench',
        'MINIMIZE': 'cmd_minimize', 'GRADIENT': 'cmd_gradient',
        'PRECISION': 'cmd_precision',
        'FIDELITY': 'cmd_fidelity', 'TOMOGRAPHY': 'cmd_tomography', 'RB': 'cmd_rb',
        'COUPLING': 'cmd_coupling', 'BASIS': 'cmd_basis', 'LAYOUT': 'cmd_layout',
        'LOADQASM': 'cmd_loadqasm', 'SAVEPNG': 'cmd_savepng',
        'HAMILTONIAN': 'cmd_hamiltonian', 'LINDBLAD': 'cmd_lindblad',
        'CHANNEL': 'cmd_channel',
        'QEC': 'cmd_qec', 'LOGICAL_ERROR_RATE': 'cmd_logical_error_rate',
        'THRESHOLD': 'cmd_threshold', 'DISTILL': 'cmd_distill', 'LATTICE': 'cmd_lattice',
        'LQUBITS': 'cmd_lqubits',
        'XEB': 'cmd_xeb', 'QVOLUME': 'cmd_qvolume', 'RBINT': 'cmd_rbint',
        'MIRROR': 'cmd_mirror', 'CONCURRENCE': 'cmd_concurrence',
        'NEGATIVITY': 'cmd_negativity',
        'IQPE': 'cmd_iqpe', 'AMPEST': 'cmd_ampest', 'QWALK': 'cmd_qwalk',
        'QKERNEL': 'cmd_qkernel', 'SHOR': 'cmd_shor', 'HHL': 'cmd_hhl',
        'QAOA': 'cmd_qaoa', 'VQE': 'cmd_vqe', 'GROVER': 'cmd_grover', 'SIMON': 'cmd_simon',
        'QPE': 'cmd_qpe', 'QCOUNT': 'cmd_qcount', 'DJ': 'cmd_dj', 'BV': 'cmd_bv',
        'MITIGATE': 'cmd_mitigate', 'ZNE': 'cmd_zne',
        'PAULIPROP': 'cmd_pauliprop',
        'QUDIT': 'cmd_qudit', 'QX': 'cmd_qx', 'QZ': 'cmd_qz', 'QF': 'cmd_qf',
        'QSUM': 'cmd_qsum', 'QMEASURE': 'cmd_qmeasure',
        'BOSONIC': 'cmd_bosonic', 'DISPLACE': 'cmd_displace', 'SQUEEZE': 'cmd_squeeze',
        'CAT': 'cmd_cat', 'BS': 'cmd_bs', 'BSTATE': 'cmd_bstate',
        'RESOURCES': 'cmd_resources', 'DEVICE': 'cmd_device', 'QPU': 'cmd_qpu', 'OPTIMIZE': 'cmd_optimize',
        'SET_STATE': 'cmd_set_state', 'SET_DENSITY': 'cmd_set_density',
        # Circuit macros
        'CIRCUIT_DEF': 'cmd_circuit_def', 'APPLY_CIRCUIT': 'cmd_apply_circuit',
        'HELP': 'cmd_help', 'CONSISTENCY': 'cmd_consistency',
        'SEED': 'cmd_seed',
        # QoL features
        'COMPARE': 'cmd_compare', 'HEATMAP': 'cmd_heatmap',
        'ANIMATE': 'cmd_animate', 'QUIZ': 'cmd_quiz',
        'DIFF': 'cmd_diff', 'PLOT': 'cmd_plot', 'THEME': 'cmd_theme',
        'CLIP': 'cmd_clip', 'EXPLAIN': 'cmd_explain', 'DRAW': 'cmd_draw',
    }

    # Every layer's keyword statements, which StatementMixin._try_stmt_handlers
    # dispatches by first word.
    _STMT_KEYWORDS = merge_statements(StatementMixin._LANGUAGE_STATEMENTS,
                                      QuantumStatementMixin._QUANTUM_STATEMENTS,
                                      PrimitivesMixin._CIRCUIT_STATEMENTS)

    def _is_command(self, word: str) -> bool:
        """Whether a word names a session command in the command tables."""
        return word in self._CMD_WITH_ARG or word in self._CMD_NO_ARG

    def dispatch(self, line: str) -> None:
        """Parse and execute an immediate command or gate.

        Splits the line on whitespace to extract the command keyword,
        then looks up in _CMD_WITH_ARG / _CMD_NO_ARG tables. Unmatched
        lines fall through to run_immediate (gate / subroutine).
        """
        parts = line.split(None, 1)
        if not parts:
            return
        cmd = parts[0].upper()
        rest = parts[1].strip() if len(parts) > 1 else ''

        method_name = self._CMD_WITH_ARG.get(cmd) or self._CMD_NO_ARG.get(cmd)
        if method_name and rest and cmd not in self._CMD_WITH_ARG and cmd in self._STMT_KEYWORDS:
            method_name = None                              # CLS 2: the statement of that name
        if method_name:
            try:
                method = getattr(self, method_name)
                if rest and cmd not in self._CMD_WITH_ARG:
                    self.io.writeln(f"?USAGE: {cmd}")
                elif cmd in self._CMD_WITH_ARG:
                    method(rest)
                else:
                    method()
            except EOFError:
                raise
            except QubasicError as e:
                self.io.writeln(f"?{e.message}")
            except Exception as e:
                self.io.writeln(f"?ERROR: {explain(e)}")
        else:
            # Implicit LET: a bare assignment (x = 5, s$ = "hi") routed to the
            # LET handler so it works without the keyword, as in every BASIC.
            from qubasic_core.parser import RE_IMPLICIT_ASSIGN
            if RE_IMPLICIT_ASSIGN.match(line.strip()):
                try:
                    self.cmd_let(line.strip())
                except QubasicError as e:
                    self.io.writeln(f"?{e.message}")
                except Exception as e:
                    self.io.writeln(f"?ERROR: {explain(e)}")
                return
            # Try as immediate gate / subroutine
            try:
                self.run_immediate(line)
            except Exception as e:
                message = explain(e)
                if message.startswith('UNKNOWN GATE'):
                    message, _, near = message.partition(' (did you mean ')
                    self.io.writeln(f"?SYNTAX ERROR: {message}")
                    self._suggest_command(cmd, near.rstrip('?)'))
                else:
                    self.io.writeln(f"?{message}")

    def _quit(self) -> None:
        """BYE | QUIT | EXIT — leave the REPL."""
        raise EOFError

    # ── Help ──────────────────────────────────────────────────────────

    # The banner's GPU line, probed once per process (None until then).
    _gpu_cache: str | None = None

    _EXPERIMENTAL_CMDS = frozenset({
        'PROBE',
    })

    def _help_about(self, word: str) -> list[tuple[str, str]]:
        """(name, description) of each demo, gate, statement, function and
        command whose name or description has a word that begins as `word`
        does, those named after it first."""
        from qubasic_core.machine import DEMOS
        from qubasic_core.parser import FUNCTIONS, STATEMENTS
        stem = re.sub(r'(ING|ION|MENT|ED|ES|S)$', '', word) if len(word) > 5 else word
        has = re.compile(rf'\b{re.escape(stem)}', re.IGNORECASE)
        entries = [(f'DEMO {name}', doc) for name, (_, doc) in DEMOS.items()]
        entries += [(name, f'{does} (gate)') for name, (_, does) in GATE_HELP.items()]
        entries += [(name, text) for _, name, _, text in (*STATEMENTS, *FUNCTIONS)]
        for name, method in {**self._CMD_NO_ARG, **self._CMD_WITH_ARG}.items():
            doc = (getattr(getattr(type(self), method, None), '__doc__', '') or '').strip().split('\n\n')[0]
            entries.append((name, ' '.join(doc.partition(' — ')[2].split())))
        found = dict(e for e in reversed(entries) if has.search(e[0]) or has.search(e[1]))
        return sorted(found.items(), key=lambda e: (not has.search(e[0]), not e[0].startswith('DEMO')))

    def cmd_help(self, rest: str = '') -> None:
        """HELP [ALL | command | statement | function | gate | word | STATUS] — how to start, everything by subject, one entry, whatever has to do with a word, or the implementation status of every command."""
        arg = rest.strip().upper()
        if arg == 'STATUS':
            self.io.writeln("\n  Command Implementation Status:")
            all_cmds = sorted(set(self._CMD_NO_ARG.keys()) | set(self._CMD_WITH_ARG.keys()))
            for cmd in all_cmds:
                if cmd in self._EXPERIMENTAL_CMDS:
                    tag = 'experimental'
                else:
                    tag = 'native'
                self.io.writeln(f"    {cmd:20s} [{tag}]")
            self.io.writeln(f"\n  {len(all_cmds)} commands registered")
            return
        # HELP <command> / HELP <gate> — show one entry's description.
        if arg and arg != 'ALL':
            method_name = self._CMD_WITH_ARG.get(arg) or self._CMD_NO_ARG.get(arg)
            if method_name:
                method = getattr(type(self), method_name, None)
                doc = (getattr(method, '__doc__', '') or '').strip()
                self.io.writeln(f"\n  {arg}: {doc or '(no description)'}\n")
                return
            from qubasic_core.parser import functions_for, statements_for
            entries = statements_for(arg) + functions_for(arg)
            if entries:
                self.io.writeln('')
                for topic, _, syntax, desc in entries:
                    self.io.writeln(f"  {syntax}\n      {desc} ({topic.lower()})")
                self.io.writeln('')
                return
            gate_key = GATE_ALIASES.get(arg, arg)
            if gate_key in GATE_TABLE:
                operands, does = GATE_HELP[gate_key]
                n_params, n_qubits = GATE_TABLE[gate_key]
                example = ', '.join([*('PI/2', 'PI/4', '0')[:n_params], *map(str, range(n_qubits))])
                self.io.writeln(f"\n  {arg} {operands}\n      {does} (gate)\n      for example  {arg} {example}\n")
                return
            found = self._help_about(arg)
            if found:
                self.io.writeln(f"\n  About {arg.lower()}:")
                for name, text in found[:12]:
                    self.io.writeln(textwrap.fill(f"{name:<18}  {text}", 78, initial_indent='    ', subsequent_indent=' ' * 24,
                                                  break_long_words=False, break_on_hyphens=False))
                if len(found) > 12:
                    self.io.writeln(f"    ... and {len(found) - 12} more")
                self.io.writeln('')
                return
            self.io.writeln(f"  No help entry for '{arg}'. HELP shows how to start, and HELP ALL everything.")
            self._suggest_command(arg)
            return
        if not arg:
            self.io.writeln(HELP_START)
            return
        self.io.writeln(HELP_TEXT)
        all_cmds = sorted(set(self._CMD_NO_ARG.keys()) | set(self._CMD_WITH_ARG.keys()))
        all_gates = sorted(g for g in GATE_TABLE if g not in GATE_ALIASES)
        for title, names in (('ALL COMMANDS', all_cmds), ('ALL GATES', all_gates)):
            self.io.writeln(title)
            self.io.writeln(textwrap.fill(', '.join(names), 78, initial_indent='  ', subsequent_indent='  ',
                                          break_long_words=False, break_on_hyphens=False) + '\n')

    def cmd_probe(self, rest: str = '') -> None:
        """PROBE — exercise CPU, noise, LOCC, and conditional control end to end."""
        results = []
        t0 = time.time()

        # 1. CPU statevector: Bell state
        self.cmd_new(silent=True)
        self.num_qubits = 2
        self.shots = 100
        self.process('10 H 0', track_undo=False)
        self.process('20 CX 0,1', track_undo=False)
        self.process('30 MEASURE', track_undo=False)
        self.noise.model = None
        self.noise.depol_p = 0.0
        self.sim_device = 'CPU'
        self.cmd_run()
        bell_ok = self.last_counts and set(self.last_counts.keys()) <= {'00', '11'}
        results.append(('CPU Bell', bell_ok))

        # 2. Noise: depolarizing on single qubit
        self.cmd_new(silent=True)
        self.num_qubits = 1
        self.shots = 200
        self.cmd_noise('depolarizing 0.3')
        self.process('10 X 0', track_undo=False)
        self.process('20 MEASURE', track_undo=False)
        self.cmd_run()
        noise_ok = self.last_counts and '0' in self.last_counts
        results.append(('Noise depol', noise_ok))
        self.cmd_noise('off')

        # 3. LOCC JOINT: Bell share
        self.cmd_new(silent=True)
        self.cmd_locc('JOINT 1 1')
        self.shots = 100
        self.process('10 SHARE A 0, B 0', track_undo=False)
        self.process('20 MEASURE', track_undo=False)
        self.cmd_run()
        locc_ok = self.last_counts and all(
            s.split('|')[0] == s.split('|')[1]
            for s in self.last_counts if '|' in s)
        results.append(('LOCC JOINT', locc_ok))

        # 4. Conditional feedforward: SEND + IF
        self.cmd_new(silent=True)
        self.cmd_locc('JOINT 2 2')
        self.shots = 100
        self.process('10 @A H 0', track_undo=False)
        self.process('20 SEND A 0 -> m', track_undo=False)
        self.process('30 IF m THEN @B X 0', track_undo=False)
        self.process('40 MEASURE', track_undo=False)
        self.cmd_run()
        cond_ok = self.last_counts is not None and len(self.last_counts) > 0
        results.append(('Conditional ctrl', cond_ok))
        self.cmd_locc('OFF')

        # 5. Combined: noise + LOCC + mid-circuit + correction
        self.cmd_new(silent=True)
        self.cmd_noise('depolarizing 0.1')
        self.cmd_locc('JOINT 2 2')
        self.shots = 200
        self.process('10 @A H 0', track_undo=False)
        self.process('20 SHARE A 1, B 0', track_undo=False)
        self.process('30 SEND A 0 -> m', track_undo=False)
        self.process('40 IF m THEN @B X 0', track_undo=False)
        self.process('50 MEASURE', track_undo=False)
        self.cmd_run()
        combo_ok = self.last_counts is not None and len(self.last_counts) > 0
        results.append(('Noise+LOCC+SEND+IF', combo_ok))
        self.cmd_noise('off')
        self.cmd_locc('OFF')

        # 6. GPU probe (non-fatal)
        gpu_ok = None
        try:
            _b = AerSimulator(method='statevector', device='GPU')
            from qiskit import QuantumCircuit as _QC
            _pqc = _QC(1)
            _pqc.h(0)
            _pqc.measure_all()
            _b.run(transpile(_pqc, _b), shots=1).result()
            gpu_ok = True
        except Exception:
            gpu_ok = False
        results.append(('GPU', gpu_ok))

        dt = time.time() - t0
        self.io.writeln(f"\n  PROBE results ({dt:.2f}s):")
        all_pass = True
        for name, ok in results:
            status = 'PASS' if ok else ('SKIP' if ok is None else 'FAIL')
            if not ok and ok is not None:
                all_pass = False
            self.io.writeln(f"    {name:20s} {status}")
        self.io.writeln(f"\n  {'ALL PASSED' if all_pass else 'SOME FAILED'}")


# ── Banner ────────────────────────────────────────────────────────

    def print_banner(self) -> None:
        import platform
        try:
            import qiskit
            qver = qiskit.__version__
        except Exception:
            qver = '?'
        from qubasic_core import simtools as cap
        ram = ram_gb()
        ram_str = f"{ram[0]:.0f} GB RAM" if ram else "RAM unknown"
        max_d = cap.max_qubits('statevector', 'double')
        max_s = cap.max_qubits('statevector', 'single')
        if max_d is None:
            width = "statevector width unknown (install psutil)"
        else:
            width = (f"max ~{max_d} statevector"
                     + (f" ({max_s} single precision)" if max_s and max_s > max_d else ""))
        if QubasicTerminal._gpu_cache is not None:
            gpu_str = QubasicTerminal._gpu_cache
        else:
            try:
                gpu_str = ""
                import subprocess
                r = subprocess.run(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'],
                                   capture_output=True, text=True, timeout=2)
                if r.returncode == 0 and r.stdout.strip():
                    gpu_str = f" | GPU: {r.stdout.strip().split(chr(10))[0]}"
            except Exception:
                gpu_str = ""
            QubasicTerminal._gpu_cache = gpu_str
        info_line = f"Python {platform.python_version()} | Qiskit {qver} | {ram_str}{gpu_str}"
        config_line = (f"{self.num_qubits} qubits | {self.shots} shots | "
                       f"{width}, 4096 stabilizer")
        self.io.writeln(BANNER_ART.format(info_line=info_line, config_line=config_line))


# The name the class had before, for code that imports it.
QBasicTerminal = QubasicTerminal
