#!/usr/bin/env python3
"""
The core suite: the language, gate correctness, expression evaluation,
control flow, the LOCC engine (2-party and N-party), display formatting,
security boundaries and edge cases.
"""

import math
import os
import sys
import tempfile
import unittest

import numpy as np

# Ensure the package (one level up from tests/) is importable
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from conftest import capture

from qubasic_core.cli import run_script
from qubasic_core.locc import LOCCEngine
from qubasic_core.parser import GATE_ALIASES, GATE_TABLE
from qubasic_core.simtools import _apply_gate_np, _measure_np, _np_gate_matrix, _sample_np
from qubasic_core.terminal import QubasicTerminal


def ptm_rows(text):
    """The Pauli transfer matrix PTOMOGRAPHY prints, as a list of rows."""
    rows = []
    for line in text.splitlines():
        parts = line.split()
        if len(parts) == 5 and parts[0] in ('I', 'X', 'Y', 'Z'):
            rows.append([float(v) for v in parts[1:]])
    return rows


def matrix_rows(text):
    """The rows of numbers in a printed matrix."""
    rows = []
    for line in text.splitlines():
        parts = line.split()
        if parts and all(p.replace('.', '', 1).replace('-', '', 1).isdigit() for p in parts):
            rows.append([float(p) for p in parts])
    return rows


# ---------------------------------------------------------------------------
# 1. TestExpressions
# ---------------------------------------------------------------------------
class TestExpressions(unittest.TestCase):
    """Expression evaluator: arithmetic, functions, variables, conditions,
    arrays, errors, matrix parsing."""

    def setUp(self):
        self.t = QubasicTerminal()

    def test_arithmetic(self):
        for expr, expected in [
            ('2+3', 5.0), ('10-4', 6.0), ('3*7', 21.0), ('15/4', 3.75),
            ('2+3*4', 14.0), ('(2+3)*4', 20.0),
            ('-5', -5.0), ('-(2+3)', -5.0),
            ('2**10', 1024.0), ('2**50', 2**50),
            ('2**-1', 0.5), ('7//2', 3.0), ('7%3', 1.0),
            ('((((1+2))))', 3.0),
        ]:
            with self.subTest(expr=expr):
                self.assertAlmostEqual(self.t.eval_expr(expr), expected)

    def test_constants(self):
        for name, val in [('PI', math.pi), ('pi', math.pi),
                          ('TAU', math.tau), ('E', math.e),
                          ('SQRT2', math.sqrt(2))]:
            with self.subTest(name=name):
                self.assertAlmostEqual(self.t.eval_expr(name), val)

    def test_functions(self):
        for expr, expected in [
            ('sin(PI/2)', 1.0), ('cos(0)', 1.0), ('sqrt(16)', 4.0),
            ('abs(-7)', 7.0), ('log(E)', 1.0), ('exp(0)', 1.0),
            ('sqrt(abs(-9))', 3.0),
            ('atan2(1, 1)', math.pi / 4),
            ('ceil(2.3)', 3.0), ('floor(2.7)', 2.0),
            ('sin(PI/4)**2 + cos(PI/4)**2', 1.0),
        ]:
            with self.subTest(expr=expr):
                self.assertAlmostEqual(self.t.eval_expr(expr), expected)

    def test_variables(self):
        self.t.variables['theta'] = 1.5
        self.assertAlmostEqual(self.t.eval_expr('theta'), 1.5)
        self.assertAlmostEqual(self.t.eval_expr('theta*2'), 3.0)
        self.assertAlmostEqual(self.t._eval_with_vars('x + 1', {'x': 10}), 11.0)

    def test_conditions(self):
        ec = self.t._eval_condition
        for expr, vars_, expected in [
            ('5 > 3', {}, True), ('2 > 7', {}, False), ('3 == 3', {}, True),
            ('3 != 4', {}, True), ('1 <= 1', {}, True),
            ('3 <> 4', {}, True), ('1 AND 1', {}, True),
            ('1 AND 0', {}, False), ('0 OR 1', {}, True),
            ('x > 0', {'x': 5}, True), ('x > 0', {'x': -1}, False),
            ('1 AND 1 AND 1', {}, True), ('1 AND 0 AND 1', {}, False),
            ('0 OR 0 OR 1', {}, True),
            ('NOT 0', {}, True), ('NOT 1', {}, False), ('NOT -1', {}, False), ('NOT 5', {}, False),
            ('NOT (3 = 3)', {}, False),
            ('3 >= 3', {}, True), ('3 <= 3', {}, True), ('3 > 3', {}, False),
        ]:
            with self.subTest(expr=expr, vars_=vars_):
                self.assertEqual(bool(ec(expr, vars_)), expected)

    def test_arrays(self):
        self.t.arrays['data'] = [10.0, 20.0, 30.0]
        self.assertAlmostEqual(self.t._safe_eval('data(1)'), 20.0)
        self.t.arrays['arr'] = [5.0, 15.0, 25.0]
        self.assertAlmostEqual(self.t._safe_eval('arr[2]'), 25.0)

    def test_eval_errors(self):
        with self.assertRaises(ValueError):
            self.t._safe_eval('')
        with self.assertRaises(ValueError):
            self.t._safe_eval('nonexistent_var')
        with self.assertRaises((ValueError, ZeroDivisionError)):
            self.t.eval_expr('1/0')

    def test_parse_matrix(self):
        m = self.t._parse_matrix('[[1,0],[0,-1]]')
        self.assertEqual(len(m), 2)
        self.assertAlmostEqual(m[0][0], 1+0j)
        self.assertAlmostEqual(m[1][1], -1+0j)
        self.assertAlmostEqual(self.t._parse_matrix('[[1,0],[0,1j]]')[1][1], 1j)


# ---------------------------------------------------------------------------
# 2. TestSecurity
# ---------------------------------------------------------------------------
class TestSecurity(unittest.TestCase):
    """Security boundaries: blocked expressions, path sanitization,
    traversal prevention, absolute-path rejection on I/O commands."""

    def setUp(self):
        self.t = QubasicTerminal()

    def test_blocked_expressions(self):
        for expr in [
            '__import__("os")', 'exec("print(1)")', 'open("/etc/passwd")',
            'getattr(int, "__bases__")', '().__class__.__bases__',
            '"".join(["a"])', '(lambda: 1)()',
        ]:
            with self.subTest(expr=expr):
                with self.assertRaises(ValueError):
                    self.t._safe_eval(expr)
        # string literals should pass
        self.assertEqual(self.t._safe_eval('"hello"'), "hello")

    def test_path_sanitization(self):
        for bad in ["file\x00.qb", "file\x01.qb", "", "../../etc/passwd",
                     "foo/../../../bar", "C:\\Windows\\system32\\file.qb"]:
            with self.subTest(path=repr(bad)):
                with self.assertRaises(ValueError):
                    self.t._sanitize_path(bad)
        for good, expected in [("test.qb", "test.qb"), ("  test.qb  ", "test.qb"),
                               ("examples/bell.qb", "examples/bell.qb"),
                               ("dir/sub/file.qb", "dir/sub/file.qb")]:
            with self.subTest(path=good):
                self.assertEqual(self.t._sanitize_path(good), expected)

    @unittest.skipIf(os.name == 'nt', "Unix paths not absolute on Windows")
    def test_unix_absolute_rejected(self):
        with self.assertRaises(ValueError):
            self.t._sanitize_path("/etc/passwd")

    def test_io_commands_reject_absolute(self):
        windows = os.name == 'nt'
        _, out = capture(self.t.cmd_include, 'C:\\Windows\\system32\\file.qb' if windows else '/etc/passwd')
        self.assertIn('absolute', out.lower())
        self.t.program = {10: 'H 0'}
        _, out = capture(self.t.cmd_save, 'C:\\tmp\\evil.qb' if windows else '/tmp/evil.qb')
        self.assertIn('absolute', out.lower())
        self.t.num_qubits = 1
        self.t.program = {10: 'X 0', 20: 'MEASURE'}
        capture(self.t.cmd_run)
        _, out = capture(self.t.cmd_csv, 'C:\\tmp\\evil.csv' if windows else '/tmp/evil.csv')
        self.assertIn('?CSV ERROR: Absolute paths are not allowed', out)
        _, out = capture(self.t.cmd_export, 'C:\\tmp\\evil.qasm' if windows else '/tmp/evil.qasm')
        self.assertIn('?EXPORT ERROR: Absolute paths are not allowed', out)


# ---------------------------------------------------------------------------
# 3. TestGates
# ---------------------------------------------------------------------------
class TestGates(unittest.TestCase):
    """Gate matrices, dispatch, registry, custom gates, CTRL validation."""

    def setUp(self):
        self.t = QubasicTerminal()

    def _is_unitary(self, m):
        return np.allclose(m @ m.conj().T, np.eye(m.shape[0]))

    def test_all_gates_unitary(self):
        # 0-param gates
        for g in [g for g, (np_, nq) in GATE_TABLE.items()
                   if np_ == 0 and g not in GATE_ALIASES]:
            with self.subTest(gate=g):
                self.assertTrue(self._is_unitary(_np_gate_matrix(g)), f"{g} not unitary")
        # 1-param gates
        for g in ['RX', 'RY', 'RZ', 'P']:
            self.assertTrue(self._is_unitary(_np_gate_matrix(g, (0.5,))))
        for g in ['CRX', 'CRY', 'CRZ', 'CP', 'RXX', 'RYY', 'RZZ']:
            self.assertTrue(self._is_unitary(_np_gate_matrix(g, (0.7,))))
        # U gate
        self.assertTrue(self._is_unitary(_np_gate_matrix('U', (0.5, 0.3, 0.1))))

    def test_parametric_2q_gates_match_qiskit(self):
        from qiskit import QuantumCircuit
        from qiskit.quantum_info import Operator
        swap = np.array([[1,0,0,0],[0,0,1,0],[0,1,0,0],[0,0,0,1]], dtype=complex)
        for gate_name, qiskit_method in {'RXX': 'rxx', 'RYY': 'ryy', 'RZZ': 'rzz',
                                          'CRX': 'crx', 'CRY': 'cry', 'CRZ': 'crz',
                                          'CP': 'cp'}.items():
            our = _np_gate_matrix(gate_name, (0.7,))
            qc = QuantumCircuit(2)
            getattr(qc, qiskit_method)(0.7, 0, 1)
            qk = Operator(qc).data
            self.assertTrue(np.allclose(our, qk, atol=1e-6) or
                            np.allclose(swap @ our @ swap, qk, atol=1e-6),
                            f"{gate_name} mismatch")

    def test_specific_gate_behaviors(self):
        # Hadamard
        r = _np_gate_matrix('H') @ np.array([1, 0], dtype=complex)
        self.assertAlmostEqual(abs(r[0])**2, 0.5)
        self.assertAlmostEqual(abs(r[1])**2, 0.5)
        # Pauli-X
        x = _np_gate_matrix('X')
        np.testing.assert_array_almost_equal(x @ [1, 0], [0, 1])
        np.testing.assert_array_almost_equal(x @ [0, 1], [1, 0])
        # CNOT
        cx = _np_gate_matrix('CX')
        np.testing.assert_array_almost_equal(cx @ [0, 0, 1, 0], [0, 0, 0, 1])
        np.testing.assert_array_almost_equal(cx @ [1, 0, 0, 0], [1, 0, 0, 0])
        # Toffoli
        ccx = _np_gate_matrix('CCX')
        s = np.zeros(8, dtype=complex); s[6] = 1
        self.assertAlmostEqual(abs((ccx @ s)[7])**2, 1.0)
        s2 = np.zeros(8, dtype=complex); s2[4] = 1
        self.assertAlmostEqual(abs((ccx @ s2)[4])**2, 1.0)
        # Aliases
        np.testing.assert_array_almost_equal(_np_gate_matrix('CNOT'), _np_gate_matrix('CX'))
        np.testing.assert_array_almost_equal(_np_gate_matrix('TOFFOLI'), _np_gate_matrix('CCX'))
        np.testing.assert_array_almost_equal(_np_gate_matrix('FREDKIN'), _np_gate_matrix('CSWAP'))
        # Unknown gate
        with self.assertRaises(ValueError):
            _np_gate_matrix('NONEXISTENT')

    def test_dispatch_all_gates(self):
        """_apply_gate puts every gate of the table into a circuit as the matrix
        _np_gate_matrix gives, whose first qubit is the highest bit of its index."""
        from qiskit import QuantumCircuit
        from qiskit.quantum_info import Operator
        for gate, (n_params, n_qubits) in GATE_TABLE.items():
            if gate in GATE_ALIASES:
                continue
            with self.subTest(gate=gate):
                params = [0.5] * n_params
                qc = QuantumCircuit(n_qubits)
                self.t._apply_gate(qc, gate, params, list(range(n_qubits)))
                want = Operator(_np_gate_matrix(gate, tuple(params)))
                self.assertTrue(Operator(qc).reverse_qargs().equiv(want))

    def test_custom_gates(self):
        from qiskit import QuantumCircuit
        m = np.array([[1+1j, 1-1j], [1-1j, 1+1j]], dtype=complex) / 2
        self.t._custom_gates['SQX'] = m
        qc = QuantumCircuit(1)
        self.t._apply_gate(qc, 'SQX', [], [0])
        self.assertEqual(qc.size(), 1)
        # Leak check
        self.t._custom_gates['LEAK'] = m
        self.assertIsNone(QubasicTerminal()._gate_info('LEAK'))
        # Non-unitary rejected
        self.t.num_qubits = 1
        self.t.program = {10: 'UNITARY BAD = [[1,0],[0,0]]', 20: 'MEASURE'}
        _, out = capture(self.t.cmd_run)
        self.assertIn('not unitary', out)
        self.assertNotIn('BAD', self.t._custom_gates)
        # Valid custom gate in program (sqrt(X) applied twice = X)
        t2 = QubasicTerminal()
        t2.num_qubits = 1; t2.shots = 100
        t2.program = {
            10: 'UNITARY SQX = [[0.5+0.5j, 0.5-0.5j], [0.5-0.5j, 0.5+0.5j]]',
            20: 'SQX 0', 30: 'SQX 0', 40: 'MEASURE',
        }
        capture(t2.cmd_run)
        self.assertIn('SQX', t2._custom_gates)
        self.assertEqual(t2.last_counts.get('1', 0), 100)

    def test_ctrl_wrong_target_count(self):
        capture(self.t.cmd_locc, '4 4')
        self.t.program = {10: '@A CTRL SWAP 0, 1', 20: 'MEASURE'}
        _, out = capture(self.t.cmd_run)
        self.assertIn('CTRL SWAP needs 0 parameter(s), 1 or more controls and 2 target qubit(s); got 2 argument(s)',
                      out)


# ---------------------------------------------------------------------------
# 4. TestStatevector
# ---------------------------------------------------------------------------
class TestStatevector(unittest.TestCase):
    """Statevector operations and numerical stability."""

    def test_apply_and_measure(self):
        # apply H
        sv = np.array([1, 0], dtype=complex)
        result = np.ascontiguousarray(
            _apply_gate_np(sv, _np_gate_matrix('H'), [0], 1)).ravel()
        self.assertAlmostEqual(abs(result[0])**2, 0.5)
        self.assertAlmostEqual(abs(result[1])**2, 0.5)
        # measure collapses
        sv2 = np.array([1, 1], dtype=complex) / np.sqrt(2)
        outcome, new_sv = _measure_np(sv2, 0, 1)
        self.assertIn(outcome, [0, 1])
        self.assertAlmostEqual(max(np.abs(new_sv)**2), 1.0)
        # sample |0> always 0
        counts = _sample_np(np.array([1, 0], dtype=complex), 1, 1000)
        self.assertEqual(list(counts.keys()), ['0'])
        self.assertEqual(counts['0'], 1000)

    def test_bell_state_correlations(self):
        sv = np.zeros(4, dtype=complex)
        sv[0] = sv[3] = 1 / np.sqrt(2)
        counts = _sample_np(sv, 2, 10000)
        for state in counts:
            self.assertIn(state, ['00', '11'])
        self.assertGreater(counts.get('00', 0), 3000)
        self.assertGreater(counts.get('11', 0), 3000)

    def test_measure_near_zero_state(self):
        sv = np.array([1e-310, 1e-310], dtype=complex)
        outcome, new_sv = _measure_np(sv, 0, 1)
        self.assertEqual(outcome, 0)
        self.assertEqual(new_sv.shape, (2,))
        self.assertAlmostEqual(np.sum(np.abs(new_sv)**2), 1.0)


# ---------------------------------------------------------------------------
# 5. TestCommands
# ---------------------------------------------------------------------------
class TestCommands(unittest.TestCase):
    """REPL commands and variable substitution."""

    def setUp(self):
        self.t = QubasicTerminal()

    def test_qubit_and_shot_setup(self):
        _, out = capture(self.t.cmd_qubits, '8')
        self.assertEqual(self.t.num_qubits, 8)
        self.assertIn('8 QUBITS', out)
        # Ceilings are per METHOD: automatic reaches 1024 (stabilizer/MPS),
        # statevector keeps the 32-qubit memory wall.
        _, out = capture(self.t.dispatch, 'QUBITS 50')
        self.assertEqual(self.t.num_qubits, 50)
        _, out = capture(self.t.dispatch, 'QUBITS 2000')
        self.assertIn('RANGE', out)
        capture(self.t.cmd_method, 'statevector')
        self.assertEqual(self.t.num_qubits, 32)   # clamped to the new method
        _, out = capture(self.t.dispatch, 'QUBITS 50')
        self.assertIn('RANGE', out)
        capture(self.t.cmd_method, 'automatic')
        capture(self.t.cmd_qubits, '4')
        _, out = capture(self.t.cmd_shots, '512')
        self.assertEqual(self.t.shots, 512)

    def test_new_let_clear(self):
        self.t.program = {10: "H 0"}; self.t.variables['x'] = 5
        capture(self.t.cmd_new)
        self.assertEqual(len(self.t.program), 0)
        self.assertEqual(len(self.t.variables), 0)
        capture(self.t.cmd_let, 'angle = PI/4')
        self.assertAlmostEqual(self.t.variables['angle'], math.pi / 4)
        self.t.variables['x'] = 5
        capture(self.t.cmd_clear, 'x')
        self.assertNotIn('x', self.t.variables)
        self.t.arrays['data'] = [1, 2, 3]
        capture(self.t.cmd_clear, 'data')
        self.assertNotIn('data', self.t.arrays)

    def test_reg(self):
        self.t.num_qubits = 8
        capture(self.t.cmd_reg, 'data 3')
        self.assertIn('data', self.t.registers)
        self.assertEqual(self.t.registers['data'], (0, 3))
        self.t.num_qubits = 4
        capture(self.t.dispatch, 'REG big 10')
        self.assertNotIn('big', self.t.registers)

    def test_def_subroutine(self):
        capture(self.t.cmd_def, 'BELL = H 0 : CX 0,1')
        self.assertIn('BELL', self.t.subroutines)
        self.assertEqual(len(self.t.subroutines['BELL']['body']), 2)
        capture(self.t.cmd_def, 'ROT(angle, q) = RX angle, q')
        self.assertIn('ROT', self.t.subroutines)
        self.assertEqual(self.t.subroutines['ROT']['params'], ['angle', 'q'])
        _, out = capture(self.t.dispatch, 'DEF H = X 0')
        self.assertIn('CANNOT REDEFINE', out)

    def test_program_editing(self):
        self.t.process('10 H 0')
        self.assertIn(10, self.t.program)
        self.assertEqual(self.t.program[10], 'H 0')
        self.t.process('20 CX 0,1')
        capture(self.t.cmd_undo)
        self.assertNotIn(20, self.t.program)
        self.assertIn(10, self.t.program)
        capture(self.t.process, '10')  # delete line
        self.assertNotIn(10, self.t.program)
        self.t.program = {10: 'H 0', 20: 'X 1', 30: 'Z 2'}
        capture(self.t.cmd_delete, '10-20')
        self.assertNotIn(10, self.t.program)
        self.assertIn(30, self.t.program)

    def test_renum(self):
        self.t.program = {5: 'H 0', 17: 'CX 0,1', 42: 'MEASURE'}
        capture(self.t.cmd_renum)
        self.assertEqual(sorted(self.t.program.keys()), [10, 20, 30])

    def test_method(self):
        capture(self.t.cmd_method, 'statevector')
        self.assertEqual(self.t.sim_method, 'statevector')
        # GPU probe may fail on systems without CUDA — verify it either
        # sets the device or prints an error, but does not crash.
        _, out = capture(self.t.cmd_method, 'GPU')
        if 'NOT AVAILABLE' in out:
            self.assertEqual(self.t.sim_device, 'CPU')
        else:
            self.assertEqual(self.t.sim_device, 'GPU')

    def test_variables_in_gate_operands(self):
        t = QubasicTerminal(); t.num_qubits = 3
        t.variables.update({'angle': 0.5, 'qubit': 2})
        t.process('10 RX angle, qubit', track_undo=False)
        capture(t.cmd_run)
        inst = t.last_circuit.data[0]
        self.assertEqual(inst.operation.name, 'rx')
        self.assertAlmostEqual(float(inst.operation.params[0]), 0.5)
        self.assertEqual(t.last_circuit.find_bit(inst.qubits[0]).index, 2)


# ---------------------------------------------------------------------------
# 6. TestExecution
# ---------------------------------------------------------------------------
class TestExecution(unittest.TestCase):
    """Circuit execution, control flow, the colon splitter, single execution of
    each statement, FOR-loop floats, RENUM targets."""

    def setUp(self):
        self.t = QubasicTerminal()

    def test_bell_state(self):
        self.t.num_qubits = 2; self.t.shots = 1000; self.t._seed = 3
        self.t.program = {10: 'H 0', 20: 'CX 0,1', 30: 'MEASURE'}
        capture(self.t.cmd_run)
        counts = self.t.last_counts
        self.assertEqual(set(counts), {'00', '11'})
        self.assertEqual(sum(counts.values()), 1000)
        self.assertAlmostEqual(counts['00'] / 1000, 0.5, delta=0.06)

    def test_x_gate_and_statevector(self):
        self.t.num_qubits = 1; self.t.shots = 100
        self.t.program = {10: 'X 0', 20: 'MEASURE'}
        capture(self.t.cmd_run)
        self.assertEqual(self.t.last_counts['1'], 100)
        self.t.program = {10: 'H 0', 20: 'MEASURE'}
        capture(self.t.cmd_run)
        self.assertIsNotNone(self.t.last_sv)
        probs = np.abs(self.t.last_sv)**2
        self.assertAlmostEqual(probs[0], 0.5, places=2)

    def test_loops(self):
        # FOR/NEXT
        t = QubasicTerminal(); t.num_qubits = 4
        t.program = {10: 'FOR I = 0 TO 3', 20: 'H I', 30: 'NEXT I', 40: 'MEASURE'}
        capture(t.cmd_run)
        self.assertGreater(len(t.last_counts), 1)
        # WHILE/WEND
        t2 = QubasicTerminal(); t2.num_qubits = 3
        t2.program = {10: 'LET n = 0', 20: 'WHILE n < 3', 30: 'H n',
                      40: 'LET n = n + 1', 50: 'WEND', 60: 'MEASURE'}
        capture(t2.cmd_run)
        self.assertIsNotNone(t2.last_counts)
        # Float STEP
        t3 = QubasicTerminal(); t3.num_qubits = 1; t3.variables['count'] = 0
        t3.program = {10: 'LET count = 0', 20: 'FOR theta = 0 TO 1 STEP 0.5',
                      30: 'LET count = count + 1', 40: 'NEXT theta', 50: 'MEASURE'}
        capture(t3.cmd_run)
        self.assertEqual(t3.variables['count'], 3)
        # Integer step
        t4 = QubasicTerminal(); t4.num_qubits = 4
        t4.program = {10: 'FOR I = 0 TO 3', 20: 'H I', 30: 'NEXT I', 40: 'MEASURE'}
        capture(t4.cmd_run)
        self.assertIsNotNone(t4.last_counts)
        # Loop limit
        t5 = QubasicTerminal(); t5.num_qubits = 1; t5._max_iterations = 100
        t5.program = {10: 'GOTO 10'}
        _, out = capture(t5.cmd_run)
        self.assertIn('LOOP LIMIT', out)

    def test_branching(self):
        # IF/THEN/ELSE
        t = QubasicTerminal(); t.num_qubits = 2; t.variables['flag'] = 1
        t.program = {10: 'IF flag == 1 THEN H 0 ELSE X 0', 20: 'MEASURE'}
        capture(t.cmd_run)
        self.assertIsNotNone(t.last_counts)
        # GOTO
        t2 = QubasicTerminal(); t2.num_qubits = 1
        t2.program = {10: 'GOTO 30', 20: 'X 0', 30: 'H 0', 40: 'MEASURE'}
        capture(t2.cmd_run)
        self.assertGreater(len(t2.last_counts), 1)
        # GOSUB/RETURN
        t3 = QubasicTerminal(); t3.num_qubits = 2
        t3.program = {10: 'GOSUB 100', 20: 'MEASURE', 30: 'END',
                      100: 'H 0', 110: 'CX 0,1', 120: 'RETURN'}
        capture(t3.cmd_run)
        for s in t3.last_counts:
            self.assertIn(s, ['00', '11'])
        # END stops
        t4 = QubasicTerminal(); t4.num_qubits = 1
        t4.program = {10: 'H 0', 20: 'END', 30: 'X 0'}
        capture(t4.cmd_run)
        self.assertIsNone(t4.last_counts)

    def test_colon_subroutine_register(self):
        t = QubasicTerminal(); t.num_qubits = 2
        t.program = {10: 'H 0 : CX 0,1', 20: 'MEASURE'}
        capture(t.cmd_run)
        for s in t.last_counts:
            self.assertIn(s, ['00', '11'])
        # Subroutine expansion
        capture(t.cmd_def, 'BELL = H 0 : CX 0,1')
        t.program = {10: 'BELL', 20: 'MEASURE'}
        capture(t.cmd_run)
        for s in t.last_counts:
            self.assertIn(s, ['00', '11'])
        # Register notation
        t2 = QubasicTerminal(); t2.num_qubits = 4
        capture(t2.cmd_reg, 'data 2'); capture(t2.cmd_reg, 'anc 2')
        t2.program = {10: 'H data[0]', 20: 'CX data[0],anc[0]', 30: 'MEASURE'}
        capture(t2.cmd_run)
        self.assertIsNotNone(t2.last_counts)

    def test_print_and_dim(self):
        t = QubasicTerminal(); t.num_qubits = 1
        t.program = {10: 'PRINT "hello"', 20: 'H 0'}
        _, out = capture(t.cmd_run)
        self.assertIn('hello', out)
        t2 = QubasicTerminal(); t2.num_qubits = 1
        t2.program = {10: 'DIM vals(3)', 20: 'LET vals(0) = PI', 30: 'H 0'}
        capture(t2.cmd_run)
        self.assertAlmostEqual(t2.arrays['vals'][0], math.pi)

    def test_statements_run_once(self):
        t = QubasicTerminal(); t.num_qubits = 1; t.variables['counter'] = 0
        t.program = {10: 'LET counter = counter + 1', 20: 'H 0', 30: 'MEASURE'}
        capture(t.cmd_run)
        self.assertEqual(t.variables['counter'], 1)
        t2 = QubasicTerminal(); t2.num_qubits = 1; t2.variables['x'] = 10
        t2.program = {10: 'LET x = x * 2', 20: 'H 0', 30: 'MEASURE'}
        capture(t2.cmd_run)
        self.assertEqual(t2.variables['x'], 20)

    def test_cf_helpers(self):
        from qubasic_core.parser import parse_stmt
        self.t.arrays['data'] = [0.0, 0.0, 0.0]
        p = parse_stmt('LET data(1) = 42')
        self.assertIsNotNone(self.t._cf_let_array('LET data(1) = 42', {}, parsed=p))
        self.assertAlmostEqual(self.t.arrays['data'][1], 42.0)
        rv = {}
        p2 = parse_stmt('LET x = 10')
        self.assertIsNotNone(self.t._cf_let_var('LET x = 10', rv, parsed=p2))
        self.assertEqual(rv['x'], 10)
        p3 = parse_stmt('GOTO 30')
        self.assertEqual(self.t._cf_goto('GOTO 30', [10, 20, 30, 40], parsed=p3), (True, 2))
        with self.assertRaises(RuntimeError):
            self.t._cf_goto('GOTO 999', [10, 20, 30], parsed=parse_stmt('GOTO 999'))
        rv2 = {}; ls = []
        p4 = parse_stmt('FOR I = 0 TO 2')
        self.t._cf_for('FOR I = 0 TO 2', rv2, ls, 0, parsed=p4)
        self.assertEqual(rv2['I'], 0)
        p5 = parse_stmt('NEXT I')
        self.t._cf_next('NEXT I', rv2, ls, parsed=p5)
        self.assertEqual(rv2['I'], 1)

    def test_colon_splitter(self):
        sp = QubasicTerminal._split_colon_stmts
        for input_, expected in [
            ('H 0 : CX 0,1', ['H 0', 'CX 0,1']),
            ('@A H 0 : X 1 : CX 0,1', ['@A H 0', '@A X 1', '@A CX 0,1']),
            ('@A H 0 : SEND A 0 -> x', ['@A H 0', 'SEND A 0 -> x']),
            ('@A H 0 : IF x THEN @B X 0', ['@A H 0', 'IF x THEN @B X 0']),
            ('@A H 0 : @B X 0', ['@A H 0', '@B X 0']),
            ('H 0 : : X 1', ['H 0', 'X 1']),
        ]:
            with self.subTest(input_=input_):
                self.assertEqual(sp(input_), expected)

    def test_renum_targets(self):
        self.t.program = {5: 'GOTO 15', 10: 'X 0', 15: 'H 0'}
        capture(self.t.cmd_renum)
        self.assertIn('GOTO 30', self.t.program[10])
        self.t.program = {5: 'GOSUB 15', 10: 'END', 15: 'H 0', 20: 'RETURN'}
        capture(self.t.cmd_renum)
        self.assertIn('GOSUB 30', self.t.program[10])
        # preserves execution
        self.t.num_qubits = 1
        self.t.program = {5: 'GOTO 15', 10: 'X 0', 15: 'H 0', 20: 'MEASURE'}
        capture(self.t.cmd_renum)
        capture(self.t.cmd_run)
        self.assertGreater(len(self.t.last_counts), 1)


# ---------------------------------------------------------------------------
# 7. TestDisplay
# ---------------------------------------------------------------------------
class TestDisplay(unittest.TestCase):
    """Display formatting, display values, banner."""

    def setUp(self):
        self.t = QubasicTerminal()
        self.t.num_qubits = 2
        self.t.program = {10: 'H 0', 20: 'CX 0,1', 30: 'MEASURE'}
        capture(self.t.cmd_run)

    def test_display_commands(self):
        for cmd, substr in [
            (lambda: self.t.cmd_state(), 'Statevector'),
            (lambda: self.t.cmd_hist(), '%'),
            (lambda: self.t.cmd_probs(), 'Probability'),
            (lambda: self.t.cmd_bloch('0'), 'Qubit 0'),
            (lambda: self.t.cmd_decompose(), 'Circuit'),
            (lambda: self.t.cmd_csv(''), 'state,count,probability'),
            (lambda: self.t.cmd_density(), 'Density matrix'),
            (lambda: self.t.cmd_expect('Z 0'), '<Z>'),
            (lambda: self.t.cmd_entropy('0'), 'entropy'),
        ]:
            _, out = capture(cmd)
            self.assertIn(substr, out)
        _, out = capture(self.t.cmd_circuit)
        self.assertTrue(len(out) > 0)
        _, out = capture(self.t.cmd_export, '')
        self.assertTrue('OPENQASM' in out or 'qubit' in out or 'EXPORT' in out)

    def test_display_values(self):
        # |+> amplitudes
        t2 = QubasicTerminal(); t2.num_qubits = 1
        t2.program = {10: 'H 0', 20: 'MEASURE'}; capture(t2.cmd_run)
        _, out = capture(t2.cmd_state)
        self.assertIn('0.5000', out); self.assertIn('+0.7071', out)
        # deterministic hist
        t3 = QubasicTerminal(); t3.num_qubits = 1
        t3.program = {10: 'X 0', 20: 'MEASURE'}; capture(t3.cmd_run)
        _, out = capture(t3.cmd_hist)
        self.assertIn('100.0%', out)
        # superposition probs
        _, out = capture(t2.cmd_probs)
        self.assertIn('50.00%', out)
        # entropy: product vs bell
        t4 = QubasicTerminal(); t4.num_qubits = 2
        t4.program = {10: 'X 0', 20: 'MEASURE'}; capture(t4.cmd_run)
        _, out = capture(t4.cmd_entropy, '0')
        self.assertIn('0.000000', out); self.assertIn('separable', out)
        t5 = QubasicTerminal(); t5.num_qubits = 2
        t5.program = {10: 'H 0', 20: 'CX 0,1', 30: 'MEASURE'}; capture(t5.cmd_run)
        _, out = capture(t5.cmd_entropy, '0')
        self.assertIn('1.000000', out); self.assertIn('entangled', out)

    def test_banner(self):
        _, out = capture(QubasicTerminal().print_banner)
        self.assertIn('Quantum BASIC', out); self.assertIn('qubits', out)


# ---------------------------------------------------------------------------
# 8. TestLOCC
# ---------------------------------------------------------------------------
class TestLOCC(unittest.TestCase):
    """LOCC engine: 2-party, N-party, terminal integration, unequal registers,
    split independence, Born rule, CTRL in LOCC, per-line error, demos."""

    def setUp(self):
        self.t = QubasicTerminal()

    def test_2party_engine(self):
        eng = LOCCEngine([3, 3])
        self.assertEqual(eng.n_regs, 2)
        self.assertEqual(eng.names, ['A', 'B'])
        self.assertEqual(eng.n_a, 3); self.assertEqual(eng.n_b, 3)
        eng_j = LOCCEngine([3, 3], joint=True)
        self.assertEqual(eng_j.n_total, 6)
        # apply, send, sample, mem, reset
        eng2 = LOCCEngine([2, 2])
        eng2.apply('A', 'H', (), [0])
        probs = np.abs(eng2.svs['A'].ravel())**2
        self.assertAlmostEqual(probs[0], 0.5)
        outcome = eng2.send('A', 0)
        self.assertIn(outcome, [0, 1])
        eng3 = LOCCEngine([2, 2])
        eng3.apply('A', 'X', (), [0])
        per_reg, _ = eng3.sample_joint(100)
        self.assertEqual(per_reg['A']['01'], 100)
        total, _ = LOCCEngine([20, 20]).mem_gb()
        self.assertGreater(total, 0)
        eng3.classical['x'] = 1; eng3.reset()
        a_probs = np.abs(eng3.svs['A'].ravel())**2
        self.assertAlmostEqual(a_probs[0], 1.0)
        self.assertEqual(len(eng3.classical), 0)

    def test_share_and_split_raises(self):
        eng_j = LOCCEngine([2, 2], joint=True)
        eng_j.share('A', 0, 'B', 0)
        _, joint = eng_j.sample_joint(10000)
        for state in joint:
            parts = state.split('|')
            self.assertEqual(parts[0][-1], parts[1][-1])
        with self.assertRaises(RuntimeError):
            LOCCEngine([2, 2]).share('A', 0, 'B', 0)

    def test_nparty_engine(self):
        eng3 = LOCCEngine([4, 4, 4])
        self.assertEqual(eng3.n_regs, 3)
        self.assertEqual(eng3.n_total, 12)
        eng4 = LOCCEngine([2, 3, 4, 5])
        self.assertEqual(eng4.n_regs, 4)
        self.assertEqual(eng4.sizes, [2, 3, 4, 5])
        # gates
        eng = LOCCEngine([3, 3, 3])
        eng.apply('A', 'H', (), [0]); eng.apply('B', 'X', (), [1])
        a_probs = np.abs(eng.svs['A'].ravel())**2
        b_probs = np.abs(eng.svs['B'].ravel())**2
        self.assertAlmostEqual(a_probs[0], 0.5)
        self.assertAlmostEqual(b_probs[2], 1.0)
        # send
        eng2 = LOCCEngine([2, 2, 2])
        eng2.apply('C', 'H', (), [0])
        self.assertIn(eng2.send('C', 0), [0, 1])
        # sample
        eng3s = LOCCEngine([2, 2, 2])
        eng3s.apply('A', 'X', (), [0]); eng3s.apply('B', 'X', (), [1])
        per_reg, _ = eng3s.sample_joint(100)
        self.assertEqual(per_reg['A']['01'], 100)
        self.assertEqual(per_reg['B']['10'], 100)
        # joint mode
        eng_j = LOCCEngine([2, 2, 2], joint=True)
        eng_j.apply('A', 'H', (), [0]); eng_j.apply('C', 'X', (), [0])
        per_reg, joint = eng_j.sample_joint(100)
        self.assertEqual(len(per_reg), 3)
        # share across A-C
        eng_j2 = LOCCEngine([2, 2, 2], joint=True)
        eng_j2.share('A', 0, 'C', 0)
        _, joint = eng_j2.sample_joint(10000)
        for state in joint:
            parts = state.split('|')
            self.assertEqual(parts[0][-1], parts[2][-1])
        # offsets, sizes, compat
        eng_o = LOCCEngine([3, 5, 7])
        self.assertEqual(eng_o.offsets, [0, 3, 8])
        self.assertEqual(eng_o.get_size('C'), 7)
        eng_c = LOCCEngine([5, 7, 9])
        self.assertEqual(eng_c.n_a, 5); self.assertEqual(eng_c.n_b, 7)

    def test_unequal_registers(self):
        eng2 = LOCCEngine([2, 5])
        self.assertEqual(eng2.n_total, 7); self.assertEqual(eng2.offsets, [0, 2])
        eng3 = LOCCEngine([1, 3, 5])
        self.assertEqual(eng3.offsets, [0, 1, 4])
        # joint sampling unequal 2-party
        ej = LOCCEngine([2, 3], joint=True)
        ej.apply('A', 'X', (), [0]); ej.apply('B', 'X', (), [2])
        per_reg, _ = ej.sample_joint(100)
        self.assertEqual(per_reg['A']['01'], 100)
        self.assertEqual(per_reg['B']['100'], 100)
        # joint sampling unequal 3-party
        ej3 = LOCCEngine([1, 2, 3], joint=True)
        ej3.apply('A', 'X', (), [0]); ej3.apply('C', 'X', (), [0])
        per_reg, _ = ej3.sample_joint(100)
        self.assertEqual(per_reg['A']['1'], 100)
        self.assertEqual(per_reg['B']['00'], 100)
        self.assertEqual(per_reg['C']['001'], 100)

    def test_split_independence(self):
        eng = LOCCEngine([2, 2])
        eng.apply('A', 'X', (), [0])
        b_probs = np.abs(eng.svs['B'].ravel())**2
        a_probs = np.abs(eng.svs['A'].ravel())**2
        self.assertAlmostEqual(b_probs[0], 1.0)
        self.assertAlmostEqual(a_probs[1], 1.0)
        eng2 = LOCCEngine([3, 3])
        eng2.apply('A', 'H', (), [0]); eng2.apply('A', 'CX', (), [0, 1])
        per_reg, _ = eng2.sample_joint(1000)
        self.assertEqual(per_reg['B']['000'], 1000)
        eng3 = LOCCEngine([2, 2, 2])
        eng3.apply('B', 'X', (), [0])
        per_reg, _ = eng3.sample_joint(100)
        self.assertEqual(per_reg['A']['00'], 100)
        self.assertEqual(per_reg['C']['00'], 100)

    def test_born_rule(self):
        outcomes = {0: 0, 1: 0}
        for _ in range(5000):
            eng = LOCCEngine([2, 2])
            eng.apply('A', 'H', (), [0])
            outcomes[eng.send('A', 0)] += 1
        ratio = outcomes[0] / 5000
        self.assertGreater(ratio, 0.45); self.assertLess(ratio, 0.55)
        outcomes2 = {0: 0, 1: 0}
        for _ in range(5000):
            eng = LOCCEngine([1, 1])
            eng.apply('A', 'RY', (math.pi / 3,), [0])
            outcomes2[eng.send('A', 0)] += 1
        r0 = outcomes2[0] / 5000
        self.assertGreater(r0, 0.70); self.assertLess(r0, 0.80)

    def test_terminal_integration(self):
        _, out = capture(self.t.cmd_locc, '4 4 4')
        self.assertTrue(self.t.locc_mode)
        self.assertEqual(self.t.locc.n_regs, 3)
        self.assertIn('C=4q', out)
        capture(self.t.cmd_locc, 'OFF')
        self.assertFalse(self.t.locc_mode)
        # 3-party run
        capture(self.t.cmd_locc, '2 2 2')
        self.t.shots = 50
        self.t.program = {10: '@A H 0', 20: '@B H 0', 30: '@C H 0', 40: 'MEASURE'}
        _, out = capture(self.t.cmd_run)
        for reg in ['Register A', 'Register B', 'Register C']:
            self.assertIn(reg, out)
        # SEND from any register
        capture(self.t.cmd_locc, '2 2 2')
        self.t.shots = 50
        self.t.program = {10: '@C H 0', 20: 'SEND C 0 -> c0',
                          30: 'IF c0 THEN @A X 0', 40: 'MEASURE'}
        capture(self.t.cmd_run)
        self.assertIsNotNone(self.t.last_counts)
        # STATUS
        capture(self.t.cmd_locc, '5 10 15')
        _, out = capture(self.t.cmd_locc, 'STATUS')
        self.assertIn('A=5q', out); self.assertIn('C=15q', out)
        # JOINT limit
        _, out = capture(self.t.cmd_locc, 'JOINT 20 20')
        self.assertIn('limited', out)
        # LOCCINFO
        capture(self.t.cmd_locc, '3 3 3')
        _, out = capture(self.t.cmd_loccinfo)
        self.assertIn('3 parties', out)
        # colon inheritance
        capture(self.t.cmd_locc, '2 2 2')
        self.t.shots = 50
        self.t.program = {10: '@C H 0 : X 1', 20: 'MEASURE'}
        capture(self.t.cmd_run)
        self.assertIsNotNone(self.t.last_counts)
        # per-line error
        capture(self.t.cmd_locc, '2 2')
        self.t.program = {10: '@A H 0', 20: '@A FOOBAR 0', 30: 'MEASURE'}
        _, out = capture(self.t.cmd_run)
        self.assertIn('LINE 20', out)
        # CTRL in LOCC
        capture(self.t.cmd_locc, '3 3')
        self.t.shots = 100
        self.t.program = {10: '@A X 0', 20: '@A CTRL H 0, 1', 30: 'MEASURE'}
        capture(self.t.cmd_run)
        self.assertIsNotNone(self.t.last_counts)
        capture(self.t.cmd_locc, 'JOINT 3 3')
        self.t.shots = 100
        self.t.program = {10: '@A X 0', 20: '@A CTRL H 0, 1', 30: 'MEASURE'}
        capture(self.t.cmd_run)
        self.assertIsNotNone(self.t.last_counts)
        # 20-qubit LOCC
        capture(self.t.cmd_locc, '20 20 20')
        self.assertEqual(self.t.locc.n_total, 60)

    def test_locc_demos(self):
        _, out = capture(self.t.cmd_demo, 'LOCC-TELEPORT')
        self.assertIn('LOCC Teleportation', out)
        self.assertIsNotNone(self.t.last_counts)
        t2 = QubasicTerminal()
        _, out = capture(t2.cmd_demo, 'LOCC-COORD')
        self.assertIn('Classical Coordination', out)
        self.assertIsNotNone(t2.last_counts)


# ---------------------------------------------------------------------------
# 9. TestFileIO
# ---------------------------------------------------------------------------
class TestFileIO(unittest.TestCase):
    """Save/load, include depth, nested include, blocks export,
    run_script, DEF BEGIN."""

    def setUp(self):
        self.t = QubasicTerminal()

    def test_save_load(self):
        self.t.num_qubits = 3; self.t.shots = 512
        self.t.program = {10: 'H 0', 20: 'CX 0,1', 30: 'MEASURE'}
        path = '_test_save_load_roundtrip.qb'
        try:
            capture(self.t.cmd_save, path)
            t2 = QubasicTerminal(); capture(t2.cmd_load, path)
            self.assertEqual(t2.num_qubits, 3)
            self.assertEqual(t2.shots, 512)
            self.assertEqual(len(t2.program), 3)
        finally:
            if os.path.exists(path):
                os.unlink(path)
        # LOAD silent
        path2 = '_test_load_silent.qb'
        with open(path2, 'w') as f:
            f.write("QUBITS 2\n10 H 0\n")
        try:
            t3 = QubasicTerminal()
            _, out = capture(t3.cmd_load, path2)
            self.assertNotIn('READY', out); self.assertIn('LOADED', out)
        finally:
            os.unlink(path2)
        # directory rejected
        _, out = capture(self.t.cmd_load, '.')
        self.assertIn('directory', out.lower())

    def test_include_security(self):
        for cmd in ["EXPORT evil.qasm", "CSV evil.csv", "SAVE evil.qb", "LOAD something.qb"]:
            path = '_test_include_block.qb'
            with open(path, 'w') as f:
                f.write(f"10 H 0\n{cmd}\n20 X 0\n")
            try:
                _, out = capture(QubasicTerminal().cmd_include, path)
                self.assertIn(f'line 2 left out: {cmd}', out)
            finally:
                os.unlink(path)
        # depth limit
        self.t.editor.include_depth = 100
        _, out = capture(self.t.cmd_include, 'anything.qb')
        self.assertIn('DEPTH LIMIT', out)
        self.t.editor.include_depth = 0
        # nonexistent
        _, out = capture(self.t.cmd_include, 'nonexistent_file_xyz.qb')
        self.assertIn('NOT FOUND', out)

    def test_nested_include(self):
        inner = '_test_inner.qb'; outer = '_test_outer.qb'
        with open(inner, 'w') as f:
            f.write("10 H 0\n")
        with open(outer, 'w') as f:
            f.write(f"INCLUDE {inner}\n20 X 1\n")
        try:
            _, out = capture(self.t.cmd_include, outer)
            self.assertIn(10, self.t.program)
            self.assertIn(20, self.t.program)
            self.assertNotIn('BLOCKED', out)
        finally:
            os.unlink(inner); os.unlink(outer)
        # self-including depth limit
        path = '_test_self.qb'
        with open(path, 'w') as f:
            f.write(f"10 H 0\nINCLUDE {path}\n")
        try:
            _, out = capture(QubasicTerminal().cmd_include, path)
            self.assertTrue('DEPTH LIMIT' in out or 'INCLUDE CYCLE' in out)
        finally:
            os.unlink(path)

    def test_run_script(self):
        # basic
        with tempfile.NamedTemporaryFile(suffix='.qb', delete=False, mode='w') as f:
            f.write("QUBITS 2\nSHOTS 512\n10 H 0\n20 CX 0,1\n30 MEASURE\n"); path = f.name
        try:
            t2 = QubasicTerminal(); capture(run_script, path, t2)
            self.assertEqual(t2.num_qubits, 2); self.assertEqual(t2.shots, 512)
            self.assertIn(10, t2.program)
        finally:
            os.unlink(path)
        # multiline DEF
        with tempfile.NamedTemporaryFile(suffix='.qb', delete=False, mode='w') as f:
            f.write("DEF BEGIN BELL\nH 0\nCX 0,1\nDEF END\n10 BELL\n"); path = f.name
        try:
            t3 = QubasicTerminal(); capture(run_script, path, t3)
            self.assertIn('BELL', t3.subroutines)
            self.assertEqual(len(t3.subroutines['BELL']['body']), 2)
        finally:
            os.unlink(path)
        # comments skipped
        with tempfile.NamedTemporaryFile(suffix='.qb', delete=False, mode='w') as f:
            f.write("# Comment\nQUBITS 3\n10 H 0\n"); path = f.name
        try:
            t4 = QubasicTerminal(); capture(run_script, path, t4)
            self.assertEqual(t4.num_qubits, 3)
        finally:
            os.unlink(path)

    def test_def_begin_in_script(self):
        # with params
        with tempfile.NamedTemporaryFile(suffix='.qb', delete=False, mode='w') as f:
            f.write("QUBITS 2\nDEF BEGIN ROT(angle, q)\nRX angle, q\nRZ angle, q\n"
                    "DEF END\n10 ROT PI/4, 0\n20 MEASURE\n"); path = f.name
        try:
            t2 = QubasicTerminal(); capture(run_script, path, t2)
            self.assertEqual(t2.subroutines['ROT']['params'], ['angle', 'q'])
            self.assertIsNotNone(t2.last_counts)
        finally:
            os.unlink(path)
        # builtin rejected
        with tempfile.NamedTemporaryFile(suffix='.qb', delete=False, mode='w') as f:
            f.write("DEF BEGIN H\nX 0\nDEF END\n"); path = f.name
        try:
            _, out = capture(run_script, path, QubasicTerminal())
            self.assertIn('CANNOT REDEFINE', out)
        finally:
            os.unlink(path)


# ---------------------------------------------------------------------------
# 10. TestDemos
# ---------------------------------------------------------------------------
class TestDemos(unittest.TestCase):
    """Demo circuits run and produce correct results."""

    def _run(self, name):
        t = QubasicTerminal()
        _, out = capture(t.cmd_demo, name)
        return t, out

    def test_demos_run(self):
        for name in ['BELL', 'GHZ', 'QFT', 'RANDOM']:
            with self.subTest(demo=name):
                t, _ = self._run(name)
                self.assertIsNotNone(t.last_counts)
        t, out = self._run('BELL')
        self.assertIn('Bell State', out)

    def test_demo_correctness(self):
        # Grover
        t, _ = self._run('GROVER')
        self.assertEqual(max(t.last_counts, key=t.last_counts.get), '101')
        # Bernstein-Vazirani
        t, _ = self._run('BERNSTEIN')
        self.assertTrue(max(t.last_counts, key=t.last_counts.get).endswith('1011'))
        # Superdense
        t, _ = self._run('SUPERDENSE')
        self.assertEqual(t.last_counts.get('11', 0), t.shots)
        # Deutsch
        t, _ = self._run('DEUTSCH')
        self.assertEqual(max(t.last_counts, key=t.last_counts.get)[-1], '1')
        # Teleport: the received qubit reads 1 a quarter of the time
        t, _ = self._run('TELEPORT')
        self.assertEqual(set(t.last_counts), {'0', '1'})
        self.assertAlmostEqual(t.last_counts['1'] / sum(t.last_counts.values()), 0.25, delta=0.07)

    def test_demo_list(self):
        _, out = capture(QubasicTerminal().cmd_demo, 'LIST')
        self.assertIn('BELL', out); self.assertIn('LOCC-TELEPORT', out)


# ---------------------------------------------------------------------------
# 11. TestMeasurement
# ---------------------------------------------------------------------------
class TestMeasurement(unittest.TestCase):
    """Basis measurement, MEAS, SYNDROME, RESET."""

    def setUp(self):
        self.t = QubasicTerminal()

    def test_basis_measurements(self):
        """MEASURE_X/Y/Z rotate into the basis and measure into m<basis>_<q>: |+>
        reads 0 in X, |1> reads 1 in Z, and |+> is random in Y. Printing the bit
        runs the program live, where it holds each shot's outcome."""
        for basis, var, prep, want in (('MEASURE_X', 'mx_0', 'H 0', {'0'}),
                                       ('MEASURE_Z', 'mz_0', 'X 0', {'1'}),
                                       ('MEASURE_Y', 'my_0', 'H 0', {'0', '1'})):
            with self.subTest(basis=basis):
                t = QubasicTerminal(); t.num_qubits = 1; t.shots = 200; t._seed = 3
                t.program = {10: prep, 20: f'{basis} 0', 30: 'MEASURE'}
                capture(t.cmd_run)
                self.assertEqual(set(t.last_counts), want)
                t.program = {10: prep, 20: f'{basis} 0', 30: f'PRINT {var}', 40: 'MEASURE'}
                capture(t.cmd_run)
                self.assertIn(str(int(t.variables[var])), want)

    def test_meas(self):
        # MEAS is a real mid-circuit measurement in standard mode (dynamic circuit).
        t = QubasicTerminal(); t.num_qubits = 2
        t.program = {10: 'X 0', 20: 'MEAS 0 -> result', 30: 'MEASURE'}
        capture(t.cmd_run)
        self.assertIsNotNone(t.last_counts)
        self.assertEqual(max(t.last_counts, key=t.last_counts.get), '01')
        # Feedforward: measure-and-correct always lands in |0>.
        t3 = QubasicTerminal(); t3.num_qubits = 1; t3.shots = 200
        t3.program = {10: 'H 0', 20: 'MEAS 0 -> c', 30: 'IF c THEN X 0', 40: 'MEASURE'}
        capture(t3.cmd_run)
        self.assertEqual(set(t3.last_counts), {'0'})
        # MEAS still works in LOCC mode
        t2 = QubasicTerminal()
        capture(t2.cmd_locc, '2 2')
        t2.program = {10: '@A H 0', 20: 'SEND A 0 -> result', 30: 'MEASURE'}
        capture(t2.cmd_run)
        self.assertIn('result', t2.variables)

    def test_syndrome(self):
        """SYNDROME measures a stabilizer through an ancilla (the last qubit),
        leaving the data qubits alone and the ancilla reset."""
        for prep, pauli, bit in ((['H 0', 'CX 0,1'], 'ZZ', 0),      # a Bell pair has even Z parity
                                 (['X 0'], 'ZZ', 1),                # |01> has odd Z parity
                                 (['H 0', 'H 1'], 'XX', 0)):        # |++> is a +1 eigenstate of XX
            with self.subTest(pauli=pauli, prep=prep):
                t = QubasicTerminal(); t.num_qubits = 3; t.shots = 40; t._seed = 3
                lines = prep + [f'SYNDROME {pauli} 0 1 -> s0', 'PRINT s0', 'MEASURE']
                t.program = {10 * (i + 1): ln for i, ln in enumerate(lines)}
                _, out = capture(t.cmd_run)
                self.assertEqual(out.split('RAN ')[0].split(), [str(bit)])
                self.assertEqual(t.variables['s0'], bit)
                self.assertTrue(all(key[0] == '0' for key in t.last_counts))     # ancilla reset
        t2 = QubasicTerminal(); t2.num_qubits = 4
        t2.program = {10: 'SYNDROME ZZZ 0 1 -> s', 20: 'MEASURE'}
        _, out = capture(t2.cmd_run)
        self.assertIn('Pauli string length (3) must match qubit count (2)', out)

    def test_reset(self):
        for prog, expected_state in [
            ({10: 'X 0', 20: 'RESET 0', 30: 'MEASURE'}, '0'),
            ({10: 'H 0', 20: 'RESET 0', 30: 'MEASURE'}, '0'),
            ({10: 'X 0', 20: 'RESET 0', 30: 'RESET 0', 40: 'MEASURE'}, '0'),
        ]:
            with self.subTest(prog=prog):
                t = QubasicTerminal(); t.num_qubits = 1; t.shots = 100
                t.program = prog; capture(t.cmd_run)
                self.assertEqual(t.last_counts.get(expected_state, 0), 100)
        # preserves other qubits
        t2 = QubasicTerminal(); t2.num_qubits = 2; t2.shots = 100
        t2.program = {10: 'X 1', 20: 'H 0', 30: 'RESET 0', 40: 'MEASURE'}
        capture(t2.cmd_run)
        self.assertEqual(t2.last_counts.get('10', 0), 100)


# ---------------------------------------------------------------------------
# 12. TestMisc
# ---------------------------------------------------------------------------
class TestMisc(unittest.TestCase):
    """Edge cases, DEF multiline, subroutine recursion, RAM, noise,
    sweep, benchmark, step mode, entropy comma, debug."""

    def setUp(self):
        self.t = QubasicTerminal()

    def test_edge_cases(self):
        _, out = capture(self.t.cmd_run)
        self.assertIn('NOTHING', out)
        self.t.num_qubits = 2
        _, out = capture(self.t.dispatch, 'H 5')
        self.assertIn('OUT OF RANGE', out)
        _, out = capture(self.t.dispatch, 'FOOBAR 0')
        self.assertIn('UNKNOWN', out)
        # nested for, negative step (keep 4 qubits throughout)
        t4 = QubasicTerminal(); t4.num_qubits = 4
        t4.program = {10: 'FOR I = 0 TO 1', 20: 'FOR J = 2 TO 3',
                      30: 'CX I, J', 40: 'NEXT J', 50: 'NEXT I', 60: 'MEASURE'}
        capture(t4.cmd_run)
        self.assertIsNotNone(t4.last_counts)
        t4b = QubasicTerminal(); t4b.num_qubits = 4
        t4b.program = {10: 'FOR I = 3 TO 0 STEP -1', 20: 'H I',
                       30: 'NEXT I', 40: 'MEASURE'}
        capture(t4b.cmd_run)
        self.assertGreater(len(t4b.last_counts), 1)
        # immediate gate
        capture(t4b.run_immediate, 'H 0')
        self.assertIsNotNone(t4b.last_sv)
        # CTRL
        t3 = QubasicTerminal(); t3.num_qubits = 3
        t3.program = {10: 'X 0', 20: 'CTRL H 0, 1', 30: 'MEASURE'}
        capture(t3.cmd_run)
        self.assertIsNotNone(t3.last_counts)
        # INV
        t1 = QubasicTerminal(); t1.num_qubits = 1
        t1.program = {10: 'H 0', 20: 'INV H 0', 30: 'MEASURE'}
        capture(t1.cmd_run)
        self.assertEqual(t1.last_counts.get('0', 0), t1.shots)
        # BARRIER
        t2 = QubasicTerminal(); t2.num_qubits = 2
        t2.program = {10: 'H 0', 20: 'BARRIER', 30: 'CX 0,1', 40: 'MEASURE'}
        capture(t2.cmd_run)
        self.assertIsNotNone(t2.last_counts)
        # comments
        tc = QubasicTerminal(); tc.num_qubits = 1
        tc.program = {10: "REM comment", 20: 'H 0', 30: 'MEASURE'}
        capture(tc.cmd_run)
        self.assertIsNotNone(tc.last_counts)
        tc2 = QubasicTerminal(); tc2.num_qubits = 1
        tc2.program = {10: "' comment", 20: 'X 0', 30: 'MEASURE'}
        capture(tc2.cmd_run)
        self.assertEqual(tc2.last_counts.get('1', 0), tc2.shots)
        # 20-qubit
        t20 = QubasicTerminal(); t20.num_qubits = 20; t20.shots = 10; t20.program = {}
        ln = 10
        for i in range(20):
            t20.program[ln] = f'H {i}'; ln += 10
        t20.program[ln] = 'MEASURE'
        capture(t20.cmd_run)
        self.assertIsNotNone(t20.last_counts)

    def test_info_commands(self):
        _, out = capture(self.t.cmd_dir, '.'); self.assertTrue(len(out) > 0)
        _, out = capture(self.t.cmd_help)
        self.assertIn('QUBASIC', out)
        _, out = capture(self.t.cmd_help, 'ALL')
        self.assertIn('LOCC', out)
        self.t.variables['x'] = 42
        _, out = capture(self.t.cmd_vars); self.assertIn('x = 42', out)
        capture(self.t.cmd_def, 'BELL = H 0 : CX 0,1')
        _, out = capture(self.t.cmd_defs); self.assertIn('BELL', out)
        self.t.num_qubits = 4; capture(self.t.cmd_reg, 'data 2')
        _, out = capture(self.t.cmd_regs); self.assertIn('data', out)

    def test_noise(self):
        capture(self.t.cmd_noise, 'depolarizing 0.01')
        self.assertIsNotNone(self.t.noise.model)
        capture(self.t.cmd_noise, 'OFF')
        self.assertIsNone(self.t.noise.model)
        # heavy depolarizing adds errors (1 qubit)
        t1 = QubasicTerminal(); t1.num_qubits = 1; t1.shots = 1000
        t1.program = {10: 'X 0', 20: 'MEASURE'}
        capture(t1.cmd_run)
        self.assertEqual(t1.last_counts.get('1', 0), 1000)
        capture(t1.cmd_noise, 'depolarizing 0.3')
        capture(t1.cmd_run)
        self.assertGreater(t1.last_counts.get('0', 0), 10)
        # off restores clean
        capture(t1.cmd_noise, 'OFF')
        t1.shots = 100; capture(t1.cmd_run)
        self.assertEqual(t1.last_counts.get('1', 0), 100)
        # 3-qubit gate
        t3 = QubasicTerminal(); t3.num_qubits = 3; t3.shots = 1000
        t3.program = {10: 'X 0', 20: 'X 1', 30: 'CCX 0,1,2', 40: 'MEASURE'}
        capture(t3.cmd_run)
        self.assertEqual(t3.last_counts.get('111', 0), 1000)
        capture(t3.cmd_noise, 'depolarizing 0.3'); capture(t3.cmd_run)
        self.assertGreater(sum(v for k, v in t3.last_counts.items() if k != '111'), 0)
        capture(t3.cmd_noise, 'OFF')

    def test_sweep(self):
        self.t.num_qubits = 1
        self.t.program = {10: 'RX angle, 0', 20: 'MEASURE'}
        _, out = capture(self.t.cmd_sweep, 'angle 0 PI 3')
        self.assertIn('SWEEP', out)
        self.assertEqual(len([l for l in out.split('\n') if 'angle=' in l]), 3)
        _, out = capture(self.t.cmd_sweep, 'angle 0 1 2')
        self.assertIn('angle=  0.0000', out); self.assertIn('angle=  1.0000', out)
        _, out = capture(self.t.cmd_sweep, 'angle 0 PI 5')
        self.assertEqual(len([l for l in out.split('\n') if 'angle=' in l]), 5)
        _, out = capture(self.t.cmd_sweep, 'angle 0 PI 1')
        self.assertEqual(len([l for l in out.split('\n') if 'angle=' in l]), 1)
        _, out = capture(self.t.cmd_sweep, 'angle 0 PI 0')
        self.assertIn('at least 1', out)

    def test_ram(self):
        _, out = capture(self.t.cmd_ram)
        self.assertTrue('RAM' in out or 'psutil' in out)
        if 'psutil' not in out:
            self.assertIn('qubits', out)
        capture(self.t.cmd_locc, '4 4')
        _, out = capture(self.t.cmd_ram)
        if 'psutil' not in out:
            self.assertIn('LOCC', out)

    def test_benchmark(self):
        """BENCH times a statevector run at each qubit count and skips one that
        cannot fit in memory."""
        _, out = capture(self.t.cmd_bench, '4 8 60')
        self.assertIn('statevector', out)
        rows = [line.split() for line in out.splitlines() if line.strip()[:1].isdigit()]
        self.assertEqual([r[0] for r in rows], ['4', '8', '60'])
        self.assertTrue(rows[0][1].endswith('s') and rows[1][1].endswith('s'))
        self.assertEqual(rows[2][1], 'skipped:')

    def test_def_multiline(self):
        import unittest.mock
        with unittest.mock.patch('builtins.input', side_effect=['H 0', 'CX 0,1', 'DEF END']):
            capture(self.t.cmd_def, 'BEGIN BELL')
        self.assertIn('BELL', self.t.subroutines)
        self.assertEqual(len(self.t.subroutines['BELL']['body']), 2)
        t2 = QubasicTerminal()
        with unittest.mock.patch('builtins.input', side_effect=['RX angle, q', 'RZ angle, q', 'END']):
            capture(t2.cmd_def, 'BEGIN ROT(angle, q)')
        self.assertEqual(t2.subroutines['ROT']['params'], ['angle', 'q'])
        t3 = QubasicTerminal()
        with unittest.mock.patch('builtins.input', side_effect=KeyboardInterrupt):
            capture(t3.cmd_def, 'BEGIN FOO')
        self.assertNotIn('FOO', t3.subroutines)

    def test_subroutine_recursion(self):
        t = QubasicTerminal(); t.num_qubits = 2
        capture(t.cmd_def, 'LOOP = LOOP')
        t.program = {10: 'LOOP', 20: 'MEASURE'}
        _, out = capture(t.cmd_run)
        self.assertIn('RECURSION: LOOP calls itself', out)
        self.assertIsNone(t.last_counts)

    def test_loop_without_do(self):
        t = QubasicTerminal(); t.num_qubits = 1
        t.program = {10: 'LOOP', 20: 'END'}
        _, out = capture(t.cmd_run)
        self.assertIn('LINE 10: LOOP without DO', out)

    def test_step_mode(self):
        import unittest.mock
        t = QubasicTerminal(); t.num_qubits = 2; t.program = {10: 'H 0', 20: 'CX 0,1'}
        with unittest.mock.patch('builtins.input', side_effect=['', '', 'Q']):
            _, out = capture(t.cmd_step)
        self.assertIn('STEP MODE', out)
        after_h = out.index('+0.707|00\u27e9 +0.707|01\u27e9')
        after_cx = out.index('+0.707|00\u27e9 +0.707|11\u27e9')
        self.assertLess(after_h, after_cx)
        self.assertIn('DONE', out)
        _, out = capture(QubasicTerminal().cmd_step)
        self.assertIn('NOTHING', out)

    def test_entropy_comma(self):
        """ENTROPY a, b takes a partition: a Bell pair on 0, 1 is pure, so it has
        no entanglement with qubit 2."""
        t = QubasicTerminal(); t.num_qubits = 3
        t.program = {10: 'H 0', 20: 'CX 0,1', 30: 'MEASURE'}
        capture(t.cmd_run)
        _, out = capture(t.cmd_entropy, '0, 1')
        self.assertIn('S(A) = 0.000000 bits', out)
        self.assertIn('Partition A: qubits [0, 1]', out)

    def test_every_exported_name_is_there(self):
        import qubasic_core
        from qubasic_core import engine, terminal
        for name in qubasic_core.__all__:
            with self.subTest(name=name):
                self.assertTrue(hasattr(qubasic_core, name))
        # Code written against the classes' earlier names finds the same classes.
        for module, kinds in ((terminal, ('Terminal',)), (engine, ('Error', 'SyntaxError', 'RuntimeError', 'BuildError',
                                                                   'RangeError', 'IOError', 'UndefinedError'))):
            for kind in kinds:
                with self.subTest(kind=kind):
                    self.assertIs(getattr(module, 'QBasic' + kind), getattr(module, 'Qubasic' + kind))
                    self.assertIs(getattr(qubasic_core, 'QBasic' + kind), getattr(qubasic_core, 'Qubasic' + kind))

    def test_package_exports_and_dynamic_meas(self):
        import qubasic_core
        self.assertTrue(hasattr(qubasic_core, 'QubasicTerminal'))
        t = QubasicTerminal(); t.num_qubits = 2
        t.program = {10: 'X 0', 20: 'MEAS 0 -> r', 30: 'MEASURE'}
        capture(t.cmd_run)
        self.assertIsNotNone(t.last_counts)  # MEAS is a dynamic measurement, not an error
        from qubasic_core.engine import TerminalProtocol
        self.assertIsInstance(t, TerminalProtocol)
        from qubasic_core.engine import ExecResult
        self.assertIs(ExecResult.ADVANCE, ExecResult.ADVANCE)


# ---------------------------------------------------------------------------
# 13. TestAdditionalCoverage
# ---------------------------------------------------------------------------
class TestAdditionalCoverage(unittest.TestCase):
    """Additional coverage: WAIT, ON TIMER, ON MEASURE, DIR, OPTION BASE,
    error handler limit, cache invalidation, named states, stabilizer
    fallback, multi-line IF."""

    def setUp(self):
        self.t = QubasicTerminal()

    def test_wait_timeout(self):
        # WAIT with a condition that never matches should print TIMEOUT
        # addr=0 peeks zero-page[0]=0, mask=255, target=1 -> (0 & 255) != 1 -> timeout
        _, out = capture(self.t.cmd_wait, '0, 255, 1, 0.1')
        self.assertIn('WAIT TIMEOUT', out)

    def test_on_timer_callback(self):
        # Set up ON TIMER via program execution, verify target is set
        self.t.num_qubits = 1
        self.t.program = {
            10: 'ON TIMER(5) GOSUB 100',
            20: 'H 0',
            30: 'MEASURE',
            100: 'RETURN',
        }
        capture(self.t.cmd_run)
        self.assertEqual(self.t.events.timer_target, 100)

    def test_on_measure_callback(self):
        # Set up ON MEASURE GOSUB target, verify target is set
        self.t.num_qubits = 1
        self.t.program = {
            10: 'ON MEASURE GOSUB 100',
            20: 'H 0',
            30: 'MEASURE',
            100: 'RETURN',
        }
        capture(self.t.cmd_run)
        self.assertEqual(self.t.events.measure_target, 100)

    def test_dir_with_path(self):
        """DIR lists the .qb and .bas programs in a directory with their sizes."""
        cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as d:
            os.chdir(d)
            try:
                os.mkdir('progs')
                os.mkdir(os.path.join('progs', 'sub'))
                for name, text in (('a.qb', '10 H 0\n'), ('b.bas', 'PRINT 1\n'), ('c.txt', 'x')):
                    with open(os.path.join('progs', name), 'w', newline='\n') as f:
                        f.write(text)
                _, out = capture(self.t.cmd_dir, 'progs')
            finally:
                os.chdir(cwd)
        rows = [line.split() for line in out.splitlines() if line.strip()]
        self.assertEqual(rows, [['a.qb', '7', 'bytes'], ['b.bas', '8', 'bytes']])

    def test_option_base_stored(self):
        # OPTION BASE 1 in a program should set _option_base to 1
        self.t.num_qubits = 1
        self.t.program = {10: 'OPTION BASE 1', 20: 'H 0', 30: 'MEASURE'}
        capture(self.t.cmd_run)
        self.assertEqual(self.t.symbols.option_base, 1)

    def test_error_handler_limit(self):
        # ON ERROR GOTO handler with 300+ lines should not hang
        prog = {10: 'ON ERROR GOTO 1000', 20: 'ERROR 99'}
        # Create 300+ handler lines starting at 1000
        for i in range(310):
            prog[1000 + i] = f'PRINT "handler line {i}"'
        self.t.num_qubits = 1
        self.t.program = prog
        _, out = capture(self.t.cmd_run)
        self.assertIn('ERROR HANDLER LIMIT', out)

    def test_cache_invalidation(self):
        # Run a program twice with the same config: cache key should match
        self.t.num_qubits = 1; self.t.shots = 10
        self.t.program = {10: 'X 0', 20: 'MEASURE'}
        capture(self.t.cmd_run)
        key1 = self.t._circuit_cache_key
        self.assertIsNotNone(key1)
        capture(self.t.cmd_run)
        key2 = self.t._circuit_cache_key
        self.assertEqual(key1, key2)
        # Change noise model: cache key should change
        capture(self.t.cmd_noise, 'depolarizing 0.01')
        capture(self.t.cmd_run)
        key3 = self.t._circuit_cache_key
        self.assertNotEqual(key2, key3)
        capture(self.t.cmd_noise, 'OFF')

    def test_named_state_errors(self):
        # |GHZ3> with dim < 8 (fewer than 3 qubits) falls back to |0>
        from qubasic_core.circuits import _resolve_named_state
        sv = _resolve_named_state('|GHZ3>', 2)  # 2 qubits -> dim=4 < 8
        self.assertAlmostEqual(sv[0], 1.0)  # fallback to |0>
        self.assertAlmostEqual(np.sum(np.abs(sv)**2), 1.0)
        # |GHZ3> with 3+ qubits should give a proper GHZ state
        sv3 = _resolve_named_state('|GHZ3>', 3)  # 3 qubits -> dim=8
        self.assertAlmostEqual(abs(sv3[0])**2, 0.5)
        self.assertAlmostEqual(abs(sv3[7])**2, 0.5)
        # |GHZ4> with dim < 16 falls back to |0>
        sv4 = _resolve_named_state('|GHZ4>', 3)  # 3 qubits -> dim=8 < 16
        self.assertAlmostEqual(sv4[0], 1.0)

    def test_stabilizer_fallback(self):
        """METHOD stabilizer runs a non-Clifford circuit on the statevector, says
        so, and the summary names the method used."""
        self.t.num_qubits = 1; self.t.shots = 10
        capture(self.t.cmd_method, 'stabilizer')
        self.t.program = {10: 'H 0', 20: 'T 0', 30: 'MEASURE'}
        _, out = capture(self.t.cmd_run)
        capture(self.t.cmd_method, 'automatic')
        self.assertIn('METHOD stabilizer runs Clifford circuits only', out)
        self.assertIn('method=statevector', out)
        self.assertEqual(sum(self.t.last_counts.values()), 10)

    def test_multi_line_if(self):
        # Single-line IF/THEN/ELSE verifying the correct branch executes
        t = QubasicTerminal(); t.num_qubits = 1; t.shots = 100
        t.variables['flag'] = 1
        t.program = {
            10: 'IF flag == 1 THEN X 0 ELSE H 0',
            20: 'MEASURE',
        }
        capture(t.cmd_run)
        # flag is 1, so X 0 should execute -> deterministic |1>
        self.assertEqual(t.last_counts.get('1', 0), 100)
        # Test the ELSE branch
        t2 = QubasicTerminal(); t2.num_qubits = 1; t2.shots = 100
        t2.variables['flag'] = 0
        t2.program = {
            10: 'IF flag == 1 THEN X 0 ELSE H 0',
            20: 'MEASURE',
        }
        capture(t2.cmd_run)
        # flag is 0, so H 0 should execute -> superposition
        self.assertGreater(len(t2.last_counts), 1)
        # Multi-line block using IF/GOTO pattern
        t3 = QubasicTerminal(); t3.num_qubits = 1; t3.shots = 100
        t3.variables['flag'] = 0
        t3.program = {
            10: 'IF flag == 0 THEN GOTO 30',
            20: 'X 0',
            30: 'H 0',
            40: 'MEASURE',
        }
        capture(t3.cmd_run)
        # flag is 0 -> skip X 0 -> H 0 -> superposition
        self.assertGreater(len(t3.last_counts), 1)
        # ELSE/END IF as program markers (no-op during execution)
        t4 = QubasicTerminal(); t4.num_qubits = 1; t4.shots = 100
        t4.program = {
            10: 'IF 1 == 1 THEN X 0',
            20: 'ELSE',
            30: 'END IF',
            40: 'MEASURE',
        }
        capture(t4.cmd_run)
        self.assertEqual(t4.last_counts.get('1', 0), 100)


# ---------------------------------------------------------------------------
# TestPrintAndCompounds
# ---------------------------------------------------------------------------
class TestPrintAndCompounds(unittest.TestCase):
    """PRINT separators and quoting, compound LOCC lines, SAVE_EXPECT across
    reruns."""

    def _ghz3(self):
        v = np.zeros(8, dtype=complex)
        v[0] = v[7] = 1 / np.sqrt(2)
        return v

    def test_locc_colon_compound_at_register(self):
        """LOCC: colon-compound @REG lines apply every gate (explicit and inherited)."""
        for line in ('@A H 0 : @A CX 0,1 : @A CX 0,2',   # explicit @A per clause
                     '@A H 0 : CX 0,1 : CX 0,2'):         # @A inherited
            t = QubasicTerminal()
            t.locc = LOCCEngine([3], joint=True)
            t.locc_mode = True
            t.shots = 1
            t.process(f'10 {line}', track_undo=False)
            t.process('20 MEASURE', track_undo=False)
            capture(t.cmd_run)
            sv = np.ascontiguousarray(t.locc.sv).ravel()
            fid = abs(np.vdot(self._ghz3(), sv)) ** 2
            self.assertGreater(fid, 0.999, f"GHZ not built by: {line}")

    def test_save_expect_preserved_across_rerun(self):
        """SAVE_EXPECT keeps prior values on re-run instead of zeroing them."""
        t = QubasicTerminal()
        t.num_qubits = 2
        t.shots = 64
        t.process('10 H 0', track_undo=False)
        t.process('20 CX 0,1', track_undo=False)
        t.process('30 SAVE_EXPECT ZZ 0,1 -> zz', track_undo=False)
        t.process('40 SAVE_EXPECT XX 0,1 -> xx', track_undo=False)
        capture(t.cmd_run)
        self.assertAlmostEqual(t.variables['zz'], 1.0, places=6)
        self.assertAlmostEqual(t.variables['xx'], 1.0, places=6)
        # A second run that still contains the SAVE lines must not zero zz/xx
        # before the LET on line 50 reads them.
        t.process('50 LET chsh = SQRT2 * (zz + xx)', track_undo=False)
        capture(t.cmd_run)
        self.assertAlmostEqual(t.variables['chsh'], 2 * math.sqrt(2), places=6)

    def test_print_multi_item_separators(self):
        """PRINT concatenates ';' items and tab-aligns ',' items."""
        t = QubasicTerminal()
        t.num_qubits = 1
        t.variables['S'] = 2.8284271247
        t.process('10 PRINT "S ="; S', track_undo=False)
        _, out = capture(t.cmd_run)
        self.assertIn('S = 2.8284', out)

        t2 = QubasicTerminal()
        t2.num_qubits = 1
        t2.process('10 PRINT "a", "b"', track_undo=False)
        _, out2 = capture(t2.cmd_run)
        line = next(l for l in out2.splitlines() if 'a' in l and 'b' in l)
        self.assertGreaterEqual(line.index('b') - line.index('a'), 14)

    def test_print_does_not_substitute_inside_quotes(self):
        """A variable name inside a quoted PRINT literal is emitted verbatim."""
        t = QubasicTerminal()
        t.num_qubits = 1
        t.variables['S'] = 99.0
        t.process('10 PRINT "value of S here"', track_undo=False)
        _, out = capture(t.cmd_run)
        printed = out.split('RAN ')[0]
        self.assertIn('value of S here', printed)
        self.assertNotIn('99', printed)

    def test_print_preserves_commas_in_quotes_and_calls(self):
        """Top-level split skips commas inside quotes and inside call parens."""
        t = QubasicTerminal()
        t.num_qubits = 1
        t.process('10 PRINT "x,y,z"', track_undo=False)
        _, out = capture(t.cmd_run)
        self.assertIn('x,y,z', out)

        t2 = QubasicTerminal()
        t2.num_qubits = 1
        t2.process('10 LET name$ = "hello"', track_undo=False)
        t2.process('20 PRINT LEFT$(name$, 3)', track_undo=False)
        _, out2 = capture(t2.cmd_run)
        self.assertIn('hel', out2)


class TestAlgorithmPrimitives(unittest.TestCase):
    """QFT, Grover diffusion, multi-controlled gates, adders, phase estimation."""

    @staticmethod
    def _regval(bs, lo, hi, nq):
        return sum(int(bs[nq - 1 - q]) << (q - lo) for q in range(lo, hi + 1))

    def test_qft_roundtrip(self):
        t = QubasicTerminal(); t.num_qubits = 3
        for ln in ['10 X 0', '20 H 1', '30 QFT 0-2', '40 IQFT 0-2']:
            t.process(ln, track_undo=False)
        capture(t.cmd_run)
        sv = np.ascontiguousarray(t.last_sv).ravel()
        ref = QubasicTerminal(); ref.num_qubits = 3
        for ln in ['10 X 0', '20 H 1']:
            ref.process(ln, track_undo=False)
        capture(ref.cmd_run)
        self.assertTrue(np.allclose(sv, np.ascontiguousarray(ref.last_sv).ravel(), atol=1e-9))

    def test_grover_diffuse(self):
        t = QubasicTerminal(); t.num_qubits = 3; t.shots = 2000; t._seed = 1
        for line in ['10 H 0', '20 H 1', '30 H 2']:    # uniform superposition
            t.process(line, track_undo=False)
        body = ['X 1', 'MCZ 0,1,2', 'X 1', 'DIFFUSE 0-2']
        ln = 40
        for _ in range(2):
            for g in body:
                t.process(f'{ln} {g}', track_undo=False); ln += 10
        t.process(f'{ln} MEASURE', track_undo=False)
        capture(t.cmd_run)
        top = max(t.last_counts, key=t.last_counts.get)
        self.assertEqual(top, '101')
        self.assertGreater(t.last_counts['101'] / sum(t.last_counts.values()), 0.9)

    def test_mcx_truth_table(self):
        def out(bits):
            t = QubasicTerminal(); t.num_qubits = 4; t._seed = 1
            for i, b in enumerate(bits):
                if b:
                    t.process(f'{10 + i} X {i}', track_undo=False)
            t.process('50 MCX 0,1,2,3', track_undo=False)
            t.process('60 MEASURE', track_undo=False)
            capture(t.cmd_run)
            return max(t.last_counts, key=t.last_counts.get)
        self.assertEqual(out([1, 1, 1, 0]), '1111')   # all controls 1 -> target flips
        self.assertEqual(out([1, 1, 0, 0]), '0011')   # not all 1 -> target stays

    def test_qadd_and_qaddc(self):
        def qaddc(s, k, n=3):
            t = QubasicTerminal(); t.num_qubits = n; t.shots = 200; t._seed = 1
            for b in range(n):
                if (s >> b) & 1:
                    t.process(f'{10 + b} X {b}', track_undo=False)
            t.process(f'100 QADDC {k}, 0-{n - 1}', track_undo=False)
            t.process('110 MEASURE', track_undo=False)
            capture(t.cmd_run)
            return self._regval(max(t.last_counts, key=t.last_counts.get), 0, n - 1, n)
        for s, k in [(0, 3), (2, 3), (5, 4), (7, 1)]:
            self.assertEqual(qaddc(s, k), (s + k) % 8)

        def qadd(a, b):
            t = QubasicTerminal(); t.num_qubits = 6; t.shots = 200; t._seed = 1
            for bit in range(3):
                if (a >> bit) & 1:
                    t.process(f'{10 + bit} X {bit}', track_undo=False)
                if (b >> bit) & 1:
                    t.process(f'{50 + bit} X {3 + bit}', track_undo=False)
            t.process('100 QADD 0-2, 3-5', track_undo=False)
            t.process('110 MEASURE', track_undo=False)
            capture(t.cmd_run)
            return self._regval(max(t.last_counts, key=t.last_counts.get), 0, 2, 6)
        for a, b in [(2, 3), (1, 1), (7, 7)]:
            self.assertEqual(qadd(a, b), (a + b) % 8)

    def test_qpe(self):
        t = QubasicTerminal(); t.num_qubits = 5; t.shots = 200; t._seed = 1
        t.process('UNITARY UPH = [[1,0],[0,1j]]', track_undo=False)  # phase 0.25 on |1>
        for ln in ['10 X 4', '20 QPE 0-3 4 UPH', '30 MEASURE']:
            t.process(ln, track_undo=False)
        capture(t.cmd_run)
        val = self._regval(max(t.last_counts, key=t.last_counts.get), 0, 3, 5)
        self.assertAlmostEqual(val / 16, 0.25, places=6)


class TestNewCommands(unittest.TestCase):
    """FIDELITY, MINIMIZE, dynamic feedforward IF, device coupling."""

    def test_fidelity(self):
        t = QubasicTerminal(); t.num_qubits = 2
        for ln in ['10 H 0', '20 CX 0,1']:
            t.process(ln, track_undo=False)
        capture(t.cmd_run)
        _, out = capture(t.cmd_fidelity, '|BELL>')
        self.assertIn('1.000000', out)
        _, out2 = capture(t.cmd_fidelity, '[1,0,0,0]')
        self.assertIn('0.500000', out2)

    def test_minimize_vqe(self):
        t = QubasicTerminal(); t.num_qubits = 1
        t.process('10 RY theta, 0', track_undo=False)
        t.process('20 SAVE_EXPECT Z 0 -> cost', track_undo=False)
        t.variables['theta'] = 0.4
        capture(t.cmd_minimize, 'theta -> cost ITERS 120')
        self.assertAlmostEqual(t.variables['_COST'], -1.0, places=3)
        self.assertAlmostEqual(abs(math.cos(t.variables['theta'])), 1.0, places=3)

    def test_dynamic_feedforward(self):
        # Measure-and-correct: always lands in |0> via if_test feedforward.
        t = QubasicTerminal(); t.num_qubits = 1; t.shots = 200; t._seed = 2
        for ln in ['10 H 0', '20 MEAS 0 -> c', '30 IF c THEN X 0', '40 MEASURE']:
            t.process(ln, track_undo=False)
        capture(t.cmd_run)
        self.assertEqual(set(t.last_counts), {'0'})

    def test_coupling_routes(self):
        t = QubasicTerminal(); t.num_qubits = 4; t.shots = 500; t._seed = 1
        for ln in ['10 H 0', '20 CX 0,1', '30 CX 0,2', '40 CX 0,3', '50 MEASURE']:
            t.process(ln, track_undo=False)
        capture(t.cmd_coupling, 'linear')
        capture(t.cmd_run)
        # GHZ correlations survive routing; only all-0 / all-1 appear.
        self.assertEqual(set(t.last_counts), {'0000', '1111'})
        self.assertIsNotNone(t._last_transpiled)


class TestCharacterization(unittest.TestCase):
    """Partial measurement, process tomography, randomized benchmarking."""

    def test_partial_measurement(self):
        # GHZ measured on a subset gives correlated subset counts.
        t = QubasicTerminal(); t.num_qubits = 3; t.shots = 1000; t._seed = 1
        for ln in ['10 H 0', '20 CX 0,1', '30 CX 0,2', '40 MEASURE 0,2']:
            t.process(ln, track_undo=False)
        capture(t.cmd_run)
        self.assertTrue(all(len(k) == 2 for k in t.last_counts))   # two-bit keys
        self.assertEqual(set(t.last_counts), {'00', '11'})         # correlated
        # single-qubit subset gives one-bit keys
        t2 = QubasicTerminal(); t2.num_qubits = 3; t2.shots = 1000; t2._seed = 1
        for ln in ['10 H 0', '20 CX 0,1', '30 MEASURE 1']:
            t2.process(ln, track_undo=False)
        capture(t2.cmd_run)
        self.assertEqual(set(t2.last_counts), {'0', '1'})

    def test_process_tomography(self):
        """PTOMOGRAPHY gives the Pauli transfer matrix: X keeps I and X and flips
        Y and Z; H swaps X and Z and flips Y."""
        for gate, want in (('X 0', [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, -1, 0], [0, 0, 0, -1]]),
                           ('H 0', [[1, 0, 0, 0], [0, 0, 0, 1], [0, 0, -1, 0], [0, 1, 0, 0]])):
            with self.subTest(gate=gate):
                t = QubasicTerminal(); t.num_qubits = 1
                t.process(f'10 {gate}', track_undo=False)
                _, out = capture(t.cmd_ptomography)
                self.assertIn('Trace-preserving: True', out)
                np.testing.assert_allclose(ptm_rows(out), want, atol=1e-3)

    def test_randomized_benchmarking(self):
        # Noiseless single-qubit RB: perfect recovery, f = 1, error per Clifford = 0.
        t = QubasicTerminal(); t.num_qubits = 1; t.shots = 400; t._seed = 3
        capture(t.cmd_rb, '4 3')
        self.assertAlmostEqual(t.variables['_RB_F'], 1.0, places=6)
        self.assertAlmostEqual(t.variables['_RB_EPC'], 0.0, places=6)
        # 24 single-qubit Cliffords are generated.
        self.assertEqual(len(t._single_qubit_cliffords()), 24)


class TestDynamics(unittest.TestCase):
    """Hamiltonian declaration, Trotter evolution, Lindblad, custom channels."""

    @staticmethod
    def _exact_evolve(Hmat, t, dim):
        w, V = np.linalg.eigh(Hmat)
        U = V @ np.diag(np.exp(-1j * t * w)) @ V.conj().T
        psi0 = np.zeros(dim, dtype=complex); psi0[0] = 1
        return U @ psi0

    def test_evolve_exact_single_term(self):
        t = QubasicTerminal(); t.num_qubits = 1
        t.cmd_hamiltonian('H = X 0')
        t.process('10 EVOLVE H, 0.5', track_undo=False)
        capture(t.cmd_run)
        ref = self._exact_evolve(t._hamiltonians['H'].to_matrix(), 0.5, 2)
        sv = np.ascontiguousarray(t.last_sv).ravel()
        self.assertAlmostEqual(abs(np.vdot(ref, sv)) ** 2, 1.0, places=8)

    def test_evolve_trotter_noncommuting(self):
        t = QubasicTerminal(); t.num_qubits = 1
        t.cmd_hamiltonian('H = 1.0 X 0 + 1.0 Z 0')
        t.process('10 EVOLVE H, 0.8, 300', track_undo=False)
        capture(t.cmd_run)
        ref = self._exact_evolve(t._hamiltonians['H'].to_matrix(), 0.8, 2)
        sv = np.ascontiguousarray(t.last_sv).ravel()
        self.assertGreater(abs(np.vdot(ref, sv)) ** 2, 0.9999)

    def test_builders_unitary(self):
        for spec in ('ISING 1.0 0.5', 'HEISENBERG 1.0', 'HUBBARD 1.0 2.0', 'RYDBERG 1.0 0.5 8.0'):
            t = QubasicTerminal(); t.num_qubits = 4
            t.cmd_hamiltonian(f'H = {spec}')
            t.process('10 H 0', track_undo=False)
            t.process('20 EVOLVE H, 0.4, 10', track_undo=False)
            capture(t.cmd_run)
            self.assertAlmostEqual(
                float(np.linalg.norm(np.ascontiguousarray(t.last_sv).ravel())), 1.0, places=6)

    def test_lindblad_decay(self):
        # |1> under sigma-minus at rate 1, t=1 -> excited population e^-1.
        t = QubasicTerminal(); t.num_qubits = 1
        t.process('10 X 0', track_undo=False)
        capture(t.cmd_run)
        capture(t.cmd_lindblad, 'NONE, 1.0, 300, 1.0 SM 0')
        self.assertAlmostEqual(t.variables['_RHO1'], np.exp(-1.0), places=4)

    def test_custom_kraus_channel(self):
        import math
        t = QubasicTerminal(); t.num_qubits = 1; t.shots = 4000; t._seed = 1
        t.cmd_channel(f'AD = [[1,0],[0,{math.sqrt(0.9)}]] ; [[0,{math.sqrt(0.1)}],[0,0]]')
        for ln in ['10 X 0', '20 APPLYCHANNEL AD 0', '30 MEASURE']:
            t.process(ln, track_undo=False)
        capture(t.cmd_run)
        tot = sum(t.last_counts.values())
        self.assertAlmostEqual(t.last_counts.get('1', 0) / tot, 0.9, delta=0.03)


class TestQEC(unittest.TestCase):
    """Stabilizer codes, optimal decoding, logical error rates, thresholds."""

    def test_codes_valid(self):
        t = QubasicTerminal()
        from qubasic_core.qec import _anticommute
        for name in ('REP', 'STEANE', 'SHOR'):
            c = t._qec_code(name)
            self.assertTrue(all(not _anticommute(c['lx'], s) for s in c['stab']))
            self.assertTrue(all(not _anticommute(c['lz'], s) for s in c['stab']))
            self.assertEqual(_anticommute(c['lx'], c['lz']), 1)

    def test_decoder_corrects_weight_one(self):
        # A distance-3 code's optimal decoder must correct every weight-1 error.
        from qubasic_core.qec import _anticommute, _pmul
        t = QubasicTerminal()
        for name in ('REP', 'STEANE', 'SHOR'):
            c = t._qec_code(name)
            dec = t._qec_decoder(c)
            n = c['n']
            for q in range(n):
                for pauli in c['alphabet'].replace('I', ''):
                    err = 'I' * q + pauli + 'I' * (n - q - 1)
                    synd = tuple(_anticommute(err, s) for s in c['stab'])
                    res = _pmul(err, dec.get(synd, 'I' * n))
                    self.assertFalse(_anticommute(res, c['lx']) or _anticommute(res, c['lz']),
                                     f"{name}: weight-1 error {err} not corrected")

    def test_logical_error_rate_and_threshold(self):
        t = QubasicTerminal(); t._seed = 1
        rng = np.random.default_rng(1)
        c3 = t._qec_code('REP', 3)
        c5 = t._qec_code('REP', 5)
        # Below threshold (p=0.1): logical << physical, and larger distance is better.
        ler3 = t._logical_error_rate(c3, 0.1, 8000, rng)
        ler5 = t._logical_error_rate(c5, 0.1, 8000, rng)
        self.assertLess(ler3, 0.1)
        self.assertLess(ler5, ler3)


class TestFrontier(unittest.TestCase):
    """Benchmarking, advanced algorithms, Pauli propagation, qudits, bosonic."""

    def test_pauli_propagation(self):
        t = QubasicTerminal(); t.num_qubits = 1
        t.process('10 X 0', track_undo=False)
        capture(t.cmd_run)
        capture(t.cmd_pauliprop, 'Z 0')
        self.assertAlmostEqual(t.variables['_PAULIPROP'], -1.0, places=6)
        t2 = QubasicTerminal(); t2.num_qubits = 1
        t2.process('10 RY 0.5, 0', track_undo=False)
        capture(t2.cmd_run)
        capture(t2.cmd_pauliprop, 'Z 0')
        self.assertAlmostEqual(t2.variables['_PAULIPROP'], math.cos(0.5), places=6)

    def test_entanglement_measures(self):
        t = QubasicTerminal(); t.num_qubits = 2
        for ln in ['10 H 0', '20 CX 0,1']:
            t.process(ln, track_undo=False)
        capture(t.cmd_run)
        capture(t.cmd_concurrence, '0 1')
        capture(t.cmd_negativity, '0')
        self.assertAlmostEqual(t.variables['_CONCURRENCE'], 1.0, places=5)
        self.assertAlmostEqual(t.variables['_NEGATIVITY'], 0.5, places=5)

    def test_xeb_ideal(self):
        t = QubasicTerminal(); t.num_qubits = 3; t.shots = 1000; t._seed = 1
        capture(t.cmd_xeb, '3 6 8')
        self.assertGreater(t.variables['_XEB'], 0.6)   # ideal ~ 1

    def test_iqpe_and_ampest(self):
        t = QubasicTerminal(); t.num_qubits = 1; t._seed = 1
        t.process('UNITARY UP = [[1,0],[0,-0.7071067811865476+0.7071067811865476j]]', track_undo=False)
        t.process('10 X 0', track_undo=False)
        capture(t.cmd_iqpe, '4 0 UP')
        self.assertAlmostEqual(t.variables['_IQPE'], 0.375, places=6)
        t2 = QubasicTerminal(); t2.num_qubits = 2; t2.shots = 3000; t2._seed = 1
        capture(t2.cmd_ampest, '5 0')
        self.assertAlmostEqual(t2.variables['_AMPEST'], 0.5, delta=0.08)

    def test_shor_factors_15(self):
        t = QubasicTerminal(); t.shots = 3000; t._seed = 2
        capture(t.cmd_shor, '15 7')
        self.assertIn(t.variables.get('_SHOR_FACTOR'), (3, 5))

    def test_hhl(self):
        t = QubasicTerminal(); t.num_qubits = 2; t._seed = 1
        capture(t.cmd_hhl, '1 0 0 2 1 1')
        self.assertGreater(t.variables['_HHL_FIDELITY'], 0.99)

    def test_qudits(self):
        t = QubasicTerminal()
        capture(t.cmd_qudit, '3'); capture(t.cmd_qf, '0')
        self.assertTrue(np.allclose(np.abs(t.qudit.sv) ** 2, 1 / 3, atol=1e-9))
        t2 = QubasicTerminal()
        capture(t2.cmd_qudit, '3')
        for _ in range(3):
            capture(t2.cmd_qx, '0')
        self.assertAlmostEqual(abs(t2.qudit.sv[0]), 1.0, places=9)
        t3 = QubasicTerminal()
        capture(t3.cmd_qudit, '3 2'); capture(t3.cmd_qf, '0'); capture(t3.cmd_qsum, '0 1')
        nz = sorted(i for i, a in enumerate(t3.qudit.sv) if abs(a) > 1e-9)
        self.assertEqual(nz, [0, 4, 8])   # |00>, |11>, |22>

    def test_bosonic(self):
        t = QubasicTerminal()
        capture(t.cmd_bosonic, '1 25'); capture(t.cmd_displace, '0 1')
        diag = t._mode_rdm_diag(0)
        nbar = float(np.sum(np.arange(25) * diag))
        self.assertAlmostEqual(nbar, 1.0, places=3)          # <n> = |alpha|^2
        self.assertAlmostEqual(diag[0], math.exp(-1), places=3)  # Poisson P(0)
        t2 = QubasicTerminal()
        capture(t2.cmd_bosonic, '1 25'); capture(t2.cmd_cat, '0 2')
        cat = t2._mode_rdm_diag(0)
        self.assertLess(sum(cat[k] for k in range(1, 25, 2)), 1e-6)  # even photons only


class TestQECExtras(unittest.TestCase):
    """Surface code, matching decoder, magic-state distillation, lattice surgery."""

    def test_surface_code_valid_and_distance(self):
        from qubasic_core.qec import _anticommute, _pmul
        t = QubasicTerminal()
        c = t._qec_code('SURFACE', 3)
        self.assertEqual(c['n'], 9)
        self.assertTrue(all(not _anticommute(a, b) for a in c['stab'] for b in c['stab']))
        self.assertTrue(all(not _anticommute(c['lx'], s) for s in c['stab']))
        self.assertTrue(all(not _anticommute(c['lz'], s) for s in c['stab']))
        self.assertEqual(_anticommute(c['lx'], c['lz']), 1)
        dec = t._qec_decoder(c)
        for q in range(9):
            for p in 'XYZ':
                err = 'I' * q + p + 'I' * (9 - q - 1)
                synd = tuple(_anticommute(err, s) for s in c['stab'])
                res = _pmul(err, dec.get(synd, 'I' * 9))
                self.assertFalse(_anticommute(res, c['lx']) or _anticommute(res, c['lz']))

    def test_matching_decoder(self):
        from qubasic_core.qec import _anticommute, _pmul
        t = QubasicTerminal()
        # Corrects all weight-1 errors on repetition and surface (matching codes).
        for name, d in [('REP', 5), ('SURFACE', 3)]:
            c = t._qec_code(name, d)
            for q in range(c['n']):
                for p in (c['alphabet'].replace('I', '') if name != 'REP' else 'X'):
                    err = 'I' * q + p + 'I' * (c['n'] - q - 1)
                    synd = tuple(_anticommute(err, s) for s in c['stab'])
                    res = _pmul(err, t._qec_matching_decode(c, synd))
                    self.assertFalse(_anticommute(res, c['lx']) or _anticommute(res, c['lz']))
        # Logical error rate tracks the optimal lookup decoder on repetition.
        c = t._qec_code('REP', 5)
        lk = t._logical_error_rate(c, 0.08, 6000, np.random.default_rng(1), uf=False)
        uf = t._logical_error_rate(c, 0.08, 6000, np.random.default_rng(1), uf=True)
        self.assertLess(abs(lk - uf), 0.02)

    def test_magic_state_distillation(self):
        t = QubasicTerminal(); t._seed = 1
        capture(t.cmd_distill, '0.02 200000')
        p_out = t.variables['_DISTILL_POUT']
        self.assertLess(p_out, 0.02)                 # below input
        self.assertLess(p_out, 5e-3)                 # cubic suppression (~35 p^3)

    def test_lattice_surgery(self):
        # Z_A Z_B of |0>|0> is +1 and of |0>|1> is -1 in every shot, and the
        # split readout agrees with the merge outcome.
        t = QubasicTerminal(); t._seed = 1
        capture(t.cmd_lattice, '0 0 SHOTS 60')
        self.assertEqual(t.variables['_LATTICE_PLUS'], 1.0)
        self.assertEqual(t.variables['_LATTICE_AGREE'], 1.0)
        capture(t.cmd_lattice, '0 1 SHOTS 60')
        self.assertEqual(t.variables['_LATTICE_PLUS'], 0.0)
        self.assertEqual(t.variables['_LATTICE_AGREE'], 1.0)


class TestResources(unittest.TestCase):
    """Fault-tolerant resource estimation, device models, optimization, crosstalk."""

    def test_resource_estimation(self):
        t = QubasicTerminal(); t.num_qubits = 10
        t.process('10 H 0', track_undo=False)
        capture(t.cmd_resources, '1e-12 0.001')
        self.assertEqual(t.variables['_FT_DISTANCE'] % 2, 1)   # odd distance
        self.assertGreater(t.variables['_FT_DISTANCE'], 1)

    def test_device_and_optimize(self):
        t = QubasicTerminal(); t.num_qubits = 3; t.shots = 500; t._seed = 1
        capture(t.cmd_device, 'linear 3')
        self.assertIsNotNone(t.noise.model)
        self.assertIsNotNone(t._coupling_map)
        # OPTIMIZE collapses redundant gates.
        t2 = QubasicTerminal(); t2.num_qubits = 1
        t2.process('10 H 0', track_undo=False); t2.process('20 H 0', track_undo=False)
        capture(t2.cmd_optimize, '3')
        self.assertLessEqual(t2.variables['_OPT_DEPTH'], 1)

    def test_crosstalk_noise(self):
        """Crosstalk adds a ZZ error after each two-qubit gate. Between two CZs on
        |++>, an odd number of errors turns the outcome 00 into 11, which happens
        with probability 2p(1 - p)."""
        prog = ['10 H 0', '20 H 1', '30 CZ 0,1', '40 BARRIER', '50 CZ 0,1', '60 H 0', '70 H 1',
                '80 MEASURE']
        counts = {}
        for noise in ('', 'crosstalk 0.1'):
            t = QubasicTerminal(); t.num_qubits = 2; t.shots = 1000; t._seed = 1
            if noise:
                _, out = capture(t.cmd_noise, noise)
                self.assertIn('NOISE crosstalk (correlated ZZ after 2-qubit gates) p=0.1', out)
            for ln in prog:
                t.process(ln, track_undo=False)
            capture(t.cmd_run)
            counts[noise] = t.last_counts
        self.assertEqual(counts[''], {'00': 1000})
        noisy = counts['crosstalk 0.1']
        self.assertLessEqual(set(noisy), {'00', '11'})
        self.assertAlmostEqual(noisy['11'] / 1000, 2 * 0.1 * 0.9, delta=0.04)


class TestExpressionsAndStrings(unittest.TestCase):
    """Case-insensitive functions, bitwise/logical operators in every expression
    context, string-variable assignment, and PRINT surfacing errors."""

    def setUp(self):
        self.t = QubasicTerminal()
        self.t.num_qubits = 1

    def test_math_functions_case_insensitive(self):
        # Uppercase and lowercase names resolve to the same function.
        self.assertAlmostEqual(self.t.eval_expr('SQRT(2)'), math.sqrt(2))
        self.assertAlmostEqual(self.t.eval_expr('SQRT(2)'), self.t.eval_expr('sqrt(2)'))
        self.assertAlmostEqual(self.t.eval_expr('SIN(0)'), 0.0)
        self.assertEqual(self.t.eval_expr('ABS(-5)'), 5.0)
        self.assertEqual(self.t.eval_expr('INT(-3.2)'), -4.0)   # BASIC INT floors
        self.assertEqual(self.t.eval_expr('FIX(-3.2)'), -3.0)   # FIX truncates toward zero

    def test_rnd_case_insensitive(self):
        for expr in ('RND(1)', 'rnd(1)'):
            v = self.t.eval_expr(expr)
            self.assertTrue(0.0 <= v < 1.0)

    def test_bitwise_logical_operators_in_expressions(self):
        # AND/OR/XOR work in ordinary expressions (not just IF) and are bitwise.
        self.assertEqual(self.t.eval_expr('6 AND 3'), 2.0)
        self.assertEqual(self.t.eval_expr('5 OR 2'), 7.0)
        self.assertEqual(self.t.eval_expr('5 XOR 3'), 6.0)
        # <> works as an expression operator.
        self.assertTrue(self.t._safe_eval('3 <> 4'))
        self.assertFalse(self.t._safe_eval('3 <> 3'))

    def test_logical_operator_precedence_preserved(self):
        # AND must bind below comparison: a > b AND c > d groups correctly.
        self.assertTrue(self.t._eval_condition('3 > 2 AND 5 > 1', {}))
        self.assertFalse(self.t._eval_condition('3 > 5 AND 5 > 1', {}))
        self.assertTrue(self.t._eval_condition('1 > 5 OR 5 > 1', {}))
        self.assertTrue(self.t._eval_condition('NOT 0', {}))
        self.assertFalse(self.t._eval_condition('NOT 1 = 1', {}))       # NOT binds below the comparison

    def test_string_assignment_program_mode(self):
        t = QubasicTerminal(); t.num_qubits = 1
        t.program = {10: 'LET s$ = "foo" + "bar"',
                     20: 'LET t$ = LEFT$("hello", 3)',
                     30: 'LET u$ = MID$("hello", 2)'}
        capture(t.cmd_run)
        self.assertEqual(t.variables['s$'], 'foobar')
        self.assertEqual(t.variables['t$'], 'hel')
        self.assertEqual(t.variables['u$'], 'ello')

    def test_string_assignment_immediate_mode(self):
        capture(self.t.cmd_let, 's$ = "hi"')
        self.assertEqual(self.t.variables['s$'], 'hi')
        capture(self.t.cmd_let, 'g$ = "foo" + "bar"')
        self.assertEqual(self.t.variables['g$'], 'foobar')

    def test_numeric_var_rejects_string(self):
        _, out = capture(self.t.cmd_let, 'n = "hi"')
        self.assertIn('TYPE MISMATCH', out)
        self.assertNotIn('n', self.t.variables)

    def test_print_surfaces_errors_no_masking(self):
        # A valid (now case-insensitive) call evaluates instead of printing source.
        self.assertEqual(self.t._eval_print_item('SQRT(9)', {}), ' 3 ')
        # A genuine error is raised, not silently printed as raw text.
        with self.assertRaises(Exception):
            self.t._eval_print_item('GARBAGEFUNC(3)', {})


class TestConventions(unittest.TestCase):
    """INT floors, implicit LET,
    MEAS/MEASURE disambiguation, reserved constants, STATUS, bit-order labels."""

    def setUp(self):
        self.t = QubasicTerminal()
        self.t.num_qubits = 2

    def test_int_floors_and_fix_truncates(self):
        self.assertEqual(self.t.eval_expr('INT(-3.2)'), -4.0)
        self.assertEqual(self.t.eval_expr('INT(3.7)'), 3.0)
        self.assertEqual(self.t.eval_expr('FIX(-3.2)'), -3.0)
        self.assertEqual(self.t.eval_expr('FIX(3.7)'), 3.0)

    def test_implicit_let_parses_as_assignment(self):
        from qubasic_core.parser import LetArrayStmt, LetStmt, LetStrStmt, parse_stmt
        self.assertIsInstance(parse_stmt('x = 5'), LetStmt)
        self.assertIsInstance(parse_stmt('s$ = "hi"'), LetStrStmt)
        self.assertIsInstance(parse_stmt('a(1) = 5'), LetArrayStmt)
        # '==' is a comparison, never an implicit assignment.
        self.assertNotIsInstance(parse_stmt('x == 5'), LetStmt)

    def test_implicit_let_runs(self):
        t = QubasicTerminal(); t.num_qubits = 1
        t.program = {10: 'x = 5', 20: 's$ = "ok"', 30: 'y = x + 1'}
        capture(t.cmd_run)
        self.assertEqual(t.variables['x'], 5.0)
        self.assertEqual(t.variables['s$'], 'ok')
        self.assertEqual(t.variables['y'], 6.0)

    def test_meas_bare_form_errors_measure_does_not(self):
        # MEAS without a target bit raises a helpful error...
        with self.assertRaises(ValueError):
            self.t._try_exec_meas('MEAS 0', None, {})
        # ...while MEASURE is a different statement and is left untouched here.
        self.assertFalse(self.t._try_exec_meas('MEASURE 0', None, {}))

    def test_only_a_const_is_not_assignable(self):
        for name in ('E', 'e', 'PI', 'pi', 'TAU', 'SQRT2', 'x', 'e1'):
            self.t._assert_assignable(name)
        self.t._stmt_const('CONST Limit = 3', self.t.variables)
        for name in ('Limit', 'LIMIT', 'limit!'):
            with self.assertRaises(ValueError):
                self.t._assert_assignable(name)

    def test_status_dict_reports_modes(self):
        t = QubasicTerminal(); t.num_qubits = 3; t.shots = 128
        d = t._status_dict()
        self.assertEqual(d['qubits'], 3)
        self.assertEqual(d['shots'], 128)
        self.assertIn('rightmost', d['bit_order'])
        self.assertFalse(d['noise_active'])
        self.assertIn('option_base', d)

    def test_bit_order_label_and_result(self):
        t = QubasicTerminal(); t.num_qubits = 3
        note = t._bit_order_note([('001', 5)])
        self.assertIn('q2 q1 q0', note)
        self.assertIn('rightmost', note)
        self.assertIn('bit_order', t.result())

    def test_config_command_as_program_line_errors_clearly(self):
        # A config/REPL command used as a numbered program line explains itself
        # instead of failing with the misleading "UNKNOWN GATE".
        for cmd in ('QUBITS 3', 'SHOTS 256', 'METHOD stabilizer', 'LOCC 2 2'):
            t = QubasicTerminal(); t.num_qubits = 2
            t.program = {10: cmd, 20: 'H 0', 30: 'MEASURE'}
            _, out = capture(t.cmd_run)
            self.assertIn('configuration', out.lower())
            self.assertNotIn('UNKNOWN GATE', out)

    def test_subroutine_call_not_treated_as_config_command(self):
        t = QubasicTerminal(); t.num_qubits = 2
        t.process('DEF BELL = H 0 : CX 0,1', track_undo=False)
        t.program = {10: 'BELL', 20: 'MEASURE'}
        capture(t.cmd_run)
        self.assertEqual(set(t.last_counts), {'00', '11'})


class TestProgramState(unittest.TestCase):
    """SHARED writeback, RESTORE, array write bounds, string arrays,
    SET_DENSITY inspection, STATUS var count, immediate DEF FN."""

    def _runp(self, lines, nq=1):
        t = QubasicTerminal(); t.num_qubits = nq
        for l in lines:
            t.process(l, track_undo=False)
        capture(t.cmd_run)
        return t

    def test_shared_writeback(self):
        t = self._runp(['10 LET acc=0', '20 SUB ADD(n)', '30 SHARED acc',
                        '40 LET acc=acc+n', '50 END SUB', '60 CALL ADD(5)',
                        '70 CALL ADD(3)'])
        self.assertEqual(t.variables.get('acc'), 8.0)

    def test_restore_resets_data_pointer(self):
        t = self._runp(['10 DATA 5', '20 READ a', '30 RESTORE', '40 READ b',
                        '50 LET s=a+b'])
        self.assertEqual(t.variables.get('s'), 10.0)

    def test_dimmed_array_write_is_bounds_checked(self):
        t = QubasicTerminal(); t.num_qubits = 1
        for l in ['10 DIM a(3)', '20 LET a(99)=1']:
            t.process(l, track_undo=False)
        _, out = capture(t.cmd_run)
        self.assertIn('OUT OF RANGE', out)
        # An implicit (undimensioned) array still auto-grows on write.
        t2 = self._runp(['10 LET b(50)=7', '20 LET v=b(50)'])
        self.assertEqual(t2.variables.get('v'), 7.0)

    def test_string_array(self):
        t = self._runp(['10 LET s$(0)="he"+"llo"', '20 LET t$=s$(0)'])
        self.assertEqual(t.variables.get('t$'), 'hello')

    def test_set_density_no_measure_does_not_crash(self):
        t = QubasicTerminal(); t.num_qubits = 1
        t.process('SET_DENSITY [[0.5,0],[0,0.5]]', track_undo=False)
        t.process('10 ID 0', track_undo=False)
        _, out = capture(t.cmd_run)
        self.assertNotIn('Unable to translate', out)
        # Density is solved lazily: the measure-free circuit is captured now,
        # and DENSITY computes the matrix on demand.
        self.assertIsNotNone(getattr(t, '_last_density_qc', None))
        _, dout = capture(t.cmd_density, '')
        self.assertIn('Density matrix', dout)

    def test_status_excludes_internal_vars(self):
        t = self._runp(['10 H 0', '20 MEASURE'])
        self.assertEqual(t._status_dict()['variables'], 0)

    def test_immediate_def_fn(self):
        t = QubasicTerminal(); t.num_qubits = 1
        capture(t.cmd_def, 'FN sq(x) = x*x')
        self.assertEqual(t.eval_expr('sq(5)'), 25.0)


class TestRoundingAndBounds(unittest.TestCase):
    """round half-away, chained-comparison guard, inclusive DIM, REDIM
    PRESERVE, MEAS print hint, DENSITY after MEASURE."""

    def setUp(self):
        self.t = QubasicTerminal(); self.t.num_qubits = 1

    def _runp(self, lines, nq=1):
        t = QubasicTerminal(); t.num_qubits = nq
        for l in lines:
            t.process(l, track_undo=False)
        _, out = capture(t.cmd_run)
        t._out = out
        return t

    def test_round_half_away_from_zero(self):
        self.assertEqual(self.t.eval_expr('round(2.5)'), 3.0)
        self.assertEqual(self.t.eval_expr('round(3.5)'), 4.0)
        self.assertEqual(self.t.eval_expr('round(-2.5)'), -3.0)
        self.assertAlmostEqual(self.t.eval_expr('round(2.345, 2)'), 2.35)

    def test_comparison_truth_and_chaining(self):
        # Comparisons yield BASIC truth values: -1 for true, 0 for false.
        self.assertEqual(self.t._safe_eval('3 < 5'), -1)
        self.assertEqual(self.t._safe_eval('3 > 5'), 0)
        # Python-style chaining, so range checks work as written.
        self.assertEqual(self.t._safe_eval('0 <= 5 <= 10'), -1)
        self.assertEqual(self.t._safe_eval('0 <= 50 <= 10'), 0)

    def test_dim_inclusive_top_index(self):
        t = self._runp(['10 DIM a(5)', '20 LET a(5)=7', '30 LET v=a(5)'])
        self.assertEqual(t.variables.get('v'), 7.0)
        t2 = self._runp(['10 DIM a(5)', '20 LET a(6)=1'])
        self.assertIn('OUT OF RANGE', t2._out)

    def test_redim_clear_vs_preserve(self):
        t = self._runp(['10 DIM a(3)', '20 LET a(1)=9', '30 REDIM a(5)', '40 LET v=a(1)'])
        self.assertEqual(t.variables.get('v'), 0.0)
        t2 = self._runp(['10 DIM a(3)', '20 LET a(1)=9', '30 REDIM PRESERVE a(5)', '40 LET v=a(1)'])
        self.assertEqual(t2.variables.get('v'), 9.0)

    def test_meas_print_reads_outcome(self):
        # PRINT of a measurement bit runs the program live and prints the bit.
        t = self._runp(['10 X 0', '20 MEAS 0 -> m', '30 PRINT m', '40 MEASURE'])
        self.assertEqual(t._out.splitlines()[0].strip(), '1')
        self.assertIn('method=live', t._out)
        self.assertEqual(t.last_counts, {'1': t.shots})

    def test_density_after_measure(self):
        """The maximally mixed state is unchanged by H, so DENSITY after the run
        shows I/2 with purity 1/2."""
        t = QubasicTerminal(); t.num_qubits = 1
        t.process('SET_DENSITY [[0.5,0],[0,0.5]]', track_undo=False)
        for l in ['10 H 0', '20 MEASURE']:
            t.process(l, track_undo=False)
        capture(t.cmd_run)
        _, dout = capture(t.cmd_density, '')
        np.testing.assert_allclose(matrix_rows(dout), [[0.5, 0], [0, 0.5]], atol=1e-3)
        self.assertIn('Purity: 0.500000', dout)

    def test_meas_bit_classical_use(self):
        t = QubasicTerminal(); t.num_qubits = 1
        for l in ['10 X 0', '20 MEAS 0 -> m', '30 LET y = m + 1', '40 MEASURE']:
            t.process(l, track_undo=False)
        capture(t.cmd_run)
        self.assertEqual(t.variables['y'], 2.0)

    def test_string_array_default_empty(self):
        t = QubasicTerminal(); t.num_qubits = 1
        t.process('DIM s$(3)', track_undo=False)
        self.assertEqual(t._safe_eval('s$(1)'), '')

    def test_spec_statements_present(self):
        from qubasic_core.parser import STATEMENTS
        names = {n for (_t, n, _s, _h) in STATEMENTS}
        for op in ('QFT', 'MEAS', 'SYNDROME', 'EVOLVE', 'QADD'):
            self.assertIn(op, names)


if __name__ == '__main__':
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    unittest.main(verbosity=2)
