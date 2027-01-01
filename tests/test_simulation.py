"""Simulation: the numpy engine, noise models and mitigation, the RUN
pipeline, live runs, the circuit builder, LOCC mode, the memory map, the
configuration commands and the qudit engine."""

import functools
import json
import math
import os
import re
import tempfile
import unittest
from unittest import mock

import numpy as np
from conftest import feed, term
from qiskit import QuantumCircuit
from qiskit.circuit.library import CXGate, RXGate, RYGate
from qiskit.quantum_info import DensityMatrix, Operator, Pauli, Statevector, SuperOp

from qubasic_core import simtools
from qubasic_core.api import CaptureIO
from qubasic_core.locc import LOCCEngine
from qubasic_core.noise import Defect, DeviceNoise, correct_readout, extrapolate, fold_circuit, for_qubits
from qubasic_core.simtools import (
    _apply_gate_inplace,
    _apply_gate_np,
    _marginal_p1,
    _measure_inplace,
    _np_gate_matrix,
    _sample_counts,
    is_mixed,
    subsystem_rdm,
)
from qubasic_core.simulator import BufferedIO, LiveNoise, LiveState, ShotIO

# ---------------------------------------------------------------------------
# In-place chunked numpy engine: equivalence with dense linear algebra.
#
# The chunk size is shrunk so small states exercise the split paths that only
# large states take in normal use.
# ---------------------------------------------------------------------------

def _dense_apply(sv, matrix, qubits, n):
    """Reference: build the full 2^n x 2^n operator (MSB-first over qubits)."""
    k = len(qubits)
    full = np.zeros((2 ** n, 2 ** n), dtype=complex)
    for col in range(2 ** n):
        sub = 0
        for i, q in enumerate(qubits):
            sub |= ((col >> q) & 1) << (k - 1 - i)
        for row_sub in range(2 ** k):
            amp = matrix[row_sub, sub]
            if amp == 0:
                continue
            row = col
            for i, q in enumerate(qubits):
                bit = (row_sub >> (k - 1 - i)) & 1
                row = (row & ~(1 << q)) | (bit << q)
            full[row, col] += amp
    return full @ sv


def _random_state(n, rng):
    v = rng.normal(size=2 ** n) + 1j * rng.normal(size=2 ** n)
    return v / np.linalg.norm(v)


def _random_unitary(k, rng):
    m = rng.normal(size=(2 ** k, 2 ** k)) + 1j * rng.normal(size=(2 ** k, 2 ** k))
    q, r = np.linalg.qr(m)
    return q * (np.diag(r) / np.abs(np.diag(r)))


class TestChunkedEngine(unittest.TestCase):
    def setUp(self):
        self._saved = simtools._CHUNK_AMPS
        simtools._CHUNK_AMPS = 4          # force splitting on 6-qubit states

    def tearDown(self):
        simtools._CHUNK_AMPS = self._saved

    def test_apply_matches_dense_for_every_target_layout(self):
        rng = np.random.default_rng(7)
        n = 6
        for qubits in ([0], [5], [2], [0, 5], [5, 0], [3, 1], [1, 4, 2], [5, 3, 0]):
            sv = _random_state(n, rng)
            u = _random_unitary(len(qubits), rng)
            ref = _dense_apply(sv, u, qubits, n)
            out = sv.copy()
            _apply_gate_inplace(out, u, qubits, n)
            np.testing.assert_allclose(out, ref, atol=1e-12, err_msg=str(qubits))
            np.testing.assert_allclose(_apply_gate_np(sv, u, qubits, n), ref, atol=1e-12)

    def test_apply_keeps_single_precision(self):
        rng = np.random.default_rng(3)
        sv = _random_state(5, rng).astype(np.complex64)
        _apply_gate_inplace(sv, _np_gate_matrix('H'), [2], 5)
        self.assertEqual(sv.dtype, np.complex64)
        self.assertAlmostEqual(float(np.vdot(sv, sv).real), 1.0, places=5)

    def test_measure_collapses_in_place(self):
        rng = np.random.default_rng(11)
        n = 6
        for q in range(n):
            sv = _random_state(n, rng)
            p1 = _marginal_p1(sv, q, n)
            ref_p1 = sum(abs(sv[i]) ** 2 for i in range(2 ** n) if (i >> q) & 1)
            self.assertAlmostEqual(p1, ref_p1, places=12)
            np.random.seed(q)
            out = _measure_inplace(sv, q, n)
            mask = np.array([((i >> q) & 1) == out for i in range(2 ** n)])
            self.assertTrue(np.allclose(sv[~mask], 0))
            self.assertAlmostEqual(float(np.vdot(sv, sv).real), 1.0, places=12)

    def test_sampling_matches_born_rule_across_chunks(self):
        n = 6
        sv = np.zeros(2 ** n, dtype=complex)
        sv[3], sv[40], sv[63] = np.sqrt(0.5), np.sqrt(0.3), np.sqrt(0.2)
        np.random.seed(1)
        counts = _sample_counts(sv, n, 20000)
        self.assertEqual(set(counts), {format(3, '06b'), format(40, '06b'), format(63, '06b')})
        self.assertAlmostEqual(counts[format(3, '06b')] / 20000, 0.5, delta=0.02)
        self.assertAlmostEqual(counts[format(40, '06b')] / 20000, 0.3, delta=0.02)

    def test_locc_engine_runs_in_place(self):
        eng = LOCCEngine([3, 3], joint=True)
        buf = eng.sv
        eng.apply('A', 'H', (), [0])
        eng.share('A', 2, 'B', 0)
        eng.apply('B', 'CX', (), [0, 1])
        self.assertIs(eng.sv, buf)              # no reallocation
        outcome = eng.send('A', 0)
        self.assertIn(outcome, (0, 1))
        self.assertIs(eng.sv, buf)
        self.assertAlmostEqual(float(np.vdot(eng.sv, eng.sv).real), 1.0, places=12)

    def test_locc_single_precision_dtype(self):
        eng = LOCCEngine([2, 2], precision='single')
        eng.apply('A', 'H', (), [0])
        self.assertEqual(eng.svs['A'].dtype, np.complex64)


# ---------------------------------------------------------------------------
# Noise models: channels on every gate width, composition, NOISE ADD, LOCC propagation.
# ---------------------------------------------------------------------------


def run(t, lines):
    for k, line in enumerate(lines):
        t.process(f'{(k + 1) * 10} {line}', track_undo=False)
    t.cmd_run()
    return t.last_counts


class TestChannels(unittest.TestCase):

    def test_separate_two_qubit_depolarizing_rate(self):
        t = term(seed=4, shots=2000)
        t.cmd_noise('depolarizing 0 0.3')
        counts = run(t, ['X 0', 'X 1', 'MEASURE'])
        self.assertEqual(counts, {'11': 2000})          # one-qubit gates noiseless
        t2 = term(seed=4, shots=2000)
        t2.cmd_noise('depolarizing 0 0.3')
        counts = run(t2, ['X 0', 'CX 0, 1', 'MEASURE'])
        self.assertGreater(sum(c for k, c in counts.items() if k != '11'), 100)

    def test_single_qubit_channels_reach_multi_qubit_gates(self):
        for spec in ('amplitude_damping 0.1', 'phase_flip 0.1', 'thermal 50 70 1 5',
                     'combined 0.1 0.1', 'pauli 0.01 0.02 0.03', 'reset 0.01 0.01'):
            with self.subTest(spec=spec):
                t = term(seed=4, shots=2000)
                t.cmd_noise(spec)
                errors = t.noise.model._default_quantum_errors
                self.assertEqual(errors['cx'].num_qubits, 2)
                self.assertEqual(errors['ccx'].num_qubits, 3)
                self.assertEqual(errors['h'].num_qubits, 1)

    def test_amplitude_damping_on_cx_decays(self):
        t = term(seed=4, shots=2000)
        t.cmd_noise('amplitude_damping 0.4')
        counts = run(t, ['X 0', 'X 1', 'CX 0, 1', 'CX 0, 1', 'MEASURE'])
        self.assertGreater(counts.get('00', 0) + counts.get('01', 0) + counts.get('10', 0), 600)

    def test_parameter_validation(self):
        t = term(seed=4, shots=2000)
        t.cmd_noise('thermal 10 50 1')
        self.assertIn('T2 <= 2 T1', t.io.text)
        self.assertIsNone(t.noise.model)
        t.cmd_noise('pauli 0.5 0.5 0.5')
        self.assertIn('sum past 1', t.io.text)
        t.cmd_noise('sparkle 0.1')
        self.assertIn('UNKNOWN NOISE TYPE', t.io.text)
        self.assertIsNone(t.noise.model)


class TestComposition(unittest.TestCase):

    def test_semicolon_composes_and_add_extends(self):
        t = term(seed=4, shots=2000)
        t.cmd_noise('depolarizing 0.01; readout 0.05')
        self.assertEqual(t.noise.spec, 'depolarizing 0.01; readout 0.05')
        self.assertIsNotNone(t.noise.model._default_readout_error)
        t.cmd_noise('ADD crosstalk 0.02')
        self.assertEqual(t.noise.spec, 'depolarizing 0.01; readout 0.05; crosstalk 0.02')
        t.cmd_noise('INFO')
        self.assertIn('crosstalk 0.02', t.io.text)

    def test_readout_errors_compose(self):
        t = term(seed=4, shots=2000)
        t.cmd_noise('readout 0.1 0.2; readout 0.3 0.1')
        p = np.asarray(t.noise.model._default_readout_error.probabilities)
        want = np.array([[0.9, 0.1], [0.2, 0.8]]) @ np.array([[0.7, 0.3], [0.1, 0.9]])
        np.testing.assert_allclose(p, want)

    def test_add_without_a_model_starts_one(self):
        t = term(seed=4, shots=2000)
        t.cmd_noise('ADD readout 0.1')
        self.assertEqual(t.noise.spec, 'readout 0.1')

    def test_composed_noise_runs_live(self):
        t = term(1, seed=4, shots=400)
        t.cmd_noise('depolarizing 0.05; readout 0.1')
        run(t, ['H 0', 'MEAS 0 -> m', 'PRINT m', 'MEASURE'])
        self.assertIn('noise=trajectories', t.io.text)
        self.assertEqual(sum(t.last_counts.values()), 400)


class TestLoccPropagation(unittest.TestCase):

    def test_single_channel_reaches_locc_composite_does_not(self):
        t = term(seed=4, shots=2000)
        t.cmd_noise('phase_flip 0.2')
        t.cmd_locc('JOINT 1 1')
        self.assertEqual((t.locc.noise_type, t.locc.noise_param), ('phase_flip', 0.2))
        t.cmd_noise('depolarizing 0.1; readout 0.1')
        self.assertEqual(t.locc.noise_type, 'none')
        t.cmd_noise('OFF')
        self.assertEqual(t.locc.noise_param, 0.0)


# ---------------------------------------------------------------------------
# Error mitigation: readout correction and zero-noise extrapolation.
# ---------------------------------------------------------------------------


class TestReadoutCorrection(unittest.TestCase):

    def test_inverts_a_known_confusion_exactly(self):
        errors = [(0.05, 0.10), (0.02, 0.07)]
        true = {'00': 0.1, '01': 0.2, '10': 0.3, '11': 0.4}
        p = np.zeros(4)
        for key, v in true.items():
            p[int(key, 2)] = v
        A0 = np.array([[1 - 0.05, 0.10], [0.05, 1 - 0.10]])
        A1 = np.array([[1 - 0.02, 0.07], [0.02, 1 - 0.07]])
        noisy = np.kron(A1, A0) @ p                      # qubit 0 is the low bit
        counts = {format(i, '02b'): int(round(v * 1_000_000)) for i, v in enumerate(noisy)}
        fixed = correct_readout(counts, errors)
        for key, v in true.items():
            self.assertAlmostEqual(fixed[key], v, places=4)

    def test_result_is_a_distribution(self):
        fixed = correct_readout({'0': 3, '1': 997}, [(0.2, 0.0)])
        self.assertAlmostEqual(sum(fixed.values()), 1.0)
        self.assertTrue(all(v >= 0 for v in fixed.values()))


class TestFolding(unittest.TestCase):

    def test_folded_circuit_is_the_same_operation(self):
        qc = QuantumCircuit(2)
        qc.h(0)
        qc.cx(0, 1)
        qc.rz(0.3, 1)
        qc.t(0)
        for scale in (1, 3, 5):
            folded = fold_circuit(qc, scale)
            self.assertEqual(len(folded.data), scale * len(qc.data))
            self.assertTrue(Operator(folded).equiv(Operator(qc)))

    def test_rejects_even_scales_and_measurements(self):
        qc = QuantumCircuit(1, 1)
        qc.h(0)
        with self.assertRaises(ValueError):
            fold_circuit(qc, 2)
        qc.measure(0, 0)
        with self.assertRaises(ValueError):
            fold_circuit(qc, 3)


class TestExtrapolation(unittest.TestCase):

    def test_each_fit_is_exact_on_its_own_family(self):
        xs = [1, 3, 5]
        self.assertAlmostEqual(extrapolate(xs, [2 - 0.1 * x for x in xs], 'LINEAR'), 2.0)
        self.assertAlmostEqual(extrapolate(xs, [1 + 0.2 * x - 0.03 * x * x for x in xs], 'QUADRATIC'), 1.0)
        self.assertAlmostEqual(extrapolate(xs, [0.5 + 0.1 * x + 0.01 * x * x for x in xs], 'RICHARDSON'), 0.5)
        self.assertAlmostEqual(extrapolate(xs, [0.9 * np.exp(-0.2 * x) for x in xs], 'EXP'), 0.9)
        self.assertAlmostEqual(extrapolate(xs, [-0.9 * np.exp(-0.2 * x) for x in xs], 'EXP'), -0.9)

    def test_bad_fits(self):
        with self.assertRaises(ValueError):
            extrapolate([1, 3], [0.9, 0.8], 'QUADRATIC')
        with self.assertRaises(ValueError):
            extrapolate([1, 3], [0.9, 0.8], 'CUBIC')


class TestMitigateCommand(unittest.TestCase):

    def _program(self, t):
        t.dispatch('QUBITS 3')
        for line in ('10 X 0', '20 X 2', '30 MEASURE'):
            t.process(line)

    def test_readout_mitigation_recovers_the_prepared_state(self):
        t = term(4, seed=11)
        self._program(t)
        t.shots = 4000
        t.dispatch('NOISE readout 0.05 0.08')
        t.dispatch('MITIGATE READOUT ON')
        self.assertIn('MITIGATE READOUT ON', t.io.text)
        t.dispatch('RUN')
        raw = t.last_counts.get('101', 0) / sum(t.last_counts.values())
        self.assertLess(raw, 0.9)
        self.assertGreater(t.last_mitigated['101'], 0.97)
        self.assertIn('readout-mitigated', t.io.text)
        t.dispatch('MITIGATE STATUS')
        self.assertIn('3 qubits', t.io.text)
        t.dispatch('MITIGATE READOUT OFF')
        self.assertIsNone(t.last_mitigated)
        t.dispatch('MITIGATE')
        self.assertTrue(t.io.text.rstrip().endswith('MITIGATE READOUT OFF'))

    def test_a_run_calibrates_what_it_reads(self):
        """The histogram is corrected with the errors of the qubits its bits
        were read from, under the noise it was taken with."""
        t = term(4, seed=11, shots=20000)
        feed(t, 'QUBITS 1', 'NOISE readout 0.1 0.2', 'MITIGATE READOUT ON', 'QUBITS 4', '10 X 1', '20 MEASURE 3, 1', 'RUN')
        self.assertGreater(t.last_mitigated['10'], 0.97)
        self.assertEqual(set(t.noise.readout), {0, 1, 3})
        feed(t, 'NOISE readout 0.02 0.3', 'RUN')
        self.assertGreater(t.last_mitigated['10'], 0.97)
        self.assertAlmostEqual(t.noise.readout[1][1], 0.3, delta=0.03)

    def test_a_layout_is_calibrated_where_routing_leaves_the_program(self):
        t = term(3, seed=11, shots=20000)
        feed(t, 'COUPLING linear 5', 'LAYOUT 0, 2, 4', 'NOISE readout 0.1 0.2', 'MITIGATE READOUT ON', '10 X 0',
             '20 CX 0, 1', '30 CX 1, 2', '40 CX 0, 2', '50 MEASURE', 'RUN')
        self.assertGreater(t.last_mitigated['011'], 0.97)
        self.assertEqual(sorted(t._measured_wires), sorted(set(t._measured_wires)))
        self.assertLessEqual(set(t._measured_wires), set(t.noise.readout))

    def test_usage(self):
        t = term(4, seed=11)
        t.dispatch('MITIGATE SOMETHING')
        self.assertIn('?USAGE: MITIGATE', t.io.text)


class TestZNECommand(unittest.TestCase):

    def _ghz(self, t):
        t.dispatch('QUBITS 3')
        for line in ('10 H 0', '20 CX 0, 1', '30 CX 1, 2', '40 MEASURE'):
            t.process(line)

    def test_extrapolation_beats_the_raw_value(self):
        t = term(4, seed=11)
        self._ghz(t)
        t.dispatch('NOISE depolarizing 0.01 0.04')
        t.dispatch('ZNE 1.0 ZZ 0 1 + 1.0 ZZ 1 2')
        self.assertNotIn('?', t.io.text)
        ideal, noisy = t.variables['_ZNE_IDEAL'], t.variables['_ZNE_NOISY']
        self.assertAlmostEqual(ideal, 2.0, places=6)
        linear = t.variables['_ZNE']
        self.assertLess(abs(linear - ideal), abs(noisy - ideal))
        t.dispatch('ZNE 1.0 ZZ 0 1 + 1.0 ZZ 1 2 SCALES 1 3 5 7 FIT EXP')
        self.assertLess(abs(t.variables['_ZNE'] - ideal), abs(linear - ideal))

    def test_named_hamiltonian_and_noiseless(self):
        t = term(4, seed=11)
        self._ghz(t)
        t.dispatch('HAMILTONIAN OBS = 1.0 XXX 0 1 2')
        t.dispatch('ZNE OBS')
        self.assertAlmostEqual(t.variables['_ZNE'], 1.0, places=6)

    def test_errors(self):
        t = term(4, seed=11)
        t.dispatch('ZNE')
        self.assertIn('?USAGE: ZNE', t.io.text)
        t.dispatch('ZNE 1.0 Z 0')
        self.assertIn('no program', t.io.text)
        self._ghz(t)
        t.dispatch('ZNE 1.0 Z 0 SCALES 1 2')
        self.assertIn('odd', t.io.text)
        t.process('15 MEASURE 0')
        t.dispatch('ZNE 1.0 Z 0')
        self.assertIn('?ZNE ERROR', t.io.text)


# ---------------------------------------------------------------------------
# The RUN pipeline's paths: unitary and superoperator methods, single
# precision, memory refusals, per-qubit noise from the memory map, dynamic
# circuits, device routing, SAMPLE, ESTIMATE, STEP and the JSON result.
# ---------------------------------------------------------------------------


class TestMethods(unittest.TestCase):

    def test_unitary_and_superop(self):
        t = term(1)
        out = feed(t, 'METHOD unitary', '10 H 0', 'RUN')
        self.assertIn('UNITARY (2x2)', out)
        np.testing.assert_allclose(np.abs(t.variables['unitary']), np.full((2, 2), 1 / np.sqrt(2)), atol=1e-9)
        out = feed(t, 'METHOD superop', 'RUN')
        self.assertIn('SUPEROP (4x4)', out)
        self.assertEqual(t.variables['superop'].shape, (4, 4))

    def test_single_precision_and_density_matrix(self):
        t = term()
        out = feed(t, 'PRECISION SINGLE', '10 H 0', '20 CX 0, 1', '30 MEASURE', 'RUN')
        self.assertIn('precision=single', out)
        self.assertEqual(set(t.last_counts), {'00', '11'})
        t2 = term()
        out = feed(t2, 'METHOD density_matrix', 'NOISE amplitude_damping 0.3', '10 X 0', '20 MEASURE', 'RUN')
        self.assertIn('method=density_matrix', out)
        self.assertIn('noise=on', out)
        self.assertIn('00', t2.last_counts)

    def test_memory_refusals(self):
        with mock.patch.dict(os.environ, {'QUBASIC_MEMORY_LIMIT': '4MB'}):
            t = term(1)
            t.sim_method = 'statevector'
            feed(t, 'QUBITS 22', '10 H 0', '20 MEASURE')
            out = feed(t, 'RUN')
            self.assertIn('try PRECISION SINGLE or METHOD matrix_product_state', out)
            self.assertIn('?STEP: a 22-qubit state needs', feed(t, 'STEP'))
            t.sim_method = 'automatic'
            out = feed(t, '10 T 0', 'RUN')
            self.assertIn('method=matrix_product_state', out)

    def test_memory_mapped_noise(self):
        t = term()
        t.shots = 400
        feed(t, 'POKE &HD100, 2', 'POKE &HD101, 1', '10 X 0', '20 X 1', '30 CX 1, 0', '40 MEASURE', 'RUN')
        self.assertTrue(all(k[-1] == '0' for k in t.last_counts))   # qubit 0 always decays to |0>
        noise = t._build_qubit_noise()
        self.assertIn('cx', noise.noise_instructions)


class TestDynamicAndRouting(unittest.TestCase):

    def test_feedforward_counts_keep_the_final_register(self):
        t = term()
        feed(t, '10 H 0', '20 MEAS 0 -> b', '30 IF b THEN X 1', '40 MEASURE', 'RUN')
        self.assertTrue(all(' ' not in k for k in t.last_counts))
        self.assertEqual(set(t.last_counts), {'00', '11'})

    def test_routed_summary(self):
        t = term(3)
        out = feed(t, 'COUPLING linear', 'BASIS rz, sx, x, cx', '10 H 0', '20 CX 0, 2', '30 MEASURE', 'RUN')
        self.assertIn('routed onto device', out)
        self.assertIn('swaps=', out)
        self.assertIn('basis=rz+sx+x+cx', out)

    def test_coupling_without_basis_routes_any_program(self):
        t = term(4, seed=2, shots=200)
        out = feed(t, 'COUPLING linear', '10 X 0', '20 X 1', '30 T 3', '40 CCX 0, 1, 3', '50 MEASURE', 'RUN')
        self.assertIn('routed onto device', out)
        self.assertEqual(t.last_counts, {'1011': 200})
        out = feed(t, 'NOISE depolarizing 0.001', 'RUN')
        self.assertIn('routed onto device', out)
        self.assertEqual(sum(t.last_counts.values()), 200)


class TestPrimitivesAndStep(unittest.TestCase):

    def test_sample_and_estimate(self):
        t = term()
        self.assertIn('NOTHING TO SAMPLE', feed(t, 'SAMPLE'))
        feed(t, '10 H 0', '20 CX 0, 1', '30 MEASURE 1')
        out = feed(t, 'SAMPLE 300')
        self.assertIn('SAMPLED 300 shots', out)
        self.assertLessEqual(set(t.last_counts), {'0', '1'})
        out = feed(t, 'ESTIMATE ZZ 0 1', 'NOISE depolarizing 0.1', 'ESTIMATE ZZ 0 1')
        values = [float(line.split('=')[1]) for line in out.splitlines() if '<ZZ>' in line]
        self.assertAlmostEqual(values[0], 1.0)
        self.assertLess(values[1], 0.99)

    def test_step(self):
        t = term(1, inputs=['', 'Q'])
        feed(t, '10 H 0', '20 X 0', '30 H 0')
        out = feed(t, 'STEP')
        self.assertIn('STEP MODE', out)
        self.assertIn('STOPPED', out)
        t2 = term(1, inputs=['A1'])
        feed(t2, '10 H 0', '20 MEAS 0 -> m', '30 PRINT m', '40 END', '50 X 0')
        out = feed(t2, 'STEP')
        self.assertIn('DONE', out)
        self.assertNotIn('>>    50', out)
        t3 = term(1, inputs=[])
        feed(t3, '10 H 0')
        self.assertIn('STOPPED', feed(t3, 'STEP'))
        self.assertIn('NOTHING TO STEP', feed(term(), 'STEP'))
        t4 = term(1, inputs=['A'])
        feed(t4, '10 H 0', '20 BOGUS 0')
        self.assertIn('?LINE 20', feed(t4, 'STEP'))

    def test_result_dictionary(self):
        t = term()
        feed(t, 'OPTION ENDIAN BIG', '10 X 0', '20 MEASURE', 'label$ = "x"', 'k = 3', 'RUN')
        r = t.result()
        self.assertEqual(r['counts'], {'10': t.shots})
        self.assertIn('big-endian', r['bit_order'])
        self.assertEqual(r['variables'], {'label$': 'x', 'k': 3})
        self.assertEqual(len(r['statevector']), 4)
        self.assertEqual((r['method'], r['gates']), ('stabilizer', t.variables['_GATES']))


# ---------------------------------------------------------------------------
# Live (shot-by-shot) runs: custom and controlled gates, injected states,
# Kraus channels, noise as trajectories with readout error, per-qubit noise,
# INPUT replay across shots, and the output buffering around a build that
# turns live.
# ---------------------------------------------------------------------------


def p_one(t, qubit_char=-1):
    total = sum(t.last_counts.values())
    return sum(c for k, c in t.last_counts.items() if k[qubit_char] == '1') / total


class TestLiveGates(unittest.TestCase):

    def test_custom_controlled_and_injected_states(self):
        t = term(seed=3)
        t.shots = 50
        out = feed(t, 'UNITARY SWAPPY = [[0, 1], [1, 0]]', '10 SWAPPY 0', '20 CTRL H 0, 1', '30 MEAS 0 -> m',
                   '40 PRINT "m="; m', '50 MEASURE', 'RUN')
        self.assertIn('method=live', out)
        self.assertIn('m= 1', out)
        self.assertEqual({k[-1] for k in t.last_counts}, {'1'})
        t2 = term(seed=3)
        t2.shots = 40
        feed(t2, '10 SET_STATE [0, 0, 0, 1]', '20 MEAS 1 -> b', '30 IF b = 1 THEN X 0', '40 MEASURE', 'RUN')
        self.assertEqual(t2.last_counts, {'10': 40})

    def test_kraus_channel(self):
        t = term(1, seed=3)
        t.shots = 300
        feed(t, 'CHANNEL AD = [[1, 0], [0, 0.6]] ; [[0, 0.8], [0, 0]]', '10 X 0', '20 APPLYCHANNEL AD 0',
             '30 MEAS 0 -> m', '40 PRINT m;', '50 MEASURE', 'RUN')
        self.assertAlmostEqual(p_one(t), 0.36, delta=0.1)              # survival 0.6^2

    def test_live_rejects_what_it_cannot_run(self):
        state = LiveState(1)
        state.qc.save_statevector()
        with self.assertRaises(ValueError):
            state.flush()
        two = LiveState(2)
        from qiskit.quantum_info import Statevector
        from qiskit_aer.library import SetStatevector
        two.qc.append(SetStatevector(Statevector([0, 1])), [0])
        with self.assertRaises(ValueError):
            two.flush()


class TestTrajectories(unittest.TestCase):

    def test_noise_models(self):
        t = term(1, seed=3)
        t.shots = 400
        feed(t, 'NOISE depolarizing 0.3', '10 X 0', '20 MEAS 0 -> m', '30 PRINT m;', '40 MEASURE', 'RUN')
        self.assertAlmostEqual(p_one(t), 0.85, delta=0.06)              # X then I/2 with probability 0.3
        t2 = term(1, seed=3)
        t2.shots = 400
        feed(t2, 'NOISE amplitude_damping 0.5', '10 X 0', '20 MEAS 0 -> m', '30 PRINT m;', '40 MEASURE',
             'RUN')
        self.assertLess(p_one(t2), 0.75)
        t3 = term(1, seed=3)
        t3.shots = 400
        feed(t3, 'NOISE readout 0.2 0.0', '10 MEAS 0 -> m', '20 PRINT m;', '30 MEASURE', 'RUN')
        self.assertAlmostEqual(p_one(t3), 0.2, delta=0.06)              # readout flips the record only

    def test_per_qubit_noise(self):
        t = term(seed=3)
        t.shots = 200
        feed(t, 'POKE &HD100, 2', 'POKE &HD101, 1', '10 X 0', '20 X 1', '30 MEAS 1 -> m', '40 PRINT m;',
             '50 MEASURE', 'RUN')
        self.assertEqual({k[-1] for k in t.last_counts}, {'0'})          # qubit 0 always decays
        self.assertEqual({k[0] for k in t.last_counts}, {'1'})

    def test_channel_lookup(self):
        from qiskit_aer.noise import NoiseModel, ReadoutError, depolarizing_error
        nm = NoiseModel()
        nm.add_all_qubit_quantum_error(depolarizing_error(0.1, 1), ['x'])
        nm.add_quantum_error(depolarizing_error(0.2, 1), ['x'], [1])
        nm.add_readout_error(ReadoutError([[0.9, 0.1], [0.2, 0.8]]), [1])
        noise = LiveNoise(nm)
        self.assertIsNot(noise.channel('x', [1]), noise.channel('x', [0]))
        self.assertIsNone(noise.channel('cx', [0, 1]))
        self.assertIsNone(noise.channel('x', [0, 1]))
        self.assertIsNone(noise.readout(0))
        np.testing.assert_allclose(noise.readout(1), [[0.9, 0.1], [0.2, 0.8]])


class TestStabilizerTableau(unittest.TestCase):
    """The stabilizer tableau against qiskit's statevector, and live runs on
    it past the statevector's memory."""

    def test_random_clifford_circuits_match_the_statevector(self):
        import itertools

        from qiskit.quantum_info import Pauli, Statevector, random_clifford
        rng = np.random.default_rng(11)
        on_tableau = {'h': 'h', 's': 's', 'sdg': 'sdg', 'x': 'pauli_x', 'y': 'pauli_y', 'z': 'pauli_z'}
        for n in (1, 2, 3, 4):
            for _ in range(10):
                tab = simtools.Tableau(n)
                sv = Statevector.from_label('0' * n)
                for _ in range(24):
                    kind = int(rng.integers(0, 10))
                    a, b = (int(v) for v in rng.permutation(n)[:2]) if n > 1 else (0, 0)
                    qc = QuantumCircuit(n)
                    if kind < 6:
                        gate = list(on_tableau)[kind]
                        getattr(tab, on_tableau[gate])(a)
                        getattr(qc, gate)(a)
                    elif kind == 6 and n > 1:
                        tab.cx(a, b)
                        qc.cx(a, b)
                    elif kind == 7 and n > 1:
                        gate = 'cz' if rng.random() < 0.5 else 'swap'
                        getattr(tab, gate)(a, b)
                        getattr(qc, gate)(a, b)
                    elif kind == 8 and n > 1:
                        m = random_clifford(2, seed=int(rng.integers(1 << 30))).to_matrix()
                        tab.apply_table(simtools.clifford_table(m), [a, b])
                        qc.unitary(m, [a, b])
                    else:
                        qs = [int(q) for q in rng.permutation(n)[:min(n, 2)]]
                        np.testing.assert_allclose(tab.probabilities(qs), sv.probabilities(qs), atol=1e-9)
                        q = qs[0]
                        p1 = sv.probabilities([q])[1]
                        bit = 1 if p1 > 0.75 else 0 if p1 < 0.25 else int(rng.integers(0, 2))
                        got = tab.measure(q, force=bit) if tab.is_random(q) else tab.measure(q)
                        self.assertEqual(got, bit)
                        proj = np.zeros((2, 2))
                        proj[bit, bit] = 1
                        sv = sv.evolve(proj, [q])
                        sv = Statevector(sv.data / np.linalg.norm(sv.data))
                        continue
                    sv = sv.evolve(qc)
                for label in map(''.join, itertools.product('IXYZ', repeat=n)):
                    px = np.array([c in 'XY' for c in label[::-1]])
                    pz = np.array([c in 'ZY' for c in label[::-1]])
                    self.assertAlmostEqual(tab.expectation(px, pz),
                                           sv.expectation_value(Pauli(label)).real, places=9)

    def test_clifford_tables_and_pauli_channels(self):
        from qiskit.quantum_info import Kraus
        from qiskit_aer.noise import amplitude_damping_error, depolarizing_error, phase_damping_error
        self.assertIsNone(simtools.clifford_table(_np_gate_matrix('T')))
        self.assertIsNotNone(simtools.clifford_table(_np_gate_matrix('RZ', (math.pi / 2,))))
        self.assertIsNone(simtools.clifford_table(_np_gate_matrix('RZ', (0.3,))))
        cum, codes = simtools.pauli_mixture(Kraus(depolarizing_error(0.3, 1)).data)
        self.assertEqual(list(codes), [0, 1, 2, 3])
        np.testing.assert_allclose(np.diff(cum, prepend=0), [0.775, 0.075, 0.075, 0.075])
        _, codes = simtools.pauli_mixture(Kraus(phase_damping_error(0.4)).data)
        self.assertEqual(list(codes), [0, 2])                                  # dephasing: I and Z
        self.assertIsNone(simtools.pauli_mixture(Kraus(amplitude_damping_error(0.4)).data))

    def test_a_wide_clifford_program_runs_live(self):
        t = term(60, seed=5, shots=40)
        out = feed(t, '10 H 0', '20 FOR i = 0 TO 58: CX i, i + 1: NEXT i', '30 MEAS 0 -> m',
                   '40 PRINT "m ="; m', '50 MEAS 59 -> k', '60 IF k <> m THEN PRINT "broken"', '70 MEASURE',
                   'RUN')
        self.assertIn('stabilizer tableau', out)
        self.assertNotIn('broken', out)
        self.assertEqual(set(t.last_counts), {'0' * 60, '1' * 60})
        self.assertEqual(t.result()['counts'], t.last_counts)
        out = feed(t, '20 T 0', 'RUN')
        self.assertIn('T is not a Clifford gate', out)
        self.assertIn('60-qubit statevector needs', out)

    def test_method_stabilizer_agrees_with_the_statevector(self):
        prog = ['10 X 0', '15 H 0', '20 H 1', '30 CX 1, 2', '40 CX 0, 1', '50 H 0', '60 MEAS 0 -> a', '70 MEAS 1 -> b',
                '80 IF b = 1 THEN X 2', '90 IF a = 1 THEN Z 2', '100 PRINT a + b', '110 H 2', '120 MEASURE 2']
        for method in ('automatic', 'stabilizer'):
            t = term(3, seed=2, shots=30)
            out = feed(t, f'METHOD {method}', *prog, 'RUN')
            self.assertEqual(t.last_counts, {'1': 30})                         # |-> teleported, then H
        self.assertIn('stabilizer tableau', out)

    def test_saved_values_and_state_on_the_tableau(self):
        t = term(40, seed=1, shots=20)
        out = feed(t, '10 H 0', '20 CX 0, 1', '30 SAVE_EXPECT ZZ 0, 1 -> zz', '40 SAVE_EXPECT XX 0, 1 -> xx',
                   '50 SAVE_EXPECT Z 0 -> z', '60 SAVE_PROBS 0, 1 -> p', '70 SAVE_AMPS 0 -> a', '80 MEAS 0 -> m',
                   '90 PRINT m', '100 MEASURE 0, 1', 'RUN')
        self.assertIn('SAVE_AMPS reads amplitudes', out)
        self.assertEqual((t.variables['zz'], t.variables['xx'], t.variables['z']), (1.0, 1.0, 0.0))
        np.testing.assert_allclose(t.arrays['p'], [0.5, 0, 0, 0.5])
        self.assertEqual(set(t.last_counts), {'00', '11'})
        t2 = term(40, seed=1, shots=10)
        out = feed(t2, '10 H 0', '20 CX 0, 1', '30 MEAS 2 -> m', '40 PRINT m', '50 MEASURE 0, 1', 'RUN',
                   'STATE', 'BLOCH 2', 'BLOCH 0', 'PROBS')
        self.assertIn('+' + '_' * 38 + 'XX', out)
        self.assertIn('+' + '_' * 38 + 'ZZ', out)
        self.assertIn('Qubit 2  (0.000, 0.000, 1.000)', out)
        self.assertIn('Qubit 0  (0.000, 0.000, 0.000)  maximally mixed', out)
        self.assertIn('?PROBS reads a statevector', out)
        feed(t2, 'OPTION ENDIAN BIG')
        self.assertIn('+XX' + '_' * 38, feed(t2, 'STATE'))

    def test_pauli_noise_runs_on_the_tableau(self):
        t = term(40, seed=3, shots=400)
        feed(t, 'NOISE depolarizing 0.3', '10 X 0', '20 MEAS 0 -> m', '30 PRINT m;', '40 MEASURE 0', 'RUN')
        self.assertAlmostEqual(p_one(t), 0.85, delta=0.06)                   # X flips back with p/2
        t2 = term(40, seed=3, shots=10)
        out = feed(t2, 'NOISE amplitude_damping 0.5', '10 X 0', '20 MEAS 0 -> m', '30 PRINT m', 'RUN')
        self.assertIn('the noise on X is not a Pauli channel', out)


class TestAerGatesAndNoise(unittest.TestCase):
    """The gates and noise Aer added: ECR, CS, CSDG, CSX, SXDG, CCZ and RZX,
    the stabilizer method on ECR, SXDG and RZ at multiples of pi/2, and the
    Pauli-Lindblad channel."""

    def test_gate_matrices_match_qiskit(self):
        from qiskit.circuit.library import (
            CCZGate,
            CSdgGate,
            CSGate,
            CSXGate,
            ECRGate,
            RZXGate,
            SXdgGate,
        )
        for name, params, gate in (('SXDG', (), SXdgGate()), ('ECR', (), ECRGate()), ('CS', (), CSGate()),
                                   ('CSDG', (), CSdgGate()), ('CSX', (), CSXGate()), ('CCZ', (), CCZGate()),
                                   ('RZX', (0.7,), RZXGate(0.7))):
            np.testing.assert_allclose(_np_gate_matrix(name, params),
                                       Operator(gate).reverse_qargs().data, atol=1e-12, err_msg=name)

    def test_new_gates_run_and_clifford_ones_take_the_stabilizer_method(self):
        t = term(2, seed=1, shots=200)
        out = feed(t, '10 H 0', '20 ECR 0, 1', '30 RZ PI/2, 0', '40 SXDG 1', '50 MEASURE', 'RUN')
        self.assertIn('method=stabilizer', out)
        out = feed(t, '30 RZ 0.3, 0', 'RUN')
        self.assertNotIn('method=stabilizer', out)
        t3 = term(3, seed=1)
        feed(t3, '10 X 0', '20 X 1', '30 H 2', '40 CCZ 0, 1, 2', '50 H 2', '60 CS 0, 1', '70 CSX 0, 2',
             '80 RZX 0.4, 0, 1', 'RUN')
        qc = QuantumCircuit(3)
        qc.x([0, 1])
        qc.h(2)
        qc.ccz(0, 1, 2)
        qc.h(2)
        qc.cs(0, 1)
        qc.csx(0, 2)
        qc.rzx(0.4, 0, 1)
        from qiskit.quantum_info import Statevector
        self.assertAlmostEqual(abs(np.vdot(Statevector(qc).data, t3.last_sv)), 1.0, places=9)

    def test_noisy_measure_free_saves_are_ensemble_values(self):
        t = term(1, seed=1)
        feed(t, 'NOISE phase_damping 0.3', '10 H 0', '20 ID 0', '30 SAVE_EXPECT X 0 -> a', 'RUN')
        self.assertAlmostEqual(t.variables['a'], 0.7, places=9)       # sqrt(0.7) after each of H and ID

    def test_pauli_lindblad_noise(self):
        flip = (1 - math.exp(-2 * 0.1)) / 2                  # an X generator at rate r flips (1 - e^-2r)/2
        t = term(1, seed=4, shots=6000)
        out = feed(t, 'NOISE lindblad X 0.1', '10 X 0', '20 MEASURE', 'RUN')
        self.assertIn('lindblad X:0.1', feed(t, 'NOISE INFO') + out)
        self.assertAlmostEqual(t.last_counts.get('0', 0) / 6000, flip, delta=0.015)
        t2 = term(2, seed=4, shots=6000)
        feed(t2, 'NOISE lindblad XX 0.1', '10 CX 0, 1', '20 MEASURE', 'RUN')
        self.assertAlmostEqual(t2.last_counts.get('11', 0) / 6000, flip, delta=0.015)
        t3 = term(40, seed=4, shots=1500)                     # a live run on the stabilizer tableau
        out = feed(t3, 'NOISE lindblad X 0.1', '10 X 0', '20 MEAS 0 -> m', '30 PRINT m;', '40 MEASURE 0', 'RUN')
        self.assertIn('stabilizer tableau', out)
        self.assertAlmostEqual(t3.last_counts.get('0', 0) / 1500, flip, delta=0.03)
        for bad in ('NOISE lindblad X', 'NOISE lindblad Q 0.1', 'NOISE lindblad XYZ 0.1', 'NOISE lindblad X -1'):
            self.assertIn('?', feed(term(1), bad), bad)


MIXED_GATES = ('H 0', 'RY 0.7, 1', 'CX 0, 2', 'S 0', 'T 1', 'RZ 0.3, 2', 'CZ 0, 1', 'CP 0.4, 1, 2', 'RZZ 0.2, 0, 1',
               'CCX 0, 1, 2', 'SDG 2', 'CRZ 0.9, 2, 0', 'P 1.1, 1')


class TestCompiling(unittest.TestCase):
    """What Aer is given, on the gate sets and precisions a program can choose."""

    def state(self, t, *lines):
        out = feed(t, *(f'{10 * k + 10} {ln}' for k, ln in enumerate(lines)), 'RUN')
        self.assertNotIn('?', out)
        return np.asarray(t.last_sv)

    def assertSame(self, a, b, msg=None):
        self.assertAlmostEqual(abs(np.vdot(a, b)), 1, places=5, msg=msg)

    def test_a_unitary_beside_gates_aer_lacks(self):
        for gate in ('CH 0, 1', 'CS 0, 1', 'CSDG 0, 1', 'DCX 0, 1', 'ISWAP 0, 1'):
            lines = ('UNITARY W = [[0.6, 0.8], [-0.8, 0.6]]', 'H 0', 'RY 0.4, 1', gate, 'W 1')
            want = np.array([1, 0, 0, 0], dtype=complex)
            for name, params, qubits in (('H', (), [0]), ('RY', (0.4,), [1]), (gate.split()[0], (), [0, 1])):
                want = _apply_gate_np(want, _np_gate_matrix(name, params), qubits, 2)
            want = _apply_gate_np(want, np.array([[0.6, 0.8], [-0.8, 0.6]]), [1], 2)
            self.assertSame(self.state(term(2), *lines), want, gate)

    def test_single_precision_agrees_with_double(self):
        want = self.state(term(3), *MIXED_GATES)
        for setup in ((), ('METHOD statevector',), ('BASIS rz, sx, x, cx',), ('COUPLING linear',), ('METHOD density_matrix',)):
            t = term(3)
            feed(t, 'PRECISION SINGLE', *setup)
            for _ in range(3):
                got = self.state(t, *MIXED_GATES)
                self.assertSame(got, want, setup)

    def test_single_precision_through_reset_measurement_and_noise(self):
        for lines, setup in ((('X 0', 'RESET 0', 'S 1', 'MEASURE'), ()), (('X 0', 'MEAS 0 -> m', 'IF m THEN X 1', 'MEASURE'), ()),
                             (('X 0', 'CZ 0, 1', 'MEASURE'), ('NOISE amplitude_damping 0',)),
                             (('X 0', 'UNITARY D = [[1, 0], [0, 1j]]', 'D 0', 'MEASURE'), ())):
            t = term(2, shots=50, seed=1)
            feed(t, 'PRECISION SINGLE', *setup, *(f'{10 * k + 10} {ln}' for k, ln in enumerate(lines)))
            self.assertNotIn('?', feed(t, 'RUN', 'RUN'))
            self.assertEqual(t.last_counts, {{'RESET 0': '00', 'MEAS 0 -> m': '11'}.get(lines[1], '01'): 50})

    def test_an_if_on_a_qubit_nothing_measures(self):
        for method in ('automatic', 'statevector', 'density_matrix', 'matrix_product_state'):
            t = term(2, shots=40, seed=1)
            feed(t, f'METHOD {method}', 'UNITARY W = [[0, 1], [1, 0]]', '10 X 1', '20 MEAS 1 -> m', '30 IF m THEN X 0', '40 W 1',
                 '50 MEASURE 1')
            for command in ('RUN', 'SAMPLE'):
                self.assertNotIn('?', feed(t, command), method)
                self.assertEqual(t.last_counts, {'0': 40}, (method, command))

    def test_sample_in_single_precision(self):
        t = term(3, shots=100, seed=1)
        feed(t, 'PRECISION SINGLE', *(f'{10 * k + 10} {ln}' for k, ln in enumerate(MIXED_GATES)))
        for _ in range(3):
            self.assertNotIn('?', feed(t, 'SAMPLE', 'ESTIMATE ZZ 0 1'))

    def test_a_rounded_matrix_becomes_the_unitary_beside_it(self):
        t = term(2)
        feed(t, 'BASIS rz, sx, x, cx')
        self.state(t, 'H 1', 'UNITARY W = [[0.70710678, 0.70710678], [0.70710678, -0.70710678]]', 'W 0', 'CX 0, 1')
        w = t._custom_gates['W']
        self.assertLess(np.abs(w @ w.conj().T - np.eye(2)).max(), 1e-14)
        self.assertLess(np.abs(w - np.array([[1, 1], [1, -1]]) / math.sqrt(2)).max(), 1e-8)

    def test_pauliprop_takes_gates_of_many_qubits(self):
        t = term(4)
        gates = ['H 0', 'H 1', 'H 2', 'RY 0.8, 3', 'MCP 0.7, 0, 1, 2, 3', 'MCX 0, 1, 2, 3']
        sv = self.state(t, *gates)
        want = float(np.real(Statevector(sv).expectation_value(Pauli('XIIX'))))
        self.assertAlmostEqual(float(re.search(r'= ([-+]?[\d.]+)', feed(t, 'PAULIPROP XX 0 3')).group(1)), want, places=4)

    def test_a_gate_takes_one_error_in_both_engines(self):
        """Exactly, against the channel applied by hand to the density matrix."""
        from qiskit_aer.noise import amplitude_damping_error, depolarizing_error
        w = np.array([[0.6, 0.8], [-0.8, 0.6]])
        gates = {'CH 0, 1': 2, 'ISWAP 0, 1': 2, 'INV ISWAP 0, 1': 2, 'DCX 1, 0': 2, 'CS 0, 1': 2, 'CTRL SX 0, 1': 2,
                 'CRZ 0.7, 0, 1': 2, 'W 1': 1, 'CX 1, 0': 2}
        for spec, channel in (('depolarizing 0.2', lambda k: depolarizing_error(0.2, k)),
                              ('amplitude_damping 0.3', lambda k: functools.reduce(
                                  lambda a, b: a.tensor(b), [amplitude_damping_error(0.3)] * k))):
            for gate, width in gates.items():
                t = term(2)
                feed(t, 'UNITARY W = [[0.6, 0.8], [-0.8, 0.6]]', '10 RY 0.9, 0', '20 RY 1.3, 1', f'30 {gate}')
                qc, _ = t.build_circuit()
                want = DensityMatrix(np.eye(4)[0])
                for inst in qc.data:
                    on = [qc.find_bit(q).index for q in inst.qubits]
                    m = w if inst.operation.name == 'unitary' else Operator(inst.operation)
                    want = want.evolve(Operator(m), on).evolve(SuperOp(channel(len(on))), on)
                for method in ('density_matrix', 'automatic'):
                    feed(t, f'NOISE {spec}', f'METHOD {method}')
                    out = feed(t, 'RUN', 'DENSITY')
                    self.assertNotIn('?', out)
                    np.testing.assert_allclose(np.asarray(t._last_density), want.data, atol=1e-6, err_msg=f'{gate} {spec} {method}')

    def test_device_noise_is_worked_out_for_the_qubits_in_use(self):
        from qiskit.providers.fake_provider import GenericBackendV2
        from qiskit_aer.noise import NoiseModel
        backend = GenericBackendV2(6, seed=2, control_flow=True)
        whole, lazy = NoiseModel.from_backend(backend), DeviceNoise(backend)

        def table(model):
            errors = model.to_dict(True)['errors']
            for e in errors:
                e.pop('id', None)
            return sorted(errors, key=lambda e: (e['type'], e['operations'], e['gate_qubits']))
        for used in ({1, 2}, {0, 5}, set(range(6))):
            self.assertEqual(table(for_qubits(lazy, used)), table(for_qubits(whole, used)))
            self.assertIs(lazy.of(used), lazy.of(used))
        self.assertNotIn('_local_quantum_errors', vars(lazy))
        self.assertEqual(table(lazy), table(whole))                      # read directly, it holds them all


class TestSharedShots(unittest.TestCase):
    """Shots that draw the same outcomes run once: the same histograms, saved
    values and variables as running every shot."""

    PROGRAMS = (
        (['H 0', 'MEAS 0 -> m', 'IF m = 0 THEN GOTO 10', 'k = m + 1', 'MEASURE'], ()),
        (['H 0', 'CX 0, 1', 'MEAS 0 -> a', 'MEAS 1 -> b', 'FOR i = 0 TO a + b: RY 0.3 * i, 2: NEXT', 'SAVE_EXPECT Z 2 -> e',
          'SAVE_PROBS 0 2 -> p', 'MEASURE 2, 0'], ()),
        (['H 0', 'MEAS 0 -> a', 'RESET 0', 'IF a THEN MEASURE 0 ELSE MEASURE 0, 1', 's = s + a'], ()),
        (['H 0', 'CX 0, 1', 'MEAS 0 -> a', 'k = a * 2', 'RX 0.4 * k, 1', 'MEASURE'], ('NOISE depolarizing 0.05; readout 0.1 0.2',)),
        (['H 0', 'MEAS 0 -> a', 'k = a * 2', 'RY 0.4 * k, 1', 'DELAY 1, 20', 'MEASURE'], ('NOISE amplitude_damping 0.2',)),
        (['H 0', 'CX 0, 1', 'MEAS 0 -> a', 'k = a * 2', 'IF k > 1 THEN H 2', 'MEASURE'], ('METHOD stabilizer', 'NOISE depolarizing 0.05')),
        (['H 0', 'SYNDROME ZZ 0 1 -> a', 'k = a * 2', 'APPLYCHANNEL AD 0', 'MEASURE'],
         ('CHANNEL AD = [[1, 0], [0, sqrt(0.5)]] ; [[0, sqrt(0.5)], [0, 0]]',)))

    def results(self, lines, setup, shared):
        t = term(3, shots=300, seed=5)
        feed(t, *setup, *(f'{10 * k + 10} {ln}' for k, ln in enumerate(lines)))
        with mock.patch.object(type(t), '_shots_repeat', lambda self: shared):
            with mock.patch.object(type(t), 'build_circuit', autospec=True, side_effect=type(t).build_circuit) as built:
                out = feed(t, 'RUN')
        self.assertIn('method=live', out)
        self.assertNotIn('?', out)
        held = {k: v for k, v in t.variables.items() if not k.startswith('_')}
        return (t.last_counts, held, {k: list(v) for k, v in t.arrays.items()}), built.call_count

    def test_the_same_results_from_fewer_runs(self):
        for lines, setup in self.PROGRAMS:
            with self.subTest(lines=lines):
                (counts, held, arrays), runs = self.results(lines, setup, True)
                (counts_1, held_1, arrays_1), every = self.results(lines, setup, False)
                self.assertEqual(counts, counts_1)
                self.assertEqual(set(held), set(held_1))
                for k, v in held.items():
                    np.testing.assert_allclose(v, held_1[k], atol=1e-12)
                for k, v in arrays.items():
                    np.testing.assert_allclose(v, arrays_1[k], atol=1e-12)
                self.assertGreaterEqual(every, 300)
                self.assertLess(runs, 200)

    def test_programs_whose_shots_can_differ_otherwise_run_them_all(self):
        base = ['H 0', 'MEAS 0 -> m', 'k = m + 1', 'MEASURE']
        t = term(2)
        feed(t, *(f'{10 * k + 10} {ln}' for k, ln in enumerate(base)))
        self.assertTrue(t._shots_repeat())
        for line in ('x = RND', 'x = TIMER', 'PRINT INKEY$', 'x = PEEK(5)', 'POKE 5, m', 'OPEN "f" FOR APPEND AS #1', 'PRINT #1, m',
                     'RANDOMIZE 3', 'DEF FNA(z) = z * RND', 'SHELL "x"', 'ON TIMER(1) GOSUB 10', 'PSET (1, 1)', 'BEEP'):
            u = term(2)
            feed(u, *(f'{10 * k + 10} {ln}' for k, ln in enumerate(base)), f'25 {line}')
            self.assertFalse(u._shots_repeat(), line)
        for setup in ('PROFILE ON', 'WATCH k', 'BREAK 20', 'NOISE DEFECT 0 1 1'):
            u = term(2)
            feed(u, *(f'{10 * k + 10} {ln}' for k, ln in enumerate(base)), setup)
            self.assertFalse(u._shots_repeat(), setup)
        feed(t, 'DEF KICK(q) = RX RND, q', '5 KICK 0')
        self.assertFalse(t._shots_repeat())

    def test_words_in_comments_and_data_read_no_bit(self):
        for note in ("REM a note on a", "x = 1: REM a and RND", "DATA a, RND, 3", "x = 2 ' a"):
            t = term(2, shots=20)
            self.assertIn('RAN', feed(t, f'5 {note}', '10 X 0', '20 MEAS 0 -> a', '30 IF a THEN X 1', '40 MEASURE', 'RUN'))
            self.assertNotEqual(t._run_manifest['method'], 'live', note)
            self.assertEqual(t.last_counts, {'11': 20})
            self.assertTrue(t._shots_repeat(), note)

    def test_rnd_still_differs_from_shot_to_shot(self):
        t = term(1, shots=400, seed=3)
        feed(t, '10 MEAS 0 -> m', '20 k = m', '30 IF RND < 0.5 THEN X 0', '40 MEASURE', 'RUN')
        self.assertGreater(min(t.last_counts['0'], t.last_counts['1']), 120)

    def test_no_room_for_a_path_runs_it_again(self):
        from qubasic_core.simulator import _Paths
        lines, setup = self.PROGRAMS[1]
        want, _ = self.results(lines, setup, False)
        with mock.patch.object(_Paths, '__init__', lambda self, room, start=_Paths.__init__: start(self, 0)):
            got, runs = self.results(lines, setup, True)
        self.assertEqual(got[0], want[0])
        self.assertGreaterEqual(runs, 300)


def _telegraph(segments, khz, tau, p):
    """The exact coherence of a qubit under a two-level defect (its frequency
    khz higher while the defect is excited) after free evolution in (time,
    sign) segments, the sign flipped by each refocusing pulse."""
    from scipy.linalg import expm
    up, down = p / tau, (1 - p) / tau
    gen = np.array([[-up, down], [up, -down]])
    omega = np.diag([0.0, 2 * math.pi * khz * 1e-3])
    v = np.array([1 - p, p], dtype=complex)
    for time, sign in segments:
        v = expm((gen + 1j * sign * omega) * time) @ v
    return v.sum()


def p_zero(t, qubit_char=-1):
    return sum(c for k, c in t.last_counts.items() if k[qubit_char] == '0') / sum(t.last_counts.values())


class TestDefects(unittest.TestCase):
    """NOISE DEFECT: a two-level fluctuator Aer carries as an extra qubit."""

    def test_a_frozen_defect_beats_and_an_echo_undoes_it(self):
        t = term(1, seed=3, shots=2000)
        feed(t, 'NOISE DEFECT 0 80 1e9 0.5')
        out = feed(t, '10 H 0', '20 DELAY 0, 6.25', '30 H 0', '40 MEASURE', 'RUN')    # half the 12.5 us beat
        self.assertIn('defects=1', out)
        self.assertAlmostEqual(p_zero(t), 0.5, delta=0.05)
        feed(t, '20 DELAY 0, 12.5', 'RUN')                                              # the whole beat
        self.assertEqual(t.last_counts, {'0': 2000})
        feed(t, '20 DELAY 0, 3.125', '25 X 0', '27 DELAY 0, 3.125', 'RUN')             # an echo refocuses
        self.assertEqual(t.last_counts, {'0': 2000})

    def test_the_channel_gives_the_exact_telegraph_coherence(self):
        t = term(1, seed=3)
        feed(t, 'NOISE DEFECT 0 50 10 0.3')
        for T in (4, 9, 17):
            feed(t, 'NEW', '10 H 0', f'20 DELAY 0, {T}', '30 SAVE_EXPECT X 0 -> vx', '40 SAVE_EXPECT Y 0 -> vy', 'RUN')
            c = _telegraph([(T, 1)], 50, 10, 0.3)
            self.assertAlmostEqual(t.variables['vx'], c.real, places=9)
            self.assertAlmostEqual(t.variables['vy'], c.imag, places=9)
        feed(t, 'NEW', '10 H 0', '20 DELAY 0, 10', '30 X 0', '40 DELAY 0, 10', '50 SAVE_EXPECT X 0 -> vx', 'RUN')
        self.assertAlmostEqual(t.variables['vx'], _telegraph([(10, -1), (10, 1)], 50, 10, 0.3).real, places=9)
        self.assertIn('Purity', feed(t, 'DENSITY'))                       # the qubit's mixed state

    def test_a_defect_acts_only_while_its_qubit_idles(self):
        t = term(2, seed=3, shots=500)
        feed(t, 'NOISE DEFECT 0 80 1e9 0.5')
        out = feed(t, '10 H 0', '20 H 0', '30 MEASURE', 'RUN')
        self.assertNotIn('defects=', out)
        self.assertEqual(t.last_counts, {'00': 500})
        out = feed(t, '15 DELAY 1, 6.25', 'RUN')                          # only the other qubit idles
        self.assertNotIn('defects=', out)
        self.assertEqual(t.last_counts, {'00': 500})
        self.assertIsNotNone(t.last_sv)

    def test_a_defect_follows_its_qubit_through_routing(self):
        t = term(4, seed=3, shots=2000)
        feed(t, 'COUPLING linear', 'NOISE DEFECT 0 80 1e9 0.5')
        feed(t, '10 CX 0, 1', '12 CX 0, 2', '14 CX 0, 3', '20 H 0', '30 DELAY 0, 6.25', '40 H 0', '50 MEASURE',
             'RUN')
        self.assertAlmostEqual(p_zero(t), 0.5, delta=0.05)
        feed(t, '30 DELAY 0, 12.5', 'RUN')
        self.assertEqual(p_zero(t), 1.0)

    def test_a_defect_composes_with_a_device_model(self):
        t = term(2, seed=3, shots=4000)
        out = feed(t, 'DEVICE linear 2 50 70', 'NOISE DEFECT 0 80 1e9 0.5', '10 H 0', '20 DELAY 0, 6.25', '30 H 0',
                   '40 MEASURE', 'RUN')
        self.assertIn('defects=1', out)
        self.assertAlmostEqual(p_zero(t), 0.5, delta=0.03)                # the beat's zero is the defect's
        feed(t, '20 DELAY 0, 12.5', 'RUN')
        self.assertAlmostEqual(p_zero(t), (1 + math.exp(-12.5 / 70)) / 2, delta=0.03)   # T2 alone remains

    def test_noise_defect_command(self):
        t = term(2)
        self.assertIn('no defects', feed(t, 'NOISE DEFECT'))
        out = feed(t, 'NOISE DEFECT 1 80 25')
        self.assertIn('qubit 1: 80 kHz', out)
        self.assertIn('excited 0.5', out)
        self.assertIn('qubit 1', feed(t, 'NOISE INFO'))
        for bad in ('NOISE DEFECT 0 80', 'NOISE DEFECT 0 80 -1', 'NOISE DEFECT 0 80 25 1', 'NOISE DEFECT 5 80 25'):
            self.assertIn('?', feed(t, bad), bad)
        feed(t, 'NOISE DEFECT OFF')
        self.assertEqual(t.noise.defects, ())
        feed(t, 'NOISE DEFECT 0 80 25 0.25', 'NOISE OFF')
        self.assertEqual(t.noise.defects, ())

    def test_save_and_load_keep_the_defects(self):
        cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as d:
            os.chdir(d)
            try:
                t = term(2)
                feed(t, 'NOISE DEFECT 1 80 25 0.25', '10 H 1', 'SAVE prog.qb')
                with open('prog.qb', encoding='utf-8') as f:
                    self.assertIn('NOISE DEFECT 1 80 25 0.25', f.read())
                t2 = term(2)
                feed(t2, 'NOISE DEFECT 0 10 10', 'LOAD prog.qb')
                self.assertEqual(t2.noise.defects, (Defect(1, 80.0, 25.0, 0.25),))
            finally:
                os.chdir(cwd)

    def test_a_live_run_idles_like_a_compiled_one(self):
        for setup in (['NOISE DEFECT 0 50 10 0.3'], ['DEVICE linear 2 60 40']):
            for T in (6.25, 30):
                compiled = term(2, seed=4, shots=3000)
                feed(compiled, *setup, '10 H 0', f'20 DELAY 0, {T}', '30 H 0', '40 MEASURE', 'RUN')
                live = term(2, seed=4, shots=3000)
                out = feed(live, *setup, '10 H 0', f'20 DELAY 0, {T}', '30 H 0', '35 MEAS 1 -> m', '36 PRINT m;',
                           '40 MEASURE', 'RUN')
                self.assertIn('method=live', out)
                self.assertAlmostEqual(p_zero(live), p_zero(compiled), delta=0.04, msg=f'{setup} {T}')
        t = term(3, seed=1, shots=20)                                 # the tableau holds no phase
        out = feed(t, 'METHOD stabilizer', 'NOISE DEFECT 0 50 10', '10 H 0', '20 DELAY 0, 5', '30 MEAS 0 -> m',
                   '40 PRINT m;', '50 MEASURE', 'RUN')
        self.assertIn('needs the statevector', out)

    def test_a_measure_free_channel_program_saves_its_ensemble_values(self):
        t = term(1, seed=3)
        feed(t, 'CHANNEL AD = [[1, 0], [0, 0.6]] ; [[0, 0.8], [0, 0]]', '10 X 0', '20 APPLYCHANNEL AD 0',
             '30 SAVE_EXPECT Z 0 -> z', 'RUN')
        self.assertAlmostEqual(t.variables['z'], 1 - 2 * 0.36, places=9)


class TestLayout(unittest.TestCase):
    """LAYOUT: program qubit i on device qubit q_i under a device model."""

    def test_layout_places_the_program(self):
        t = term(2, seed=1, shots=200)
        out = feed(t, 'DEVICE linear 5', 'LAYOUT 3, 4', '10 H 0', '20 CX 0, 1', '30 MEASURE', 'RUN')
        self.assertIn('routed onto device', out)
        used = {t._last_transpiled.find_bit(q).index for inst in t._last_transpiled.data
                if inst.operation.name not in ('barrier', 'measure') for q in inst.qubits}
        self.assertEqual(used, {3, 4})
        self.assertEqual(set(t.last_counts), {'00', '11'})
        self.assertIn('LAYOUT names 1 device qubit(s) for a 2-qubit program', feed(t, 'LAYOUT 3', 'RUN'))
        self.assertIn('layout       [2, 0]', feed(t, 'LAYOUT 2, 0', 'STATUS'))
        for bad in ('LAYOUT 1, 1', 'LAYOUT -1', 'LAYOUT a'):
            self.assertIn('?', feed(t, bad), bad)
        self.assertIn('chosen by the transpiler', feed(t, 'LAYOUT OFF', 'LAYOUT'))

    def test_save_and_load_keep_the_layout(self):
        cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as d:
            os.chdir(d)
            try:
                t = term(2)
                feed(t, 'DEVICE linear 5', 'LAYOUT 4, 2', '10 H 1', 'SAVE prog.qb')
                t2 = term(2)
                feed(t2, 'LOAD prog.qb')
                self.assertEqual(t2._layout, [4, 2])
            finally:
                os.chdir(cwd)

    def test_save_probs_takes_spaces_like_save_expect(self):
        t = term(2, seed=1)
        feed(t, '10 X 1', '20 SAVE_PROBS 0 1 -> pp', 'RUN')
        np.testing.assert_allclose(t.arrays['pp'], [0, 0, 1, 0], atol=1e-12)


class TestCombinations(unittest.TestCase):
    """Every kind of program under every topology, noise and method setting
    runs, keeps its invariants, and, noiseless, gives the plain result."""

    PROGRAMS = {
        'clifford': ['10 H 0', '20 CX 0, 2', '30 S 1', '40 MEASURE'],
        'nonclifford': ['10 H 0', '20 T 0', '30 CCX 0, 1, 2', '40 RY 0.3, 1', '50 MEASURE'],
        'saves': ['10 H 0', '20 CX 0, 1', '30 SAVE_EXPECT ZZ 0 1 -> zz', '40 SAVE_PROBS 0 1 -> pp', '50 MEASURE'],
        'measure-free': ['10 H 0', '20 CX 0, 1', '30 SAVE_EXPECT ZZ 0 1 -> zz'],
        'delay': ['10 H 0', '20 DELAY 0, 5', '30 H 0', '40 MEASURE'],
        'live': ['10 H 0', '20 MEAS 0 -> m', '30 IF m = 1 THEN X 1', '40 MEASURE'],
        'feedforward': ['10 H 0', '20 MEAS 0 -> b', '30 IF b THEN X 1', '40 MEASURE'],
        'channel': ['CHANNEL AD = [[1, 0], [0, 0.6]] ; [[0, 0.8], [0, 0]]', '10 X 0', '20 APPLYCHANNEL AD 0',
                    '30 MEASURE'],
        'reset': ['10 X 0', '20 RESET 0', '30 H 1', '40 MEASURE'],
        'set_state': ['10 SET_STATE [0, 0.6, 0, 0, 0, 0, 0, 0.8]', '20 MEASURE'],
        'subset': ['10 X 2', '20 H 0', '30 MEASURE 2, 0'],
        'unitary': ['UNITARY SQX = [[0.5+0.5j, 0.5-0.5j], [0.5-0.5j, 0.5+0.5j]]', '10 SQX 0', '20 SQX 0',
                    '30 MEASURE'],
    }
    TOPOLOGIES = {'plain': [], 'coupling': ['COUPLING linear'],
                  'coupling+basis': ['COUPLING linear', 'BASIS rz, sx, x, cx'],
                  'device': ['DEVICE linear 3'], 'device+layout': ['DEVICE linear 5', 'LAYOUT 4, 2, 0']}
    NOISES = {'none': [], 'depolarizing': ['NOISE depolarizing 0.01'], 'defect': ['NOISE DEFECT 0 50 20']}

    SHOTS = 600

    def run_program(self, pname, *setup):
        t = term(3, seed=11, shots=self.SHOTS)
        out = feed(t, *setup, *self.PROGRAMS[pname], 'RUN')
        if pname != 'live':
            out += feed(t, 'STATE', 'DENSITY')
        self.assertEqual([ln for ln in out.splitlines() if ln.lstrip().startswith('?')], [])
        return t

    def check(self, topology):
        for pname, program in self.PROGRAMS.items():
            reference = None
            for noise, nlines in self.NOISES.items():
                for method in ('automatic', 'density_matrix'):
                    with self.subTest(program=pname, topology=topology, noise=noise, method=method):
                        t = self.run_program(pname, *self.TOPOLOGIES[topology], *nlines, f'METHOD {method}')
                        exact = noise == 'none' and not topology.startswith('device')
                        if 'zz' in program[-1] or pname == 'saves':
                            self.assertIn('zz', t.variables)
                            if exact:
                                self.assertAlmostEqual(t.variables['zz'], 1.0, places=6)
                        if pname == 'measure-free':
                            continue
                        self.assertEqual(sum(t.last_counts.values()), self.SHOTS)
                        if exact and pname != 'channel':
                            reference = reference or self.run_program(pname).last_counts
                            tvd = 0.5 * sum(abs(reference.get(k, 0) - t.last_counts.get(k, 0))
                                            for k in set(reference) | set(t.last_counts)) / self.SHOTS
                            self.assertLess(tvd, 0.12)

    def test_plain(self):
        self.check('plain')

    def test_coupling(self):
        self.check('coupling')

    def test_coupling_and_basis(self):
        self.check('coupling+basis')

    def test_device(self):
        self.check('device')

    def test_device_and_layout(self):
        self.check('device+layout')


class TestMeasureThatNeverRuns(unittest.TestCase):
    """Only a MEASURE the program gets to measures."""

    def counts(self, *lines, qubits=1):
        t = term(qubits, seed=1, shots=20)
        out = feed(t, *lines, 'RUN')
        return t.last_counts, out

    def test_skipped(self):
        for lines in (['10 H 0', '20 IF n = 1 THEN MEASURE'], ['10 H 0', '20 GOTO 40', '30 MEASURE', '40 X 0'],
                      ['10 H 0', '20 END', '30 SUB Look', '40 MEASURE', '50 END SUB'],
                      ['10 H 0', '20 MEAS 0 -> a', '30 PRINT a;', '40 IF a > 5 THEN MEASURE']):
            with self.subTest(lines=lines):
                counts, out = self.counts(*lines)
                self.assertIsNone(counts)
                self.assertRegex(out, r'MEASURE')            # the note that says so
        counts, _ = self.counts('LOCC 1 1', '10 @A H 0', '20 IF n = 1 THEN MEASURE', qubits=2)
        self.assertIsNone(counts)

    def test_reached(self):
        for lines in (['10 H 0', '20 Look', '30 END', '40 SUB Look', '50 MEASURE', '60 END SUB'],
                      ['DEF FOO = H 0 : MEASURE', '10 FOO'], ['10 X 0', '20 IF 1 THEN MEASURE'],
                      ['10 H 0', '20 MEAS 0 -> a', '30 PRINT a;', '40 IF a < 5 THEN MEASURE']):
            with self.subTest(lines=lines):
                self.assertEqual(sum(self.counts(*lines)[0].values()), 20)


class TestOperands(unittest.TestCase):
    """Gates, measurements and resets take their whole operand: expressions
    however they are spaced, registers, ranges and lists."""

    def counts(self, *lines, qubits=3):
        t = term(qubits, seed=1, shots=50)
        out = feed(t, *lines, 'RUN')
        return t, (set(t.last_counts) if t.last_counts else None), out

    def test_what_each_form_acts_on(self):
        cases = [
            (['10 i = 1', '20 X i + 1', '30 MEASURE'], '100'),
            (['10 X LOG(8) / LOG(2) - 1', '20 MEASURE'], '100'),
            (['10 FOR i = 0 TO 2 STEP 2', '20 X i', '30 NEXT', '40 MEASURE'], '101'),
            (['10 i = 0', '20 X 0 : X 1', '30 RESET i + 1', '40 MEASURE'], '001'),
            (['10 X 0 : X 1 : X 2', '20 RESET 0, 2', '30 MEASURE'], '010'),
            (['REG data 3', '10 FOR i = 0 TO 1', '20 X data[i + 1]', '30 NEXT', '40 MEASURE'], '110'),
            (['REG low 2', '10 X 0 : X 1 : X 2', '20 RESET low', '30 MEASURE'], '100'),
            (['10 CX (0) 1 : X 0 : CX 0 1', '20 MEASURE'], '011'),
            (['10 RX ATAN2(0, -1) 1', '20 MEASURE'], '010'),
            (['10 X 0 : X 1', '20 CTRL X 0, 1, 2', '30 MEASURE'], '111'),
            (['10 X 0', '20 CTRL X 0, 1, 2', '30 MEASURE'], '001'),
        ]
        for lines, want in cases:
            with self.subTest(lines=lines):
                _, got, out = self.counts(*lines)
                self.assertEqual(got, {want}, out)

    def test_measure_lists(self):
        prepare = '10 X 2'
        cases = [('MEASURE i + 1', '1'), ('MEASURE 2, 0', '01'), ('MEASURE 0-2', '100'), ('MEASURE 2-0', '001'),
                 ('MEASURE 0 TO i', '00'), ('MEASURE i TO i + 1', '10'), ('MEASURE high', '1'), ('MEASURE high[0]', '1'),
                 ('MEASURE 2 : MEASURE 0', '01'), ('MEASURE 0 : MEASURE', '100'), ('MEASURE 2 : MEASURE 2, 1', '01')]
        for statement, want in cases:
            with self.subTest(statement=statement):
                _, got, out = self.counts('REG low 2', 'REG high 1', prepare, '20 i = 1', f'30 {statement}')
                self.assertEqual(got, {want}, out)

    def test_what_does_not_fit_is_an_error(self):
        for lines, message in [
                (['10 X 0, 1, 2'], 'X takes 1 qubit, and this has 3 operands; for several qubits, X 0 : X 1 : X 2'),
                (['10 H 0 1'], 'H takes 1 qubit, and this has 2 operands'),
                (['10 MEASURE 7'], 'QUBIT 7 OUT OF RANGE'),
                (['10 RESET nope[0]'], 'UNKNOWN REGISTER: nope'),
                (['DEF FLIP = X 0', '10 FLIP 2'], 'ARGUMENT-COUNT MISMATCH: FLIP takes 0 argument(s), got 1'),
                (['10 SAVE_EXPECT ZZ 0 -> e', '20 MEASURE'], 'ZZ needs 2 different qubit(s), got 1'),
                (['10 SAVE_PROBS 1, 1 -> p', '20 MEASURE'], 'the same qubit twice'),
                (['10 SAVE_AMPS 9 -> a', '20 MEASURE'], 'index 9 is outside 0-7'),
                (['10 SYNDROME ZZ 0 -> s'], 'Pauli string length (2) must match')]:
            with self.subTest(lines=lines):
                _, _, out = self.counts(*lines)
                self.assertIn(message, out)

    def test_bits_go_into_arrays(self):
        t, _, out = self.counts('5 DIM b(2)', '10 X 1', '20 FOR i = 0 TO 2 : MEAS i -> b(i) : NEXT',
                                '30 PRINT b(0); b(1); b(2)', '40 IF b(1) THEN X 0', '50 MEASURE')
        self.assertIn(' 0  1  0 ', out)
        self.assertEqual(set(t.last_counts), {'011'})
        t, got, out = self.counts('10 X 0 : X 1', '20 SYNDROME ZZ 0, 1 -> s(1)', '30 MEASURE_X 0-1', '40 PRINT s(1); mz_0; mx_1 * 0',
                                  '50 MEASURE')
        self.assertIn(' 0  0  0 ', out)

    def test_not_of_a_bit_is_the_other_outcome(self):
        _, got, _ = self.counts('10 MEAS 0 -> m', '20 IF NOT m THEN X 1', '30 MEASURE')           # one circuit
        self.assertEqual(got, {'010'})
        _, got, out = self.counts('10 X 0 : MEAS 0 -> m : MEAS 1 -> k', '20 PRINT NOT m; NOT k; m XOR k; m AND 1',
                                  '30 IF NOT m THEN X 2', '40 MEASURE')                             # live
        self.assertEqual(got, {'001'})
        self.assertIn(' 0  1  1  1 ', out)

    def test_a_run_leaves_one_shots_bits(self):
        t, _, _ = self.counts('10 X 0', '20 MEAS 0 -> m : MEAS 1 -> k', '30 IF m THEN X 1', '40 MEASURE')
        self.assertIn(' 1  0 ', feed(t, 'PRINT m; k'))


class TestAtThePrompt(unittest.TestCase):
    """What a statement typed at the prompt leaves is what RUN leaves."""

    def test_states_agree(self):
        for line in ('X 0 : SWAP 0, 1', 'X 0 : RY 0.7, 2 : SWAP 0, 1 : SWAP 1, 2', 'X 0 : RX 0.4, 1 : QFT 0-2'):
            with self.subTest(line=line):
                t, u = term(3), term(3)
                feed(t, line)
                feed(u, f'10 {line}', 'RUN')
                self.assertAlmostEqual(abs(np.vdot(t.last_sv, u.last_sv)), 1.0, places=9)
                self.assertAlmostEqual(abs(np.vdot(t.last_sv, Statevector(u.last_circuit).data)), 1.0, places=9)

    def test_bits_and_variables(self):
        t = term(2)
        feed(t, 'X 0 : MEAS 0 -> m : MEAS 1 -> k(3)')
        self.assertIn(' 1  0 ', feed(t, 'PRINT m; k(3)'))
        feed(t, 'v = 2', 'SWAP v, w')
        self.assertIn(' 0  2 ', feed(t, 'PRINT v; w'))

    def test_messages_name_the_error(self):
        t = term(2)
        self.assertEqual(feed(t, 'PRINT 1 / 0'), '?DIVISION BY ZERO\n')
        self.assertTrue(feed(t, 'PRINT 2 +').startswith('?SYNTAX ERROR: expression ends early'))
        self.assertIn('?SYNTAX ERROR: UNKNOWN GATE: HH', feed(t, 'HH 0'))


class TestCommandsRunTheProgramAsRunDoes(unittest.TestCase):
    """Every command that runs the program's circuit applies what RUN applies
    to it: noise, defects, the device model and LAYOUT, the MEASURE subset,
    SET_STATE and precision."""

    PROGRAM = ['10 RX a, 0', '20 CX 0, 1', '30 RY 0.7, 2', '40 CX 1, 2', '50 DELAY 0, 1, 2, 4']
    SHOTS = 6000
    SETTINGS = {
        'plain': [], 'single': ['PRECISION SINGLE'], 'mps': ['METHOD matrix_product_state'],
        'noise': ['NOISE depolarizing 0.03 0.08'], 'readout': ['NOISE readout 0.06 0.15'],
        'poked': ['POKE $D102, 1', 'POKE $D103, 0.3'],
        'defects': ['NOISE DEFECT 0 80 25 0.5', 'NOISE DEFECT 2 60 10 0.3'],
        'coupling': ['COUPLING linear', 'BASIS rz, sx, x, cx'], 'layout': ['COUPLING linear 5', 'LAYOUT 0, 2, 4'],
        'device': ['DEVICE linear 5 60 40', 'LAYOUT 4, 1, 0'], 'state': ['SET_STATE [0.6, 0, 0.8, 0, 0, 0, 0, 0]'],
    }

    def session(self, setting, *extra):
        t = term(3, seed=11, shots=self.SHOTS)
        feed(t, *self.SETTINGS[setting], *self.PROGRAM, *extra, 'LET a = 0.9')
        return t

    def value(self, text, pattern=r'= (-?[\d.]+)'):
        m = re.search(pattern, text)
        self.assertIsNotNone(m, text)
        return float(m.group(1))

    def far(self, a, b):
        """The total variation distance of two histograms."""
        return 0.5 * sum(abs(a.get(k, 0) / sum(a.values()) - b.get(k, 0) / sum(b.values())) for k in set(a) | set(b))

    def test_expectation_values(self):
        for setting in self.SETTINGS:
            with self.subTest(setting=setting):
                t = self.session(setting, '60 SAVE_EXPECT ZZ 0, 2 -> zz')
                feed(t, 'RUN')
                exact = t.variables['zz']
                ctx = t._alg_parametric_setup(['a'])                   # what MINIMIZE and GRADIENT evaluate
                self.assertIsNotNone(ctx)
                self.assertAlmostEqual(t._alg_eval_cost_parametric(ctx, ['a'], [0.9], 'zz'), exact, places=4)
                t = self.session(setting)
                feed(t, 'RUN')
                self.assertAlmostEqual(self.value(feed(t, 'EXPECT ZZ 0 2')), exact, places=4)
                self.assertAlmostEqual(self.value(feed(t, 'ESTIMATE ZZ 0, 2')), exact, places=4)
                self.assertAlmostEqual(self.value(feed(t, 'ZNE 1.0 ZZ 0 2'), r'scale 1\s+<O> = ([-+][\d.]+)'), exact, delta=3e-3)

    def test_histograms(self):
        for setting in self.SETTINGS:
            with self.subTest(setting=setting):
                t = self.session(setting, '60 MEASURE 2, 0')
                feed(t, 'RUN')
                ran = t.last_counts
                self.assertEqual(set(map(len, ran)), {2})
                feed(t, 'SAMPLE')
                self.assertLess(self.far(t.last_counts, ran), 0.03)
                feed(t, 'STATS CLEAR', 'STATS 1')
                self.assertLess(self.far(t.machine.runs[0], ran), 0.03)
                out = feed(t, 'SWEEP a 0.9 0.9 1')
                m = re.search(r'\|(\d+)\u27e9\s+(\d+)/', out)
                self.assertIsNotNone(m, out)
                self.assertAlmostEqual(int(m.group(2)) / self.SHOTS, ran.get(m.group(1), 0) / self.SHOTS, delta=0.03)

    def test_step_is_a_shot_of_the_run(self):
        t = term(1, seed=4, inputs=[''] * 400)
        feed(t, 'NOISE DEFECT 0 80 1e9 0.5', '10 H 0', '20 DELAY 0, 6.25', '30 H 0')      # half a beat, half the time
        ended = []
        for seed in range(40):
            t._seed = seed
            feed(t, 'STEP')
            ended.append(int(abs(t.last_sv[1]) > 0.5))
        self.assertTrue(8 < sum(ended) < 32, ended)

    def test_data_is_read_from_the_start(self):
        t = term(1, seed=1)
        feed(t, '10 READ a', '20 RX a, 0', '30 DATA 3.141592653589793', 'RUN')
        self.assertAlmostEqual(self.value(feed(t, 'ESTIMATE Z 0')), -1.0, places=5)
        feed(t, 'SAMPLE 100')
        self.assertEqual(t.last_counts, {'1': 100})

    def test_what_is_not_one_circuit(self):
        t = term(2, seed=1, shots=100)
        feed(t, '10 X 0', '20 MEAS 0 -> m', '30 PRINT m', '40 MEASURE')
        feed(t, 'SAMPLE 60')
        self.assertEqual(t.last_counts, {'01': 60})
        self.assertIn('runs shot by shot', feed(t, 'ESTIMATE Z 0'))
        self.assertIn('|01\u27e9   100/100', feed(t, 'SWEEP a 0 1 1'))
        self.assertIn('no MEASURE', feed(t, '40', 'SWEEP a 0 1 1'))

    def test_channels_by_hand(self):
        """RUN, SAVE_EXPECT and the state commands under NOISE against the
        depolarizing channels applied to a density matrix here."""
        def depolarize(p, n):
            d = 2 ** n
            eye = np.eye(d).reshape(-1)
            return SuperOp((1 - p) * np.eye(d * d) + p * np.outer(eye / d, eye))
        t = term(2, seed=5, shots=20000)
        feed(t, 'NOISE depolarizing 0.1 0.2', '10 RY 0.8, 0', '20 CX 0, 1', '30 RX 0.4, 1', '40 SAVE_EXPECT XX 0, 1 -> xx', '50 MEASURE',
             'RUN')
        rho = DensityMatrix.from_label('00')
        for gate, p, qubits in ((RYGate(0.8), 0.1, [0]), (CXGate(), 0.2, [0, 1]), (RXGate(0.4), 0.1, [1])):
            rho = rho.evolve(gate, qubits).evolve(depolarize(p, len(qubits)), qubits)
        self.assertAlmostEqual(t.variables['xx'], rho.expectation_value(Pauli('XX')).real, places=6)
        np.testing.assert_allclose(t._active_state, rho.data, atol=1e-6)
        for key, p in rho.probabilities_dict().items():
            self.assertAlmostEqual(t.last_counts.get(key, 0) / 20000, p, delta=0.015)


class TestMixedStates(unittest.TestCase):
    """A run whose shots end in different states leaves a density matrix, and
    every command that reads the state reads it."""

    def test_noise(self):
        t = term(1, seed=3)
        feed(t, 'NOISE depolarizing 0.4', '10 H 0', '20 PRINT STATE', 'RUN')
        self.assertIsNone(t.last_sv)
        self.assertIn('Purity: 0.680000', feed(t, 'DENSITY'))
        self.assertIn('= 0.600000', feed(t, 'EXPECT X 0'))
        self.assertIn('(0.600, 0.000, 0.000)', feed(t, 'BLOCH 0'))
        self.assertIn('The state is mixed', feed(t, 'STATE'))
        self.assertIn('F = <target|rho|target> = 0.800000', feed(t, 'FIDELITY |+>'))
        self.assertIn('mixed state, purity 0.6800', feed(t, 'PRINT STATE'))
        self.assertAlmostEqual(t._peek(0x0101), 0.6, places=6)                      # the memory map's Bloch x
        self.assertIn('Trace distance to the simulated mixed state = 0.000000', feed(t, 'TOMOGRAPHY'))

    def test_a_noisy_pair(self):
        t = term(2, seed=3)
        feed(t, 'NOISE depolarizing 0.2', '10 H 0', '20 CX 0, 1', 'RUN')
        rho = t._active_state
        self.assertTrue(is_mixed(rho))
        for command, want in [('CONCURRENCE 0 1', '= 0.540000'), ('NEGATIVITY 0', '= 0.270000'),
                              ('PROBS', '45.00%'), ('ENTROPY 0', 'S(A) = 1.000000 bits, of 1.105181 in the whole')]:
            self.assertIn(want, feed(t, command))
        self.assertAlmostEqual(np.trace(subsystem_rdm(rho, [1])).real, 1.0, places=9)

    def test_reset(self):
        t = term(2, seed=3)
        out = feed(t, '10 H 0', '20 CX 0, 1', '30 RESET 0', '40 SAVE_EXPECT Z 1 -> z', 'RUN')
        self.assertIn('the state is mixed', out)
        self.assertAlmostEqual(t.variables['z'], 0.0, places=9)
        np.testing.assert_allclose(t._active_state, np.diag([0.5, 0, 0.5, 0]), atol=1e-9)
        out = feed(t, '10 RESET 0', '20 H 1', '30', '40', 'RUN', 'STATE')           # nothing was entangled with it
        self.assertIn('Statevector', out)
        self.assertIn('+0.7071', out)

    def test_after_meas_the_state_is_one_shots(self):
        t = term(2, seed=3, shots=4000)
        feed(t, '10 H 0', '20 CX 0, 1', '30 MEAS 0 -> m', '40 SAVE_EXPECT Z 1 -> z', 'RUN')
        self.assertAlmostEqual(t.variables['z'], 0.0, delta=0.06)                   # the mean over the shots
        self.assertAlmostEqual(np.max(np.abs(t.last_sv)), 1.0, places=9)

    def test_a_new_state_replaces_it(self):
        t = term(1, seed=3)
        feed(t, 'NOISE depolarizing 0.4', '10 H 0', 'RUN', 'SAMPLE 10')
        self.assertIn('0.680000', feed(t, 'DENSITY'))                               # sampling left it alone
        feed(t, 'SET_STATE |1>')
        self.assertIn('= -1.000000', feed(t, 'EXPECT Z 0'))
        feed(t, 'NOISE readout 0.2', 'RUN')                                         # a readout error leaves the state pure
        self.assertIsNotNone(t.last_sv)


class TestActiveNoise(unittest.TestCase):

    def test_what_replaces_what(self):
        t = term(2)
        feed(t, 'LOCC 1 1', 'NOISE depolarizing 0.4', 'DEVICE linear 2')
        self.assertEqual((t.noise.depol_p, t.noise.spec, t.locc.noise_param), (0.0, None, 0.0))
        feed(t, 'NOISE depolarizing 0.1', 'LQUBITS OFF')
        self.assertEqual((t.noise.depol_p, t.noise.spec), (0.1, 'depolarizing 0.1'))
        self.assertIsNotNone(t.noise.model)
        model = t.noise.model
        feed(t, 'LQUBITS 2 CODE SURFACE 3 PHYS 0.001')
        self.assertIsNot(t.noise.model, model)
        self.assertEqual(t.noise.depol_p, 0.0)
        feed(t, 'LQUBITS OFF')
        self.assertIs(t.noise.model, model)
        self.assertEqual((t.noise.depol_p, t.locc.noise_param), (0.1, 0.1))
        feed(t, 'POKE $D100, 1', 'POKE $D101, 0.3', 'NOISE OFF')
        self.assertEqual(t.noise.per_qubit, {})

    def test_routing_repeats(self):
        t = term(4, shots=100)
        feed(t, 'DEVICE linear 6', '10 H 0', '20 CX 0, 3', '30 CX 1, 3', '40 CX 2, 0', '50 MEASURE')
        routed = []
        for _ in range(2):
            t._circuit_cache_key = None
            self.assertIn('routed onto device', feed(t, 'RUN'))
            routed.append(t._last_transpiled)
        self.assertEqual(*routed)
        self.assertIn('routed onto device', feed(t, 'RUN'))                          # from the cache as well


class TestLoccPrograms(unittest.TestCase):
    """The BASIC a LOCC program is written in is the whole language."""

    def test_data_arrays_and_random_numbers(self):
        t = term(2, seed=3, shots=30)
        out = feed(t, 'LOCC JOINT 2 2', '10 DATA 1, 2, 3', '20 DIM a(3)', '30 READ x, y', '40 a(1) = a(1) + x', '45 r = RND',
                   '50 @A H 0', '60 SEND A 0 -> m', '70 IF m THEN @B X 0', '80 PRINT x; y; a(1); r', '90 MEASURE', 'RUN')
        self.assertRegex(out, r' 1  2  1  [\d.E-]+ ')
        self.assertEqual(t.arrays['a'][1], 1.0)                                     # each shot starts from the same arrays
        self.assertTrue(all(k[1] == k[4] for k in t.last_counts), t.last_counts)

    def test_expressions_and_arrays_of_bits(self):
        t = term(2, seed=3, shots=20)
        feed(t, 'LOCC JOINT 2 2', '10 i = 0', '20 SHARE A i, B i + 1', '30 SEND A i -> b(i)', '40 IF b(i) = 1 THEN @B X i + 1',
             '50 MEASURE', 'RUN')
        self.assertTrue(t.last_counts)
        self.assertTrue(all(k.split('|')[1][0] == '0' for k in t.last_counts), t.last_counts)

    def test_macros_and_controls(self):
        t = term(2, seed=3, shots=200)
        feed(t, 'LOCC JOINT 3 1', 'DEF PAIR(q) = X q : CTRL X q, q + 1', '10 @A PAIR 0', '20 @A CTRL X 0, 1, 2', '30 MEASURE', 'RUN')
        self.assertEqual(set(t.last_counts), {'111|0'})

    def test_errors(self):
        t = term(2, shots=5)
        out = feed(t, 'LOCC 1 1', '5 ON ERROR GOTO 100', '10 x = 1 / 0', '20 PRINT "on"', '30 @A X 0', '40 MEASURE', '50 END',
                   '100 PRINT "trapped"; ERR', '110 RESUME NEXT', 'RUN')
        self.assertIn('trapped 11 \non\n', out)
        self.assertIn('MEASURE takes no qubits in LOCC mode', feed(t, '40 MEASURE 0', 'RUN'))
        self.assertIn('UNKNOWN REGISTER: C', feed(t, '5', '10', '40 @C X 0', 'RUN'))


class TestInputAcrossShots(unittest.TestCase):

    def test_first_shot_reads_and_later_shots_replay(self):
        t = term(1, seed=3, inputs=['2'])
        t.shots = 20
        out = feed(t, '10 INPUT "reps"; r', '20 H 0', '30 MEAS 0 -> m', '40 PRINT "r ="; r; m', '50 MEASURE',
                   'RUN')
        self.assertEqual(out.count('reps?'), 1)
        self.assertEqual(out.count('r = 2'), 1)
        self.assertEqual(sum(t.last_counts.values()), 20)

    def test_shot_io(self):
        sink = CaptureIO(['typed'])
        rio = ShotIO(sink, skip=4)
        rio.write('abc')
        rio.writeln('def')
        self.assertEqual(sink.text, 'ef\n')
        self.assertEqual(rio.read_line('? '), 'typed')
        rio.record('k')
        rio.start_replay()
        rio.writeln('hidden')
        self.assertEqual((rio.read_line(''), rio.read_line('')), ('typed', 'k'))
        with self.assertRaises(EOFError):
            rio.read_line('')
        self.assertNotIn('hidden', sink.text)

    def test_buffered_io(self):
        sink = CaptureIO(['yes'])
        buf = BufferedIO(sink)
        buf.write('a')
        buf.writeln('b')
        self.assertEqual(sink.text, '')
        self.assertEqual(buf.read_line('? '), 'yes')
        self.assertTrue(sink.text.startswith('ab\n'))
        buf.writeln('dropped')
        buf.discard()
        buf.record('x')
        self.assertEqual(buf.answers, ['yes', 'x'])
        self.assertNotIn('dropped', sink.text)


# ---------------------------------------------------------------------------
# The circuit builder: DEF macros (offsets, parenthesized calls, nested
# modifiers, recursion), named registers, gate argument errors, and gates typed
# at the prompt, including LOCC register lines.
# ---------------------------------------------------------------------------


def built(t):
    qc, _ = t.build_circuit()
    return qc


class TestMacros(unittest.TestCase):

    def test_offsets_parameters_and_modifiers(self):
        t = term(4)
        feed(t, 'DEF BELL = H 0 : CX 0, 1', 'DEF ROT(a, q) = RX a, q : REM turn : BARRIER : RZ a, q',
             'DEF MIXED = CTRL X 0, 1 : INV S 0', '10 BELL @2', '20 ROT(0.5, 1)', '30 MIXED')
        qc = built(t)
        names = [i.operation.name for i in qc.data]
        self.assertEqual(names[:2], ['h', 'cx'])
        self.assertEqual([qc.find_bit(q).index for q in qc.data[1].qubits], [2, 3])
        self.assertIn('barrier', names)
        self.assertIn('rx', names)
        self.assertIn('sdg', [i.operation.name for i in qc.decompose().data] + names)
        self.assertEqual(t._offset_qubits('RX 0.5, 1', 2), 'RX 0.5, 3')
        self.assertEqual(t._offset_qubits('H', 2), 'H')
        self.assertEqual(t._offset_qubits('CX q, 1', 1), 'CX (q) + 1, 2')
        self.assertEqual(t._offset_qubits('CTRL X 0, q + 1', 2), 'CTRL X 2, (q + 1) + 2')
        self.assertEqual(t._offset_qubits('X data[1]', 2), 'X data[1]')
        self.assertEqual(t._offset_qubits('BELL', 2), 'BELL @2')
        self.assertEqual(t._offset_qubits('BELL @1', 2), 'BELL @(1) + 2')

    def test_registers(self):
        t = term(4)
        feed(t, 'REG data 2', 'REG anc 2', '10 X data[1]', '20 CX data[1], anc[0]')
        qc = built(t)
        self.assertEqual([qc.find_bit(q).index for q in qc.data[1].qubits], [1, 2])
        self.assertIn('OUT OF RANGE (size=2)', feed(t, '10 X data[5]', 'RUN'))
        self.assertIn('UNKNOWN REGISTER: nope', feed(t, '10 X nope[0]', 'RUN'))

    def test_build_errors(self):
        cases = {
            'DEF LOOPY = LOOPY': 'RECURSION',
            'DEF BAD = FROB 0': 'UNKNOWN GATE: FROB',
            'DEF SHORT = CX 0': 'CX takes 2 qubits',
            'DEF DUP = CX 1, 1': 'duplicate qubit',
            'DEF CTL = CTRL X 0': 'needs 0 parameter(s), 1 or more controls and 1 target',
            'DEF CTLDUP = CTRL X 1, 1': 'duplicate qubit arguments in CTRL X',
            'DEF WHAT = CTRL FROB 0, 1': 'CTRL FROB: gate not found',
            'DEF FAR = H 7': 'OUT OF RANGE',
            'DEF ODD = H q?': 'CANNOT RESOLVE QUBIT',
        }
        for definition, msg in cases.items():
            with self.subTest(definition=definition):
                t = term()
                name = definition.split()[1]
                out = feed(t, definition, f'10 {name}', 'RUN')
                self.assertIn(msg, out)

    def test_gate_objects(self):
        t = term()
        feed(t, 'UNITARY W = [[0, 1], [1, 0]]')
        self.assertTrue(Operator(t._gate_object('W', [])).equiv(Operator(np.array([[0, 1], [1, 0]]))))
        with self.assertRaises(ValueError):
            t._gate_object('NOSUCH', [])
        with self.assertRaises(ValueError):
            t._apply_gate(built(t), 'NOSUCH', [], [0])


class TestImmediateMode(unittest.TestCase):

    def test_gates_at_the_prompt(self):
        t = term()
        out = feed(t, 'H 0', 'CX 0, 1')
        self.assertIn('|ψ⟩ = +0.707|00⟩ +0.707|01⟩', out)
        self.assertIn('+0.707|11⟩', out)
        self.assertEqual(feed(t, 'PRINT 1').strip(), '1')
        with mock.patch.dict(os.environ, {'QUBASIC_MEMORY_LIMIT': '1MB'}):
            t2 = term(30)
            self.assertIn('so it is not shown', feed(t2, 'H 0'))

    def test_locc_register_lines(self):
        t = term()
        self.assertIn('requires LOCC mode', feed(t, '@A H 0'))
        feed(t, 'LOCC 1 1')
        out = feed(t, '@A X 0 : @B H 0', '@C H 0', '@A')
        self.assertIn('UNKNOWN REGISTER: C', out)
        self.assertIn('BAD @register statement', out)
        sv = t.locc.svs['A']
        self.assertAlmostEqual(abs(complex(np.asarray(sv).reshape(-1)[1])), 1.0)


# ---------------------------------------------------------------------------
# LOCC register programs: measurements, resets, basis measurements and
# syndromes inside a register, CTRL, INV and UNITARY gates on the numpy engine,
# and the errors a register line can raise.
# ---------------------------------------------------------------------------


class TestRegisterStatements(unittest.TestCase):

    def test_measure_reset_and_bases(self):
        t = term(4)
        t.shots = 30
        feed(t, 'LOCC 3 1', '10 @A X 0', '20 @A MEAS 0 -> m', '30 @A RESET 0', '40 @A H 1',
             '50 @A MEASURE_X 1', '60 @A SDG 2', '70 @A H 2', '80 @A MEASURE_Y 2', '90 PRINT m; mx_1; my_2',
             '100 MEASURE')
        out = feed(t, 'RUN')
        self.assertNotIn('?', out)
        self.assertEqual(t.variables['m'], 1)
        self.assertEqual(t.variables['mx_1'], 0)                  # |+> reads + in the X basis
        self.assertIn(t.variables['my_2'], (0, 1))
        a_counts = {}
        for key, c in t.last_counts.items():
            a_counts[key.split('|')[0][-1]] = a_counts.get(key.split('|')[0][-1], 0) + c
        self.assertEqual(set(a_counts), {'0'})                    # qubit 0 was reset

    def test_syndrome(self):
        t = term(4)
        t.shots = 20
        feed(t, 'LOCC 3 1', '10 @A X 0', '20 @A SYNDROME ZZ 0 1 -> s', '30 PRINT "s="; s', '40 MEASURE')
        self.assertIn('s= 1', feed(t, 'RUN'))
        t2 = term(4)
        feed(t2, 'LOCC 2 1', '10 @A SYNDROME ZZ 0 1 -> s', '20 MEASURE')
        self.assertIn('needed as ancilla', feed(t2, 'RUN'))

    def test_modifiers_and_custom_gates(self):
        t = term(4)
        feed(t, 'LOCC 2 2', 'UNITARY FLIP = [[0, 1], [1, 0]]')
        feed(t, '@A FLIP 0', '@A CTRL X 0, 1', '@B H 0', '@B INV H 0', '@B CTRL FLIP 0, 1')
        a = np.asarray(t.locc.svs['A']).reshape(-1)
        self.assertAlmostEqual(abs(a[3]), 1.0)                      # |11>
        b = np.asarray(t.locc.svs['B']).reshape(-1)
        self.assertAlmostEqual(abs(b[0]), 1.0)                      # H then INV H
        out = feed(t, '@A FROB 0', '@A CX 0', '@A H 5')
        self.assertIn('UNKNOWN GATE: FROB', out)
        self.assertIn('CX takes 2 qubits, and this has 1 operand, as in CX 0, 1', out)
        self.assertIn('OUT OF RANGE', out)

    def test_lines_need_a_register(self):
        t = term(4)
        feed(t, 'LOCC 1 1', '10 H 0', '20 MEASURE')
        self.assertIn('a gate names its register, as in @A H 0', feed(t, 'RUN'))


# ---------------------------------------------------------------------------
# The memory map, run statistics and profiling, the configuration commands,
# LOCC sessions and the qudit engine: values read back, state prepared
# through POKE, files written and the errors reported.
# ---------------------------------------------------------------------------


class TestMemoryMap(unittest.TestCase):

    def test_zero_page_and_unmapped_addresses(self):
        t = term(agent=True)
        out = feed(t, 'POKE 5, 42', 'PEEK 5', 'POKE &H9000, 1', 'PEEK &H9000', 'POKE 5', 'PEEK')
        self.assertIn('$0005 = 42.0', out)
        self.assertIn('unmapped', out)
        self.assertIn('?USAGE: POKE', out)
        self.assertIn('?USAGE: PEEK', out)
        self.assertEqual(t._peek(0x9000), 0.0)
        self.assertIn('suspiciously large', feed(t, 'POKE 1, 1E16'))

    def test_qpu_configuration_round_trips(self):
        t = term(agent=True)
        for addr, value in ((0xD001, 300), (0xD002, 2), (0xD006, 77), (0xD008, 0), (0xD009, 1e-10),
                            (0xD00A, 12), (0xD00B, 0.02), (0xD00C, 1), (0xD000, 3)):
            t._poke(addr, value)
            self.assertAlmostEqual(t._peek(addr), value, msg=hex(addr))
        self.assertEqual((t.shots, t.sim_method, t.num_qubits, t.sim_precision), (300, 'stabilizer', 3, 'single'))
        t._poke(0xD003, 0)
        self.assertEqual(t._peek(0xD003), 0.0)
        t._poke(0xD000, 10 ** 6)                                 # clamped to the method's ceiling
        self.assertEqual(t.num_qubits, 4096)
        self.assertIn('?READ-ONLY', feed(t, 'POKE &HD010, 1'))

    def test_screen_mode_address_acts_as_screen(self):
        t = term(agent=True)
        t._poke(0xD007, 13)
        self.assertEqual((t.graphics.canvas.mode, t._peek(0xD007)), (13, 13.0))
        t._poke(0xD007, 0)
        self.assertIsNone(t.graphics.canvas)
        t._poke(0xD007, 3)
        self.assertEqual((t._screen_mode, t._peek(0xD007)), (3, 3.0))

    def test_noise_addresses(self):
        t = term(agent=True)
        self.assertEqual((t._peek(0xD004), t._peek(0xD005)), (0.0, 0.0))
        feed(t, 'NOISE depolarizing 0.02')
        self.assertEqual((t._peek(0xD004), t._peek(0xD005)), (1.0, 0.02))
        feed(t, 'POKE &HD100, 1', 'POKE &HD101, 0.05')
        self.assertEqual((t._peek(0xD100), t._peek(0xD101)), (1.0, 0.05))

    def test_qubit_state_block(self):
        t = term(agent=True)
        self.assertEqual(t._peek(0x0100), 0.0)                    # no state yet
        feed(t, '10 H 0', '20 X 1', 'RUN')
        self.assertAlmostEqual(t._peek(0x0100), 0.5)               # P(1) of qubit 0
        self.assertAlmostEqual(t._peek(0x0101), 1.0)               # Bloch x
        self.assertAlmostEqual(t._peek(0x0103), 0.0)               # Bloch z
        self.assertAlmostEqual(t._peek(0x0108), 1.0)               # P(1) of qubit 1
        self.assertAlmostEqual(t._peek(0x010E), 1.0)               # Re(beta) of qubit 1
        self.assertEqual(t._peek(0x0100 + 8 * 5), 0.0)             # no qubit 5
        self.assertAlmostEqual(t._peek(0xD013), 1.0)
        self.assertAlmostEqual(t._peek(0xD014), 0.0)

    def test_poking_qubit_state_prepares_the_next_run(self):
        t = term(agent=True)
        out = feed(t, 'POKE &H0100, 0.25', 'POKE &H0109, 0', 'POKE &H010A, 1', 'POKE &H010B, 0',
                   'POKE &H0104, 1', 'POKE &H0100 + 8 * 7, 1')
        self.assertIn('POKE q0: P(1)=0.2500', out)
        self.assertIn('NOT WRITABLE', out)
        self.assertIn('OUT OF RANGE', out)
        feed(t, '10 SAVE_EXPECT Z 0 -> z0', '20 SAVE_EXPECT Y 1 -> y1', 'RUN')
        self.assertAlmostEqual(t.variables['z0'], 0.5)             # P(1) = 1/4
        self.assertAlmostEqual(t.variables['y1'], 1.0)             # Bloch vector +y

    def test_sys_usr_and_catalog(self):
        t = term(agent=True)
        out = feed(t, 'DEF FLIP = X 0', 'SYS INSTALL &HF000, FLIP', 'SYS INSTALL &H1000, FLIP',
                   'SYS INSTALL &HF000', 'CATALOG')
        self.assertIn('INSTALLED FLIP AT $F000', out)
        self.assertIn('USER SYS RANGE', out)
        self.assertIn('?USAGE: SYS INSTALL', out)
        self.assertIn('$F000  FLIP', out)
        out = feed(t, 'SYS &HE000', 'SYS &HF000', 'SYS &HE123')
        self.assertIn('?NO ROUTINE AT $E123', out)
        feed(t, 'SYS INSTALL &HF010, MISSING')
        self.assertIn('?UNDEFINED ROUTINE', feed(t, 'SYS &HF010'))
        t2 = term(agent=True)
        feed(t2, 'DEF SAVER = SAVE x.qb', 'SYS INSTALL &HF020, SAVER')
        self.assertEqual(t2._usr_fn(0xF020), 0.0)
        self.assertIn('BLOCKED IN USR: SAVE', t2.io.text)
        self.assertIn(t2._usr_fn(0xE000), (0.0, 3.0))               # BELL reads 00 or 11

    def test_wait_dump_map_monitor(self):
        t = term(agent=True)
        feed(t, 'POKE 3, 6')
        self.assertEqual(feed(t, 'WAIT 3, 2'), '')
        self.assertIn('?WAIT TIMEOUT', feed(t, 'WAIT 3, 1, 1, 0.1'))
        self.assertIn('?USAGE: WAIT', feed(t, 'WAIT 3'))
        out = feed(t, 'DUMP 0 15')
        self.assertIn('$0000: 00 00 00 06', out)
        feed(t, '10 H 0', '20 H 1', 'RUN')
        out = feed(t, 'MAP')
        self.assertIn('q0: P(1)=0.500', out)
        self.assertIn('$D00C precision', out)
        t2 = term(inputs=['3', '7=2', 'oops=', '?', 'Q'], agent=True)
        out = feed(t2, 'MONITOR')
        self.assertIn('$0007 <- 2.0', out)
        self.assertEqual(t2.machine.zero_page[7], 2.0)
        self.assertIn('MONITOR OFF', out)


class TestStatsAndProfile(unittest.TestCase):

    def test_stats_accumulate_and_export(self):
        t = term(agent=True)
        feed(t, '10 H 0', '20 MEASURE')
        out = feed(t, 'STATS', 'STATS 0', 'STATS many', 'STATS CSV')
        self.assertIn('No statistics collected', out)
        self.assertIn('at least 1 run', out)
        self.assertIn('?USAGE: STATS', out)
        out = feed(t, 'STATS 4', 'STATS SHOW')
        self.assertIn('Collected 4 runs', out)
        self.assertIn('Statistics over 4 runs', out)
        cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as d:
            os.chdir(d)
            try:
                out = feed(t, 'STATS CSV', 'STATS CSV stats.csv')
                self.assertIn('?USAGE: STATS CSV', out)
                self.assertIn('STATS EXPORTED', out)
                rows = open('stats.csv').read().splitlines()
                self.assertEqual(rows[0], 'state,mean,stddev,min,max,probability')
                self.assertEqual(len(rows), 3)
            finally:
                os.chdir(cwd)
        self.assertIn('STATS CLEARED', feed(t, 'STATS CLEAR'))

    def test_runs_under_a_seed_are_independent(self):
        """Aer draws shot i of a noisy run from its seed plus i: the trials of
        STATS and the runs of SEEDs side by side spread as independent ones."""
        for method in ('statevector', 'stabilizer'):
            with self.subTest(method=method):
                t = term(shots=400, seed=None)
                feed(t, f'METHOD {method}', 'NOISE depolarizing 0.2', '10 H 0', '20 CX 0, 1', '30 MEASURE')

                def spread(runs):
                    p = np.array([[run.get(k, 0) for k in ('00', '01', '10', '11')] for run in runs]) / 400
                    mean = p.mean(axis=0)
                    return float(np.sum((p - mean) ** 2) / (len(runs) - 1) / np.sum(mean * (1 - mean) / 400))

                feed(t, 'SEED 1', 'STATS 30')
                trials = [dict(run) for run in t.machine.runs]
                self.assertTrue(0.5 < spread(trials) < 1.7, spread(trials))
                feed(t, 'STATS CLEAR', 'STATS 30')
                self.assertEqual(t.machine.runs, trials)
                seeds = []
                for n in range(30):
                    feed(t, f'SEED {n}', 'RUN')
                    seeds.append(dict(t.last_counts))
                self.assertTrue(0.5 < spread(seeds) < 1.7, spread(seeds))

    def test_every_seed_reaches_aer(self):
        t = term(1, shots=10)
        feed(t, '10 H 0', '20 MEASURE')
        for n in (0, 2**32 - 1):
            self.assertNotIn('ERROR', feed(t, f'SEED {n}', 'RUN', 'IQPE 2', 'STATS 2'))
        out = feed(t, 'SEED 3', 'SEED -1', f'SEED {2**32}')
        self.assertEqual(out.count('?'), 2, out)
        self.assertEqual(t._seed, 3)

    def test_profile(self):
        t = term(agent=True)
        feed(t, '10 H 0', '20 CX 0, 1', '30 MEASURE')
        out = feed(t, 'PROFILE ON', 'RUN', 'PROFILE SHOW', 'PROFILE OFF', 'PROFILE')
        self.assertIn('PROFILE ON', out)
        self.assertIn('PROFILE OFF', out)


class TestConfiguration(unittest.TestCase):

    def test_method_names_aliases_and_probe(self):
        t = term(40, agent=True)
        t.sim_method = 'stabilizer'
        out = feed(t, 'METHOD sv')
        self.assertIn('QUBITS clamped to 32', out)
        for alias, name in (('mps', 'matrix_product_state'), ('dm', 'density_matrix'),
                            ('clifford', 'stabilizer'), ('auto', 'automatic')):
            feed(t, f'METHOD {alias}')
            self.assertEqual(t.sim_method, name)
        out = feed(t, 'METHOD stabilzer')
        self.assertIn('did you mean stabilizer', out)
        out = feed(t, 'METHOD')
        self.assertIn('methods: automatic', out)
        self.assertIn('devices: CPU', out)
        out = feed(t, 'METHOD CPU')
        self.assertIn('DEVICE = CPU', out)

    def test_precision_coupling_basis(self):
        t = term(4, agent=True)
        out = feed(t, 'PRECISION', 'PRECISION SINGLE', 'PRECISION HALF')
        self.assertIn('PRECISION = DOUBLE', out)
        self.assertIn('widest statevector run', out)
        self.assertIn('SINGLE or DOUBLE', out)
        for spec, edges in (('linear', 3), ('ring', 4), ('0-1, 1-2', 2)):
            out = feed(t, f'COUPLING {spec}')
            self.assertIn(f'({edges} edge(s))', out)
        self.assertIn('heavyhex', feed(t, 'COUPLING heavyhex'))
        self.assertIn("?bad edge 'x'", feed(t, 'COUPLING x'))
        self.assertIn('all-to-all', feed(t, 'COUPLING OFF', 'COUPLING'))
        out = feed(t, 'BASIS rz, sx, x, cx', 'BASIS', 'BASIS OFF')
        self.assertIn("['rz', 'sx', 'x', 'cx']", out)
        self.assertIn('default (all gates)', out)
        t3 = term(agent=True)
        self.assertIn('(1 edge(s))', feed(t3, 'COUPLING ring'))

    def test_routed_runs_respect_the_coupling_map(self):
        t = term(3, agent=True)
        feed(t, 'COUPLING linear', 'BASIS rz, sx, x, cx', '10 H 0', '20 CX 0, 2', '30 MEASURE', 'RUN')
        ops = set(t._last_transpiled.count_ops()) - {'measure', 'barrier'}
        self.assertLessEqual(ops, {'rz', 'sx', 'x', 'cx'})
        self.assertEqual(set(t.last_counts), {'000', '101'})

    def test_status(self):
        t = term(agent=True)
        feed(t, 'NOISE depolarizing 0.01', 'COUPLING linear', 'BASIS cx, rz, sx', 'SET_STATE |BELL>',
             'DISPLAY STATE', 'TRON', 'SCREEN 13', 'LOCC 1 1', 'UNITARY G = [[0, 1], [1, 0]]')
        out = feed(t, 'STATUS')
        for text in ('noise        on', 'coupling', 'basis gates', 'pending      SET_STATE',
                     'display      statevector', 'graphics     SCREEN 13', 'trace        on', 'LOCC mode',
                     "custom gates ['G']"):
            self.assertIn(text, out)
        d = json.loads(feed(t, 'STATUS JSON'))
        self.assertEqual((d['graphics_screen'], d['screen_mode'], d['locc_registers']), (13, 2, ['A', 'B']))

    def test_seed_and_version(self):
        t = term(agent=True)
        out = feed(t, 'SEED 9', 'SEED OFF', 'VERSION')
        self.assertIn('SEED = 9', out)
        self.assertIn('SEED OFF', out)
        self.assertIn('Qiskit Aer', out)
        self.assertIsNone(t._seed)

    def test_qubits_reports(self):
        t = term(agent=True)
        out = feed(t, 'QUBITS', 'QUBITS 20', 'QUBITS 40')
        self.assertIn('QUBITS = 2', out)
        self.assertIn('Max parallel instances', out)
        self.assertIn('exceeds', out)
        t.sim_method = 'statevector'
        out = feed(t, 'QUBITS 31', 'QUBITS 33')
        self.assertIn('RUN will refuse', out)
        self.assertIn('RANGE: 1-32', out)
        for method in ('stabilizer', 'matrix_product_state'):
            t.sim_method = method
            self.assertIn('ALLOCATED', feed(t, 'QUBITS 50'))


class TestLOCCCommands(unittest.TestCase):

    def test_session_lifecycle(self):
        t = term(agent=True)
        out = feed(t, 'LOCC', 'LOCC STATUS', 'LOCC 2 2', 'LOCC', 'LOCC STATUS', 'LOCC SHOTCAP',
                   'LOCC SHOTCAP 50', 'LOCC SHOTCAP x', 'LOCC SHOTCAP OFF', 'LOCC OFF')
        for text in ('LOCC OFF. Usage', 'NOT IN LOCC MODE', 'LOCC SPLIT: A=2q  B=2q', 'RAM per instance',
                     'LOCC SHOTCAP = auto', 'LOCC SHOTCAP = 50', '?USAGE: LOCC SHOTCAP', 'SHOTCAP OFF',
                     'back to normal Aer mode'):
            self.assertIn(text, out)
        self.assertFalse(t.locc_mode)

    def test_teleportation_with_send(self):
        t = term(agent=True)
        t.shots = 200
        feed(t, 'LOCC JOINT 2 1', '10 @A RY 1.2, 0', '20 SHARE A 1, B 0', '30 @A CX 0, 1', '40 @A H 0',
             '50 SEND A 0 -> m0', '60 SEND A 1 -> m1', '70 IF m1 THEN @B X 0', '80 IF m0 THEN @B Z 0',
             '90 MEASURE')
        out = feed(t, 'RUN', 'LOCCINFO')
        self.assertNotIn('?', out)
        self.assertIn('Joint', out)
        ones = sum(c for k, c in t.last_counts.items() if k.split('|')[-1] == '1') / t.shots
        self.assertAlmostEqual(ones, math.sin(0.6) ** 2, delta=0.12)

    def test_errors(self):
        t = term(agent=True)
        out = feed(t, 'LOCC 2', 'LOCC 2 banana', 'SEND A 0 -> m', 'SHARE A 0, B 0')
        for text in ('?USAGE: LOCC', 'sizes must be integers', '?SEND requires LOCC mode',
                     '?SHARE requires LOCC mode'):
            self.assertIn(text, out)
        feed(t, 'LOCC 1 1')
        self.assertIn('?SHARE requires LOCC JOINT mode', feed(t, 'SHARE A 0, B 0'))


class TestQudits(unittest.TestCase):

    def test_gates_and_measurement(self):
        t = term(1)
        out = feed(t, 'QUDIT', 'QSTATE', 'QMEASURE', 'QUDIT 1', 'QUDIT 40', 'QUDIT 3 20')
        for text in ('?USAGE: QUDIT', '?NO QUDIT STATE', 'dimension must be 2-36', 'too large'):
            self.assertIn(text, out)
        feed(t, 'QUDIT 3 2', 'QF 0', 'QSUM 0 1')
        np.testing.assert_allclose(np.abs(t.qudit.sv[[0, 4, 8]]) ** 2, [1 / 3] * 3, atol=1e-12)
        out = feed(t, 'QSTATE', 'QMEASURE 300', 'QUDIT')
        self.assertIn('|11>', out)
        self.assertIn('QMEASURE (300 shots, base-3)', out)
        self.assertIn('QUDIT: 2 qudits of dimension 3', out)
        feed(t, 'QUDIT 5 1', 'QX 0 2', 'QZ 0')
        self.assertAlmostEqual(complex(t.qudit.sv[2]), np.exp(2j * math.pi * 2 / 5))
        out = feed(t, 'QX 3', 'QZ', 'QF 9', 'QSUM 0')
        for text in ('?QX ERROR', '?QZ ERROR', '?QF ERROR', '?QSUM ERROR'):
            self.assertIn(text, out)
        t2 = term(1)
        self.assertIn('no qudit register', feed(t2, 'QX 0'))


if __name__ == '__main__':
    unittest.main()
