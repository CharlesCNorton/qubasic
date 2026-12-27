"""What a session keeps, and what a program's answers mean: files that are not
programs, UNDO, interrupts, MEASURE where it is written, STOP and CONT, the
order of measured qubits, and names that are no function."""

import os
import unittest
from unittest import mock

import numpy as np
import pytest
from conftest import InTempDir, ScriptIO, feed, term

from qubasic_core.engine import StdIOPort
from qubasic_core.terminal import QubasicTerminal


def shares(t):
    total = sum(t.last_counts.values())
    return {key: n / total for key, n in t.last_counts.items()}


class TestFilesThatAreNotSafeToLoad(InTempDir):

    def write(self, name, text):
        with open(name, 'w', encoding='utf-8') as f:
            f.write(text)

    def test_text_that_is_not_a_program_leaves_the_current_one(self):
        self.write('notes.txt', 'Buy milk\nCall the bank\n')
        for command in ('LOAD notes.txt', 'MERGE "notes.txt"', 'INCLUDE notes.txt', 'RUN "notes.txt"'):
            with self.subTest(command=command):
                t = term()
                out = feed(t, '10 H 0', command)
                self.assertIn('is not a program: line 1 is', out)
                self.assertEqual(t.program, {10: 'H 0'})

    def test_a_loaded_file_runs_no_commands(self):
        command = 'SHELL "echo ran > proof.txt"'
        bodies = [command, 'DIM a(3) : ' + command, 'x = 1 : ' + command, 'LET x = 1 : ' + command,
                  'QUBITS 2 : ' + command, 'TYPE P\n  x AS INTEGER : ' + command + '\nEND TYPE',
                  'DEF BEGIN\n' + command, 'DEF BEGIN K\nH 0\nEND\n' + command, '\ufeffCONST k = 2 : ' + command]
        self.write('mine.qb', '10 X 0\n')
        for body in bodies:
            self.write('f.qb', body + '\nSAVE mine.qb\n10 H 0\n')
            for load in ('LOAD f.qb', 'MERGE "f.qb"', 'INCLUDE f.qb', 'IMPORT "f.qb"'):
                with self.subTest(body=body, load=load):
                    feed(term(), load)
                    self.assertFalse(os.path.exists('proof.txt'))
                    with open('mine.qb') as f:
                        self.assertEqual(f.read(), '10 X 0\n')

    def test_what_a_saved_session_holds_comes_back(self):
        t = term(3)
        feed(t, '10 FLIP', '20 MEASURE', 'DEF FLIP = X 0', 'LET a = 2', 'REG data 2', 'SAVE it')
        t2 = term(1)
        out = feed(t2, 'LOAD it')
        self.assertNotIn('left out', out)
        self.assertEqual((t2.num_qubits, t2.variables['a']), (3, 2))
        self.assertIn('FLIP', t2.subroutines)

    def test_saving_over_another_program_says_so(self):
        feed(term(), '10 X 0', 'SAVE one')
        self.assertIn('replacing', feed(term(), '10 H 0', 'SAVE one'))
        t = term()
        feed(t, 'LOAD one', '20 H 0')
        self.assertNotIn('replacing', feed(t, 'SAVE one'))


class TestUndoAndInterrupts(InTempDir):

    def test_undo_brings_back_what_a_command_took_away(self):
        with open('other.qb', 'w') as f:
            f.write('10 Z 0\n')
        for command in ('NEW', 'DELETE 10-20', 'RENUM 100', 'LOAD other.qb'):
            with self.subTest(command=command):
                t = term()
                for line in ('10 H 0', '20 CX 0, 1', command):
                    t.process(line)
                self.assertNotEqual(t.program, {10: 'H 0', 20: 'CX 0, 1'})
                t.process('UNDO')
                self.assertEqual(t.program, {10: 'H 0', 20: 'CX 0, 1'})

    def test_an_interrupt_at_input_stops_the_program(self):
        class Interrupted(ScriptIO):
            def read_line(self, prompt):
                raise KeyboardInterrupt
        for line in ('10 INPUT "N"; n', '10 LINE INPUT a$'):
            with self.subTest(line=line):
                t = QubasicTerminal()
                t.io = Interrupted()
                t.process(line)
                t.process('20 PRINT "went on"')
                t.process('RUN')
                self.assertIn('?INTERRUPTED', t.io.text)
                self.assertNotIn('went on', t.io.text)

    def test_an_interrupt_a_console_reports_as_the_end_of_input(self):
        with mock.patch('builtins.input', side_effect=EOFError), mock.patch('qubasic_core.engine.sys') as system, \
                mock.patch('qubasic_core.engine.time.sleep', side_effect=KeyboardInterrupt) as wait:
            system.platform, system.stdin.isatty.return_value = 'win32', True
            with pytest.raises(KeyboardInterrupt):
                StdIOPort().read_line('] ')
            wait.assert_called_once()
            system.platform = 'linux'
            with pytest.raises(EOFError):
                StdIOPort().read_line('] ')


@pytest.mark.parametrize('live', [False, True], ids=['compiled', 'live'])
class TestMeasureWhereItIsWritten:

    def run(self, live, *lines, qubits=2, shots=4000):
        t = term(qubits, shots=shots)
        with mock.patch.object(QubasicTerminal, '_needs_live', lambda s, l: True) if live else mock.MagicMock():
            out = feed(t, *lines, 'RUN')
        assert ('method=live' in out) == live, out
        return t

    @pytest.mark.parametrize('noise', [[], ['METHOD density_matrix'], ['BASIS rz, sx, x, cx']])
    def test_it_ends_interference(self, live, noise):
        t = self.run(live, *([] if live else noise), '10 H 0', '20 MEASURE 0', '30 H 0', '40 MEASURE 0', qubits=1)
        assert abs(shares(t)['0'] - 0.5) < 0.05

    def test_the_histogram_holds_the_value_at_the_last_measure(self, live):
        assert set(self.run(live, '10 X 0', '20 MEASURE 0', '30 X 0').last_counts) == {'1'}
        assert set(self.run(live, '10 X 0', '20 MEASURE', '30 X 0', '40 X 1').last_counts) == {'01'}
        assert set(self.run(live, '10 X 0', '20 MEASURE 0', '30 X 0', '40 MEASURE 0').last_counts) == {'0'}
        assert set(self.run(live, '10 X 0', '20 MEASURE 0', '30 RESET 0', '40 MEASURE 1').last_counts) == {'01'}

    def test_half_a_bell_pair_stays_correlated(self, live):
        t = self.run(live, '10 H 0', '20 CX 0, 1', '30 MEASURE 0', '40 H 0', '50 MEASURE 1')
        assert set(t.last_counts) == {'00', '11'}

    def test_beside_a_measurement_bit(self, live):
        t = self.run(live, '10 H 0', '20 MEASURE 0', '30 H 0', '40 MEAS 0 -> a', '50 MEASURE 1, 0')
        assert set(t.last_counts) == {'00', '01'}
        assert abs(shares(t)['00'] - 0.5) < 0.05

    def test_in_a_loop(self, live):
        t = self.run(live, '10 FOR i = 1 TO 5', '20 RY PI / 4, 0', '30 MEASURE 0', '40 NEXT i', qubits=1)
        # Each pass keeps cos(PI/4) of <Z>.
        assert abs(shares(t)['0'] - (1 + np.cos(np.pi / 4) ** 5) / 2) < 0.04


class TestMeasureElsewhere(unittest.TestCase):

    def test_registers_and_logical_qubits_measure_at_the_end(self):
        out = feed(term(), 'LOCC 1 1', '10 @A X 0', '20 MEASURE', '30 @A X 0', 'RUN')
        self.assertIn('MEASURE comes after the last gate', out)
        out = feed(term(), 'LQUBITS 1 CODE STEANE PHYS 0.001', '10 X 0', '20 MEASURE 0', '30 X 0', 'RUN')
        self.assertIn('no gate after a MEASURE', out)

    def test_methods_that_work_out_a_matrix(self):
        for method in ('unitary', 'superop'):
            with self.subTest(method=method):
                out = feed(term(1), 'METHOD ' + method, '10 H 0', '20 MEASURE 0', '30 H 0', '40 MEASURE', 'RUN')
                self.assertIn('this one measures earlier', out)
                self.assertNotIn('?', feed(term(1), 'METHOD ' + method, '10 H 0', '20 MEASURE', 'RUN'))

    def test_export_keeps_the_measurement_and_leaves_out_what_only_a_simulator_reads(self):
        out = feed(term(1), '10 H 0', '20 MEASURE 0', '30 H 0', '40 SAVE_EXPECT Z 0 -> z', '50 MEASURE 0', 'RUN', 'EXPORT')
        qasm = out[out.index('OPENQASM'):]
        self.assertEqual((qasm.count('measure q[0]'), qasm.count('h q[0]')), (2, 2))
        self.assertNotIn('save', qasm)

    def test_the_tableau_measures_there_too(self):
        t = term(40, shots=200)
        feed(t, '10 X 0', '20 MEASURE 0', '30 X 0', '40 MEAS 0 -> a', '50 WHILE a = 1', '60 X 0', '70 MEAS 0 -> a',
             '80 WEND', '90 MEASURE 1', 'RUN')
        self.assertEqual(t.last_counts, {'01': 200})


class TestStopAndCont(unittest.TestCase):

    def outputs(self, *lines, answers=()):
        t = term(1, inputs=answers)
        return feed(t, *lines), t

    def test_cont_goes_on_rather_than_starting_again(self):
        out, _ = self.outputs('10 PRINT "one"', '20 STOP', '30 PRINT "two"', 'RUN', 'CONT')
        self.assertEqual((out.count('one'), out.count('two')), (1, 1))
        out, _ = self.outputs('10 FOR i = 1 TO 3', '20 PRINT "pass"; i', '30 STOP', '40 NEXT i', '50 PRINT "end"',
                              'RUN', 'CONT', 'CONT', 'CONT', 'CONT')
        self.assertEqual([out.count(f'pass {i}') for i in (1, 2, 3)], [1, 1, 1])
        self.assertEqual((out.count('end'), out.count('?CANNOT CONTINUE')), (1, 1))

    def test_a_variable_changed_at_the_stop_is_used(self):
        out, _ = self.outputs('10 x = 1', '20 STOP', '30 PRINT "x is"; x', 'RUN', 'x = 5', 'CONT')
        self.assertIn('x is 5', out)

    def test_input_is_not_asked_for_again(self):
        out, _ = self.outputs('10 INPUT n', '20 STOP', '30 PRINT "twice"; n * 2', 'RUN', 'CONT', answers=['21'])
        self.assertIn('twice 42', out)

    def test_a_changed_program_does_not_go_on(self):
        out, _ = self.outputs('10 STOP', 'RUN', '20 PRINT 2', 'CONT')
        self.assertIn('the program has changed since it stopped', out)

    def test_gates_and_measurements_before_the_stop_count(self):
        t = term(2)
        feed(t, '10 X 0', '20 MEASURE 0', '30 STOP', '40 X 1', '50 MEASURE 1', 'RUN', 'CONT')
        self.assertEqual(set(t.last_counts), {'11'})

    def test_a_breakpoint_is_gone_past_once(self):
        out, _ = self.outputs('10 PRINT "a"', '20 PRINT "b"', '30 PRINT "c"', 'BREAK 20', 'RUN', 'CONT', 'RUN')
        self.assertEqual([out.count(x) for x in ('BREAKPOINT AT', 'a\n', 'b\n', 'c\n')], [2, 2, 1, 1])

    def test_shot_by_shot_and_inside_a_procedure(self):
        out, t = self.outputs('10 X 0', '20 MEAS 0 -> a', '30 PRINT "a is"; a', '40 STOP', '50 PRINT "then"; a + 1',
                              '60 MEASURE', 'RUN', 'CONT')
        self.assertEqual((out.count('a is 1'), out.count('then 2')), (1, 1))
        self.assertEqual(sum(t.last_counts.values()), t.shots)
        out, _ = self.outputs('10 PRINT "main"', '20 CALL f(3)', '30 PRINT "done"', '40 END', '50 SUB f (n)',
                              '60 PRINT "n"; n', '70 STOP', '80 PRINT "after"', '90 END SUB', 'RUN', 'CONT')
        self.assertEqual([out.count(x) for x in ('main', 'n 3', 'after', 'done')], [1, 1, 1, 1])


class TestAnswersThatMeanWhatTheySay(unittest.TestCase):

    def test_a_name_that_is_no_function(self):
        for line, said in (('b = MEASURE(0)', 'MEAS q -> b measures qubit q'), ('y = SQT(16)', 'did you mean SQRT?'),
                           ('PRINT frobnicate(2)', 'NOT A FUNCTION: frobnicate')):
            with self.subTest(line=line):
                self.assertIn(said, feed(term(), '10 ' + line, 'RUN'))
        out = feed(term(), '10 a(3) = 5: PRINT a(3); a(2)', '20 MEAS 0 -> b(1)', '30 PRINT b(0)', 'RUN')
        self.assertNotIn('?', out)

    def test_phase_flip_and_phase_damping(self):
        # Between the two H gates the channel acts twice: a flip of probability p leaves a 1 with
        # probability 2p(1 - p), a damping of strength g with g / 2.
        for noise, ones in (('phase_flip 1', 0.0), ('phase_flip 0.25', 0.375), ('phase_damping 0.75', 0.375)):
            for engine in ('compiled', 'live', 'LOCC'):
                with self.subTest(noise=noise, engine=engine):
                    t = term(1, shots=6000 if engine != 'LOCC' else 1500)
                    at = '@A ' if engine == 'LOCC' else ''
                    setup = ['LOCC 1 1'] if at else []
                    live = mock.patch.object(QubasicTerminal, '_needs_live', lambda s, l: True)
                    with live if engine == 'live' else mock.MagicMock():
                        # SEND makes a LOCC run draw the noise anew for each shot.
                        feed(t, *setup, 'NOISE ' + noise, f'10 {at}H 0', f'20 {at}ID 0', f'30 {at}H 0',
                             *(['35 SEND A 0 -> a'] if at else []), '40 MEASURE', 'RUN')
                    total = sum(t.last_counts.values())
                    got = sum(n for key, n in t.last_counts.items() if '1' in key) / total
                    self.assertAlmostEqual(got, ones, delta=0.05)

    def test_the_heading_names_the_qubits_measured(self):
        t = term(3)
        out = feed(t, '10 X 2', '20 MEASURE 2, 0', 'RUN', 'HIST')
        self.assertEqual(set(t.last_counts), {'01'})
        self.assertEqual(out.count('bit order  q0 q2'), 2)
        self.assertIn('bit order  q2 q1 q0', feed(t, '20 MEASURE', 'RUN'))
        self.assertNotIn('q0 q2', feed(t, '20 MEASURE 2, 0', 'RUN', 'GROVER 101', 'HIST').split('GROVER')[-1][-400:])

    def test_swapping_variables_that_number_qubits(self):
        t = term(4)
        lines = ('10 X 0', '20 i = 0: j = 3', '30 SWAP i, j', '40 MEASURE', 'RUN')
        self.assertIn('the gate on the qubits they number is SWAP (i), (j)', feed(t, *lines))
        self.assertEqual(set(t.last_counts), {'0001'})
        self.assertNotIn('exchanged the variables', feed(t, '30 SWAP (i), (j)', 'RUN'))
        self.assertEqual(set(t.last_counts), {'1000'})

    def test_set_state(self):
        t = term(2)
        feed(t, '10 SET_STATE |10>', '20 MEASURE', 'RUN')
        self.assertEqual(set(t.last_counts), {'10'})
        for state, said in (('|foo>', 'no state is called |foo>'), ('|101>', 'names 3 qubit(s) and there are 2'),
                            ('[1,', 'MATRIX SYNTAX ERROR')):
            with self.subTest(state=state):
                out = feed(term(2), f'10 SET_STATE {state}', '20 PRINT "went on"', 'RUN')
                self.assertIn(said, out)
                self.assertNotIn('went on', out)

    def test_demos_show_what_they_say(self):
        t = term(seed=1)
        self.assertIn("Alice's state has 25%", feed(t, 'DEMO TELEPORT'))
        self.assertAlmostEqual(shares(t)['1'], 0.25, delta=0.06)
        for gates, bits in (([], '11'), (['110'], '01'), (['100'], '10'), (['100', '110'], '00')):
            with self.subTest(bits=bits):
                t = term()
                feed(t, 'DEMO SUPERDENSE', *gates, 'RUN')
                self.assertEqual(set(t.last_counts), {bits})


class TestGatesAtThePrompt(unittest.TestCase):

    def test_they_build_on_each_other(self):
        t = term(2)
        feed(t, 'H 0', 'CX 0, 1')
        np.testing.assert_allclose(np.abs(t.last_sv) ** 2, [0.5, 0, 0, 0.5], atol=1e-9)
        self.assertIn('+1.000|00', feed(t, 'CX 0, 1', 'H 0'))
        self.assertEqual(t.last_circuit.size(), 4)
        for again in ('QUBITS 2', 'NEW'):
            feed(t, 'X 0', again)
            self.assertIn('+1.000|10', feed(t, 'X 1'))
        self.assertIn('+1.000|01', feed(t, '10 X 1', 'RUN', 'X 0'))

    def test_a_measured_bit_is_known_to_what_follows(self):
        for seed in range(4):
            t = term(1, seed=seed)
            out = feed(t, 'H 0 : MEAS 0 -> b : PRINT "b is"; b', 'MEAS 0 -> c', 'IF b THEN X 0', 'MEAS 0 -> d')
            self.assertIn(f"b is {t.variables['b']:g}", out)
            self.assertEqual((t.variables['c'], t.variables['d']), (t.variables['b'], 0))

    def test_measure_shows_a_histogram_and_leaves_the_state(self):
        t = term(3, shots=500)
        self.assertIn('?NOTHING TO MEASURE YET', feed(t, 'MEASURE'))
        out = feed(t, 'X 2', 'MEASURE 2, 0', 'HIST')
        self.assertEqual(t.last_counts, {'01': 500})
        self.assertEqual(out.count('bit order  q0 q2'), 2)
        self.assertIn('+1.000|101', feed(t, 'X 0'))

    def test_set_state_and_states_too_large_or_mixed(self):
        self.assertIn('+1.000|11', feed(term(2), 'SET_STATE |10>', 'CX 1, 0'))
        self.assertIn('so it is not shown', feed(term(40), 'H 0'))
        t = term(1, shots=4000)
        out = feed(t, 'CHANNEL FLIP = [[0.8660254, 0], [0, 0.8660254]] ; [[0, 0.5], [0.5, 0]]', 'APPLYCHANNEL FLIP 0',
                   'X 0', 'MEASURE')
        self.assertEqual(out.count('the state is mixed'), 2)
        self.assertAlmostEqual(shares(t)['1'], 0.75, delta=0.04)

    def test_a_line_that_fails_leaves_the_state(self):
        self.assertIn('+1.000|11', feed(term(2), 'X 0', 'H 5', 'X 1'))

    def test_the_same_gates_in_a_program_make_the_same_state(self):
        rng = np.random.default_rng(3)
        for _ in range(6):
            gates = [f'{rng.choice(["H", "T", "SX", "Y"])} {rng.integers(3)}' if rng.random() < 0.6 else
                     'CRY 0.7, {}, {}'.format(*rng.permutation(3)[:2]) for _ in range(12)]
            typed, stored = term(3), term(3)
            feed(typed, *gates)
            feed(stored, *(f'{10 * k + 10} {gate}' for k, gate in enumerate(gates)), 'RUN')
            self.assertAlmostEqual(abs(np.vdot(typed.last_sv, stored.last_sv)), 1, places=9)

    def test_a_jump_belongs_to_a_program(self):
        self.assertIn('GOTO works inside a program', feed(term(), '10 PRINT 1', 'GOTO 10'))


class TestSayingWhatIsShown(unittest.TestCase):

    def test_results_of_an_older_program_say_so(self):
        t = term(1)
        feed(t, '10 X 0', '20 MEASURE', 'RUN')
        said = 'the program has changed since'
        for command in ('STATE', 'PROBS', 'BLOCH', 'HIST', 'CIRCUIT'):
            with self.subTest(command=command):
                self.assertNotIn(said, feed(t, command))
        feed(t, '10 H 0')
        for command in ('STATE', 'PROBS', 'BLOCH', 'HIST', 'CIRCUIT'):
            with self.subTest(command=command, edited=True):
                self.assertIn(said, feed(t, command))

    def test_a_run_shot_by_shot(self):
        t = term(1)
        feed(t, '10 H 0', '20 MEAS 0 -> a', '30 WHILE a = 1', '40 X 0', '50 MEAS 0 -> a', '60 WEND', '70 MEASURE', 'RUN')
        self.assertIn("this is one shot's", feed(t, 'STATE'))
        self.assertIn('each shot chose its own gates', feed(t, 'CIRCUIT'))

    def test_a_state_that_is_one_shots(self):
        said = "this is one shot's"
        t = term(2)
        feed(t, '10 H 0', '20 MEAS 0 -> a', '30 IF a THEN X 1', '40 MEASURE', 'RUN')
        for command in ('STATE', 'PROBS', 'BLOCH 0', 'EXPECT Z 0', 'ENTROPY 0', 'FIDELITY |BELL>', 'STATE'):
            with self.subTest(command=command):
                self.assertEqual(feed(t, command).count(said), 1)
        self.assertNotIn(said, feed(t, 'HIST', 'H 0', 'STATE'))
        self.assertNotIn(said, feed(term(2), '10 H 0', '20 CX 0, 1', '30 MEASURE', 'RUN', 'STATE'))

    def test_noise_alone_reports(self):
        t = term(1)
        self.assertIn('NOISE OFF', feed(t, 'NOISE'))
        self.assertIn('NOISE depolarizing 0.1 ', feed(t, 'NOISE depolarizing 0.1', 'NOISE'))
        self.assertIsNotNone(t.noise.model)

    def test_list_takes_lines(self):
        t = term(1)
        feed(t, '10 H 0', '20 X 0', '30 Z 0')
        for arg, lines in (('20', [20]), ('20-', [20, 30]), ('-20', [10, 20]), ('15-25', [20]), ('', [10, 20, 30])):
            with self.subTest(arg=arg):
                self.assertEqual([int(line.split()[0]) for line in feed(t, 'LIST ' + arg).splitlines()], lines)
        self.assertIn('?NO LINES IN 99', feed(t, 'LIST 99'))
        self.assertIn('?USAGE: LIST', feed(t, 'LIST foo'))

    def test_mistakes_say_what_to_write(self):
        for line, said in (('10 HH 0', 'did you mean H?'), ('10 PRNT "x"', 'did you mean PRINT?'),
                           ('10 H 0, 1', 'for several qubits, H 0 : H 1'), ('10 CX 0', 'CX takes 2 qubits'),
                           ('10 RY 0, PI/3', 'an angle comes before the qubits'), ('10 RY 0', 'as in RY PI/2, 0'),
                           ('10 MEASURE 0 -> b', 'MEAS 0 -> b puts one into a variable')):
            with self.subTest(line=line):
                self.assertIn(said, feed(term(), line, 'RUN'))
        for line, said in (('SHOTS 0', 'a whole number from 1 up'), ('QPE H', 'no Hamiltonian is called H'),
                           ('GROVER', 'GROVER 101 searches'), ('HH 0', 'Did you mean: H or')):
            with self.subTest(line=line):
                self.assertIn(said, feed(term(), line))
        self.assertIn('LOCC OFF leaves the mode', feed(term(), 'LOCC 1 1', '10 H 0', 'RUN'))

    def test_help(self):
        out = feed(term(), 'HELP')
        self.assertLess(len(out.splitlines()), 25)
        self.assertIn('DEMO TELEPORT', feed(term(), 'HELP teleportation'))
        self.assertIn('H  ', feed(term(), 'HELP superposition'))
        self.assertIn("No help entry for 'QWERTZ'", feed(term(), 'HELP qwertz'))
        self.assertTrue(all(len(line) < 100 for line in feed(term(), 'HELP ALL').splitlines()))

    def test_explain(self):
        out = feed(term(), '10 MEASURE 0', '20 MEAS 1 -> b', '30 IF b THEN X 0', '40 PRINT "a: b"', 'EXPLAIN')
        for said in ('measure qubit 0 into the histogram', 'measure qubit 1 into the variable b', 'when b: flip qubit 0'):
            self.assertIn(said, out)
