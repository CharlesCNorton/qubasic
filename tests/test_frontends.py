"""Front ends and presentation: the CLI, web REPL and Jupyter kernel, the
REPL loop, displays, export, analysis and benchmarking commands."""

import io
import json
import math
import os
import re
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np
from conftest import InTempDir, feed, term
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

from qubasic_core import cli, simulator
from qubasic_core.api import CaptureIO
from qubasic_core.noise import measured_qubits

# ---------------------------------------------------------------------------
# Benchmarking commands, the web REPL server, and the CLI entry point.
# ---------------------------------------------------------------------------


class TestBenchmarks(unittest.TestCase):

    def test_xeb_is_near_one_without_noise(self):
        t = term(seed=3, shots=200)
        t.cmd_xeb('2 3 3')
        self.assertIn('XEB', t.io.text.upper())
        self.assertNotIn('?', t.io.text.split('\n')[0])

    def test_qvolume_passes_noiseless(self):
        t = term(seed=3, shots=200)
        t.cmd_qvolume('2 4')
        self.assertIn('PASS', t.io.text.upper())

    def test_rbint_reports_fidelity(self):
        t = term(1, seed=3, shots=100)
        t.cmd_rbint('H 4')
        self.assertIn('fidelity', t.io.text.lower())

    def test_mirror_returns_to_zero(self):
        t = term(seed=3, shots=100)
        t.cmd_mirror('2 2')
        self.assertIn('1.000', t.io.text)

    def test_gst_identity_channel(self):
        t = term(1, seed=3, shots=400)
        t.process('10 H 0', track_undo=False)
        t.process('20 H 0', track_undo=False)
        t.cmd_gst('')
        self.assertIn('TRANSFER MATRIX', t.io.text.upper())

    def test_concurrence_and_negativity_of_a_bell_pair(self):
        t = term(seed=3, shots=200)
        for line in ('10 H 0', '20 CX 0, 1'):
            t.process(line, track_undo=False)
        t.cmd_run()
        t.cmd_concurrence('0 1')
        t.cmd_negativity('0')
        self.assertIn('1.0000', t.io.text)


class TestCommandSurface(unittest.TestCase):
    """Smoke coverage for codes, devices, qudits, bosonic modes and the memory map."""

    def test_bb_code_and_bp_decoder(self):
        t = term(seed=3, shots=200)
        t.cmd_qec('BB 6 6')
        t.cmd_logical_error_rate('BB 0.02 200')
        self.assertIn('[[72,12,6]]', t.io.text.replace(' ', ''))
        self.assertIn('BP', t.io.text.upper())

    def test_resources_and_device_models(self):
        t = term(seed=3, shots=200)
        t.cmd_resources('1e-12 0.001')
        self.assertIn('_FT_DISTANCE', t.variables)
        t.cmd_device('heavyhex 7')
        self.assertIsNotNone(t._coupling_map)
        t.cmd_device('')
        t.cmd_device('OFF')
        self.assertIsNone(t._coupling_map)
        t.cmd_device('torus 4')
        self.assertIn('unknown topology', t.io.text)

    def test_qudit_fourier_and_shift(self):
        t = term(seed=3, shots=200)
        t.cmd_qudit('3 2')
        t.cmd_qx('0 1')
        t.cmd_qsum('0 1')
        t.cmd_qstate('')
        self.assertIn('|11>', t.io.text)
        t.cmd_qf('0')
        t.cmd_qmeasure('300')
        self.assertNotIn('ERROR', t.io.text)

    def test_bosonic_modes(self):
        """Displacement, squeezing and a beamsplitter give each mode the mean
        photon number the formulas give; CAT replaces a free mode and refuses
        one entangled with the others."""
        t = term(seed=3, shots=200)

        def nbar(term_, mode):
            return float(np.sum(np.arange(term_.bosons.cutoff) * term_._mode_rdm_diag(mode)))

        t.cmd_bosonic('2 12')
        t.cmd_displace('0 1.0')                      # <n> = |alpha|^2
        t.cmd_squeeze('1 0.3')                       # <n> = sinh(r)^2
        n0, n1 = 1.0, np.sinh(0.3) ** 2
        self.assertAlmostEqual(nbar(t, 0), n0, places=4)
        self.assertAlmostEqual(nbar(t, 1), n1, places=4)
        t.cmd_bs('0 1 0.5')                          # mixes by cos^2 and sin^2 of theta
        c, s = np.cos(0.5) ** 2, np.sin(0.5) ** 2
        self.assertAlmostEqual(nbar(t, 0), c * n0 + s * n1, places=3)
        self.assertAlmostEqual(nbar(t, 1), s * n0 + c * n1, places=3)
        t.cmd_cat('0 1.0')
        self.assertIn('?CAT ERROR: mode 0 is entangled with the other modes', t.io.text)
        t.cmd_bstate('')
        self.assertIn('Mode 0: <n> = 0.7915', t.io.text)
        t2 = term(seed=3)
        t2.cmd_bosonic('2 12')
        t2.cmd_displace('1 0.5')
        t2.cmd_cat('0 1.0')                          # even cat: <n> = |alpha|^2 tanh |alpha|^2
        self.assertAlmostEqual(nbar(t2, 0), np.tanh(1.0), places=3)
        self.assertAlmostEqual(nbar(t2, 1), 0.25, places=3)

    def test_loccinfo_after_send(self):
        t = term(seed=3, shots=200)
        t.cmd_locc('JOINT 1 1')
        for line in ('10 SHARE A 0, B 0', '20 SEND A 0 -> c', '30 IF c THEN @B X 0',
                     '40 MEASURE'):
            t.process(line, track_undo=False)
        t.cmd_run()
        t.cmd_loccinfo()
        self.assertIn('SEND', t.io.text.upper())

    def test_memory_map_views(self):
        t = term(seed=3, shots=200)
        t.process('10 H 0', track_undo=False)
        t.cmd_run()
        t.cmd_map()
        t.cmd_dump('')
        self.assertIn('$D00C', t.io.text.upper())


class _Conn:
    """An in-memory connection: the request bytes in, the response bytes out."""

    def __init__(self, data):
        self._in = io.BytesIO(data)
        self.out = io.BytesIO()

    def makefile(self, mode, *args, **kwargs):
        return self._in if 'r' in mode else self.out

    def sendall(self, data):
        self.out.write(data)


class TestWebServer(unittest.TestCase):
    """The request handler, driven through in-memory connections."""

    def setUp(self):
        from qubasic_core.cli import make_server
        self.httpd, self.token = make_server(0, '127.0.0.1')

    def tearDown(self):
        self.httpd.server_close()

    def _request(self, raw):
        conn = _Conn(raw)
        self.httpd.RequestHandlerClass(conn, ('127.0.0.1', 0), self.httpd)
        head, _, body = conn.out.getvalue().partition(b'\r\n\r\n')
        return int(head.split()[1]), body

    def _get(self, token):
        return self._request(f'GET /?t={token} HTTP/1.0\r\n\r\n'.encode())

    def _post(self, line, token=None):
        body = json.dumps({'line': line}).encode()
        raw = (f'POST /run?t={token or self.token} HTTP/1.0\r\n'
               f'Content-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n'
               ).encode() + body
        return self._request(raw)

    def test_page_needs_the_token(self):
        code, body = self._get(self.token)
        self.assertEqual(code, 200)
        self.assertIn(b'QUBASIC', body)
        self.assertEqual(self._get('wrong')[0], 403)

    def test_lines_build_and_run_a_program(self):
        for line in ('QUBITS 1', '10 X 0', '20 MEASURE'):
            self._post(line)
        code, body = self._post('RUN')
        self.assertEqual(code, 200)
        self.assertIn('RAN 2 lines', json.loads(body)['output'])

    def test_bad_token_and_oversized_body_are_refused(self):
        self.assertEqual(self._post('PRINT 1', token='nope')[0], 403)
        raw = (f'POST /run?t={self.token} HTTP/1.0\r\nContent-Length: 999999\r\n\r\n').encode()
        self.assertEqual(self._request(raw)[0], 413)


class TestCli(unittest.TestCase):

    def _main(self, *args):
        from qubasic_core import cli
        old_argv, old_out = sys.argv, sys.stdout
        sys.argv = ['qubasic', *args]
        sys.stdout = buf = io.StringIO()
        try:
            try:
                cli.main()
            except SystemExit:
                pass
        finally:
            sys.argv, sys.stdout = old_argv, old_out
        return buf.getvalue()

    def test_spec_lists_live_semantics(self):
        spec = json.loads(self._main('--spec'))
        names = {s['name'] for s in spec['statements']}
        self.assertIn('MEAS', names)
        self.assertIn('SELECT', names)

    def test_json_script(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, 'bell.qb')
            with open(path, 'w', encoding='utf-8') as f:
                f.write('QUBITS 2\n10 H 0\n20 CX 0, 1\n30 MEASURE\n')
            out = self._main('--json', '--seed', '7', path)
        data = json.loads(out[out.index('{'):])
        self.assertEqual(set(data['counts']), {'00', '11'})

    def test_version_and_help(self):
        from qubasic_core import __version__
        self.assertIn(__version__, self._main('--version'))
        self.assertIn('--json', self._main('--help'))


# ---------------------------------------------------------------------------
# The Jupyter kernel and kernelspec installer, run against stand-ins for
# ipykernel and jupyter_client so they are exercised without the extra.
# ---------------------------------------------------------------------------

class _FakeKernel:
    """The parts of ipykernel's Kernel that QubasicKernel uses."""

    def __init__(self, **kwargs):
        self.sent = []
        self.iopub_socket = object()
        self.execution_count = 1
        self.asked = []

    def send_response(self, socket, kind, content):
        self.sent.append((kind, content))

    def raw_input(self, prompt):
        self.asked.append(prompt)
        return '42'


def _fake_modules(installed):
    kernelbase = types.ModuleType('ipykernel.kernelbase')
    kernelbase.Kernel = _FakeKernel
    kernelapp = types.ModuleType('ipykernel.kernelapp')
    launched = []

    class IPKernelApp:
        @staticmethod
        def launch_instance(kernel_class):
            launched.append(kernel_class)

    kernelapp.IPKernelApp = IPKernelApp
    kernelspec = types.ModuleType('jupyter_client.kernelspec')

    class KernelSpecManager:
        def install_kernel_spec(self, source, name, user):
            with open(os.path.join(source, 'kernel.json'), encoding='utf-8') as f:
                installed.append((name, user, json.load(f)))
            return f'/kernels/{name}'

    kernelspec.KernelSpecManager = KernelSpecManager
    modules = {
        'ipykernel': types.ModuleType('ipykernel'),
        'ipykernel.kernelbase': kernelbase,
        'ipykernel.kernelapp': kernelapp,
        'jupyter_client': types.ModuleType('jupyter_client'),
        'jupyter_client.kernelspec': kernelspec,
    }
    return modules, launched


class TestJupyterKernel(unittest.TestCase):

    def setUp(self):
        self.installed = []
        modules, self.launched = _fake_modules(self.installed)
        for name, module in modules.items():
            self.addCleanup(self._restore, name, sys.modules.get(name))
            sys.modules[name] = module
        from qubasic_core import jupyter_kernel
        self.jk = jupyter_kernel

    @staticmethod
    def _restore(name, previous):
        if previous is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = previous

    def test_cells_share_one_session(self):
        kernel = self.jk._make_kernel_class()()
        reply = kernel.do_execute('QUBITS 2\nSEED 4\n10 H 0\n20 CX 0, 1\n30 MEASURE', silent=False)
        self.assertEqual(reply['status'], 'ok')
        reply = kernel.do_execute('RUN', silent=False)
        self.assertEqual(reply['status'], 'ok')
        text = kernel.sent[-1][1]['text']
        self.assertIn('|00', text)
        self.assertEqual(set(kernel.term.last_counts), {'00', '11'})
        sent = len(kernel.sent)
        kernel.do_execute('PRINT 6 * 7', silent=True)
        self.assertEqual(len(kernel.sent), sent)

    def test_input_goes_through_the_notebook(self):
        kernel = self.jk._make_kernel_class()()
        kernel.do_execute('10 INPUT "n"; n\n20 PRINT n * 2\nRUN', silent=False, allow_stdin=True)
        self.assertEqual(kernel.asked, ['n? '])
        self.assertIn('84', kernel.sent[-1][1]['text'])

    def test_a_failing_cell_reports_an_error(self):
        kernel = self.jk._make_kernel_class()()
        with mock.patch.object(kernel.term, 'process', side_effect=RuntimeError('boom')):
            reply = kernel.do_execute('PRINT 1', silent=False)
        self.assertEqual(reply['status'], 'error')
        self.assertIn('?ERROR: boom', kernel.sent[-1][1]['text'])

    def test_install_and_launch(self):
        self.assertEqual(self.jk.install_kernelspec(), '/kernels/qubasic')
        name, user, spec = self.installed[0]
        self.assertEqual((name, user, spec['display_name'], spec['language']),
                         ('qubasic', True, 'QUBASIC', 'qubasic'))
        self.assertIn('qubasic_core.jupyter_kernel', spec['argv'])
        self.jk.main()
        self.assertEqual(self.launched[0].implementation, 'qubasic')


# ---------------------------------------------------------------------------
# The REPL loop and tab completion, command-line flags, the plain and rich
# histograms and statevector tables, the Bloch sphere labels, and the assist
# commands (THEME, EXPLAIN, UNDO, DIFF, COMPARE, QUIZ, CLIP).
# ---------------------------------------------------------------------------


def main(*args):
    old_argv, old_out = sys.argv, sys.stdout
    sys.argv = ['qubasic', *args]
    sys.stdout = buf = io.StringIO()
    code = 0
    try:
        cli.main()
    except SystemExit as e:
        code = e.code or 0
    finally:
        sys.argv, sys.stdout = old_argv, old_out
    return code, buf.getvalue()


class TestRepl(unittest.TestCase):

    def test_loop_runs_lines_until_end_of_input(self):
        t = term(inputs=['QUBITS 1', '10 X 0', '20 MEASURE', '', 'RUN'])
        with mock.patch.object(t, '_setup_readline'):
            t.repl()
        self.assertIn('Tip:', t.io.text)
        self.assertIn("|1", t.io.text)
        self.assertTrue(t.io.text.rstrip().endswith('BYE'))

    def test_interrupt_returns_to_the_prompt(self):
        class Io(CaptureIO):
            calls = 0

            def read_line(self, prompt):
                Io.calls += 1
                if Io.calls == 1:
                    raise KeyboardInterrupt
                return super().read_line(prompt)

        t = term()
        t.io = Io(['PRINT 7'])
        with mock.patch.object(t, '_setup_readline'):
            t.repl()
        self.assertIn(' 7 ', t.io.text)
        self.assertEqual(t._status_prompt(), '2q ] ')
        feed(t, 'LOCC 1 1', 'NOISE depolarizing 0.1')
        self.assertEqual(t._status_prompt(), '2q LOCC noisy ] ')

    def test_completions(self):
        t = term()
        feed(t, 'DEF BELLPAIR = H 0 : CX 0, 1', 'LET bvalue = 3', 'REG BREG 1')
        self.assertIn('PRINT', t._completions('PR'))
        self.assertIn('PRECISION', t._completions('pre'))
        self.assertIn('BELLPAIR', t._completions('BELL'))
        self.assertIn('bvalue', t._completions('BV'))
        self.assertIn('breg', t._completions('BR'))
        cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as d:
            os.chdir(d)
            try:
                open('alpha.qb', 'w').close()
                open('alpha.bas', 'w').close()
                self.assertEqual(t._completions('al', 'LOAD al'), ['alpha.qb'])
                self.assertEqual(t._completions('', 'SAVE '), ['alpha.qb'])
                self.assertEqual(t._completions('alpha.bas', 'LOAD alpha.bas'), ['alpha.bas'])
            finally:
                os.chdir(cwd)

    def test_readline_setup(self):
        fake = types.ModuleType('readline')
        fake.bound = []
        fake.set_completer = lambda f: setattr(fake, 'completer', f)
        fake.parse_and_bind = fake.bound.append
        fake.set_completer_delims = lambda d: setattr(fake, 'delims', d)
        fake.get_line_buffer = lambda: 'QU'
        t = term()
        with mock.patch.dict(sys.modules, {'readline': fake}):
            t._setup_readline()
        self.assertEqual(fake.completer('QU', 0), 'QUBITS ')
        self.assertIsNone(fake.completer('QU', 99))
        self.assertEqual(fake.delims, ' \t\n')
        self.assertIn('tab: complete', fake.bound)
        self.assertIn('"\\eOP": "DEMO BELL\\n"', fake.bound)


class TestCommandLine(unittest.TestCase):

    def test_version_and_help(self):
        code, out = main('--version')
        self.assertEqual(code, 0)
        self.assertTrue(out.startswith('QUBASIC '))
        code, out = main('--help')
        self.assertIn('--install-kernel', out)

    def test_scripts(self):
        with tempfile.TemporaryDirectory() as d:
            ok = os.path.join(d, 'ok.qb')
            with open(ok, 'w') as f:
                f.write('QUBITS 1\n10 X 0\n20 MEASURE\n')
            code, out = main('--quiet', '--seed', '1', ok)
            self.assertEqual(code, 0)
            self.assertNotIn('QUBASIC', out.split('\n')[0])
            self.assertIn('|1', out)
            code, out = main('--json', os.path.join(d, 'missing.qb'))
            self.assertEqual((code, json.loads(out)['error'][:14]), (1, 'FILE NOT FOUND'))
            code, out = main(os.path.join(d, 'missing.qb'))
            self.assertIn('?FILE NOT FOUND', out)
            with mock.patch.object(cli, 'run_script', side_effect=RuntimeError('broken')):
                code, out = main('--json', ok)
                self.assertEqual((code, json.loads(out)), (1, {'error': 'broken'}))
                code, out = main('--quiet', ok)
                self.assertIn('?ERROR: broken', out)
            bas = os.path.join(d, 'p.bas')
            with open(bas, 'w') as f:
                f.write('PRINT "from bas"\n')
            code, out = main('--quiet', bas)
            self.assertIn('from bas', out)

    def test_install_kernel(self):
        with mock.patch('qubasic_core.jupyter_kernel.install_kernelspec', return_value='/k/qubasic'):
            code, out = main('--install-kernel')
        self.assertEqual(code, 0)
        self.assertIn('/k/qubasic', out)
        with mock.patch('qubasic_core.jupyter_kernel.install_kernelspec', side_effect=ImportError):
            code, out = main('--install-kernel')
        self.assertEqual(code, 1)
        self.assertIn('pip install qubasic[jupyter]', out)

    def test_spec(self):
        code, out = main('--spec')
        spec = json.loads(out)
        self.assertEqual(code, 0)
        self.assertTrue(any(f['name'] == 'LEN' for f in spec['functions']))
        self.assertIn('PI', spec['constants'])


class TestHistogramsAndTables(unittest.TestCase):

    def _wide_run(self, n=6):
        t = term(n)
        t.shots = 4000
        feed(t, f'10 FOR q = 0 TO {n - 1}: H q: NEXT q', '20 MEASURE', 'RUN')
        return t

    def test_rich_tables_truncate(self):
        t = self._wide_run()
        self.assertIn('Showing top', t.io.text)
        self.assertIn('(remaining)', t.io.text)
        t7 = term(7)
        out = feed(t7, '10 FOR q = 0 TO 6: H q: NEXT q', 'RUN', 'STATE')
        self.assertIn('+64 more', out)                      # 128 amplitudes, 64 shown

    def test_plain_output(self):
        t = term()
        with mock.patch.object(simulator, '_RICH', False):
            out = feed(t, '10 H 0', '20 MEASURE', 'RUN')
            self.assertIn('%)', out)
            out = feed(t, '20', 'RUN', 'STATE')
            self.assertIn('Statevector (2 qubits)', out)
            t6 = self._wide_run()
            self.assertIn('Showing top', t6.io.text)
            t._theme = {'reset': '<r>', 'bar_hi': '<h>', 'bar_mid': '<m>', 'bar_lo': '<l>'}
            with mock.patch.object(sys.stdout, 'isatty', return_value=True):
                t.print_histogram({'00': 60, '01': 25, '11': 15})
            self.assertIn('<h>', t.io.text)
            self.assertIn('<m>', t.io.text)

    def test_bloch_labels(self):
        cases = (('H 0: S 0', '|+i⟩'), ('H 0: SDG 0', '|-i⟩'), ('H 0', '|+⟩'), ('X 0: H 0', '|-⟩'),
                 ('X 0', '|1⟩ (south pole)'), ('RY 1, 0', 'θ=1.00'))
        for prog, label in cases:
            t = term(1)
            out = feed(t, f'10 {prog}', 'RUN', 'BLOCH 0')
            self.assertIn(label, out, prog)
        t = term()
        out = feed(t, '10 H 0', '20 CX 0, 1', 'RUN', 'BLOCH 0')
        self.assertIn('maximally mixed', out)
        self.assertIn('(0.000, 0.000, 0.000)', out)

    def test_step_shows_compact_states(self):
        t = term(4, inputs=['A0'])
        feed(t, '10 FOR q = 0 TO 3: H q: NEXT q', '20 S 0')
        out = feed(t, 'STEP')
        self.assertIn('...', out)
        self.assertIn('j)|', out)


class TestAssist(unittest.TestCase):

    def test_theme_explain_list(self):
        t = term()
        out = feed(t, 'THEME', 'THEME neon', 'THEME retro')
        self.assertIn('Current theme: default', out)
        self.assertIn('?Unknown theme: neon', out)
        self.assertIn('THEME = retro', out)
        self.assertIn('EMPTY PROGRAM', feed(t, 'EXPLAIN'))
        feed(t, '10 REM setup', '20 H 0 : CX 0, 1', '30 RX PI/4, 1', '40 FOR i = 1 TO 2', '50 NEXT i',
             '60 PRINT "x"', '70 FOO')
        out = feed(t, 'EXPLAIN')
        for text in ('(comment)', 'put qubit 0 in superposition; CNOT: flip 1 if 0=|1>',
                     'rotate 1 around X by PI/4', 'begin loop', 'output text or value', 'FOO'):
            self.assertIn(text, out)
        t2 = term()
        feed(t2, 'LOCC 1 1', '10 @A H 0', '20 SEND A 0 -> m', 'LOCC JOINT 1 1', '30 SHARE A 0, B 0')
        out = feed(t2, 'EXPLAIN')
        self.assertIn('in register A: put qubit 0 in superposition', out)
        self.assertIn('send the bit', out)
        self.assertIn('entangle a qubit of each register', out)
        self.assertIn('EMPTY PROGRAM', feed(term(), 'LIST'))
        t._theme = {'comment': '<c>', 'gate': '<g>', 'flow': '<f>', 'string': '<s>', 'reset': '</>'}
        t.cmd_list_colored()
        self.assertIn('<g>H</>', t.io.text)
        self.assertIn('<f>FOR</>', t.io.text)
        self.assertIn('<s>"x"</>', t.io.text)
        self.assertIn('<c>REM setup</>', t.io.text)

    def test_undo_diff_compare(self):
        t = term()
        t.process('10 H 0')
        t.process('20 X 1')
        t.process('20 Y 1')
        out = feed(t, 'UNDO')
        self.assertIn('Undo will revert 20: Y 1 -> X 1', out)
        t.process('30 Z 0')
        self.assertIn('Undo will remove: [30]', feed(t, 'UNDO'))
        t.process('20')
        self.assertIn('Undo will restore: [20]', feed(t, 'UNDO'))
        t.editor.undo.clear()
        self.assertIn('?NOTHING TO UNDO', feed(t, 'UNDO'))
        out = feed(t, 'DIFF', 'DIFF 3')
        self.assertIn('?USAGE: DIFF', out)
        self.assertIn('?BANK 3 is empty', out)
        t.editor.slots[3] = {10: 'H 0'}
        self.assertIn('+20 X 1', feed(t, 'DIFF 3'))
        t.editor.slots[4] = dict(t.program)
        self.assertIn('No differences with bank 4', feed(t, 'DIFF 4'))
        feed(t, '30 MEASURE')
        out = feed(t, 'COMPARE statevector stabilizer', 'COMPARE statevector')
        self.assertIn('stabilizer', out)
        self.assertIn('?USAGE: COMPARE', out)

    def test_quiz_and_clip(self):
        t = term(inputs=['Z'])
        out = feed(t, 'QUIZ')
        self.assertIn('Wrong -- the answer is', out)
        with mock.patch('random.choice', side_effect=lambda seq: seq[0]), \
                mock.patch('random.shuffle'):                   # options stay in order: A is right
            self.assertIn('Correct!', feed(term(inputs=['A']), 'QUIZ'))
            self.assertNotIn('Correct', feed(term(inputs=[]), 'QUIZ'))
        t2 = term()
        self.assertIn('?NO RESULTS TO COPY', feed(t2, 'CLIP'))
        feed(t2, '10 H 0', '20 MEASURE', 'RUN')
        with mock.patch('subprocess.run', side_effect=OSError('no clipboard')):
            out = feed(t2, 'CLIP')
        self.assertIn('?Clipboard not available', out)
        with mock.patch('subprocess.run') as run:
            out = feed(t2, 'CLIP')
        self.assertIn('COPIED 2 lines', out)
        run.assert_called_once()
        t3 = term(1)
        feed(t3, '10 H 0', 'RUN')
        with mock.patch('subprocess.run', side_effect=OSError):
            out = feed(t3, 'CLIP')
        self.assertIn('+0.7071+0.0000j', out)


# ---------------------------------------------------------------------------
# State display, export and quantum-ML commands: the outputs they produce,
# the files they write and the errors they report.
# ---------------------------------------------------------------------------


class TestStateDisplay(unittest.TestCase):

    def test_commands_before_a_run(self):
        t = term(agent=True)
        out = feed(t, 'STATE', 'HIST', 'PROBS', 'BLOCH', 'CIRCUIT', 'DECOMPOSE')
        for msg in ('?NO STATE', '?NO RESULTS', '?NO CIRCUIT'):
            self.assertIn(msg, out)

    def test_state_probs_bloch_circuit_decompose(self):
        t = term(agent=True)
        feed(t, '10 H 0', '20 CX 0, 1', 'RUN')
        out = feed(t, 'STATE', 'PROBS', 'BLOCH', 'BLOCH 1', 'CIRCUIT', 'DECOMPOSE')
        self.assertIn('0.7071', out)
        self.assertIn('50.0', out)
        self.assertIn('cx', out)
        self.assertIn('Circuit: 2 qubits', out)

    def test_print_forms(self):
        t = term(3, agent=True)
        feed(t, '10 H 0', '20 CX 0, 1', '30 S 1', '40 PRINT STATE', '50 PRINT QUBIT(2)',
             '60 PRINT ENTANGLEMENT(0, 1)', '70 X 2', '80 Z 2', '90 PRINT STATE')
        out = feed(t, 'RUN')
        self.assertIn('+0.7071|000⟩', out)
        self.assertIn('0.707j)|011⟩', out)
        self.assertIn('q2: P(1)=0.0000 Bloch=(0.000,0.000,1.000)', out)
        self.assertIn('E(q0,q1) = 1.000000 ebits (concurrence 1.000000)', out)
        self.assertIn('-0.7071|100⟩', out)

    def test_print_errors(self):
        for stmt, msg in (('PRINT QUBIT(5)', 'OUT OF RANGE'), ('PRINT ENTANGLEMENT(0, 0)', 'two different'),
                          ('PRINT ENTANGLEMENT(0)', 'takes two qubits')):
            t = term(agent=True)
            out = feed(t, '10 H 0', f'20 {stmt}', 'RUN')
            self.assertIn(msg, out)

    def test_dirac_notation_truncates_after_sixteen_terms(self):
        t = term(5, agent=True)
        feed(t, '10 FOR q = 0 TO 4: H q: NEXT q', '20 PRINT STATE')
        out = feed(t, 'RUN')
        self.assertIn('...', out)
        self.assertEqual(out.count('⟩'), 16)

    def test_basis_and_phase_states(self):
        t = term(1, agent=True)
        self.assertEqual(t._format_dirac(np.array([0, 1]), 1), '|1⟩')
        self.assertEqual(t._format_dirac(np.array([0, -1]), 1), '-|1⟩')
        self.assertEqual(t._format_dirac(np.array([0, 0]), 1), '|0⟩')
        self.assertEqual(t._format_dirac(np.array([1, 0, 0, 0]), 2, segments=[1, 1]), '|0|0⟩')

    def test_live_run_prints_the_shot_state(self):
        t = term(1, agent=True)
        t.shots = 4
        feed(t, '10 H 0', '20 MEAS 0 -> m', '30 PRINT m; STATE')
        out = feed(t, 'RUN')
        self.assertTrue('|0⟩' in out or '|1⟩' in out)

    def test_locc_registers(self):
        t = term(agent=True)
        feed(t, 'LOCC 1 1', '10 @A X 0', '20 PRINT @A', '30 PRINT @B', '40 PRINT STATE')
        out = feed(t, 'RUN')
        self.assertIn('|1⟩', out)
        self.assertIn('SPLIT registers have no joint state', out)
        out = feed(t, 'STATE A', 'BLOCH A 0')
        self.assertIn('Register A', out)
        t2 = term(agent=True)
        feed(t2, 'LOCC JOINT 1 1', '10 @A X 0', '20 PRINT @A', '30 PRINT STATE')
        out = feed(t2, 'RUN')
        self.assertIn('|1|0⟩', out)              # register A first


class TestExport(InTempDir):

    def test_export_and_loadqasm_round_trip(self):
        t = term(agent=True)
        feed(t, '10 H 0', '20 CX 0, 1', '30 RZ 0.25, 1', '40 BARRIER', '50 RESET 0', '60 MEASURE', 'RUN')
        out = feed(t, 'EXPORT')
        self.assertIn('OPENQASM 2.0', out)
        out = feed(t, 'EXPORT bell.qasm', 'EXPORT bell.qasm')
        self.assertIn('EXPORTED to', out)
        self.assertIn('overwriting', out)
        t2 = term(agent=True)
        out = feed(t2, 'LOADQASM bell')
        self.assertIn('2 qubits', out)
        self.assertEqual([t2.program[k] for k in sorted(t2.program)],
                         ['H 0', 'CX 0, 1', 'RZ 0.25, 1', 'BARRIER', 'RESET 0', 'MEASURE'])

    def imported(self, qc):
        """The state a program made from a circuit runs to, against the circuit's own."""
        from qiskit.quantum_info import Statevector
        t = term(qc.num_qubits, agent=True)
        lines, _, custom = t._circuit_to_qb(qc)
        t._custom_gates.update(custom)
        out = feed(t, *(f'{10 * k + 10} {ln}' for k, ln in enumerate(lines)), 'RUN')
        self.assertNotIn('?', out)
        self.assertAlmostEqual(abs(np.vdot(t.last_sv, Statevector(qc).data)), 1, places=7)
        return lines, custom

    def test_loadqasm_writes_out_gates_it_has_no_name_for(self):
        from qiskit.circuit.library import UnitaryGate, XXPlusYYGate
        from qiskit.quantum_info import random_unitary
        qc = QuantumCircuit(3)
        qc.h(range(3))
        qc.append(XXPlusYYGate(0.3, 0.2), [0, 2])
        qc.mcp(0.4, [0, 1], 2)
        self.assertEqual(self.imported(qc)[1], {})
        qc.append(UnitaryGate(random_unitary(4, seed=1)), [2, 1])
        lines, custom = self.imported(qc)
        self.assertEqual(lines[-1], 'G0 2, 1')
        self.assertEqual(custom['G0'].shape, (4, 4))
        known = QuantumCircuit(2)
        known.rzx(0.3, 0, 1)
        self.assertEqual(self.imported(known), (['RZX 0.3, 0, 1'], {}))

    def test_exported_gates_load_again(self):
        for gates in (['U 0.1, 0.2, 0.3, 0'], ['SXDG 0', 'RZX 0.3, 0, 1'], ['CTRL SX 0, 1'], ['ISWAP 0, 1', 'DCX 1, 2'],
                      ['MCX 0, 1, 2', 'MCP 0.3, 0, 1, 2'], ['DIFFUSE 0-2'], ['QFT 0-2', 'QADDC 3, 0-2'],
                      ['UNITARY MYG = [[0.6, 0.8], [-0.8, 0.6]]', 'MYG 1', 'ECR 1, 2']):
            t, back = term(3, agent=True), term(agent=True)
            lines = [f'{10 * k + 40} {ln}' for k, ln in enumerate(gates)]
            feed(t, '10 RY 0.4, 0', '20 RY 1.1, 1', '30 RY 2, 2', *lines, 'RUN', 'EXPORT g.qasm', 'EXPORT g.qasm')
            out = feed(back, 'LOADQASM g.qasm', 'RUN')
            self.assertNotIn('?', out, gates)
            self.assertAlmostEqual(abs(np.vdot(t.last_sv, back.last_sv)), 1, places=6, msg=str(gates))

    def loaded(self, body):
        with open('m.qasm', 'w') as f:
            f.write('OPENQASM 2.0;\ninclude "qelib1.inc";\n' + body)
        t = term(agent=True)
        out = feed(t, 'SEED 1', 'LOADQASM m.qasm', 'RUN')
        self.assertNotIn('?', out)
        return list(t.program.values()), set(t.last_counts or {})

    def test_loadqasm_keeps_what_is_measured_and_when(self):
        self.assertEqual(self.loaded('qreg q[3];\ncreg c[2];\nx q[2];\nmeasure q[2]->c[0];\nmeasure q[0]->c[1];\n'),
                         (['X 2', 'MEASURE 2, 0'], {'01'}))
        lines, counts = self.loaded(
            'qreg q[3];\ncreg a[1];\ncreg b[1];\ncreg r[1];\nx q[0];\nh q[1];\ncx q[1],q[2];\ncx q[0],q[1];\nh q[0];\n'
            'measure q[0]->a[0];\nmeasure q[1]->b[0];\nif(b==1) x q[2];\nif(a==1) z q[2];\nmeasure q[2]->r[0];\n')
        self.assertEqual(lines[5:], ['MEAS 0 -> c0', 'MEAS 1 -> c1', 'IF c1 = 1 THEN X 2', 'IF c0 = 1 THEN Z 2', 'MEASURE 2'])
        self.assertEqual(counts, {'1'})
        lines, counts = self.loaded('qreg q[2];\ncreg c[2];\ncreg d[1];\nx q[0];\nmeasure q[0]->c[0];\n'
                                    'if(c==1) x q[1];\nif(c==2) x q[0];\nmeasure q[1]->d[0];\n')
        self.assertIn('IF c0 = 1 AND c1 = 0 THEN X 1', lines)
        self.assertEqual(counts, {'1'})

    def test_loadqasm_refuses_what_it_cannot_say(self):
        from qiskit.circuit.classical import expr
        qc = QuantumCircuit(1, 1)
        qc.measure(0, 0)
        with qc.if_test(expr.logic_not(qc.clbits[0])):
            qc.x(0)
        with self.assertRaisesRegex(ValueError, 'no QUBASIC form'):
            term(agent=True)._circuit_to_qb(qc)

    def test_loadqasm_errors(self):
        t = term(agent=True)
        with open('bad.qasm', 'w') as f:
            f.write('not qasm at all')
        out = feed(t, 'LOADQASM', 'LOADQASM missing.qasm', 'LOADQASM bad.qasm', 'LOADQASM /abs/path.qasm')
        self.assertIn('?USAGE: LOADQASM', out)
        self.assertIn('?FILE NOT FOUND', out)
        self.assertIn('could not parse', out)

    def test_export_needs_a_run(self):
        self.assertIn('?NO CIRCUIT', feed(term(agent=True), 'EXPORT'))
        self.assertIn('?NO RESULTS', feed(term(agent=True), 'CSV'))

    def test_csv_to_screen_and_file(self):
        t = term(agent=True)
        feed(t, '10 H 0', '20 CX 0, 1', '30 MEASURE', 'RUN')
        out = feed(t, 'CSV')
        self.assertIn('state,count,probability', out)
        out = feed(t, 'CSV results.csv', 'CSV results.csv')
        self.assertIn('EXPORTED 2 states', out)
        self.assertIn('overwriting', out)
        text = open('results.csv').read()
        self.assertIn('state,amplitude_re,amplitude_im,probability', text)
        t2 = term(5, agent=True)
        feed(t2, '10 FOR q = 0 TO 4: H q: NEXT q', 'RUN')
        out = feed(t2, 'CSV')
        self.assertIn('more)', out)

    def test_amplitude_rows_keep_the_most_probable(self):
        t = term(3, agent=True)
        t.MAX_EXPORT_AMPLITUDES = 2
        sv = np.array([0.1, 0.9, 0.3, 0, 0, 0.2, 0, 0.2], dtype=complex)
        rows = t._amplitude_rows(sv / np.linalg.norm(sv))
        self.assertTrue(rows[0].startswith('# 5 non-zero amplitudes'))
        self.assertEqual([r.split(',')[0] for r in rows[1:]], ['001', '010'])

    def test_savepng(self):
        t = term(agent=True)
        out = feed(t, 'SAVEPNG')
        self.assertIn('?USAGE: SAVEPNG', out)
        out = feed(t, 'SAVEPNG pic screen', 'SAVEPNG pic hist', 'SAVEPNG pic bloch', 'SAVEPNG pic circuit',
                   'SAVEPNG pic sideways')
        self.assertIn('?NO GRAPHICS SCREEN', out)
        feed(t, '10 H 0', '20 MEASURE', 'RUN')
        try:
            import matplotlib  # noqa: F401
        except ImportError:
            self.assertIn('requires matplotlib', feed(t, 'SAVEPNG hist.png hist'))
            return
        out = feed(t, 'SAVEPNG hist.png hist', 'SAVEPNG bloch.png bloch', 'SAVEPNG pic sideways')
        self.assertIn('SAVED hist image', out)
        self.assertIn('SAVED bloch image', out)
        self.assertIn('must be screen, hist, bloch or circuit', out)
        self.assertTrue(os.path.getsize('hist.png') > 0)
        feed(t, 'SCREEN 13', '5 PSET (1, 1), 4', 'RUN')
        self.assertIn('SAVED screen image', feed(t, 'SAVEPNG frame'))
        with open('frame.png', 'rb') as f:
            self.assertEqual(f.read(8), b'\x89PNG\r\n\x1a\n')


class TestQML(unittest.TestCase):

    def test_feature_map_matches_qiskit(self):
        t = term(3, agent=True)
        x = [0.3, 1.1, 2.0]
        qc = QuantumCircuit(3)
        t._emit_feature_map(qc, x)
        try:
            from qiskit.circuit.library import zz_feature_map
            ref = zz_feature_map(3, reps=2, entanglement='linear')
        except ImportError:
            from qiskit.circuit.library import ZZFeatureMap
            ref = ZZFeatureMap(3, reps=2, entanglement='linear')
        ref = ref.assign_parameters(x)
        self.assertAlmostEqual(abs(np.vdot(Statevector(qc).data, Statevector(ref).data)), 1.0, places=9)

    def test_featuremap_statement(self):
        t = term(agent=True)
        feed(t, '10 FEATUREMAP 0.5, 1.5', '20 SAVE_PROBS 0, 1 -> p', 'RUN')
        self.assertAlmostEqual(sum(t.arrays['p']), 1.0)
        out = feed(t, '10 FEATUREMAP 0.5', 'RUN')
        self.assertIn('needs 2 values', out)

    def test_qkernel(self):
        t = term(agent=True)
        feed(t, 'QKERNEL 0.5 0.3 ; 0.5 0.3')
        self.assertAlmostEqual(t.variables['_QKERNEL'], 1.0)
        feed(t, 'QKERNEL 0.5 0.3 ; 0.4 0.9')
        self.assertLess(t.variables['_QKERNEL'], 1.0)
        out = feed(t, 'QKERNEL 0.5 0.3', 'QKERNEL 0.5 ; 0.1 0.2')
        self.assertIn('?USAGE: QKERNEL', out)
        self.assertIn('?QKERNEL ERROR', out)


# ---------------------------------------------------------------------------
# Analysis commands against exact values: expectation values, entropies,
# density matrices, consistency checks, fidelities and state and process
# tomography.
# ---------------------------------------------------------------------------


def bell():
    t = term()
    feed(t, '10 H 0', '20 CX 0, 1', 'RUN')
    return t


class TestExpectAndEntropy(unittest.TestCase):

    def test_expect(self):
        t = bell()
        out = feed(t, 'EXPECT ZZ 0 1', 'EXPECT XX 0 1', 'EXPECT YY', 'EXPECT Z 1')
        self.assertIn('<ZZ> on qubits [0, 1] = 1.000000', out)
        self.assertIn('<XX> on qubits [0, 1] = 1.000000', out)
        self.assertIn('<YY> on qubits [0, 1] = -1.000000', out)
        self.assertIn('<Z> on qubits [1] = 0.000000', out)
        out = feed(t, 'EXPECT', 'EXPECT Q 0', 'EXPECT ZZ 0', 'EXPECT Z 5')
        for msg in ('?USAGE: EXPECT', 'must be over I, X, Y, Z', 'needs 2 qubit(s), got 1', 'out of range'):
            self.assertIn(msg, out)
        self.assertIn('?NO STATE', feed(term(), 'EXPECT Z 0'))

    def test_entropy(self):
        t = bell()
        out = feed(t, 'ENTROPY', 'ENTROPY 0 1', 'ENTROPY 4')
        self.assertIn('S(A) = 1.000000 bits', out)
        self.assertIn('Maximally entangled', out)
        self.assertIn('S(A) = 0.000000 bits', out)
        self.assertIn('separable', out)
        self.assertIn('?ENTROPY ERROR', out)
        self.assertIn('?NO STATE', feed(term(), 'ENTROPY'))

    def test_split_registers(self):
        t = term()
        feed(t, 'LOCC 1 1', '10 @A H 0', 'RUN')
        out = feed(t, 'EXPECT A X 0', 'ENTROPY A 0', 'DENSITY A', 'EXPECT Z 0', 'ENTROPY', 'DENSITY')
        self.assertIn('<X> on qubits [0] = 1.000000', out)
        self.assertIn('S(A) = 0.000000', out)
        self.assertIn('0.500    0.500', out)
        self.assertIn('?SPLIT mode: prefix a register, e.g. EXPECT A Z 0', out)
        self.assertIn('?SPLIT mode: prefix a register, e.g. ENTROPY A 0', out)
        self.assertIn('?SPLIT mode: prefix a register, e.g. DENSITY A', out)


class TestDensity(unittest.TestCase):

    def test_pure_mixed_and_large(self):
        t = term(1)
        feed(t, '10 H 0', '20 S 0', 'RUN')
        out = feed(t, 'DENSITY')
        self.assertIn('+0.00-0.50j', out)
        self.assertIn('Purity: 1.000000', out)
        t2 = term(1)
        feed(t2, 'SET_DENSITY [[0.75, 0], [0, 0.25]]', '10 BARRIER', 'RUN')
        out = feed(t2, 'DENSITY')
        self.assertIn('0.750', out)
        self.assertIn('Purity: 0.625000', out)
        t3 = term(5)
        feed(t3, '10 H 0', 'RUN')
        self.assertIn('32x32 (too large to display)', feed(t3, 'DENSITY'))
        self.assertIn('?NO STATE', feed(term(), 'DENSITY'))


class TestConsistencyAndFidelity(unittest.TestCase):

    def test_consistency(self):
        t = term()
        t.shots = 2000
        feed(t, '10 H 0', '20 CX 0, 1', '30 MEASURE', 'RUN')
        out = feed(t, 'CONSISTENCY')
        self.assertIn('ALL CONSISTENT', out)
        self.assertIn('Histogram ~ state', out)
        feed(t, '30 MEASURE 0', 'RUN')
        self.assertIn('partial MEASURE subset', feed(t, 'CONSISTENCY'))
        feed(t, '30 MEASURE', 'NOISE depolarizing 0.05', 'RUN')
        out = feed(t, 'CONSISTENCY')                    # the mixed state, against the noisy histogram
        self.assertIn('ALL CONSISTENT', out)
        self.assertIn('Tr(rho) == 1', out)
        self.assertRegex(out, r'Histogram ~ state\s+PASS')
        feed(t, 'NOISE readout 0.05', 'RUN')
        self.assertIn('the readout error is not in the state', feed(t, 'CONSISTENCY'))
        ok, detail = t._histogram_agrees(np.array([1, 0, 0, 0]), {'00': 10, '11': 1}, 2)
        self.assertFalse(ok)
        self.assertIn('forbids', detail)
        self.assertEqual(t._histogram_agrees(np.array([1, 0]), {'0': 50}, 1), (True, 'one outcome'))
        self.assertIn('?NO STATE', feed(term(), 'CONSISTENCY'))

    def test_fidelity(self):
        t = bell()
        out = feed(t, 'FIDELITY |BELL>', 'FIDELITY [1, 0, 0, -1]', 'FIDELITY [0, 1, 1, 0]',
                   'FIDELITY [1, 0]', 'FIDELITY')
        self.assertIn('F = |<target|psi>|^2 = 1.000000', out)
        self.assertIn('states match', out)
        self.assertIn('F = |<target|psi>|^2 = 0.000000', out)
        self.assertIn('orthogonal', out)
        self.assertIn('target length 2 != 2^2 = 4', out)
        self.assertIn('?USAGE: FIDELITY', out)
        self.assertIn('?NO STATE', feed(term(), 'FIDELITY |0>'))


class TestTomography(unittest.TestCase):

    def test_state_tomography(self):
        t = bell()
        out = feed(t, 'TOMOGRAPHY')
        self.assertIn('Fidelity to the simulated pure state = 1.000000', out)
        self.assertIn('Purity Tr(rho^2) = 1.000000', out)
        out = feed(t, 'TOMOGRAPHY 4000')
        fid = float(out.split('pure state = ')[1].split()[0])
        self.assertGreater(fid, 0.95)
        t4 = term(4)
        feed(t4, '10 H 0', 'RUN')
        self.assertIn('limited to 3 qubits', feed(t4, 'TOMOGRAPHY'))
        self.assertIn('?NO STATE', feed(term(), 'TOMOGRAPHY'))

    def test_process_tomography(self):
        t = term(1)
        feed(t, '10 H 0')
        out = feed(t, 'PTOMOGRAPHY')
        rows = {line.split()[0]: [float(v) for v in line.split()[1:]] for line in out.splitlines()
                if line.strip()[:1] in 'IXYZ' and len(line.split()) == 5}
        np.testing.assert_allclose(rows['X'], [0, 0, 0, 1], atol=1e-9)     # H maps Z to X
        self.assertIn('Trace-preserving: True   Unital: True', out)
        feed(t, 'NOISE amplitude_damping 0.2', '10 ID 0')
        self.assertIn('Unital: False', feed(t, 'PTOMOGRAPHY'))

    def matrix(self, out, n=1):
        """The Pauli transfer matrix a command printed."""
        rows = [[float(v) for v in line.split()[1:]] for line in out.splitlines()
                if line.split() and set(line.split()[0]) <= set('IXYZ') and len(line.split()) == 4 ** n + 1
                and re.match(r'[-+]\d', line.split()[1])]
        return np.array(rows)

    def test_the_channel_a_run_applies(self):
        g = 0.3
        damped_x = np.array([[1, 0, 0, 0], [0, math.sqrt(1 - g), 0, 0], [0, 0, -math.sqrt(1 - g), 0], [g, 0, 0, -(1 - g)]])
        t = term(1, seed=1, shots=20000)
        feed(t, f'NOISE amplitude_damping {g}', '10 X 0')
        np.testing.assert_allclose(self.matrix(feed(t, 'PTOMOGRAPHY')), damped_x, atol=1e-3)
        # GST's own rotations are damped too; its empty experiment takes them out.
        r = self.matrix(feed(t, 'GST'))
        self.assertAlmostEqual(np.trace(r), np.trace(damped_x), delta=0.06)
        np.testing.assert_allclose(np.diag(r), np.diag(damped_x), atol=0.06)
        reset = np.zeros((4, 4))
        reset[0, 0] = reset[3, 0] = 1
        t = term(1)
        np.testing.assert_allclose(self.matrix(feed(t, '10 RESET 0', 'PTOMOGRAPHY')), reset, atol=1e-9)
        t = term(1)
        half_beat = self.matrix(feed(t, 'NOISE DEFECT 0 80 1e9 0.5', '10 DELAY 0, 6.25', 'PTOMOGRAPHY'))
        np.testing.assert_allclose(half_beat, np.diag([1, 0, 0, 1]), atol=1e-3)      # half the time a half turn

    def test_two_qubits_by_either_route(self):
        """The unitary's matrix and the channel route's agree."""
        for lines in (['10 H 0', '20 CX 0, 1'], ['10 RX 0.4, 1', '20 CX 1, 0', '30 S 0']):
            t, u = term(2), term(2)
            pure = self.matrix(feed(t, *lines, 'PTOMOGRAPHY'), 2)
            feed(u, 'COUPLING linear', 'NOISE depolarizing 0.0000001', *lines)
            np.testing.assert_allclose(self.matrix(feed(u, 'PTOMOGRAPHY'), 2), pure, atol=2e-3)

    def test_what_process_tomography_refuses(self):
        self.assertIn('limited to 2 qubits', feed(term(3), '10 H 0', 'PTOMOGRAPHY'))
        self.assertIn('?NOTHING TO CHARACTERIZE', feed(term(), 'PTOMOGRAPHY'))


class TestBench(unittest.TestCase):

    def test_bench_rows(self):
        out = feed(term(), 'BENCH 2 3')
        rows = [line.split() for line in out.splitlines() if line.strip()[:1].isdigit()]
        self.assertEqual([r[0] for r in rows], ['2', '3'])
        self.assertTrue(all(r[1].endswith('s') for r in rows))



class _FakeBackend:
    """A five-qubit stand-in for an IBM device: GenericBackendV2's target and
    calibration, with a status like the real ones."""

    def __init__(self):
        from qiskit.providers.fake_provider import GenericBackendV2
        self._real = GenericBackendV2(5, seed=3)
        self.name = 'fake_five'
        self.num_qubits = 5
        self.target = self._real.target

    def __getattr__(self, attr):
        return getattr(self._real, attr)

    def status(self):
        return types.SimpleNamespace(operational=True, pending_jobs=4)


class _FakeJob:
    def __init__(self, result, backend, pubs):
        self._result, self._backend = result, backend
        self.inputs = {'pubs': [(qc,) for qc in pubs]}

    def job_id(self):
        return 'job-123'

    def result(self):
        return self._result

    def backend(self):
        return self._backend

    def usage(self):
        return 2.0


class _FakeRuntime:
    """qiskit_ibm_runtime as QPU and DEVICE IBM use it, with Aer behind it."""

    def __init__(self):
        backend = _FakeBackend()
        jobs = {}
        self.jobs_sent = jobs_sent = []                  # circuits in each job, in order
        self.pubs_sent = pubs_sent = []                  # the circuits themselves
        self.options_sent = options_sent = []            # (dynamical decoupling, twirling) of each job
        self.job = None                                  # the last one
        runtime = self

        class Service:
            def backends(self):
                return [backend]

            def backend(self, name):
                return backend

            def job(self, job_id):
                return jobs[job_id]

        class Sampler:
            def __init__(self, mode):
                self.mode = mode
                self.options = types.SimpleNamespace(dynamical_decoupling=types.SimpleNamespace(),
                                                     twirling=types.SimpleNamespace())

            def run(self, pubs, shots):
                from qiskit_aer.primitives import SamplerV2
                jobs_sent.append(len(pubs))
                pubs_sent.append(list(pubs))
                options_sent.append((vars(self.options.dynamical_decoupling), vars(self.options.twirling)))
                job = _FakeJob(SamplerV2(seed=7).run(pubs, shots=shots).result(), self.mode, pubs)
                jobs[job.job_id()] = runtime.job = job
                return job

        self.QiskitRuntimeService = Service
        self.SamplerV2 = Sampler


class TestIBMHardware(unittest.TestCase):
    """QPU and DEVICE IBM against a stand-in for Qiskit Runtime."""

    def setUp(self):
        from qubasic_core import benchmarking
        self.runtime = _FakeRuntime()
        patcher = mock.patch.object(benchmarking, '_runtime', return_value=self.runtime)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_qpu_sweep_sends_every_point_in_one_job(self):
        t = term(1, seed=1)
        t.variables['theta'] = 0.25
        out = feed(t, '10 RY theta, 0', '20 MEASURE', 'QPU fake_five SHOTS 300 SWEEP theta 0 PI 3')
        self.assertEqual(self.runtime.jobs_sent, [3])                # three points, one job
        self.assertIn('3 points of 300 shots in one job', out)
        self.assertIn('theta=  0.0000  |0⟩   300/300', out)
        self.assertIn('theta=  3.1416  |1⟩   300/300', out)
        self.assertEqual(t.variables['theta'], 0.25)                 # the program's own value again
        self.assertIn('theta=  1.5708', feed(t, 'QPU JOB job-123'))
        self.assertIn('SWEEP var start end', feed(t, 'QPU fake_five SWEEP theta 0'))
        self.assertIn('1 to 300 steps', feed(t, 'QPU fake_five SWEEP theta 0 1 301'))
        feed(t, 'MITIGATE READOUT ON')                               # its two circuits count against the 300
        self.assertIn('1 to 298 steps', feed(t, 'QPU fake_five SWEEP theta 0 1 299'))

    def test_qpu_layout_options_and_readout_calibration_in_the_job(self):
        t = term(2, seed=1)
        feed(t, 'LAYOUT 3, 1', '10 X 0', '20 MEASURE')
        out = feed(t, 'QPU fake_five SHOTS 200 DD TWIRL')
        on_device = {self.runtime.pubs_sent[-1][0].find_bit(q).index
                     for inst in self.runtime.pubs_sent[-1][0].data if inst.operation.name == 'x' for q in inst.qubits}
        self.assertEqual(on_device, {3})                              # program qubit 0 on device qubit 3
        dd, twirl = self.runtime.options_sent[-1]
        self.assertTrue(dd['enable'] and twirl['enable_gates'] and twirl['enable_measure'])
        self.assertEqual(t.last_counts, {'01': 200})
        self.assertIn('?', feed(t, 'LAYOUT 3', 'QPU fake_five'))         # one device qubit for two program qubits
        feed(t, 'LAYOUT 3, 1', 'MITIGATE READOUT ON')
        out = feed(t, 'QPU fake_five SHOTS 200')
        self.assertEqual(self.runtime.jobs_sent[-1], 3)               # the program and two calibrations, one job
        self.assertIn('and 2 readout calibrations', out)
        self.assertIn('readout-mitigated: |01> 1.0000', out)
        out = feed(t, '10 RY theta, 0', 'QPU fake_five SHOTS 200 SWEEP theta 0 PI 2')
        self.assertEqual(self.runtime.jobs_sent[-1], 4)
        self.assertIn('readout-mitigated with the calibrations sent in the job', out)

    def _spoil(self, bad):
        """Give the device's calibration a high error on these qubits and couplers."""
        from qiskit.transpiler import InstructionProperties
        target = self.runtime.QiskitRuntimeService().backend('fake_five').target
        for name in target.operation_names:
            for qubits, props in list((target[name] or {}).items()):
                if qubits and props is not None and props.error is not None:
                    error = 0.3 if bad.intersection(qubits) else 1e-4
                    target.update_instruction_properties(name, qubits, InstructionProperties(props.duration, error))

    def test_programs_go_to_the_qubits_the_calibration_favours(self):
        self._spoil({0, 1, 2})
        t = term(2, seed=1)
        out = feed(t, '10 H 0', '20 CX 0, 1', '30 MEASURE', 'QPU fake_five SHOTS 100')
        self.assertRegex(out, r'on device qubits (3, 4|4, 3)')
        self.assertIn(', 1 two-qubit gate on the device', out)               # the barrier before MEASURE is none
        self.assertRegex(feed(t, 'DEVICE IBM fake_five', 'RUN'), r'routed onto device: .*device qubits (3, 4|4, 3)')
        self.assertRegex(feed(t, 'LAYOUT 2, 0', 'QPU fake_five SHOTS 100'), 'on device qubits 2, 0')

    def test_the_points_of_a_sweep_share_their_qubits(self):
        self._spoil({0, 1})
        t = term(3, seed=1)
        feed(t, '10 RY theta, 0', '20 CX 0, 1', '30 CX 0, 1', '40 CX 1, 2', '50 MEASURE', 'QPU fake_five SHOTS 50 SWEEP theta 0 PI 4')
        layouts = {tuple(qc.layout.initial_index_layout(filter_ancillas=True)) for qc in self.runtime.pubs_sent[-1]}
        self.assertEqual(len(layouts), 1)
        self.assertEqual(set(layouts.pop()), {2, 3, 4})

    def test_placement_sees_gates_inside_conditions_and_ones_that_cancel(self):
        from qubasic_core.simulator import placement
        self._spoil({0, 1})
        target = self.runtime.QiskitRuntimeService().backend('fake_five').target
        qc = QuantumCircuit(2, 1)
        qc.measure(0, 0)
        with qc.if_test((qc.clbits[0], 1)):
            qc.cx(0, 1)
            qc.cx(0, 1)
        self.assertTrue({2, 3, 4}.issuperset(placement([qc], target)))

    def test_placement_keeps_coupled_qubits_together(self):
        from qiskit.providers.fake_provider import GenericBackendV2
        from qiskit.transpiler import CouplingMap

        from qubasic_core.simulator import placement
        for seed in range(6):
            target = GenericBackendV2(16, coupling_map=CouplingMap.from_line(16), seed=seed).target
            for n in (2, 3, 5):
                qc = QuantumCircuit(n)
                qc.h(0)
                for q in range(n - 1):
                    qc.cx(q, q + 1)
                for tail in (lambda c: None, lambda c: c.measure_all(), lambda c: (c.save_statevector(), c.measure_all())):
                    tried = qc.copy()
                    tail(tried)
                    wires = placement([tried], target)
                    self.assertTrue(all(abs(a - b) == 1 for a, b in zip(wires, wires[1:])), (seed, n, wires))

    def test_every_reading_command_works_on_a_device(self):
        """ESTIMATE, EXPECT, DENSITY, ZNE and the SAVE_ statements read the state RUN leaves on an IBM device."""
        t = term(2, seed=1, shots=4000)
        out = feed(t, 'DEVICE IBM fake_five', '10 H 0', '20 CX 0, 1', '30 SAVE_EXPECT ZZ 0 1 -> z', '40 SAVE_PROBS 0 1 -> p',
                   'RUN', 'DENSITY', 'SAMPLE')
        self.assertNotIn('?', out)
        z = t.variables['z']
        self.assertGreater(z, 0.85)
        self.assertLess(z, 0.9999)                                            # the device's errors show
        self.assertAlmostEqual(t.arrays['p'][0] + t.arrays['p'][3] - t.arrays['p'][1] - t.arrays['p'][2], z, places=6)
        for command, pattern in (('EXPECT ZZ 0 1', r'= (-?[\d.]+)'), ('ESTIMATE ZZ 0 1', r'= (-?[\d.]+)'),
                                 ('ZNE 1.0 ZZ 0 1', r'scale 1\s+<O> = ([-+][\d.]+)')):
            out = feed(t, command)
            self.assertRegex(out, pattern, command)
            self.assertAlmostEqual(float(re.search(pattern, out).group(1)), z, delta=3e-3, msg=command)

    def test_a_condition_on_a_wide_device_needs_only_its_qubits(self):
        from qiskit.providers.fake_provider import GenericBackendV2
        from qiskit.transpiler import CouplingMap
        wide = GenericBackendV2(60, coupling_map=CouplingMap.from_line(60), basis_gates=['id', 'rz', 'sx', 'x', 'cz'],
                                control_flow=True, seed=1)
        t = term(3, seed=1, shots=400)
        t._ibm_service = lambda: types.SimpleNamespace(backend=lambda name: wide)
        for tail in ('50 MEASURE', '50 MEASURE 1', '50 SAVE_EXPECT ZZ 0 1 -> z'):
            out = feed(t, 'DEVICE IBM wide', '10 X 0', '20 MEAS 0 -> m', '30 IF m THEN X 1: CX 1, 2', '40 X 0', tail, 'RUN')
            self.assertNotIn('?', out, tail)
            if 'MEASURE' in tail:
                self.assertGreater(t.last_counts.get('110', 0) + t.last_counts.get('1', 0), 340)
        self.assertLess(t.variables['z'], -0.8)                                # qubit 0 back in 0, qubit 1 in 1

    def test_qpu_time_is_waited_for(self):
        t = term(1, seed=1)
        for told, said in (([0, None, 3], '3.0 s of QPU time'), ([0] * 9, 'shots\n')):
            with mock.patch.object(_FakeJob, 'usage', side_effect=told), mock.patch('time.sleep'):
                self.assertIn(said, feed(t, '10 X 0', '20 MEASURE', 'QPU fake_five SHOTS 50'))

    def test_calibration_measures_the_qubits_the_results_are_read_from(self):
        """Routing moves a program's qubits, so the calibration follows its
        measurements, for every point of a sweep and in any session."""
        t = term(3, seed=1)
        feed(t, 'LAYOUT 0, 2, 4', 'MITIGATE READOUT ON', '10 RY theta, 0', '20 CX 0, 1', '30 CX 1, 2', '40 CX 0, 2',
             '50 MEASURE 2, 0, 1')
        out = feed(t, 'QPU fake_five SHOTS 200 SWEEP theta 0 PI 2')
        self.assertIn('readout-mitigated', out)
        circuits = self.runtime.pubs_sent[-1]
        read = [measured_qubits(qc) for qc in circuits[:2]]
        self.assertEqual([qc.cregs[-1].name for qc in circuits[2:]], ['calib0', 'calib1'])
        for qc in circuits[2:]:
            wires = [qc.find_bit(inst.qubits[0]).index for inst in qc.data if inst.operation.name == 'measure']
            self.assertLessEqual({q for each in read for q in each}, set(wires))
        self.assertEqual(t.last_counts, {'110': 200})                # bits 0, 1, 2 are qubits 2, 0, 1
        u = term(3, seed=1)                                          # a session that did not send the job
        out = feed(u, 'QPU JOB job-123')
        self.assertIn('2 points of 200 shots', out)
        self.assertIn('readout-mitigated', out)
        self.assertEqual((u.last_counts, set(u.last_mitigated)), (t.last_counts, {'110'}))

    def test_a_collected_job_says_when_it_cannot_be_corrected(self):
        t = term(1, seed=1)
        feed(t, 'MITIGATE READOUT ON', '10 RY theta, 0', '20 MEASURE', 'QPU fake_five SHOTS 100 SWEEP theta 0 PI 2')
        self.runtime.job.inputs = {}
        out = feed(term(1), 'QPU JOB job-123')
        self.assertIn('readout not corrected', out)
        self.assertIn('2 points of 100 shots', out)

    def test_qpu_lists_runs_and_collects(self):
        t = term(2, seed=1)
        self.assertIn('fake_five', feed(t, 'QPU LIST'))
        out = feed(t, '10 H 0', '20 CX 0, 1', '30 MEASURE', 'QPU fake_five SHOTS 400')
        self.assertIn('job job-123 queued, 400 shots', out)
        self.assertIn('2.0 s of QPU time', out)
        self.assertEqual(set(t.last_counts), {'00', '11'})
        self.assertEqual(sum(t.last_counts.values()), 400)
        t.last_counts = None
        feed(t, 'QPU JOB job-123')
        self.assertEqual(sum(t.last_counts.values()), 400)

    def test_qpu_refuses_what_a_device_cannot_run(self):
        t = term(1, seed=1)
        self.assertIn('no MEASURE', feed(t, '10 H 0', 'QPU fake_five'))
        out = feed(t, '20 MEAS 0 -> m', '30 PRINT m', '40 MEASURE', 'QPU fake_five')
        self.assertIn('runs shot by shot', out)
        self.assertIn('?USAGE: QPU', feed(t, 'QPU'))

    def test_device_ibm_simulates_the_calibrated_device(self):
        t = term(2, seed=1, shots=2000)
        out = feed(t, 'DEVICE IBM fake_five', '10 H 0', '20 CX 0, 1', '30 MEASURE', 'RUN')
        self.assertIn('DEVICE IBM fake_five: 5 qubits', out)
        self.assertIn('routed onto device', out)
        wrong = (t.last_counts.get('01', 0) + t.last_counts.get('10', 0)) / 2000
        self.assertGreater(wrong, 0.0)                               # the calibration's errors show
        self.assertLess(wrong, 0.2)
        feed(t, 'DEVICE OFF')
        self.assertIsNone(t._device_target)
        feed(t, 'DEVICE IBM fake_five', 'DEVICE linear 2')            # an offline model replaces it
        self.assertIsNone(t._device_target)

    def test_delays_keep_the_devices_clock(self):
        # A device whose controls keep an alignment waits in multiples of it.
        target = self.runtime.QiskitRuntimeService().backend('fake_five').target
        target.acquire_alignment = target.pulse_alignment = 16
        t = term(1, seed=1, shots=100)
        out = feed(t, '10 H 0', '20 DELAY 0, T', '30 H 0', '40 MEASURE', 'QPU fake_five SHOTS 50 SWEEP T 0 7.3 4')
        self.assertNotIn('?', out)
        waits = [inst.operation.duration for qc in self.runtime.pubs_sent[-1] for inst in qc.data
                 if inst.operation.name == 'delay']
        self.assertEqual([w % 16 for w in waits], [0, 0, 0])
        for wait, us in zip(waits, (7.3 / 3, 14.6 / 3, 7.3)):
            self.assertAlmostEqual(wait * target.dt * 1e6, us, delta=16 * target.dt * 1e6)
        out = feed(t, 'DEVICE IBM fake_five', 'LET T = 1.234', 'RUN', '15 MEAS 0 -> b', '20 IF b THEN DELAY 0, T', 'RUN')
        self.assertNotIn('?', out)

    def test_a_run_carries_the_noise_of_the_qubits_it_uses(self):
        t = term(1, seed=1, shots=100)
        feed(t, 'DEVICE IBM fake_five', 'LAYOUT 3', '10 H 0', '20 MEASURE', 'RUN')
        given = t._circuit_cache[1].options.noise_model
        self.assertEqual(set(given._local_quantum_errors['sx']), {(3,)})
        self.assertEqual(set(given._local_readout_errors), {(3,)})
        self.assertEqual(len(t.noise.model._local_quantum_errors['sx']), 5)
        feed(t, 'LAYOUT 1', 'RUN')
        self.assertEqual(set(t._circuit_cache[1].options.noise_model._local_quantum_errors['sx']), {(1,)})

    def test_a_live_run_takes_the_errors_of_the_native_gates(self):
        # The device runs CZ as its CX between one-qubit gates, so CZ has CX's error.
        from qiskit_aer.noise import NoiseModel, depolarizing_error
        program = ['10 X 0', '20 FOR k = 1 TO 5: CZ 0, 1: BARRIER: NEXT', '40 MEASURE 0, 1']
        want = 0.9 ** 5 + (1 - 0.9 ** 5) / 4
        for live in ([], ['30 MEAS 2 -> m', '31 PRINT m;']):
            t = term(3, seed=4, shots=1500)
            feed(t, 'DEVICE IBM fake_five', 'LAYOUT 4, 2, 0')
            t.noise.model = NoiseModel()
            for pair in ([4, 2], [2, 4]):
                t.noise.model.add_quantum_error(depolarizing_error(0.1, 2), 'cx', pair)
            out = feed(t, *program, *live, 'RUN')
            self.assertEqual('method=live' in out, bool(live))
            self.assertAlmostEqual(t.last_counts['01'] / 1500, want, delta=0.045, msg=f'live {bool(live)}')

    def test_native_gates_follow_the_devices_couplers(self):
        from qiskit.providers.fake_provider import GenericBackendV2
        from qiskit.quantum_info import Operator
        noise = simulator.LiveNoise(None, target=GenericBackendV2(3, coupling_map=[[1, 0], [1, 2]], seed=1).target)
        for name, params, qubits in (('cz', (), [0, 1]), ('swap', (), [1, 0]), ('h', (), [2]), ('crx', (0.7,), [2, 1]),
                                     ('ccx', (), [0, 1, 2])):
            whole, gate = QuantumCircuit(3), QuantumCircuit(3)
            getattr(gate, name)(*params, *qubits)
            for own, matrix, on in noise.native(name, params, qubits):
                self.assertIn(own, ('rz', 'sx', 'x', 'cx'))
                self.assertIn(tuple(on), {(0,), (1,), (2,), (1, 0), (1, 2), (0, 2), (2, 0)})
                whole.unitary(matrix, on)
            self.assertTrue(Operator(whole).equiv(Operator(gate)), name)
            self.assertEqual(noise.uncoupled, {(0, 2)} if name == 'ccx' else set())
        self.assertIsNone(noise.native('cx', (), [1, 0]))
        self.assertIsNone(simulator.LiveNoise(None).native('h', (), [0]))      # no IBM device
        t = term(3, seed=1, shots=20)
        backend = self.runtime.QiskitRuntimeService().backend('fake_five')
        backend._real = GenericBackendV2(5, coupling_map=[[0, 1], [1, 2], [2, 3], [3, 4]], seed=1)
        backend.target = backend._real.target
        out = feed(t, 'DEVICE IBM fake_five', '10 CZ 0, 2', '20 MEAS 1 -> m', '30 PRINT m;', '40 MEASURE', 'RUN')
        self.assertIn('no coupler for 0-2', out)

    def test_delay_decoheres_only_under_a_device_model(self):
        t = term(1, seed=1, shots=2000)
        feed(t, '10 H 0', '20 DELAY 0, 300', '30 H 0', '40 MEASURE', 'RUN')
        self.assertEqual(t.last_counts, {'0': 2000})                 # ideal: idling changes nothing
        feed(t, 'DEVICE IBM fake_five', 'RUN')
        self.assertGreater(t.last_counts.get('1', 0), 200)           # T1 and T2 over 300 us
        feed(t, 'DEVICE linear 1 100 80', 'RUN')                      # the offline model relaxes idle qubits too
        self.assertAlmostEqual(t.last_counts.get('0', 0) / 2000, (1 + math.exp(-300 / 80)) / 2, delta=0.03)
        self.assertIn('negative', feed(term(1), '10 DELAY 0, -1', 'RUN'))


if __name__ == '__main__':
    unittest.main()
