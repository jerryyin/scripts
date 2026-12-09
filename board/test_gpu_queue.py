#!/usr/bin/env python3
"""Tests for gpu-queue: add, status, serve's claim/drain/release loop, crash recovery, the
one-serve-per-queue lock that lets add start a serve, and stopping the memory holder when a serve
is signalled or fails.

No GPU or docker: the queue is a local directory and the GPU wait is replaced.
"""
import argparse
import os
import importlib.machinery
import importlib.util
import io
import signal
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from pathlib import Path

HERE = Path(__file__).resolve().parent
loader = importlib.machinery.SourceFileLoader('gpu_queue', str(HERE / 'gpu-queue'))
spec = importlib.util.spec_from_loader('gpu_queue', loader)
gq = importlib.util.module_from_spec(spec)
sys.modules['gpu_queue'] = gq
loader.exec_module(gq)


def quiet(fn, *args, **kwargs):
    with redirect_stdout(io.StringIO()) as out:
        result = fn(*args, **kwargs)
    return result, out.getvalue()


@contextmanager
def served(queue: Path, count: int = 4):
    """Hold the queue's serve lock, as a running serve would."""
    queue.mkdir(parents=True, exist_ok=True)
    lock = gq.ServeLock(gq.Store(str(queue)), count)
    assert lock.acquire()
    try:
        yield
    finally:
        lock.release()


class NoHold:
    """Stands in for the memory holder, which needs a GPU."""

    def __init__(self, hip, log, queue):
        pass

    def start(self):
        return {}

    def stop(self):
        pass


def serve_once(queue: Path, log: Path, claims: list[str], hold=None):
    args = argparse.Namespace(count=4, container=None, poll=0, once=True, reclaim_after=None)

    def fake_wait(_args, _log):
        claims.append('claim')
        return '5,7,6,4'
    return quiet(gq.serve, args, gq.Store(str(queue)), log, wait=fake_wait, hold=hold or NoHold)


def test_queue_runs_back_to_back_in_one_claim(tmp=None):
    root = Path(tmp or tempfile.mkdtemp())
    queue, log = root / 'q', root / 'serve.log'
    tool = HERE / 'gpu-queue'
    # First job reports its environment and queues a follow-up while it runs: the follow-up
    # must run in the same claim, with no wait for GPUs in between.
    first = (f'echo "hip=$HIP_VISIBLE_DEVICES job=$GPU_QUEUE_JOB"; '
             f'{sys.executable} {tool} add {queue} --name follow-up -- "echo second; exit 0"')
    script = root / 'fails.sh'
    script.write_text('#!/usr/bin/env bash\necho failing; exit 3\n')
    with served(queue):
        quiet(gq.main, ['add', str(queue), '--name', 'first', '--', first])
        quiet(gq.main, ['add', str(queue), '--file', str(script)])
    claims: list[str] = []
    assert serve_once(queue, log, claims)[0] == 0
    assert claims == ['claim'], 'all jobs, including the follow-up, must share one claim'
    done = sorted(p.name for p in (queue / 'done').glob('*.sh'))
    failed = sorted(p.name for p in (queue / 'failed').glob('*.sh'))
    assert [n.split('-', 1)[1] for n in done] == ['first.sh', 'follow-up.sh'], done
    assert [n.split('-', 1)[1] for n in failed] == ['fails.sh'], failed
    first_log = (queue / 'done' / f'{done[0]}.log').read_text()
    assert first_log.startswith(f'hip=5,7,6,4 job={done[0]}'), first_log
    assert (queue / 'done' / f'{done[1]}.log').read_text() == 'second\n'
    assert (queue / 'failed' / f'{failed[0]}.exit').read_text() == '3\n'
    assert not list((queue / 'running').iterdir()) and not list((queue / 'pending').iterdir())
    _, listing = quiet(gq.main, ['status', str(queue)])
    assert 'done: 2' in listing and 'failed: 1' in listing and 'exit=3' in listing


def test_hold_spans_the_claim_and_names_its_group_to_jobs(tmp=None):
    root = Path(tmp or tempfile.mkdtemp())
    queue, log = root / 'q', root / 'serve.log'
    events: list[str] = []

    class FakeHold:
        def __init__(self, hip, _log, _queue):
            events.append(f'init {hip}')

        def start(self):
            events.append('start')
            return {'GPU_ADMISSION_OWN_PGIDS': '4242'}

        def stop(self):
            events.append('stop')

    with served(queue):
        for name in ('a', 'b'):
            quiet(gq.main, ['add', str(queue), '--name', name, '--',
                            f'echo "pgids=$GPU_ADMISSION_OWN_PGIDS"; echo ran-{name} >> {root}/order'])
    assert serve_once(queue, log, [], hold=FakeHold)[0] == 0
    assert events == ['init 5,7,6,4', 'start', 'stop'], 'one hold spans every job of the claim'
    assert (root / 'order').read_text() == 'ran-a\nran-b\n'
    for job in (queue / 'done').glob('*.sh'):
        assert (queue / 'done' / f'{job.name}.log').read_text().startswith('pgids=4242\n')


def test_empty_queue_claims_nothing_and_recovers_interrupted_jobs(tmp=None):
    root = Path(tmp or tempfile.mkdtemp())
    queue, log = root / 'q', root / 'serve.log'
    claims: list[str] = []
    assert serve_once(queue, log, claims)[0] == 0
    assert claims == [], 'an empty queue must not claim GPUs'
    stale = queue / 'running' / '20261110T000000000000Z-crashed.sh'
    stale.write_text('#!/usr/bin/env bash\n')
    (queue / 'running' / f'{stale.name}.log').write_text('partial\n')
    serve_once(queue, log, claims)
    assert (queue / 'failed' / stale.name).exists()
    assert (queue / 'failed' / f'{stale.name}.log').read_text() == 'partial\n'
    assert (queue / 'failed' / f'{stale.name}.exit').read_text() == 'interrupted\n'
    assert claims == []


def test_add_rejects_bad_names(tmp=None):
    root = Path(tmp or tempfile.mkdtemp())
    try:
        quiet(gq.main, ['add', str(root / 'q'), '--name', '../escape', '--', 'true'])
    except SystemExit as error:
        assert 'job name' in str(error)
    else:
        raise AssertionError('a name with "/" must be refused')


def test_reclaim_runs_only_after_a_timed_out_wait(tmp=None):
    root = Path(tmp or tempfile.mkdtemp())
    queue, log = root / 'q', root / 'serve.log'
    with served(queue):
        quiet(gq.main, ['add', str(queue), '--name', 'job', '--', 'true'])
    args = argparse.Namespace(count=4, container=None, poll=0, once=True,
                              reclaim_after=600, reclaim_grace=7)
    answers = iter([None, None, '4,5,6,7'])  # two timed-out waits, then a claim
    reclaimed: list[int] = []
    quiet(gq.serve, args, gq.Store(str(queue)), log, wait=lambda _a, _l: next(answers),
          reclaim=lambda _spare, grace, _log: reclaimed.append(grace), hold=NoHold)
    assert reclaimed == [7, 7], reclaimed
    assert [p.name.split('-', 1)[1] for p in (queue / 'done').glob('*.sh')] == ['job.sh']


def test_reclaim_needs_a_host_serve(tmp=None):
    root = Path(tmp or tempfile.mkdtemp())
    try:
        quiet(gq.main, ['serve', str(root / 'q'), '--count', '4', '--reclaim-after', '60'])
    except SystemExit as error:
        assert error.code == 2
    else:
        raise AssertionError('--reclaim-after without --container must be refused')


def test_holder_listing_finds_kfd_openers_and_never_pid_1():
    import subprocess
    import time
    if not Path('/dev/kfd').exists():
        print('skip: no /dev/kfd')
        return
    child = subprocess.Popen([sys.executable, '-c',
                              'import time; f = open("/dev/kfd", "rb"); time.sleep(30)'])
    try:
        time.sleep(0.5)
        out = subprocess.run(['sh', '-c', gq.KFD_HOLDERS], capture_output=True, text=True).stdout
        holders = gq.parse_holders(out)
        assert child.pid in [pid for pid, _ in holders], out
        assert 1 not in [pid for pid, _ in holders]
        if os.geteuid() == 0:  # kfd_holders lists through sudo -n otherwise
            assert child.pid in [pid for pid, _ in gq.kfd_holders()]
            own_cgroup = Path(f'/proc/{child.pid}/cgroup').read_text().strip()
            spared = [pid for pid, _ in gq.kfd_holders(spare=own_cgroup)]
            assert child.pid not in spared, 'a holder in the spared container must not be listed'
    finally:
        child.kill()
    assert gq.parse_holders('1\tinit\n12\tpython x\nnoise\n') == [(12, 'python x')]


def test_status_shows_waits_and_flags_a_queue_with_no_serve(tmp=None):
    root = Path(tmp or tempfile.mkdtemp())
    queue = root / 'q'
    log = queue / gq.SERVE_LOG
    with served(queue):
        quiet(gq.main, ['add', str(queue), '--name', 'waiting', '--', 'true'])
        job = next((queue / 'pending').glob('*.sh'))
        queued = gq.dt.datetime.strptime(job.name.split('-', 1)[0], '%Y%m%dT%H%M%S%fZ').replace(
            tzinfo=gq.dt.timezone.utc).timestamp()
        log.write_text('2026-11-10T16:00:00-0500 free=[] busy={4: ["gfx:100%"]}\n')
        _, out = quiet(gq.status, argparse.Namespace(dir=str(queue)), now=queued + 2 * 3600 + 5 * 60)
        assert 'queued 2h05m ago' in out and 'busy={4:' in out, out
        assert 'serve: running, 4 GPUs per claim' in out and 'STALE' not in out, out
    _, out = quiet(gq.status, argparse.Namespace(dir=str(queue)), now=queued + 60)
    assert 'serve: none' in out and 'STALE' in out, out


def test_one_serve_per_queue_and_add_starts_one(tmp=None):
    root = Path(tmp or tempfile.mkdtemp())
    queue = root / 'q'
    started: list[int] = []

    def add(*argv):
        return quiet(gq.add, gq.parse(['add', str(queue), *argv, '--', 'true']),
                     spawn=lambda _queue, count: started.append(count) or 4242)
    try:
        add()
    except SystemExit as error:
        assert 'no serve' in str(error), error
    else:
        raise AssertionError('a job for an unserved queue without --count must be refused')
    assert not (queue / 'pending').exists(), 'a refused job must not be queued'
    add('--count', '4')
    assert started == [4], 'add --count must start a serve when none runs'
    with served(queue, 4):
        claims: list[str] = []
        assert serve_once(queue, root / 'serve.log', claims)[0] == 1 and claims == [], \
            'a second serve of one queue must exit without claiming'
        add('--count', '4')
        assert started == [4], 'a running serve takes the job; no second serve'
        try:
            add('--count', '8')
        except SystemExit as error:
            assert 'claims 4 GPUs' in str(error), error
        else:
            raise AssertionError('a job needing more GPUs than the serve claims must be refused')
    assert len(list((queue / 'pending').glob('*.sh'))) == 2


def test_once_serve_takes_a_job_queued_as_it_stops(tmp=None):
    root = Path(tmp or tempfile.mkdtemp())
    queue = root / 'q'
    late = queue / 'pending' / '20261111T000000000000Z-late.sh'

    class LateJob(gq.ServeLock):
        """The first release lands a job, as an add that saw the lock still held would leave it."""
        def release(self):
            super().release()
            if not late.exists() and not (queue / 'done' / late.name).exists():
                late.write_text('#!/usr/bin/env bash\ntrue\n')
                late.chmod(0o755)
    store = gq.Store(str(queue))
    args = argparse.Namespace(count=4, container=None, poll=0, once=True, reclaim_after=None)
    claims: list[str] = []
    result, _ = quiet(gq.serve, args, store, root / 'serve.log',
                      wait=lambda _a, _l: claims.append('claim') or '0,1,2,3', lock=LateJob(store, 4),
                      hold=NoHold)
    assert result == 0 and claims == ['claim'], claims
    assert (queue / 'done' / late.name).exists(), 'the late job must run before the serve exits'


# Stands in for gpu-hold.py (no GPU): a child in its own group, both gone after SIGTERM or SIGINT.
# The handlers are installed before the child starts, and `--ready FILE` (as gpu-hold.py takes it) is
# written only once both are in place: a signal that arrives earlier would end the holder at the
# default action and leave the child running, which is a race of the test, not of the tool.
FAKE_HOLDER = """import signal, subprocess, sys, time
child = []
def stop(*_):
    for proc in child:
        proc.terminate()
        proc.wait()
    sys.exit(0)
signal.signal(signal.SIGTERM, stop)
signal.signal(signal.SIGINT, stop)
child.append(subprocess.Popen(['sleep', '300']))
if '--ready' in sys.argv:
    open(sys.argv[sys.argv.index('--ready') + 1], 'w').write('ready\\n')
while True:
    time.sleep(0.1)
"""

# A local serve with the real MemoryHold running the fake holder, on GPUs "0,1,2,3".
SERVE_WITH_FAKE_HOLDER = """import argparse, importlib.machinery, importlib.util, sys
from pathlib import Path
tool, fake, queue, log = sys.argv[1:]
loader = importlib.machinery.SourceFileLoader('gpu_queue', tool)
gq = importlib.util.module_from_spec(importlib.util.spec_from_loader('gpu_queue', loader))
sys.modules['gpu_queue'] = gq
loader.exec_module(gq)
gq.GPU_HOLD = Path(fake)
args = argparse.Namespace(count=4, container=None, poll=0, once=True, reclaim_after=None)
sys.exit(gq.serve(args, gq.Store(queue), Path(log), wait=lambda _a, _l: '0,1,2,3'))
"""


def group_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    return True


def wait_until(check, seconds: float = 20) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if check():
            return True
        time.sleep(0.05)
    return check()


def test_stop_signal_stops_the_holder_group_and_leaves_the_job(tmp=None):
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        root = Path(tmp or tempfile.mkdtemp()) / sig.name
        queue, log = root / 'q', root / 'serve.log'
        fake = root / 'fake-gpu-hold.py'
        root.mkdir(parents=True)
        fake.write_text(FAKE_HOLDER)
        holder_file, job_file = root / 'holder.pgid', root / 'job.pid'
        with served(queue):
            quiet(gq.main, ['add', str(queue), '--name', 'long', '--',
                            f'echo $GPU_ADMISSION_OWN_PGIDS > {holder_file}; echo $$ > {job_file}; '
                            f'exec sleep 300'])
        serve = subprocess.Popen([sys.executable, '-c', SERVE_WITH_FAKE_HOLDER, str(HERE / 'gpu-queue'),
                                  str(fake), str(queue), str(log)],
                                 stdout=subprocess.DEVNULL, start_new_session=True)
        try:
            assert wait_until(lambda: holder_file.exists() and job_file.exists()
                              and holder_file.read_text().strip() and job_file.read_text().strip()), \
                'the job never started'
            assert wait_until(lambda: (queue / 'hold.ready').exists()), \
                'the fake holder never installed its handlers and started its child'
            holder, job = int(holder_file.read_text()), int(job_file.read_text())
            assert group_alive(holder) and holder != serve.pid
            started = time.monotonic()
            serve.send_signal(sig)  # the serve process alone, not its group
            assert serve.wait(30) == 128 + sig, sig.name
            assert time.monotonic() - started < 30, 'the holder must stop on SIGTERM, not by the 60 s SIGKILL'
            assert wait_until(lambda: not group_alive(holder)), f'{sig.name}: holder group {holder} survives'
            last = log.read_text().splitlines()[-1]
            assert f'{sig.name}: memory holder stopped' in last and 'released' in last, last
            assert gq.serving(queue) is None, 'the serve lock must be released'
            os.kill(job, 0)  # the job is not the serve's to stop: it still runs
        finally:
            if serve.poll() is None:
                serve.kill()
                serve.wait()
            if group_alive(serve.pid):  # the group this test started: the left-alone job
                os.killpg(serve.pid, signal.SIGKILL)
        assert wait_until(lambda: not group_alive(serve.pid))


def test_memory_hold_stop_ends_its_group_and_is_idempotent(tmp=None):
    root = Path(tmp or tempfile.mkdtemp())
    fake = root / 'fake-gpu-hold.py'
    fake.write_text(FAKE_HOLDER)
    saved, gq.GPU_HOLD = gq.GPU_HOLD, fake
    try:
        hold = gq.MemoryHold('0,1,2,3', root / 'serve.log', root)
        pgid = int(hold.start()['GPU_ADMISSION_OWN_PGIDS'])
        assert wait_until(lambda: (root / 'hold.ready').exists()), 'holder ready'
        assert wait_until(lambda: len(subprocess.run(['pgrep', '-g', str(pgid)], capture_output=True,
                                                     text=True).stdout.split()) == 2), 'holder and child'
        hold.stop()
        assert not group_alive(pgid)
        hold.stop()  # again: nothing to stop, no error
    finally:
        gq.GPU_HOLD = saved


def test_an_exception_while_draining_stops_the_holder(tmp=None):
    root = Path(tmp or tempfile.mkdtemp())
    queue = root / 'q'
    events: list[str] = []

    class Hold(NoHold):
        def stop(self):
            events.append('stop')

    class Broken(gq.Store):
        def run(self, job, hip, extra_env=None):
            raise RuntimeError('job runner failed')
    with served(queue):
        quiet(gq.main, ['add', str(queue), '--name', 'job', '--', 'true'])
    args = argparse.Namespace(count=4, container=None, poll=0, once=True, reclaim_after=None)
    try:
        quiet(gq.serve, args, Broken(str(queue)), root / 'serve.log', wait=lambda _a, _l: '0,1,2,3',
              hold=Hold)
    except RuntimeError:
        pass
    else:
        raise AssertionError('the error must propagate')
    assert events == ['stop'], events
    assert signal.getsignal(signal.SIGTERM) == signal.SIG_DFL, 'serve must restore signal handlers'


def test_container_lock_holder_keeps_the_lock_until_stdin_closes(tmp=None):
    root = Path(tmp or tempfile.mkdtemp())
    queue = root / 'q'
    queue.mkdir()
    hold = ['sh', '-c', gq.HOLD_LOCK, 'gpu-queue', str(queue / gq.LOCK)]
    holder = subprocess.Popen([*hold, '4'], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    assert holder.stdout.readline().strip() == 'locked'
    assert gq.serving(queue) == 4
    second = subprocess.run([*hold, '8'], stdin=subprocess.DEVNULL, capture_output=True, text=True)
    assert second.stdout == '' and gq.serving(queue) == 4, 'a second holder must neither lock nor overwrite'
    holder.stdin.close()
    holder.wait()
    assert gq.serving(queue) is None


def test_hold_options_reach_the_holder_and_add_passes_them_to_the_serve_it_starts(tmp=None):
    root = Path(tmp or tempfile.mkdtemp())
    hold = gq.MemoryHold('0,1,2,3', root / 'serve.log', root, busy_free_cap=16, gate_ranks=4)
    assert hold.options == ['--busy-free-cap', '16.0', '--gate', str(root / 'hold.gate'), '--gate-ranks', '4']
    assert gq.MemoryHold('0', root / 'serve.log', root).options == [], 'the default holder is unchanged'
    args = gq.parse(['add', str(root / 'q'), '--count', '4', '--hold-busy-free-cap', '16',
                     '--hold-gate-ranks', '4', '--', 'true'])
    started = []
    quiet(gq.add, args, spawn=lambda _queue, count, *rest: started.append((count, rest)) or 4242)
    assert started == [(4, ('--hold-busy-free-cap', '16.0', '--hold-gate-ranks', '4'))], started
    args = gq.parse(['add', str(root / 'q2'), '--count', '4', '--idle-by', 'process', '--confirm', '20', '--', 'true'])
    started.clear()
    quiet(gq.add, args, spawn=lambda _queue, count, *rest: started.append((count, rest)) or 4242)
    assert started == [(4, ('--idle-by', 'process', '--confirm', '20'))], started
    assert gq.hold_argv(gq.parse(['add', 'q', '--hold-busy-free-cap', '32.123456789', '--', 'true'])) == [
        '--hold-busy-free-cap', '32.123456789'], 'the cap is passed on exactly'
    args = gq.parse(['add', str(root / 'q3'), '--count', '4', '--hold-busy-free-cap', '16', '--confirm', '20',
                     '--', 'true'])
    started.clear()
    err = io.StringIO()
    with served(root / 'q3'), redirect_stderr(err):
        quiet(gq.add, args, spawn=lambda _queue, count, *rest: started.append((count, rest)) or 4242)
    assert not started and '--hold-busy-free-cap 16.0 --confirm 20 ignored' in err.getvalue(), err.getvalue()


# --- --peers: queues under one parent never claim the same GPUs ---------------------------------
# Four stand-in GPUs. amd-smi indices 0-3 sit on PCI buses 05, 15, 65, 75; HIP enumerates the buses
# as 75, 05, 65, 15, so HIP 0,1,2,3 are amd-smi 3,0,2,1.
AMD_OF_HIP = {0: 3, 1: 0, 2: 2, 3: 1}
HIP_OF_AMD = {a: h for h, a in AMD_OF_HIP.items()}


def fake_host(root: Path) -> Path:
    """amd-smi (all four GPUs at 0%, their buses) and KFD (topology, no processes) stand-ins."""
    import json
    for node, gpu_id, bus in [(0, 0, 0), (1, 0, 0), (2, 7, 0x75), (3, 8, 0x05), (4, 9, 0x65), (10, 11, 0x15)]:
        d = root / 'topology' / str(node)
        d.mkdir(parents=True)
        (d / 'gpu_id').write_text(f'{gpu_id}\n')
        (d / 'properties').write_text(f'location_id {bus << 8}\ndomain 0\n')
    (root / 'procs').mkdir()
    (root / 'metric.json').write_text(json.dumps({'gpu_data': [
        {'gpu': i, 'usage': {'gfx_activity': {'value': 0, 'unit': '%'}}} for i in range(4)]}))
    (root / 'bus.json').write_text(json.dumps({'gpu_data': [
        {'gpu': i, 'bus': {'bdf': f'0000:{b:02x}:00.0'}} for i, b in enumerate([0x05, 0x15, 0x65, 0x75])]}))
    return root


def host_wait_args(host: Path) -> list[str]:
    return ['--amd-smi-metric-json', str(host / 'metric.json'), '--amd-smi-bus-json', str(host / 'bus.json'),
            '--host-lock', '']


@contextmanager
def host_kfd(host: Path):
    gw = gq.gpu_wait()
    saved = dict(gw.KFD)
    gw.KFD.update(topology_root=str(host / 'topology'), process_root=str(host / 'procs'))
    try:
        yield
    finally:
        gw.KFD.update(saved)


class PeerClaim:
    """Another queue's claim: PARENT/NAME/claim for the given HIP ids, flock'd while held."""

    def __init__(self, parent: Path, name: str, hips: list[int], when: float = 1.0, held: bool = True):
        import json
        (parent / name).mkdir(parents=True, exist_ok=True)
        self.fh = (parent / name / gq.CLAIM).open('w')
        self.fh.write(json.dumps({'hip': hips, 'amd_smi': [AMD_OF_HIP[h] for h in hips], 'pid': 4242,
                                  'time': when}) + '\n')
        self.fh.flush()
        if held:
            gq.fcntl.flock(self.fh, gq.fcntl.LOCK_EX)
        else:
            self.fh.close()

    def release(self):
        self.fh.close()


def peer_serve_args(queue: Path, parent: Path, host: Path, count: int):
    args = gq.parse(['serve', str(queue), '--count', str(count), '--once', '--poll', '0', '--confirm', '1',
                     '--peers', str(parent)])
    args.gpu_wait_args = host_wait_args(host)
    return args


def run_peer_serve(queue: Path, parent: Path, host: Path, count: int, wait=None):
    """Serve QUEUE in this process with the real GPU wait on the stand-in host (or `wait`)."""
    with host_kfd(host):
        return quiet(gq.serve, peer_serve_args(queue, parent, host, count), gq.Store(str(queue)),
                     queue / 'serve.log', wait=wait or gq.wait_for_gpus, hold=NoHold)


def queue_job(queue: Path, body: str, name: str = 'job') -> None:
    with served(queue):
        quiet(gq.main, ['add', str(queue), '--name', name, '--', body])


def done_hips(queue: Path) -> set[int]:
    (job,) = (queue / 'done').glob('*.sh')
    return {int(h) for h in (queue / 'done' / f'{job.name}.log').read_text().split()[0].split(',')}


def test_peer_held_claim_excludes_its_gpus_and_a_stale_one_is_ignored(tmp=None):
    root = Path(tmp or tempfile.mkdtemp())
    host, parent = fake_host(root / 'host'), root / 'queues'
    # A held claim on two GPUs: the serve takes the other two.
    peer = PeerClaim(parent, 'peer', [1, 3])
    try:
        queue = parent / 'q'
        queue_job(queue, 'echo $HIP_VISIBLE_DEVICES')
        assert run_peer_serve(queue, parent, host, 2)[0] == 0
        assert done_hips(queue) == {0, 2}, 'must take the GPUs the peer does not hold'
        log = (queue / 'serve.log').read_text()
        assert 'peer peer holds HIP [1, 3] (amd-smi [0, 1]' in log and 'excluded' in log, log
        assert 'claimed HIP' in log and 'overlap' not in log, log
        assert gq.probe_claim(queue / gq.CLAIM) is None, 'the claim lock must be released with the claim'
        # The peer's claim on all four GPUs is a file nobody holds a lock on: stale, ignored.
        peer.release()
        peer = PeerClaim(parent, 'peer', [0, 1, 2, 3], held=False)  # stale: nobody holds its lock
        queue = parent / 'q4'
        queue_job(queue, 'echo $HIP_VISIBLE_DEVICES')
        assert run_peer_serve(queue, parent, host, 4)[0] == 0
        assert done_hips(queue) == {0, 1, 2, 3}, 'a claim file whose lock is not held is stale'
        assert 'excluded' not in (queue / 'serve.log').read_text()
    finally:
        peer.fh.close()


# A local serve of the real gpu-queue on the stand-in host, its memory holder the fake one.
PEER_SERVE = """import importlib.machinery, importlib.util, sys
from pathlib import Path
tool, fake, queue, parent, host, count = sys.argv[1:]
loader = importlib.machinery.SourceFileLoader('gpu_queue', tool)
gq = importlib.util.module_from_spec(importlib.util.spec_from_loader('gpu_queue', loader))
sys.modules['gpu_queue'] = gq
loader.exec_module(gq)
gq.GPU_HOLD = Path(fake)
gq.gpu_wait().KFD.update(topology_root=host + '/topology', process_root=host + '/procs')
args = gq.parse(['serve', queue, '--count', count, '--once', '--poll', '0.05', '--confirm', '1',
                 '--peers', parent])
args.gpu_wait_args = ['--amd-smi-metric-json', host + '/metric.json', '--amd-smi-bus-json',
                      host + '/bus.json', '--host-lock', '']
sys.exit(gq.serve(args, gq.Store(queue), Path(queue) / 'serve.log'))
"""


def start_peer_serve(root: Path, queue: Path, parent: Path, host: Path, count: int) -> subprocess.Popen:
    fake = root / 'fake-gpu-hold.py'
    fake.write_text(FAKE_HOLDER)
    return subprocess.Popen([sys.executable, '-c', PEER_SERVE, str(HERE / 'gpu-queue'), str(fake), str(queue),
                             str(parent), str(host), str(count)], stdout=subprocess.DEVNULL,
                            stderr=(root / f'{queue.name}.err').open('w'), start_new_session=True)


def stop_serves(serves: list) -> None:
    for serve in serves:
        if serve.poll() is None:
            serve.terminate()  # the serve stops its holder on SIGTERM
            serve.wait(30)
        if group_alive(serve.pid):
            os.killpg(serve.pid, signal.SIGKILL)


def test_two_serves_with_peers_claim_disjoint_pairs(tmp=None):
    root = Path(tmp or tempfile.mkdtemp())
    host, parent = fake_host(root / 'host'), root / 'queues'
    queues = [parent / 'a', parent / 'b']
    go = root / 'go'
    for q in queues:  # each job reports its GPUs, then holds the claim until `go` exists
        queue_job(q, f'echo $HIP_VISIBLE_DEVICES > {root}/{q.name}.hip; while [ ! -e {go} ]; do sleep 0.05; done')
    serves = []
    try:
        serves = [start_peer_serve(root, q, parent, host, 2) for q in queues]
        hips = [root / 'a.hip', root / 'b.hip']
        assert wait_until(lambda: all(h.exists() and h.read_text().strip() for h in hips)), \
            [(q / 'serve.log').read_text() for q in queues if (q / 'serve.log').exists()]
        a, b = ({int(i) for i in h.read_text().split(',')} for h in hips)
        assert len(a) == len(b) == 2 and not a & b and a | b == {0, 1, 2, 3}, (a, b)
        _, listing = quiet(gq.status, argparse.Namespace(dir=str(queues[0])))
        assert f'claim: HIP {hips[0].read_text().strip()} (amd-smi ' in listing and 'serve pid' in listing, listing
        go.touch()
        assert [s.wait(60) for s in serves] == [0, 0]
        _, listing = quiet(gq.status, argparse.Namespace(dir=str(queues[0])))
        assert 'claim: HIP' not in listing, 'a released claim is stale and not shown'
    finally:
        stop_serves(serves)


def test_serve_waits_while_peers_hold_all_gpus_and_claims_after_they_release(tmp=None):
    root = Path(tmp or tempfile.mkdtemp())
    host, parent = fake_host(root / 'host'), root / 'queues'
    queue = parent / 'q'
    queue_job(queue, 'echo $HIP_VISIBLE_DEVICES')
    peers = [PeerClaim(parent, 'p1', [0, 1]), PeerClaim(parent, 'p2', [2, 3])]
    serves = []
    try:
        serves = [start_peer_serve(root, queue, parent, host, 2)]
        log = queue / 'serve.log'
        assert wait_until(lambda: log.exists() and log.read_text().count('excluded from this wait') == 2), \
            log.read_text() if log.exists() else 'no log'
        time.sleep(0.5)
        assert serves[0].poll() is None and 'claimed HIP' not in log.read_text(), 'no GPU is free to claim'
        assert gq.probe_claim(queue / gq.CLAIM) is None and not list((queue / 'done').glob('*.sh'))
        peers[0].release()  # p1's GPUs, HIP 0 and 1, become candidates
        assert serves[0].wait(60) == 0, log.read_text()
        assert done_hips(queue) == {0, 1}
        assert 'peer p1 released its claim' in log.read_text()
    finally:
        for peer in peers:
            peer.fh.close()
        stop_serves(serves)


def test_overlapping_claims_the_later_one_retreats(tmp=None):
    root = Path(tmp or tempfile.mkdtemp())
    host, parent = fake_host(root / 'host'), root / 'queues'
    saved = gq.claim_time

    def race(peer_name: str, peer_time: float, ours: float = 200.0):
        """A serve whose wait ignores the peer's claim (the two picked the same free pair at once)."""
        picks = iter(['1,3', '2,0'])
        waits: list[str] = []
        queue = parent / f'q-{peer_name}-{peer_time}'
        peer = PeerClaim(parent, peer_name, [1, 3], when=peer_time)  # amd-smi 0,1
        gq.claim_time = lambda: ours
        try:
            queue_job(queue, 'echo $HIP_VISIBLE_DEVICES')
            assert run_peer_serve(queue, parent, host, 2,
                                  wait=lambda _a, _l: waits.append('wait') or next(picks))[0] == 0
        finally:
            gq.claim_time = saved
            peer.release()
        return len(waits), done_hips(queue), (queue / 'serve.log').read_text()

    waits, hips, log = race('peer', 100.0)  # the peer claimed first: we give the GPUs up
    assert (waits, hips) == (2, {2, 0}) and 'mine is later: retreating' in log and 'retreat: released' in log, log
    waits, hips, log = race('peer', 300.0)  # we claimed first: we keep them
    assert (waits, hips) == (1, {1, 3}) and 'mine is earlier: keeping it' in log and 'retreat' not in log, log
    waits, hips, log = race('a-peer', 200.0)  # same time: the larger DIR name loses
    assert (waits, hips) == (2, {2, 0}) and 'retreating' in log, log
    waits, hips, log = race('z-peer', 200.0)
    assert (waits, hips) == (1, {1, 3}) and 'keeping it' in log, log
    # A peer whose GPUs do not overlap is no reason to retreat.
    queue = parent / 'q-disjoint'
    peer = PeerClaim(parent, 'other', [0, 2], when=1.0)
    try:
        queue_job(queue, 'echo $HIP_VISIBLE_DEVICES')
        assert run_peer_serve(queue, parent, host, 2, wait=lambda _a, _l: '1,3')[0] == 0
    finally:
        peer.release()
    assert 'overlap' not in (queue / 'serve.log').read_text() and done_hips(queue) == {1, 3}


def test_a_retreating_or_released_claim_leaves_no_claim_file(tmp=None):
    root = Path(tmp or tempfile.mkdtemp())
    host, parent = fake_host(root / 'host'), root / 'queues'
    saved = gq.claim_time
    queue = parent / 'q'
    claim_file = queue / gq.CLAIM
    seen: list[str] = []

    def wait(_args, _log):
        # The second wait follows the retreat: no claim file may remain of the first claim.
        seen.append('file' if claim_file.exists() else 'no file')
        return ['1,3', '2,0'][len(seen) - 1]
    peer = PeerClaim(parent, 'peer', [1, 3], when=100.0)  # earlier than ours, on the same GPUs
    gq.claim_time = lambda: 200.0
    try:
        queue_job(queue, 'echo $HIP_VISIBLE_DEVICES')
        assert run_peer_serve(queue, parent, host, 2, wait=wait)[0] == 0
    finally:
        gq.claim_time = saved
        peer.release()
    assert seen == ['no file', 'no file'], seen
    assert 'retreat: released' in (queue / 'serve.log').read_text()
    assert done_hips(queue) == {2, 0}
    assert not claim_file.exists(), 'the queue emptied: the released claim leaves no file'
    # While the claim is kept (a job runs in DIR/running), the file is there; at the end it is gone.
    queue2 = parent / 'q2'
    queue_job(queue2, 'cp ../claim ../claim.during; true')
    assert run_peer_serve(queue2, parent, host, 2, wait=lambda _a, _l: '2,0')[0] == 0
    during = gq.read_claim((queue2 / 'claim.during').read_text())
    assert during and during['hip'] == [2, 0], during
    assert not (queue2 / gq.CLAIM).exists()
    # A claim file left by a serve that died has no lock held: still ignored by probes and status.
    queue3 = parent / 'q3'
    PeerClaim(queue3.parent, 'q3', [0, 1], held=False)
    assert (queue3 / gq.CLAIM).exists() and gq.probe_claim(queue3 / gq.CLAIM) is None
    assert gq.peer_claims(str(parent), parent / 'other') == []
    _, listing = quiet(gq.status, argparse.Namespace(dir=str(queue3)))
    assert 'claim: HIP' not in listing, listing
    # Releasing twice, or after the file was removed by hand, is harmless.
    claim = gq.Claim(queue2)
    claim.take('1,3', [0, 1])
    assert (queue2 / gq.CLAIM).exists()
    (queue2 / gq.CLAIM).unlink()
    claim.release()
    claim.release()
    assert not (queue2 / gq.CLAIM).exists()


def test_without_peers_nothing_changes(tmp=None):
    root = Path(tmp or tempfile.mkdtemp())
    saved_env = os.environ.pop('GPU_QUEUE_PEERS', None)
    try:
        args = gq.parse(['serve', str(root / 'q'), '--count', '2'])
        assert args.peers is None
        calls = []
        saved_run = subprocess.run

        class Done:
            returncode, stdout, stderr = 0, '1,3\n', ''
        subprocess.run = lambda cmd, **kw: calls.append(cmd) or Done()
        try:
            assert gq.wait_for_gpus(args, root / 'serve.log') == '1,3'
        finally:
            subprocess.run = saved_run
        assert calls == [[sys.executable, str(gq.GPU_WAIT), '2', '--hip', '--idle-by', 'usage', '--poll', '1',
                          '--confirm', '2', '--timeout', gq.NO_TIME_LIMIT, '--log', str(root / 'serve.log')]], calls
        queue = root / 'q'
        queue_job(queue, 'true')
        claims: list[str] = []
        assert serve_once(queue, root / 'serve.log', claims)[0] == 0 and claims == ['claim']
        assert not (queue / gq.CLAIM).exists(), 'no claim file without --peers'
        assert gq.wait_argv(gq.parse(['add', 'q', '--', 'true'])) == []
        # The environment variable stands in for --peers; the flag overrides it; a container serve ignores it.
        os.environ['GPU_QUEUE_PEERS'] = str(root / 'env')
        assert gq.parse(['serve', 'q', '--count', '2']).peers == str(root / 'env')
        assert gq.parse(['serve', 'q', '--count', '2', '--peers', str(root / 'flag')]).peers == str(root / 'flag')
        assert gq.parse(['serve', 'q', '--count', '2', '--container', 'c']).peers is None
        started = []
        quiet(gq.add, gq.parse(['add', str(root / 'q2'), '--count', '2', '--', 'true']),
              spawn=lambda _q, count, *rest: started.append((count, rest)) or 4242)
        assert started == [(2, ('--peers', str(root / 'env')))], started
        try:
            quiet(gq.main, ['serve', str(root / 'q3'), '--count', '2', '--container', 'c', '--peers', str(root)])
        except SystemExit as error:
            assert error.code == 2
        else:
            raise AssertionError('--peers with --container must be refused')
    finally:
        os.environ.pop('GPU_QUEUE_PEERS', None)
        if saved_env is not None:
            os.environ['GPU_QUEUE_PEERS'] = saved_env


if __name__ == '__main__':
    test_queue_runs_back_to_back_in_one_claim()
    test_empty_queue_claims_nothing_and_recovers_interrupted_jobs()
    test_add_rejects_bad_names()
    test_reclaim_runs_only_after_a_timed_out_wait()
    test_reclaim_needs_a_host_serve()
    test_holder_listing_finds_kfd_openers_and_never_pid_1()
    test_status_shows_waits_and_flags_a_queue_with_no_serve()
    test_one_serve_per_queue_and_add_starts_one()
    test_once_serve_takes_a_job_queued_as_it_stops()
    test_stop_signal_stops_the_holder_group_and_leaves_the_job()
    test_memory_hold_stop_ends_its_group_and_is_idempotent()
    test_an_exception_while_draining_stops_the_holder()
    test_container_lock_holder_keeps_the_lock_until_stdin_closes()
    test_hold_options_reach_the_holder_and_add_passes_them_to_the_serve_it_starts()
    test_peer_held_claim_excludes_its_gpus_and_a_stale_one_is_ignored()
    test_two_serves_with_peers_claim_disjoint_pairs()
    test_serve_waits_while_peers_hold_all_gpus_and_claims_after_they_release()
    test_overlapping_claims_the_later_one_retreats()
    test_a_retreating_or_released_claim_leaves_no_claim_file()
    test_without_peers_nothing_changes()
    print('ok')
