"""Fake colab CLI for offline tests: sessions live under FAKE_COLAB_DIR, exec runs the shipped code against a stand-in /content."""
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time

D = os.environ['FAKE_COLAB_DIR']
TESTS = os.path.dirname(os.path.abspath(__file__))
SESS = os.path.join(D, 'sessions.json')
REFUSE = ('bash', 'gcc', 'curl', 'wget', 'mount', 'nvidia-smi')


def note(path, obj):
    with open(os.path.join(D, path), 'a') as f:
        f.write(json.dumps(dict(obj, t=time.time(), pid=os.getpid())) + '\n')


def sessions():
    try:
        with open(SESS) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def save(s):
    tmp = f'{SESS}.{os.getpid()}'
    with open(tmp, 'w') as f:
        json.dump(s, f)
    os.replace(tmp, SESS)


def vm(name):
    return os.path.join(D, 'vms', name)


def rewrite(cmd, name):
    """Maps VM paths into the fake VM dir and swaps boot.sh for a harmless stand-in; refuses anything else heavy."""
    cmd = cmd.replace('bash vm/boot.sh', '{} {}'.format(sys.executable, os.path.join(TESTS, 'fake_boot.py')))
    cmd = cmd.replace('/content', os.path.join(vm(name), 'content')).replace('/root/', os.path.join(vm(name), 'root') + '/')
    if any(re.search(rf'(^|[\s;&(]){w}\b', cmd) for w in REFUSE):
        raise SystemExit('fake colab refuses to run: ' + cmd)
    return cmd


def kill_vm(name):
    pg = os.path.join(vm(name), 'content', 'res', 'boot.pgid')
    try:
        os.killpg(int(open(pg).read()), signal.SIGKILL)
    except (OSError, ValueError):
        pass


def main():
    a = sys.argv[1:]
    if a[:1] == ['--auth']:
        a = a[2:]
    note('calls.log', {'argv': a})
    cmd, rest = a[0], a[1:]
    name = rest[rest.index('-s') + 1] if '-s' in rest else None
    pos = [x for i, x in enumerate(rest) if not x.startswith('-') and (i == 0 or rest[i - 1] not in ('-s', '-i', '--timeout', '--gpu'))]
    s = sessions()
    if cmd == 'version':
        print('Version: {}'.format(os.environ.get('FAKE_COLAB_VERSION', '0.8.1')))
    elif cmd == 'usage':
        if os.environ.get('FAKE_USAGE_FAIL'):
            print('[colab] Warning: failed to fetch compute-unit info: 401', file=sys.stderr)
            return 1
        print(
            f"Current balance: {os.environ.get('FAKE_BALANCE', '300.00')} compute units\n"
            f"Usage rate: {12.35 * len(s):.2f}/hr\n"
            f"Active assignments: {len(s)}"
        )
    elif cmd == 'sessions':
        if not s:
            print('[colab] No active sessions found on server.')
        for n in s:
            print(f'[{n}] fake-endpoint-{n} | Hardware: NVIDIA G4 | Shape: Standard | Variant: GPU')
    elif cmd == 'new':
        if name in s:
            print(f'[colab] Session {name} already exists.')
            return 1
        fail_n = int(os.environ.get('FAKE_ALLOC_FAILS', '0') or '0')
        if fail_n > 0:
            cnt_path = os.path.join(D, 'alloc_fails.txt')
            seen = int(open(cnt_path).read().strip()) if os.path.exists(cnt_path) else 0
            if seen < fail_n:
                open(cnt_path, 'w').write(str(seen + 1))
                print('[colab] Error: no G4 backend currently available', file=sys.stderr)
                return 1
        os.makedirs(os.path.join(vm(name), 'content'), exist_ok=True)
        os.makedirs(os.path.join(vm(name), 'root'), exist_ok=True)
        s[name] = {'created': time.time(), 'gpu': rest[rest.index('--gpu') + 1] if '--gpu' in rest else None}
        save(s)
        print(f"[colab] Creating session '{name}'...\n[colab] Session READY.")
    elif cmd == 'upload':
        if name not in s:
            print(f"[colab] Session '{name}' not found.")
            return 1
        dest = rewrite(pos[1], name)
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        shutil.copyfile(pos[0], dest)
        print(f"[colab] Uploaded '{pos[0]}' to '{pos[1]}'")
    elif cmd == 'exec':
        if name not in s:
            print(f"[colab] Session '{name}' not found.")
            return 1
        code = sys.stdin.read()
        real = subprocess.run
        subprocess.run = lambda c, *x, **kw: real(rewrite(c, name), *x, **kw)
        exec(compile(code, '<colab exec>', 'exec'), {'__name__': '__main__'})
    elif cmd == 'stop':
        if name not in s:
            print(f"[colab] Session '{name}' not found.")
            return 0
        kill_vm(name)
        del s[name]
        save(s)
        print(f"[colab] Stopping session '{name}'...")
    elif cmd == 'ssh' and '--proxy-mode' in rest:
        if name not in s:
            note('violations.log', {'what': 'proxy-mode for a missing session would auto-create it', 'name': name})
            print(f"[colab] Creating runtime '{name}'...", file=sys.stderr, flush=True)
            return 1
        while name in sessions():
            time.sleep(0.2)
    else:
        print(f'fake colab: unsupported {a}', file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
