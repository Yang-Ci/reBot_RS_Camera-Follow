"""Package a committed change, or install it into an idle Jetson dashboard."""
import argparse
from contextlib import ExitStack
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import tarfile
import tempfile
import time
from urllib.request import urlopen


SERVICE = 'rebot-camera-follow.service'
MARKER = '.deployed-revision'


def digest(data):
    return None if data is None else hashlib.sha256(data).hexdigest()


def add_bytes(archive, name, data, mode=0o644):
    info = tarfile.TarInfo(name)
    info.size = len(data)
    info.mode = mode
    archive.addfile(info, io.BytesIO(data))


def package(base, revision, output):
    def git(*args):
        return subprocess.check_output(['git', *args])

    base, revision = (git('rev-parse', '--verify', ref + '^{commit}').decode().strip()
                      for ref in (base, revision))
    changes = git('diff', '--no-renames', '--raw', '--no-abbrev', '-z', base, revision).split(b'\0')
    files = {}
    with tarfile.open(output, 'x:gz') as archive:
        for header, raw_name in zip(changes[0::2], changes[1::2]):
            old_mode, mode, old_oid, oid, _ = header.lstrip(b':').decode().split()
            if not {old_mode, mode} <= {'100644', '100755', '000000'}:
                raise ValueError('Expected regular files: ' + os.fsdecode(raw_name))
            name = os.fsdecode(raw_name)
            old = git('cat-file', 'blob', old_oid) if old_mode != '000000' else None
            new = git('cat-file', 'blob', oid) if mode != '000000' else None
            files[name] = [digest(old), digest(new)]
            if new is not None:
                add_bytes(archive, 'files/' + name, new, int(mode, 8) & 0o777)
        manifest = {'base': base, 'revision': revision, 'files': files}
        add_bytes(archive, 'manifest.json', json.dumps(manifest).encode())
    print(f'{base[:8]} -> {revision[:8]} ({len(files)} files), {output}')


def replace(path, data, mode):
    if data is None:
        path.unlink(missing_ok=True)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(data)
            stream.flush()
            os.chmod(tmp, mode)
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def api(endpoint):
    with urlopen('http://127.0.0.1:18765/api/' + endpoint, timeout=3) as response:
        return json.load(response)


def idle():
    state = api('controller')
    if any(state[key] is not False for key in ('running', 'preview_running', 'stopping')):
        raise RuntimeError('Controller or preview in use')


def service(action):
    subprocess.run(['systemctl', '--user', action, SERVICE], check=True)


def start():
    service('start')
    for _ in range(35):
        try:
            idle()
            return
        except OSError:
            time.sleep(.3)
    raise RuntimeError('Dashboard did not become ready')


def install(bundle, repo):
    repo = repo.resolve()
    marker = repo / MARKER
    with ExitStack() as stack:
        archive = stack.enter_context(tarfile.open(bundle, 'r:gz'))
        manifest = json.load(archive.extractfile('manifest.json'))
        for name in ('.web_controller.lock', '.web_camera.lock'):
            lock = stack.enter_context((repo / 'logs' / name).open('a'))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        idle()
        if marker.exists() and marker.read_text().strip() != manifest['base']:
            raise RuntimeError('Installed revision differs from package base')

        changes = {}
        for name, (before, after) in manifest['files'].items():
            dst = repo / name
            if Path(name).is_absolute() or not dst.resolve().is_relative_to(repo) or dst.is_symlink():
                raise ValueError('Invalid deployment path: ' + name)
            old = dst.read_bytes() if dst.exists() else None
            member = archive.getmember('files/' + name) if after else None
            new = archive.extractfile(member).read() if member else None
            if digest(old) != before or digest(new) != after:
                raise RuntimeError('Unexpected file contents: ' + name)
            changes[dst] = (old, dst.stat().st_mode & 0o777 if dst.exists() else 0,
                            new, member.mode & 0o777 if member else 0)
        changes[marker] = (marker.read_bytes() if marker.exists() else None, 0o644,
                           (manifest['revision'] + '\n').encode(), 0o644)
        directory = Path.home() / '.local/state/rebot-follow/backups'
        directory.mkdir(parents=True, exist_ok=True)
        backup = directory / f'before-{manifest["revision"][:8]}-{time.time_ns()}.tar.gz'
        with tarfile.open(backup, 'x:gz') as save:
            for dst, (old, mode, _, _) in changes.items():
                if old is not None:
                    add_bytes(save, str(dst.relative_to(repo)), old, mode)
            add_bytes(save, 'deploy-manifest.json', json.dumps(manifest).encode())
        print('Backup', backup, flush=True)
        service('stop')
        try:
            for dst, (_, _, new, mode) in changes.items():
                replace(dst, new, mode)
                if digest(dst.read_bytes() if dst.exists() else None) != digest(new):
                    raise RuntimeError('Installed checksum mismatch: ' + str(dst))
            python = str(repo / '.venv-arm/bin/python')
            env = dict(os.environ, PYTHONPATH=str(repo), OPENBLAS_NUM_THREADS='1')
            for pattern in ('test_gravity_process.py', 'test_palm_identity.py', 'test_follow_safety.py',
                            'test_servo_components.py', 'test_hand_pipeline.py', 'test_palm_replay.py'):
                subprocess.run([python, '-m', 'unittest', 'discover', '-s', 'tests', '-p', pattern],
                               cwd=repo, env=env, check=True)
            start()
            presets = api('robot/presets')
            if 'revision' in presets and presets['revision'] != manifest['revision']:
                raise RuntimeError('Dashboard revision mismatch')
            print('Installed', manifest['revision'], 'Gemini 305', presets['gemini305']['configured'],
                  'controller and preview idle', flush=True)
        except BaseException:
            service('stop')
            for dst, (old, mode, _, _) in changes.items():
                replace(dst, old, mode)
            start()
            print('Restored previous release', flush=True)
            raise


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest='action', required=True)
    pack = commands.add_parser('package')
    pack.add_argument('--base', required=True)
    pack.add_argument('--revision', default='HEAD')
    pack.add_argument('bundle', type=Path)
    apply = commands.add_parser('install')
    apply.add_argument('bundle', type=Path)
    apply.add_argument('--repo', type=Path, default=Path.home() / 'reBot_RS_Camera-Follow')
    args = cli.parse_args()
    if args.action == 'package':
        package(args.base, args.revision, args.bundle)
    else:
        install(args.bundle, args.repo)
