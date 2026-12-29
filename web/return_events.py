"""Parse SDK status lines from this session only, without opening the CAN bus."""
import re

_THERMAL = re.compile(rb'\[thermal\] (warning|clear|return|disconnect) (J[1-7]) (\d{1,5}\.\d)')
_ZERO = re.compile(rb'^\[zero\] (checking|verified|complete|protecting|residual|fault|abort) (.+)$')
_FAILURES = {'residual', 'fault', 'abort'}


class ReturnEvents:
    def __init__(self):
        self._reset(None)

    def _reset(self, path):
        self.path = path
        self.offset = 0
        self.warnings = {}
        self.thermal_stop = self.zero = None
        self.verified = self.completed = self.failed = False

    def _line(self, line):
        match = _ZERO.match(line)
        if match:
            phase = match[1].decode()
            self.zero = {'phase': phase, 'message': match[2].decode('utf-8', 'replace')}
            if phase == 'verified':
                self.verified = True
            if phase == 'complete':
                self.completed = self.verified
            if phase in _FAILURES:
                self.failed = True
            return
        match = _THERMAL.search(line)
        if not match:
            return
        action, joint = match[1].decode(), match[2].decode()
        event = {'action': action, 'joint': joint, 'celsius': float(match[3])}
        if action == 'clear':
            self.warnings.pop(joint, None)
        elif action == 'warning':
            self.warnings[joint] = event
        elif action == 'disconnect' or not self.thermal_stop:
            self.thermal_stop = event

    def read(self, path, running):
        if path != self.path:
            self._reset(path)
        if path is None:
            return None
        try:
            with path.open('rb') as stream:
                stream.seek(self.offset)
                while True:
                    block = stream.read(65536)
                    # Do not interpret partial records from a live worker.
                    end = block.rfind(b'\n') + 1
                    if not running and len(block) < 65536:
                        end = len(block)
                    for line in block[:end].splitlines():
                        self._line(line)
                    self.offset += end or (len(block) if len(block) == 65536 else 0)
                    if len(block) < 65536:
                        break
                    stream.seek(self.offset)
        except OSError:
            return None
        if self.thermal_stop or not running:
            return self.thermal_stop
        return max(self.warnings.values(), key=lambda item: item['celsius'], default=None)

    @property
    def normal_return_complete(self):
        return (self.completed and not self.failed and not self.thermal_stop
                and self.zero is not None and self.zero['phase'] == 'complete')
