"""SYN handshake state from syn_flood/extract.py at f0604fb."""
from dataclasses import dataclass
from collections import deque
MASK = 0xffffffff
@dataclass
class Attempt:
    packets: int = 1
    server_next: int = None
    answered: bool = False
    done: bool = False


class Handshakes:
    def __init__(self, timeout):
        self.timeout = timeout
        self.pending = {}
        self.deadlines = deque()

    def expire(self, limit, epoch, inclusive=True):
        while self.deadlines:
            deadline, key, attempt = self.deadlines[0]
            if deadline > limit or (deadline == limit and not inclusive):
                break
            self.deadlines.popleft()
            if self.pending.get(key) is attempt:
                del self.pending[key]
            epoch.expired += 1
            epoch.completed += attempt.done
            if not attempt.answered:
                epoch.unanswered += attempt.packets

    def observe(self, t, ip, tcp, inbound, epoch):
        flags = tcp.flags
        if inbound and flags.S and not flags.A:
            key = (ip.src, tcp.sport, tcp.dport, (tcp.seq + 1) & MASK)
            attempt = self.pending.get(key)
            if attempt is None:
                attempt = Attempt()
                self.pending[key] = attempt
                self.deadlines.append((t + self.timeout, key, attempt))
            else:
                attempt.packets += 1
                epoch.repeats += 1
        elif not inbound and flags.A and (flags.S or flags.R):
            key = (ip.dst, tcp.dport, tcp.sport, tcp.ack)
            attempt = self.pending.get(key)
            if attempt:
                attempt.answered = True
                if flags.R:
                    del self.pending[key]
                else:
                    attempt.server_next = (tcp.seq + 1) & MASK
        elif inbound and flags.A and not flags.S:
            key = (ip.src, tcp.sport, tcp.dport, tcp.seq)
            attempt = self.pending.get(key)
            if attempt and (flags.R or tcp.ack == attempt.server_next):
                attempt.done = not flags.R
                del self.pending[key]
