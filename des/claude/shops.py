"""FCFS multi-server shop with exponential service, and accumulators for time averages (SPEC_HABITAT 1.2)."""
import heapq
from collections import deque


class Shop:
    def __init__(self, servers, mu_per_h, capacity=None):
        self.servers, self.mu, self.capacity = servers, mu_per_h, capacity
        self.queue = deque()      # waiting items (FIFO)
        self.busy = 0
        self.t_last = 0.0
        self.area_n = 0.0         # integral of number in system
        self.area_busy = 0.0      # integral of busy servers
        self.area_full = 0.0      # time with n_in_system >= capacity
        self.peak = 0

    @property
    def n_in_system(self):
        return self.busy + len(self.queue)

    def has_space(self):
        return self.capacity is None or self.n_in_system < self.capacity

    def advance(self, t):
        dt = t - self.t_last
        if dt > 0:
            self.area_n += dt * self.n_in_system
            self.area_busy += dt * self.busy
            if self.capacity is not None and self.n_in_system >= self.capacity:
                self.area_full += dt
        self.t_last = t

    def reset_accumulators(self, t):
        self.advance(t)
        self.area_n = self.area_busy = self.area_full = 0.0
        self.peak = self.n_in_system

    def note_peak(self):
        self.peak = max(self.peak, self.n_in_system)

    def arrive(self, t, item, rng):
        """Item arrives at t. Returns the completion time if service starts now, else None (queued)."""
        self.advance(t)
        if self.busy < self.servers:
            self.busy += 1
            self.note_peak()
            return t + rng.exponential(1 / self.mu), item
        self.queue.append(item)
        self.note_peak()
        return None

    def complete(self, t, rng):
        """A service finishes at t. Returns (next_completion_time, next_item) if a queued item starts, else None."""
        self.advance(t)
        self.busy -= 1
        if self.queue:
            item = self.queue.popleft()
            self.busy += 1
            return t + rng.exponential(1 / self.mu), item
        return None


def shop_harness(lam_per_h, mu_per_h, servers, T_h, rng):
    """Standalone M/M/c check (V2): mean sojourn time of customers that complete by T_h."""
    shop = Shop(servers, mu_per_h)
    ev, seq = [], 0
    heapq.heappush(ev, (rng.exponential(1 / lam_per_h), 0, "arr", None)); seq = 1
    arrival_time, soj = {}, []
    cid = 0
    while ev:
        t, _, kind, item = heapq.heappop(ev)
        if t > T_h:
            break
        if kind == "arr":
            arrival_time[cid] = t
            r = shop.arrive(t, cid, rng)
            if r:
                heapq.heappush(ev, (r[0], seq, "dep", r[1])); seq += 1
            cid += 1
            heapq.heappush(ev, (t + rng.exponential(1 / lam_per_h), seq, "arr", None)); seq += 1
        else:
            soj.append(t - arrival_time.pop(item))
            r = shop.complete(t, rng)
            if r:
                heapq.heappush(ev, (r[0], seq, "dep", r[1])); seq += 1
    return sum(soj) / len(soj)
