"""DNS sketch primitives from dns_amp/8.1_final_evaluation at f0604fb."""
import math, heapq, hashlib
from array import array
def stable_hash128(key, seed, person):
    seed_bytes = int(seed).to_bytes(16, byteorder="little", signed=False)
    digest = hashlib.blake2b(
        key, digest_size=16, key=seed_bytes, person=person[:16]
    ).digest()
    return int.from_bytes(digest[:8], "little"), int.from_bytes(digest[8:], "little")


class CountMinSketch:
    """Count-Min Sketch with deterministic double hashing and uint64 counters."""

    def __init__(self, width, depth, seed, label):
        self.width = width
        self.depth = depth
        self.seed = seed
        self.label = label.encode("ascii")[:16]
        self.rows = [array("Q", [0]) * width for _ in range(depth)]
        self.total = 0

    def _indices(self, key):
        h1, h2 = stable_hash128(key, self.seed, b"cms_" + self.label)
        h2 |= 1
        for row in range(self.depth):
            yield (h1 + row * h2) % self.width

    def update(self, key):
        for row, index in zip(self.rows, self._indices(key)):
            row[index] += 1
        self.total += 1

    def estimate(self, key):
        return min(row[index] for row, index in zip(self.rows, self._indices(key)))


class HyperLogLog:
    """Small HyperLogLog cardinality estimator."""

    def __init__(self, precision, seed, label):
        self.precision = precision
        self.m = 1 << precision
        self.seed = seed
        self.label = label.encode("ascii")[:16]
        self.registers = bytearray(self.m)

    def update(self, key):
        seed_bytes = int(self.seed).to_bytes(16, byteorder="little", signed=False)
        digest = hashlib.blake2b(
            key, digest_size=8, key=seed_bytes, person=b"hll_" + self.label
        ).digest()
        value = int.from_bytes(digest, "big")
        index = value >> (64 - self.precision)
        remaining_bits = 64 - self.precision
        remainder = value & ((1 << remaining_bits) - 1)
        rank = remaining_bits + 1 if remainder == 0 else remaining_bits - remainder.bit_length() + 1
        if rank > self.registers[index]:
            self.registers[index] = rank

    def estimate(self):
        m = self.m
        if m == 16:
            alpha = 0.673
        elif m == 32:
            alpha = 0.697
        elif m == 64:
            alpha = 0.709
        else:
            alpha = 0.7213 / (1.0 + 1.079 / m)

        inverse_sum = sum(2.0 ** (-register) for register in self.registers)
        raw = alpha * m * m / inverse_sum
        zero_registers = self.registers.count(0)
        if raw <= 2.5 * m and zero_registers:
            return m * math.log(m / zero_registers)

        # Large-range correction for a 64-bit hash space.
        hash_space = float(2 ** 64)
        if raw > hash_space / 30.0 and raw < hash_space:
            return -hash_space * math.log1p(-raw / hash_space)
        return raw


class SpaceSaving:
    """Space-Saving frequent-item candidate table with a lazy min-heap."""

    def __init__(self, capacity):
        self.capacity = capacity
        self.counts = {}
        self.errors = {}
        self.versions = {}
        self.heap = []
        self.sequence = 0

    def _push(self, key, count):
        self.sequence += 1
        self.versions[key] = self.sequence
        heapq.heappush(self.heap, (count, self.sequence, key))

    def _pop_valid_min(self):
        while self.heap:
            count, version, key = heapq.heappop(self.heap)
            if (self.versions.get(key) == version
                    and self.counts.get(key) == count):
                return count, key
        raise RuntimeError("Space-Saving heap unexpectedly became empty")

    def update(self, key):
        if key in self.counts:
            new_count = self.counts[key] + 1
            self.counts[key] = new_count
            self._push(key, new_count)
            return

        if len(self.counts) < self.capacity:
            self.counts[key] = 1
            self.errors[key] = 0
            self._push(key, 1)
            return

        minimum, old_key = self._pop_valid_min()
        del self.counts[old_key]
        del self.errors[old_key]
        del self.versions[old_key]
        new_count = minimum + 1
        self.counts[key] = new_count
        self.errors[key] = minimum
        self._push(key, new_count)


class FrequencySketch:
    def __init__(self, width, depth, topk, seed, label):
        self.cms = CountMinSketch(width, depth, seed, label)
        self.candidates = SpaceSaving(topk)

    def update(self, key):
        self.cms.update(key)
        self.candidates.update(key)

    def candidate_estimates(self):
        estimates = []
        for key, ss_count in self.candidates.counts.items():
            # Both structures overestimate or upper-bound candidate frequency;
            # taking the smaller estimate is a practical conservative choice.
            estimate = min(self.cms.estimate(key), ss_count)
            estimates.append((key, float(estimate)))
        estimates.sort(key=lambda item: item[1], reverse=True)
        return estimates

    def top_share(self, total_packets):
        if total_packets <= 0 or not self.candidates.counts:
            return 0.0
        top_estimate = max(value for _, value in self.candidate_estimates())
        return min(1.0, top_estimate / total_packets)


def estimate_entropy_from_sketch(freq_sketch, cardinality_sketch):
    """Candidate-based Shannon entropy estimate with a uniform residual tail."""
    total = freq_sketch.cms.total
    if total <= 0:
        return 0.0

    distinct_estimate = cardinality_sketch.estimate()
    distinct = max(1, int(round(distinct_estimate)))
    candidates = freq_sketch.candidate_estimates()
    if not candidates:
        return 0.0

    selected = candidates[:min(len(candidates), distinct)]
    values = [max(0.0, value) for _, value in selected]
    mass = sum(values)

    # CMS/Space-Saving estimates can overcount because of collisions/errors.
    # Normalize candidate mass if it exceeds the known packet total.
    if mass > total:
        scale = total / mass
        values = [value * scale for value in values]
        mass = float(total)

    result = 0.0
    for value in values:
        if value > 0:
            probability = value / total
            result -= probability * math.log2(probability)

    residual_mass = max(0.0, total - mass)
    unseen_distinct = max(0, distinct - len(values))
    if residual_mass > 0 and unseen_distinct > 0:
        probability = residual_mass / (unseen_distinct * total)
        if probability > 0:
            result -= unseen_distinct * probability * math.log2(probability)
    elif residual_mass > 0 and values:
        # If HLL says all distinct keys are already represented, distribute the
        # residual over the represented keys rather than inventing another key.
        normalized = [value / mass for value in values] if mass else []
        result = -sum(p * math.log2(p) for p in normalized if p > 0)

    return max(0.0, result)
