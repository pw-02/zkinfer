from collections import deque
import math
from typing import Iterable, List, Optional

from zkinfer.runtime.models import NodeResources, ProofJob
from zkinfer.runtime.resource_profiles import max_stage_memory_gb


PEAK_POLICIES = frozenset({'peak_fifo', 'peak_lpt', 'srw', 'request_priority'})


def remaining_score(work, concurrency, memory, policy):
    """Work contains (remaining seconds, reserved GiB) pairs."""
    total = sum(t for t, _ in work)
    if policy == 'srw':
        return total
    return max(total / max(1, concurrency), max((t for t, _ in work), default=0),
               sum(t * m for t, m in work) / max(memory, 1e-9))


class JobScheduler:
    """Request-fair coordinator scheduler for whole-job placement.

    The coordinator decides which queued proof job should be leased to a polling
    node. It deliberately does not perform stage-level packing. ``resource_aware``
    uses historical memory only to reject jobs whose predicted peak cannot fit on
    the machine at all. Once a job is leased, the node-local admission controller
    decides when memory-intensive stages may execute using live node state.
    """

    def __init__(self, policy: str = "fifo"):
        self.policy = (policy or "fifo").lower()
        if self.policy not in {"fifo", "lpt", "resource_aware"} | PEAK_POLICIES:
            raise ValueError(f"Unsupported scheduling policy: {self.policy}")
        self.request_scores = {}
        self._queue: List[ProofJob] = []
        self._request_order: deque[str] = deque()

    def add_jobs(self, jobs: Iterable[ProofJob]) -> None:
        for job in jobs:
            self.requeue(job)

    def next_job(self, node: Optional[NodeResources] = None) -> Optional[ProofJob]:
        if not self._queue:
            return None
        node = node or NodeResources(node_id="unknown")
        candidate_index = self._select_index(node)
        if candidate_index is None:
            return None
        job = self._queue.pop(candidate_index)
        request_id = job.inference_request_id
        self._request_order.remove(request_id)
        if any(item.inference_request_id == request_id for item in self._queue):
            self._request_order.append(request_id)
        return job

    def requeue(self, job: ProofJob) -> None:
        if job.inference_request_id not in self._request_order:
            self._request_order.append(job.inference_request_id)
        self._queue.append(job)

    def _select_index(self, node: NodeResources) -> Optional[int]:
        feasible = [
            (idx, job)
            for idx, job in enumerate(self._queue)
            if self._fits_node(job, node)
        ]
        if not feasible:
            return None

        request_ids = {job.inference_request_id for _, job in feasible}
        chosen_request = next(
            request_id for request_id in self._request_order if request_id in request_ids
        )
        if self.policy in {"srw", "request_priority"}:
            chosen_request = min((rid for rid in self._request_order if rid in request_ids),
                                 key=lambda rid: self.request_scores.get(rid, math.inf))
        candidates = [
            item for item in feasible if item[1].inference_request_id == chosen_request
        ]

        if self.policy in {"fifo", "peak_fifo"}:
            return min(candidates, key=lambda item: item[0])[0]

        # Both policies prioritize duration within the selected request.
        # Resource-aware differs in its machine-feasibility check.
        return max(
            candidates,
            key=lambda item: (max(0.0, float(item[1].predicted_duration_s or 0.0)), -item[0]),
        )[0]

    @staticmethod
    def _profiled_peak_memory_gb(job: ProofJob) -> float:
        predicted_peak = max_stage_memory_gb(job.profiling_data)
        if predicted_peak <= 0.0:
            predicted_peak = max(0.0, float(job.predicted_peak_memory_gb or 0.0))
        return predicted_peak

    def _fits_node(self, job: ProofJob, node: NodeResources) -> bool:
        if self.policy in PEAK_POLICIES:
            required = float(job.predicted_peak_memory_gb or 0.0)
            return required > 0 and required <= node.memory_available_gb
        if self.policy != "resource_aware":
            # Baseline policies retain their original conservative whole-job
            # admission using the coordinator's attached peak estimate.
            required_memory = max(0.0, float(job.predicted_peak_memory_gb or 0.0))
            if required_memory > 0.0:
                return required_memory <= node.memory_available_gb
            return True

        predicted_peak = self._profiled_peak_memory_gb(job)

        # Do not lease known memory-consuming work to a node reporting no usable
        # memory. This also closes the short interval before local provisional
        # reservations become visible at the coordinator.
        if predicted_peak > 0.0 and node.memory_available_gb <= 0.0:
            return False

        # The coordinator performs only the hard machine-feasibility check. It
        # may lease a job whose eventual peak is larger than currently free RAM;
        # the node-local controller will hold that stage until it is safe.
        if predicted_peak > 0.0 and node.memory_total_gb > 0.0:
            return predicted_peak <= node.memory_total_gb

        # Older/partial node reports may omit total memory. In that case avoid
        # guessing that a known peak fits unless it is currently available.
        if predicted_peak > 0.0:
            return predicted_peak <= node.memory_available_gb
        return True

    def clear(self) -> None:
        self._queue.clear()
        self._request_order.clear()

    def empty(self) -> bool:
        return not self._queue

    def __len__(self) -> int:
        return len(self._queue)
