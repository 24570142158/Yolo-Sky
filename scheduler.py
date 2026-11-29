"""CPU-first, bounded scheduling for separately captured frames (one request per device)."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from time import monotonic


class FrameScheduler:
    def __init__(self, cpu, gpu_factory, target, gpu_limit, conf):
        self.cpu, self.factory, self.gpu = cpu, gpu_factory, None
        self.period, self.limit, self.conf = 1 / target, gpu_limit, conf
        self.pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix='predict')
        self.loading = None
        self.jobs = {}
        self.reset()

    def reset(self):
        # In-flight requests cannot be cancelled. Retire them without publishing.
        self.epoch = object()
        self.pending = deque()
        self.samples = deque()
        self.cpu_time = 0
        self.cpu_samples = 0
        self.next_cpu = self.next_gpu = self.next_display = 0
        self.credit_time = None
        self.credit = 0
        self.last_gpu_use = monotonic()

    def poll(self, now):
        if self.loading is not None and self.loading.done():
            try:
                self.gpu = self.loading.result()
                print(f'辅助设备: {self.gpu.device_name}', flush=True)
            except Exception as exc:
                self.disable_gpu(exc)
            self.loading = None
        for lane, (job, epoch, started, entry) in list(self.jobs.items()):
            if not job.done():
                continue
            del self.jobs[lane]
            try:
                entry[2] = job.result()
            except Exception as exc:
                if lane == 'CPU':
                    raise
                self.disable_gpu(exc)
            entry[3] = True
            if epoch is self.epoch and lane == 'CPU':
                elapsed = now - started
                self.cpu_time = elapsed if not self.cpu_samples else .8*self.cpu_time + .2*elapsed
                self.cpu_samples += 1
        if self.gpu is not None and 'GPU' not in self.jobs and now-self.last_gpu_use > 30:
            self.gpu = None  # return inference memory to other applications during extended idle

    def disable_gpu(self, exc):
        print(f'GPU 辅助不可用，本次继续仅用 CPU: {exc}', flush=True)
        self.factory = self.gpu = None

    def lane(self, now):
        # Track the actual target shortfall (including source/polling delays), not
        # just kernel time. Never accrue a backlog while paused or under overload.
        if self.credit_time is not None:
            self.credit = min(2., self.credit + (now-self.credit_time)/self.period)
        self.credit_time = now
        if 'CPU' not in self.jobs and now >= self.next_cpu:
            return 'CPU'
        if (self.factory is None or not self.limit or self.cpu_samples < 8 or
                self.cpu_time <= self.period or 'CPU' not in self.jobs or
                'GPU' in self.jobs or self.credit < .95 or now < self.next_gpu):
            return None
        return 'GPU'

    def submit(self, lane, frame, started):
        # Called only with a distinct source frame. Lazy GPU compilation never blocks CPU.
        if lane == 'GPU' and self.gpu is None:
            if self.loading is None:
                self.loading = self.pool.submit(self.factory)
                print('CPU 单独未达标，后台准备 GPU 辅助。', flush=True)
            return False
        if lane == 'CPU':
            model = self.cpu
            self.next_cpu = started + self.period
        else:
            model = self.gpu
            # Only make up the estimated shortfall; don't chase 10 FPS by flooding hloc's GPU.
            self.next_gpu = started + 1/self.limit
            self.last_gpu_use = started
        self.credit = max(-1., self.credit - 1.)
        entry = [started, lane, None, False]
        self.pending.append(entry)
        self.jobs[lane] = (self.pool.submit(model.predict, frame, self.conf), self.epoch, started, entry)
        return True

    def take(self, now):
        # Publish in capture order even when the faster device finishes second frame first.
        # A hung helper cannot indefinitely hide newer CPU detections.
        while self.pending:
            started, lane, boxes, done = self.pending[0]
            if now-started > max(.5, 3*self.period) and len(self.pending) > 1:
                self.pending.popleft()
                continue
            if not done or now < self.next_display:
                return None
            self.pending.popleft()
            if boxes is None or now-started > 1:
                continue
            self.next_display = now + min(.035, self.period/2)
            self.samples.append((now, lane))
            while self.samples and self.samples[0][0] < now-4:
                self.samples.popleft()
            # Count intervals between distinct published predictions, not overlay repaints.
            span = now-self.samples[0][0]
            rates = [sum(l == k for _, l in list(self.samples)[1:])/span if span else 0
                     for k in ('CPU', 'GPU')]
            return boxes, rates
        return None

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)
