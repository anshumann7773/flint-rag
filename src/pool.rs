//! Shares work between processor cores.
//!
//! A language model runs hundreds of short jobs per word, so starting threads each time would cost
//! more than the jobs. The helpers therefore stay alive and wait for the next job. On a computer
//! they are normal threads, in a browser they are web workers that share the same memory.

use std::cell::{Cell, UnsafeCell};
use std::sync::atomic::{AtomicUsize, Ordering::*};
use std::sync::{Condvar, Mutex};

type Job = *const (dyn Fn(usize) + Sync);

struct Pool {
    helpers: AtomicUsize,
    /// Goes up by one for every job. Helpers watch this number.
    round: AtomicUsize,
    job: UnsafeCell<Option<Job>>,
    tasks: AtomicUsize,
    next: AtomicUsize,
    busy: AtomicUsize,
    sleep: Mutex<()>,
    wake: Condvar,
    /// Only one job at a time.
    turn: Mutex<()>,
}

// The job is written only while all helpers wait, and read only after `round` has changed.
unsafe impl Sync for Pool {}

static POOL: Pool = Pool {
    helpers: AtomicUsize::new(0),
    round: AtomicUsize::new(0),
    job: UnsafeCell::new(None),
    tasks: AtomicUsize::new(0),
    next: AtomicUsize::new(0),
    busy: AtomicUsize::new(0),
    sleep: Mutex::new(()),
    wake: Condvar::new(),
    turn: Mutex::new(()),
};

thread_local! {
    static INSIDE_JOB: Cell<bool> = const { Cell::new(false) };
}

/// Starts the helper threads. Without this call everything still works, on one core.
pub fn start(cores: usize) {
    for _ in 1..cores {
        join();
        std::thread::spawn(help);
    }
}

/// Announces one helper, which must call `help` soon. Must not be called while a job runs.
pub fn join() {
    let _turn = POOL.turn.lock().unwrap();
    POOL.helpers.fetch_add(1, SeqCst);
}

/// The life of a helper: wait for a job, take part, repeat.
pub fn help() {
    INSIDE_JOB.set(true);
    let mut seen = 0;
    loop {
        // Jobs often follow each other within microseconds, so look a while before going to sleep.
        let mut looks = 0;
        while POOL.round.load(Acquire) == seen {
            looks += 1;
            if looks < 20_000 {
                std::hint::spin_loop();
            } else {
                let guard = POOL.sleep.lock().unwrap();
                if POOL.round.load(Acquire) == seen {
                    drop(POOL.wake.wait(guard).unwrap());
                }
            }
        }
        seen += 1;
        let job = unsafe { (*POOL.job.get()).unwrap() };
        take_tasks(unsafe { &*job });
        POOL.busy.fetch_sub(1, Release);
    }
}

fn take_tasks(job: &(dyn Fn(usize) + Sync)) {
    let tasks = POOL.tasks.load(Relaxed);
    loop {
        let task = POOL.next.fetch_add(1, Relaxed);
        if task >= tasks {
            return;
        }
        job(task);
    }
}

/// Runs `job(0)`, `job(1)`, ... `job(tasks - 1)`, spread over all cores, and waits for all of them.
/// A job that itself calls `run` does the inner tasks alone.
pub fn run(tasks: usize, job: impl Fn(usize) + Sync) {
    let helpers = POOL.helpers.load(SeqCst);
    if helpers == 0 || tasks < 2 || INSIDE_JOB.get() {
        (0..tasks).for_each(job);
        return;
    }
    let _turn = POOL.turn.lock().unwrap();
    let job: &(dyn Fn(usize) + Sync) = &job;
    // The helpers forget the job before this function returns, so its lifetime may be hidden here.
    unsafe { *POOL.job.get() = Some(std::mem::transmute::<*const (dyn Fn(usize) + Sync + '_), Job>(job)) };
    POOL.tasks.store(tasks, Relaxed);
    POOL.next.store(0, Relaxed);
    POOL.busy.store(helpers, Relaxed);
    {
        let _guard = POOL.sleep.lock().unwrap();
        POOL.round.fetch_add(1, Release);
    }
    POOL.wake.notify_all();
    INSIDE_JOB.set(true);
    take_tasks(job);
    INSIDE_JOB.set(false);
    while POOL.busy.load(Acquire) > 0 {
        std::hint::spin_loop();
    }
}

/// Computes `f(0)`, `f(1)`, ... on all cores and returns the results in order.
pub fn map<T: Send>(count: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let mut results: Vec<Option<T>> = (0..count).map(|_| None).collect();
    let slots = Slots::new(&mut results);
    run(count, |i| unsafe { slots.part(i, 1)[0] = Some(f(i)) });
    results.into_iter().map(Option::unwrap).collect()
}

/// Lets several cores write to different parts of one list.
pub struct Slots<T>(*mut T, usize);

unsafe impl<T: Send> Sync for Slots<T> {}

impl<T> Slots<T> {
    pub fn new(list: &mut [T]) -> Self {
        Slots(list.as_mut_ptr(), list.len())
    }

    #[allow(clippy::len_without_is_empty)]
    pub fn len(&self) -> usize {
        self.1
    }

    /// # Safety
    /// No two cores may ask for overlapping parts at the same time.
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn part(&self, start: usize, len: usize) -> &mut [T] {
        assert!(start + len <= self.1);
        unsafe { std::slice::from_raw_parts_mut(self.0.add(start), len) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_task_runs_once() {
        start(4);
        for round in 0..2000 {
            let count = round % 37;
            assert_eq!(map(count, |i| i * i), (0..count).map(|i| i * i).collect::<Vec<_>>());
        }
        // A job inside a job must not lock up.
        assert_eq!(map(8, |i| map(5, |j| i * j).iter().sum::<usize>()), (0..8).map(|i| i * 10).collect::<Vec<_>>());
    }
}
