//! A session issues one synchronous call at a time. Park one of the pool
//! workers between calls so external submissions do not grow Rayon's queue.
//! Only the synchronous inference loop uses this handoff. Weight packing
//! and callers already inside Rayon use its normal cooperative scheduling.
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};

struct Job {
    ptr: *mut (),
    call: unsafe fn(*mut ()),
}

// SAFETY: infer accepts only Send closures. The caller waits for the
// worker or revokes the outstanding job before its closure leaves scope.
unsafe impl Send for Job {}

enum State {
    Idle,
    Cooperate,
    Pending(Job),
    Done(std::thread::Result<()>),
    Stop,
}

struct Shared {
    state: Mutex<State>,
    changed: Condvar,
}
impl Shared {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn work(&self) {
        loop {
            let mut state = self
                .changed
                .wait_while(self.lock(), |s| matches!(s, State::Idle | State::Done(_)))
                .unwrap_or_else(|e| e.into_inner());
            if matches!(*state, State::Cooperate) {
                drop(state);
                rayon::yield_now();
                continue;
            }
            match std::mem::replace(&mut *state, State::Idle) {
                State::Pending(job) => {
                    // SAFETY: keep the mutex for the full duration of the job.
                    // That prevents the submitter from leaving its stack frame.
                    let result = catch_unwind(AssertUnwindSafe(|| unsafe {
                        (job.call)(job.ptr);
                    }));
                    *state = State::Done(result);
                    self.changed.notify_one();
                }
                State::Stop => return,
                _ => unreachable!(),
            }
        }
    }
}

// On unwinding, cancel an unstarted job or wait for the worker to finish.
struct Cancel<'a>(&'a Shared);
impl Drop for Cancel<'_> {
    fn drop(&mut self) {
        *self.0.lock() = State::Idle;
    }
}

pub(crate) struct Dispatch {
    shared: Arc<Shared>,
    pool: rayon::ThreadPool,
}
impl Dispatch {
    pub(crate) fn new(pool: rayon::ThreadPool) -> Self {
        let shared = Arc::new(Shared {
            state: Mutex::new(State::Idle),
            changed: Condvar::new(),
        });
        let worker = shared.clone();
        pool.spawn(move || worker.work());
        Self { shared, pool }
    }
    pub(crate) fn infer<F: FnOnce() + Send>(&mut self, f: F) {
        // Share one copy of the inference loop across both pool entry points.
        #[inline(never)]
        fn invoke(f: impl FnOnce()) {
            f()
        }
        unsafe fn run<F: FnOnce()>(ptr: *mut ()) {
            // SAFETY: ptr points to the exclusive Option<F> in infer. Only
            // one worker can take it, once, while holding the same mutex.
            invoke(unsafe { &mut *ptr.cast::<Option<F>>() }.take().unwrap());
        }
        // A nested caller must keep servicing its own pool. Wake a sole
        // worker to take the installed job, then park it again on return.
        if rayon::current_thread_index().is_some() {
            let _reset = (self.pool.current_num_threads() == 1).then(|| {
                *self.shared.lock() = State::Cooperate;
                self.shared.changed.notify_one();
                Cancel(&self.shared)
            });
            return self.pool.install(|| invoke(f));
        }
        let mut f = Some(f);
        // Drop the lock, then cancel, then drop the closure, in that order.
        let cancel = Cancel(&self.shared);
        let mut state = self.shared.lock();
        *state = State::Pending(Job {
            ptr: std::ptr::from_mut(&mut f).cast(),
            call: run::<F>,
        });
        self.shared.changed.notify_one();
        let mut state = self
            .shared
            .changed
            .wait_while(state, |s| matches!(s, State::Pending(_)))
            .unwrap_or_else(|e| e.into_inner());
        let State::Done(result) = std::mem::replace(&mut *state, State::Idle) else {
            unreachable!()
        };
        std::mem::forget(cancel);
        drop(state);
        if let Err(payload) = result {
            resume_unwind(payload);
        }
    }
}
impl Drop for Dispatch {
    fn drop(&mut self) {
        *self.shared.lock() = State::Stop;
        self.shared.changed.notify_one();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rayon::prelude::*;

    fn pool(n: usize) -> rayon::ThreadPool {
        rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build()
            .unwrap()
    }

    #[test]
    fn caller_and_worker_can_reuse_stack_borrows() {
        for n in [1, 2, 4] {
            let mut work = Dispatch::new(pool(n));
            let mut x = [0; 257];
            for i in 0..192 {
                work.infer(|| {
                    assert_eq!(rayon::current_num_threads(), n);
                    x.par_iter_mut().for_each(|v| *v += i);
                });
                assert_eq!(x, [i * (i + 1) / 2; 257]);
            }
        }
    }

    #[test]
    fn nested_and_panicking_jobs_release_the_waiter() {
        for (outer, n) in [(1, 1), (1, 2), (2, 1)] {
            let outer = pool(outer);
            let mut dispatch = Dispatch::new(pool(n));
            let mut x = 0;
            outer.install(|| dispatch.infer(|| outer.install(|| x = 123)));
            assert_eq!(x, 123);
            let nested = catch_unwind(AssertUnwindSafe(|| {
                outer.install(|| dispatch.infer(|| panic!("nested")))
            }));
            assert!(nested.is_err());
            let result = catch_unwind(AssertUnwindSafe(|| dispatch.infer(|| panic!("payload"))));
            assert_eq!(result.unwrap_err().downcast_ref::<&str>(), Some(&"payload"));
            dispatch.infer(|| x += 1);
            assert_eq!(x, 124);
        }
    }

    #[test]
    fn drop_before_first_call_and_move_between_threads() {
        drop(Dispatch::new(pool(1)));
        drop(Dispatch::new(pool(2)));
        let mut dispatch = Dispatch::new(pool(2));
        let mut result = 5;
        std::thread::scope(|s| {
            s.spawn(|| dispatch.infer(|| result += 1));
        });
        dispatch.infer(|| result += 1);
        assert_eq!(result, 7);
    }
}
