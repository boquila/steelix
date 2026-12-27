//! Reuse typed storage at last use. Views hold a shared reference until the
//! final reader finishes, so a live tensor can never become scratch space.
use super::*;

#[derive(Default)]
pub(super) struct Scratch {
    floats: Pool<f32>,
    doubles: Pool<f64>,
    ints: Pool<i64>,
    flags: Pool<bool>,
    indices: Vec<usize>,
    #[cfg(all(feature = "wgpu", not(target_family = "wasm")))]
    pub(super) attention: gpu_attention::Cache,
}

#[derive(Default)]
pub(super) struct Pool<T> {
    buffers: Vec<Vec<T>>,
    headers: Vec<Arc<Vec<T>>>,
    bytes: usize,
}

pub(super) trait Element: Copy + Default + Send + Sync + 'static {
    fn pool(scratch: &mut Scratch) -> &mut Pool<Self>;
    fn wrap(data: Arc<Vec<Self>>) -> Data;
}

macro_rules! storage {
    ($($t:ty => $variant:ident, $pool:ident);*) => {$(
        impl Element for $t {
            fn pool(s: &mut Scratch) -> &mut Pool<Self> { &mut s.$pool }
            fn wrap(data: Arc<Vec<Self>>) -> Data { Data::$variant(data) }
        }
        impl From<Vec<$t>> for Data {
            fn from(v: Vec<$t>) -> Data { Data::$variant(Arc::new(v)) }
        }
    )*};
}
storage!(f32 => F, floats; i64 => I, ints; f64 => D, doubles; bool => B, flags);

impl Scratch {
    pub(super) fn take<T: Element>(&mut self, len: usize) -> Vec<T> {
        if len == 0 {
            return Vec::new();
        }
        let pool = T::pool(self);
        let mut best = None;
        let mut limit = usize::MAX;
        for (i, v) in pool.buffers.iter().enumerate() {
            if (len..=limit).contains(&v.capacity()) {
                best = Some(i);
                limit = v.capacity();
                if limit == len {
                    break;
                }
            }
        }
        if let Some(i) = best {
            let v = pool.buffers.remove(i);
            pool.bytes -= v.capacity() * size_of::<T>();
            v
        } else {
            Vec::with_capacity(len)
        }
    }

    pub(super) fn buffer<T: Element>(&mut self, len: usize) -> Vec<T> {
        let mut v = self.take(len);
        v.resize(len, T::default());
        v
    }

    pub(super) fn copy<T: Element>(&mut self, src: &[T]) -> Vec<T> {
        let mut v = self.take(src.len());
        v.extend_from_slice(src);
        v
    }

    pub(super) fn indices(&mut self, n: usize) -> Vec<usize> {
        let mut v = std::mem::take(&mut self.indices);
        v.clear();
        v.reserve(n);
        v
    }

    pub(super) fn recycle_indices(&mut self, v: Vec<usize>) {
        if v.capacity() <= (16 << 20) / size_of::<usize>() {
            self.indices = v;
        }
    }

    pub(super) fn value<T: Element>(&mut self, shape: impl Into<Shape>, data: Vec<T>) -> Value {
        let mut slot = T::pool(self).headers.pop().unwrap_or_default();
        *Arc::get_mut(&mut slot).unwrap() = data;
        Value::new(shape, T::wrap(slot))
    }

    pub(super) fn recycle<T: Element>(&mut self, mut v: Vec<T>) {
        let bytes = v.capacity() * size_of::<T>();
        let cap = if std::any::TypeId::of::<T>() == std::any::TypeId::of::<f32>() {
            256 << 20
        } else {
            64 << 20
        };
        if bytes == 0 || bytes > cap {
            return;
        }
        let pool = T::pool(self);
        while pool.bytes + bytes > cap || pool.buffers.len() >= 256 {
            pool.bytes -= pool.buffers.remove(0).capacity() * size_of::<T>();
        }
        v.clear();
        pool.bytes += bytes;
        pool.buffers.push(v);
    }

    fn put<T: Element>(&mut self, mut slot: Arc<Vec<T>>) {
        if let Some(v) = Arc::get_mut(&mut slot) {
            self.recycle(std::mem::take(v));
            let headers = &mut T::pool(self).headers;
            if headers.len() < 256 {
                headers.push(slot);
            }
        }
    }

    pub(super) fn release(&mut self, data: &mut Data) {
        match std::mem::replace(data, Data::Missing) {
            Data::F(v) => self.put(v),
            Data::I(v) => self.put(v),
            Data::D(v) => self.put(v),
            Data::B(v) => self.put(v),
            Data::Missing => {}
        }
    }
}
