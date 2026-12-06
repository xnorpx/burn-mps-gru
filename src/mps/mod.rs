//! Apple `MPSGraph` fused GRU forward and backward execution on `cubecl-metal`.

mod ffi;

use burn::backend::DType;
use burn_cubecl::cubecl::metal::compute::MetalServer;
use burn_cubecl::cubecl::metal::memory::MetalResource;
use burn_cubecl::cubecl::storage::ManagedResource;
use burn_cubecl::{CubeDevice, kernel::into_contiguous, tensor::CubeTensor};
use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBuffer, MTLCommandQueue, MTLDevice, MTLResource};
use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex, OnceLock};

use ffi::{
    MPS_DATA_TYPE_BFLOAT16, MPS_DATA_TYPE_FLOAT16, MPS_DATA_TYPE_FLOAT32, Obj, add,
    compile_executable, concat, gru_gradients_op, gru_op, new_command_queue, new_graph,
    new_gru_descriptor, placeholder, reshape, run_executable_with_results, slice, squeeze,
    tensor_data_from_buffer, transpose,
};

const MAX_CACHED_GRAPHS: usize = 256;

/// Wrapper for a cached `MTLCommandQueue` keyed by `MTLDevice::registryID()`.
struct CachedQueue(Retained<ProtocolObject<dyn MTLCommandQueue>>);

// SAFETY: `MTLCommandQueue` is thread-safe for command buffer creation/submission.
unsafe impl Send for CachedQueue {}
unsafe impl Sync for CachedQueue {}

static QUEUE_CACHE: OnceLock<Mutex<HashMap<u64, CachedQueue>>> = OnceLock::new();
static FWD_GRAPH_CACHE: OnceLock<Mutex<GraphCache<ForwardGraphKey, CachedForwardGraph>>> =
    OnceLock::new();
static BWD_GRAPH_CACHE: OnceLock<Mutex<GraphCache<BackwardGraphKey, CachedBackwardGraph>>> =
    OnceLock::new();

struct GraphCache<K, V> {
    map: HashMap<K, Arc<Mutex<V>>>,
    order: VecDeque<K>,
}

impl<K: Eq + std::hash::Hash + Clone, V> GraphCache<K, V> {
    fn new() -> Self {
        Self {
            map: HashMap::new(),
            order: VecDeque::new(),
        }
    }

    fn get_or_insert_with(&mut self, key: K, build: impl FnOnce() -> V) -> Arc<Mutex<V>> {
        if let Some(entry) = self.map.get(&key) {
            return entry.clone();
        }
        if self.map.len() >= MAX_CACHED_GRAPHS
            && let Some(evict) = self.order.pop_front()
        {
            self.map.remove(&evict);
        }
        let val = Arc::new(Mutex::new(build()));
        self.order.push_back(key.clone());
        self.map.insert(key, val.clone());
        val
    }
}

fn command_queue_for(
    device: &ProtocolObject<dyn MTLDevice>,
) -> Retained<ProtocolObject<dyn MTLCommandQueue>> {
    let registry_id = device.registryID();
    let cache = QUEUE_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = cache.lock().expect("MTLCommandQueue cache poisoned");
    guard
        .entry(registry_id)
        .or_insert_with(|| CachedQueue(new_command_queue(device)))
        .0
        .clone()
}

/// Returns whether this tensor's device and dtype can execute via Apple's fused MPSGraph GRU.
pub fn can_use_mps_gru(tensor: &CubeTensor) -> bool {
    matches!(tensor.device, CubeDevice::Metal(_))
        && mps_data_type(tensor.dtype).is_some()
        && ffi::is_mpsgraph_gru_available()
}

/// Returns whether a `CubeDevice` is a Metal device with MPSGraph GRU available.
pub fn is_metal_mps_device(device: &CubeDevice) -> bool {
    matches!(device, CubeDevice::Metal(_)) && ffi::is_mpsgraph_gru_available()
}

fn mps_data_type(dtype: DType) -> Option<u32> {
    match dtype {
        DType::F32 => Some(MPS_DATA_TYPE_FLOAT32),
        DType::F16 => Some(MPS_DATA_TYPE_FLOAT16),
        DType::BF16 => Some(MPS_DATA_TYPE_BFLOAT16),
        _ => None,
    }
}

fn fits_mps_int32(shape: &[usize]) -> bool {
    shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .is_some_and(|n| n > 0 && n <= i32::MAX as usize)
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct ForwardGraphKey {
    device_id: u64,
    dtype: u32,
    seq_len: usize,
    batch: usize,
    input_size: usize,
    hidden_size: usize,
    batch_first: bool,
    reset_after: bool,
    bidirectional: bool,
    has_bias: bool,
    training: bool,
}

struct CachedForwardGraph {
    executable: Obj,
    /// Permutation mapping `executable.feedTensors[i]` -> slot index in
    /// `[x, w_ih, w_hh, h0, (b_ih, b_hh)]`.
    feed_order: Vec<usize>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct BackwardGraphKey {
    device_id: u64,
    dtype: u32,
    seq_len: usize,
    batch: usize,
    input_size: usize,
    hidden_size: usize,
    batch_first: bool,
    reset_after: bool,
    bidirectional: bool,
    has_bias: bool,
}

struct CachedBackwardGraph {
    executable: Obj,
    /// Permutation mapping `executable.feedTensors[i]` -> slot index in
    /// `[x, w_ih, w_hh, h0, output_fwd, z_state, grad_output, (b_ih, b_hh)]`.
    feed_order: Vec<usize>,
}

/// Converts Burn/PyTorch `(b_ih: [D, 3H], b_hh: [D, 3H])` into MPSGraph `(bias, secondaryBias)`.
///
/// With `reset_after = true` and `resetGateFirst = true` (`[r, z, n]`):
/// - `bias_d = [b_ir + b_hr, b_iz + b_hz, b_in]` (`[3H]`)
/// - `secondary_bias_d = b_hn` (`[H]`)
///
/// With `reset_after = false`:
/// - `bias = reshape(b_ih + b_hh, [D * 3H])`
/// - `secondary_bias = None`
fn build_mps_biases(
    graph: &Obj,
    b_ih: &Obj,
    b_hh: &Obj,
    hidden_size: usize,
    bidirectional: bool,
    reset_after: bool,
) -> (Obj, Option<Obj>) {
    let dirs = if bidirectional { 2 } else { 1 };
    let h = hidden_size as isize;
    if !reset_after {
        let sum = add(graph, b_ih, b_hh);
        let bias = reshape(graph, &sum, &[dirs * 3 * hidden_size]);
        return (bias, None);
    }

    let make_dir = |d: isize| -> (Obj, Obj) {
        let bih_d = squeeze(graph, &slice(graph, b_ih, 0, d, 1), 0);
        let bhh_d = squeeze(graph, &slice(graph, b_hh, 0, d, 1), 0);
        let bih_rz = slice(graph, &bih_d, 0, 0, 2 * h);
        let bhh_rz = slice(graph, &bhh_d, 0, 0, 2 * h);
        let primary_rz = add(graph, &bih_rz, &bhh_rz);
        let bih_n = slice(graph, &bih_d, 0, 2 * h, h);
        let bhh_n = slice(graph, &bhh_d, 0, 2 * h, h);
        let primary = concat(graph, &primary_rz, &bih_n, 0);
        (primary, bhh_n)
    };

    if bidirectional {
        let (p0, s0) = make_dir(0);
        let (p1, s1) = make_dir(1);
        (concat(graph, &p0, &p1, 0), Some(concat(graph, &s0, &s1, 0)))
    } else {
        let (p0, s0) = make_dir(0);
        (p0, Some(s0))
    }
}

fn build_forward_graph(
    key: &ForwardGraphKey,
    mtl_device: &ProtocolObject<dyn MTLDevice>,
) -> CachedForwardGraph {
    let dirs = if key.bidirectional { 2 } else { 1 };
    let x_shape = if key.batch_first {
        [key.batch, key.seq_len, key.input_size]
    } else {
        [key.seq_len, key.batch, key.input_size]
    };
    let w_ih_shape = [dirs, 3 * key.hidden_size, key.input_size];
    let w_hh_shape = [dirs, 3 * key.hidden_size, key.hidden_size];
    let h0_shape = [dirs, key.batch, key.hidden_size];
    let b_shape = [dirs, 3 * key.hidden_size];

    let graph = new_graph();
    let x_ph = placeholder(&graph, &x_shape, key.dtype);
    let w_ih_ph = placeholder(&graph, &w_ih_shape, key.dtype);
    let w_hh_ph = placeholder(&graph, &w_hh_shape, key.dtype);
    let h0_ph = placeholder(&graph, &h0_shape, key.dtype);
    let (b_ih_ph, b_hh_ph) = if key.has_bias {
        (
            Some(placeholder(&graph, &b_shape, key.dtype)),
            Some(placeholder(&graph, &b_shape, key.dtype)),
        )
    } else {
        (None, None)
    };

    let src = if key.batch_first {
        transpose(&graph, &x_ph, 0, 1)
    } else {
        x_ph.clone()
    };
    let input_weight = reshape(
        &graph,
        &w_ih_ph,
        &[dirs * 3 * key.hidden_size, key.input_size],
    );
    let recurrent_weight = if key.bidirectional {
        w_hh_ph.clone()
    } else {
        reshape(&graph, &w_hh_ph, &[3 * key.hidden_size, key.hidden_size])
    };
    let init_state = if key.bidirectional {
        let t = transpose(&graph, &h0_ph, 0, 1);
        reshape(&graph, &t, &[key.batch, 2 * key.hidden_size])
    } else {
        reshape(&graph, &h0_ph, &[key.batch, key.hidden_size])
    };

    let (bias, secondary_bias) = match (&b_ih_ph, &b_hh_ph) {
        (Some(bih), Some(bhh)) => {
            let (b, sb) = build_mps_biases(
                &graph,
                bih,
                bhh,
                key.hidden_size,
                key.bidirectional,
                key.reset_after,
            );
            (Some(b), sb)
        }
        _ => (None, None),
    };

    let desc = new_gru_descriptor(key.bidirectional, key.training, key.reset_after);
    let outs = gru_op(
        &graph,
        &src,
        &recurrent_weight,
        &input_weight,
        bias.as_ref(),
        &init_state,
        secondary_bias.as_ref(),
        &desc,
    );
    let output_seq = &outs[0];
    let output = if key.batch_first {
        transpose(&graph, output_seq, 0, 1)
    } else {
        output_seq.clone()
    };
    let z_state = if key.training {
        let z = outs[1].clone();
        let actual = ffi::tensor_shape(&z);
        let z_mult = if key.reset_after { 4 } else { 3 };
        let expected = vec![key.seq_len, key.batch, dirs * z_mult * key.hidden_size];
        assert_eq!(
            actual, expected,
            "unexpected MPSGraph GRU training zState shape (reset_after={}, bidirectional={})",
            key.reset_after, key.bidirectional
        );
        Some(z)
    } else {
        None
    };

    let mut feeds: Vec<(&Obj, &[usize], u32)> = vec![
        (&x_ph, &x_shape, key.dtype),
        (&w_ih_ph, &w_ih_shape, key.dtype),
        (&w_hh_ph, &w_hh_shape, key.dtype),
        (&h0_ph, &h0_shape, key.dtype),
    ];
    if let (Some(bih), Some(bhh)) = (&b_ih_ph, &b_hh_ph) {
        feeds.push((bih, &b_shape, key.dtype));
        feeds.push((bhh, &b_shape, key.dtype));
    }

    let mut targets: Vec<&Obj> = vec![&output];
    if let Some(ref z) = z_state {
        targets.push(z);
    }

    let (executable, feed_order) = compile_executable(&graph, mtl_device, &feeds, &targets);
    CachedForwardGraph {
        executable,
        feed_order,
    }
}

fn build_backward_graph(
    key: &BackwardGraphKey,
    mtl_device: &ProtocolObject<dyn MTLDevice>,
) -> CachedBackwardGraph {
    let dirs = if key.bidirectional { 2 } else { 1 };
    let h = key.hidden_size;
    let x_shape = if key.batch_first {
        [key.batch, key.seq_len, key.input_size]
    } else {
        [key.seq_len, key.batch, key.input_size]
    };
    let out_shape = if key.batch_first {
        [key.batch, key.seq_len, dirs * h]
    } else {
        [key.seq_len, key.batch, dirs * h]
    };
    let w_ih_shape = [dirs, 3 * h, key.input_size];
    let w_hh_shape = [dirs, 3 * h, h];
    let h0_shape = [dirs, key.batch, h];
    let b_shape = [dirs, 3 * h];
    let z_mult = if key.reset_after { 4 } else { 3 };
    let z_shape = [key.seq_len, key.batch, dirs * z_mult * h];

    let graph = new_graph();
    let x_ph = placeholder(&graph, &x_shape, key.dtype);
    let w_ih_ph = placeholder(&graph, &w_ih_shape, key.dtype);
    let w_hh_ph = placeholder(&graph, &w_hh_shape, key.dtype);
    let h0_ph = placeholder(&graph, &h0_shape, key.dtype);
    let output_fwd_ph = placeholder(&graph, &out_shape, key.dtype);
    let z_state_ph = placeholder(&graph, &z_shape, key.dtype);
    let grad_output_ph = placeholder(&graph, &out_shape, key.dtype);
    let (b_ih_ph, b_hh_ph) = if key.has_bias {
        (
            Some(placeholder(&graph, &b_shape, key.dtype)),
            Some(placeholder(&graph, &b_shape, key.dtype)),
        )
    } else {
        (None, None)
    };

    let src = if key.batch_first {
        transpose(&graph, &x_ph, 0, 1)
    } else {
        x_ph.clone()
    };
    let output_fwd_seq = if key.batch_first {
        transpose(&graph, &output_fwd_ph, 0, 1)
    } else {
        output_fwd_ph.clone()
    };
    let grad_output_seq = if key.batch_first {
        transpose(&graph, &grad_output_ph, 0, 1)
    } else {
        grad_output_ph.clone()
    };
    let input_weight = reshape(&graph, &w_ih_ph, &[dirs * 3 * h, key.input_size]);
    let recurrent_weight = if key.bidirectional {
        w_hh_ph.clone()
    } else {
        reshape(&graph, &w_hh_ph, &[3 * h, h])
    };
    let init_state = if key.bidirectional {
        let t = transpose(&graph, &h0_ph, 0, 1);
        reshape(&graph, &t, &[key.batch, 2 * h])
    } else {
        reshape(&graph, &h0_ph, &[key.batch, h])
    };

    let (bias, secondary_bias) = match (&b_ih_ph, &b_hh_ph) {
        (Some(bih), Some(bhh)) => {
            let (b, sb) = build_mps_biases(&graph, bih, bhh, h, key.bidirectional, key.reset_after);
            (Some(b), sb)
        }
        _ => (None, None),
    };

    let desc = new_gru_descriptor(key.bidirectional, true, key.reset_after);
    let grads = gru_gradients_op(
        &graph,
        &src,
        &recurrent_weight,
        &grad_output_seq,
        &z_state_ph,
        &output_fwd_seq,
        &input_weight,
        bias.as_ref(),
        &init_state,
        secondary_bias.as_ref(),
        &desc,
    );

    // Output order per MPSGraphRNNOps.h:
    //   [0] source
    //   [1] recurrentWeight
    //   [2] inputWeight
    //   [3] bias (if non-nil)
    //   [next] initState (always non-nil here)
    //   [next] secondaryBias (if non-nil, i.e. has_bias && reset_after)
    let grad_src = &grads[0];
    let grad_rec = &grads[1];
    let grad_inp = &grads[2];

    let mut idx = 3usize;
    let grad_primary_bias = if key.has_bias {
        let g = grads[idx].clone();
        idx += 1;
        Some(g)
    } else {
        None
    };
    let grad_init_raw = grads[idx].clone();
    idx += 1;
    let grad_secondary_bias = if key.has_bias && key.reset_after {
        Some(grads[idx].clone())
    } else {
        None
    };

    let grad_x = if key.batch_first {
        transpose(&graph, grad_src, 0, 1)
    } else {
        grad_src.clone()
    };
    let grad_w_ih = reshape(&graph, grad_inp, &[dirs, 3 * h, key.input_size]);
    let grad_w_hh = reshape(&graph, grad_rec, &[dirs, 3 * h, h]);
    let grad_h0 = if key.bidirectional {
        let r = reshape(&graph, &grad_init_raw, &[key.batch, 2, h]);
        transpose(&graph, &r, 0, 1)
    } else {
        reshape(&graph, &grad_init_raw, &[1, key.batch, h])
    };

    let (grad_b_ih, grad_b_sec) = match (grad_primary_bias, grad_secondary_bias) {
        (Some(gp), Some(gs)) => (
            Some(reshape(&graph, &gp, &[dirs, 3 * h])),
            Some(reshape(&graph, &gs, &[dirs, h])),
        ),
        (Some(gp), None) => (Some(reshape(&graph, &gp, &[dirs, 3 * h])), None),
        _ => (None, None),
    };

    let mut feeds: Vec<(&Obj, &[usize], u32)> = vec![
        (&x_ph, &x_shape, key.dtype),
        (&w_ih_ph, &w_ih_shape, key.dtype),
        (&w_hh_ph, &w_hh_shape, key.dtype),
        (&h0_ph, &h0_shape, key.dtype),
        (&output_fwd_ph, &out_shape, key.dtype),
        (&z_state_ph, &z_shape, key.dtype),
        (&grad_output_ph, &out_shape, key.dtype),
    ];
    if let (Some(bih), Some(bhh)) = (&b_ih_ph, &b_hh_ph) {
        feeds.push((bih, &b_shape, key.dtype));
        feeds.push((bhh, &b_shape, key.dtype));
    }

    let mut targets: Vec<&Obj> = vec![&grad_x, &grad_w_ih, &grad_w_hh, &grad_h0];
    if let Some(ref g) = grad_b_ih {
        targets.push(g);
    }
    if let Some(ref g) = grad_b_sec {
        targets.push(g);
    }

    let (executable, feed_order) = compile_executable(&graph, mtl_device, &feeds, &targets);
    CachedBackwardGraph {
        executable,
        feed_order,
    }
}

fn alloc_output(template: &CubeTensor, shape: &[usize], dedicated: bool) -> CubeTensor {
    let num_bytes = shape.iter().product::<usize>() * template.dtype.size();
    let handle = if dedicated {
        template
            .client
            .memory_dedicated_allocation(num_bytes, |bytes| template.client.empty(bytes))
    } else {
        template.client.empty(num_bytes)
    };
    CubeTensor::new_contiguous(
        template.client.clone(),
        template.device.clone(),
        shape.into(),
        handle,
        template.dtype,
    )
}

fn get_metal_resource(tensor: &CubeTensor) -> Result<ManagedResource<MetalResource>, ()> {
    tensor
        .client
        .get_resource::<MetalServer>(tensor.handle.clone())
        .map_err(|_| ())
}

fn wrap_resource(
    res: &ManagedResource<MetalResource>,
    shape: &[usize],
    mps_dtype: u32,
) -> Option<Obj> {
    let r = res.resource();
    tensor_data_from_buffer(r.buffer(), r.offset(), shape, mps_dtype)
}

/// Ensures a tensor has offset 0 when running on macOS < 15 (where `MPSNDArray`
/// buffer-offset aliasing is unavailable). On macOS 15+, returns the tensor as-is.
fn ensure_mps_compatible(tensor: CubeTensor, needs_zero_offset: bool) -> CubeTensor {
    let tensor = into_contiguous(tensor);
    if !needs_zero_offset {
        return tensor;
    }
    let res = match get_metal_resource(&tensor) {
        Ok(r) => r,
        Err(()) => return tensor,
    };
    if res.resource().offset() == 0 {
        return tensor;
    }
    drop(res);
    // Copy into a dedicated allocation (guaranteed offset 0) via CubeCL client bytes.
    let shape: Vec<usize> = tensor.meta.shape().to_vec();
    let elem_size = tensor.dtype.size();
    let num_bytes = shape.iter().product::<usize>() * elem_size;
    let dedicated_handle = tensor
        .client
        .memory_dedicated_allocation(num_bytes, |bytes| tensor.client.empty(bytes));
    let src_res = get_metal_resource(&tensor).expect("metal resource");
    let dst_res = tensor
        .client
        .get_resource::<MetalServer>(dedicated_handle.clone())
        .expect("metal dedicated resource");
    let _ = futures_lite::future::block_on(tensor.client.sync());
    unsafe {
        let src_ptr = (src_res.resource().buffer().contents().as_ptr() as *const u8)
            .add(src_res.resource().offset());
        let dst_ptr = dst_res.resource().buffer().contents().as_ptr() as *mut u8;
        std::ptr::copy_nonoverlapping(src_ptr, dst_ptr, num_bytes);
    }
    CubeTensor::new_contiguous(
        tensor.client.clone(),
        tensor.device.clone(),
        shape.into(),
        dedicated_handle,
        tensor.dtype,
    )
}

/// Runs Apple's fused MPSGraph GRU forward pass on `CubeDevice::Metal`.
///
/// Returns `None` if the inputs are outside MPSGraph's supported range (e.g.
/// zero-sized dimension, unsupported dtype, or element count > `i32::MAX`),
/// signaling the caller to run the reference fallback.
#[allow(clippy::too_many_arguments)]
pub fn try_mps_gru_forward(
    x: &CubeTensor,
    w_ih: &CubeTensor,
    w_hh: &CubeTensor,
    b_ih: &CubeTensor,
    b_hh: &CubeTensor,
    h0: &CubeTensor,
    batch_first: bool,
    reset_after: bool,
    bidirectional: bool,
    has_bias: bool,
    training: bool,
) -> Option<(CubeTensor, Option<CubeTensor>)> {
    if !can_use_mps_gru(x)
        || w_ih.dtype != x.dtype
        || w_hh.dtype != x.dtype
        || h0.dtype != x.dtype
        || (has_bias && (b_ih.dtype != x.dtype || b_hh.dtype != x.dtype))
    {
        return None;
    }
    let mps_dtype = mps_data_type(x.dtype)?;
    let x_dims = x.meta.shape();
    let (batch, seq_len, input_size) = if batch_first {
        (x_dims[0], x_dims[1], x_dims[2])
    } else {
        (x_dims[1], x_dims[0], x_dims[2])
    };
    let dirs = if bidirectional { 2 } else { 1 };
    let hidden_size = w_hh.meta.shape()[2];
    let z_mult = if reset_after { 4 } else { 3 };

    let out_shape = if batch_first {
        [batch, seq_len, dirs * hidden_size]
    } else {
        [seq_len, batch, dirs * hidden_size]
    };
    let z_shape = [seq_len, batch, dirs * z_mult * hidden_size];
    let w_ih_shape = [dirs, 3 * hidden_size, input_size];
    let w_hh_shape = [dirs, 3 * hidden_size, hidden_size];
    let b_shape = [dirs, 3 * hidden_size];
    let h0_shape = [dirs, batch, hidden_size];

    if !fits_mps_int32(x_dims)
        || !fits_mps_int32(&out_shape)
        || (training && !fits_mps_int32(&z_shape))
        || !fits_mps_int32(&w_ih_shape)
        || !fits_mps_int32(&w_hh_shape)
        || !fits_mps_int32(&h0_shape)
    {
        return None;
    }

    let needs_zero_offset = !ffi::supports_ndarray_buffer_offset();
    let x_c = ensure_mps_compatible(x.clone(), needs_zero_offset);
    let w_ih_c = ensure_mps_compatible(w_ih.clone(), needs_zero_offset);
    let w_hh_c = ensure_mps_compatible(w_hh.clone(), needs_zero_offset);
    let h0_c = ensure_mps_compatible(h0.clone(), needs_zero_offset);
    let b_ih_c = has_bias.then(|| ensure_mps_compatible(b_ih.clone(), needs_zero_offset));
    let b_hh_c = has_bias.then(|| ensure_mps_compatible(b_hh.clone(), needs_zero_offset));

    let out_tensor = alloc_output(&x_c, &out_shape, needs_zero_offset);
    let z_tensor = training.then(|| alloc_output(&x_c, &z_shape, needs_zero_offset));

    // Ensure all prior CubeCL Metal dispatches (including `into_contiguous`) have
    // finished writing the input buffers before MPSGraph reads them.
    futures_lite::future::block_on(x_c.client.sync()).ok()?;

    // Keep ManagedResource guards alive for the full MPSGraph execution so the
    // memory pool cannot reclaim or relocate any underlying MTLBuffer.
    let x_res = get_metal_resource(&x_c).ok()?;
    let w_ih_res = get_metal_resource(&w_ih_c).ok()?;
    let w_hh_res = get_metal_resource(&w_hh_c).ok()?;
    let h0_res = get_metal_resource(&h0_c).ok()?;
    let b_ih_res = match &b_ih_c {
        Some(t) => Some(get_metal_resource(t).ok()?),
        None => None,
    };
    let b_hh_res = match &b_hh_c {
        Some(t) => Some(get_metal_resource(t).ok()?),
        None => None,
    };
    let out_res = get_metal_resource(&out_tensor).ok()?;
    let z_res = match &z_tensor {
        Some(t) => Some(get_metal_resource(t).ok()?),
        None => None,
    };

    let mtl_device = x_res.resource().buffer().device();
    let key = ForwardGraphKey {
        device_id: mtl_device.registryID(),
        dtype: mps_dtype,
        seq_len,
        batch,
        input_size,
        hidden_size,
        batch_first,
        reset_after,
        bidirectional,
        has_bias,
        training,
    };

    let graph_entry = {
        let cache = FWD_GRAPH_CACHE.get_or_init(|| Mutex::new(GraphCache::new()));
        let mut guard = cache.lock().expect("MPS forward graph cache poisoned");
        guard.get_or_insert_with(key.clone(), || {
            autoreleasepool(|_| build_forward_graph(&key, &mtl_device))
        })
    };

    let ok = autoreleasepool(|_| -> Option<()> {
        let x_td = wrap_resource(&x_res, x_c.meta.shape(), mps_dtype)?;
        let w_ih_td = wrap_resource(&w_ih_res, &w_ih_shape, mps_dtype)?;
        let w_hh_td = wrap_resource(&w_hh_res, &w_hh_shape, mps_dtype)?;
        let h0_td = wrap_resource(&h0_res, &h0_shape, mps_dtype)?;
        let b_ih_td = match &b_ih_res {
            Some(r) => Some(wrap_resource(r, &b_shape, mps_dtype)?),
            None => None,
        };
        let b_hh_td = match &b_hh_res {
            Some(r) => Some(wrap_resource(r, &b_shape, mps_dtype)?),
            None => None,
        };
        let out_td = wrap_resource(&out_res, &out_shape, mps_dtype)?;
        let z_td = match &z_res {
            Some(r) => Some(wrap_resource(r, &z_shape, mps_dtype)?),
            None => None,
        };

        let queue = command_queue_for(&mtl_device);

        let mut logical_inputs: Vec<&Obj> = vec![&x_td, &w_ih_td, &w_hh_td, &h0_td];
        if let (Some(bih), Some(bhh)) = (&b_ih_td, &b_hh_td) {
            logical_inputs.push(bih);
            logical_inputs.push(bhh);
        }

        let mut results: Vec<&Obj> = vec![&out_td];
        if let Some(ref td) = z_td {
            results.push(td);
        }

        let cached = graph_entry.lock().expect("MPS forward graph lock poisoned");
        let ordered_inputs: Vec<&Obj> = cached
            .feed_order
            .iter()
            .map(|&slot| logical_inputs[slot])
            .collect();

        run_executable_with_results(&cached.executable, &queue, &ordered_inputs, &results);
        Some(())
    });

    ok?;
    Some((out_tensor, z_tensor))
}

/// Runs Apple's fused MPSGraph `GRUGradients` backward pass on `CubeDevice::Metal`.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn try_mps_gru_backward(
    x: &CubeTensor,
    w_ih: &CubeTensor,
    w_hh: &CubeTensor,
    b_ih: &CubeTensor,
    b_hh: &CubeTensor,
    h0: &CubeTensor,
    output_fwd: &CubeTensor,
    z_state: &CubeTensor,
    grad_output: &CubeTensor,
    batch_first: bool,
    reset_after: bool,
    bidirectional: bool,
    has_bias: bool,
) -> Option<(
    CubeTensor,
    CubeTensor,
    CubeTensor,
    CubeTensor,
    CubeTensor,
    CubeTensor,
)> {
    if !can_use_mps_gru(x)
        || w_ih.dtype != x.dtype
        || w_hh.dtype != x.dtype
        || h0.dtype != x.dtype
        || output_fwd.dtype != x.dtype
        || z_state.dtype != x.dtype
        || grad_output.dtype != x.dtype
        || (has_bias && (b_ih.dtype != x.dtype || b_hh.dtype != x.dtype))
    {
        return None;
    }
    let mps_dtype = mps_data_type(x.dtype)?;
    let x_dims = x.meta.shape();
    let (batch, seq_len, input_size) = if batch_first {
        (x_dims[0], x_dims[1], x_dims[2])
    } else {
        (x_dims[1], x_dims[0], x_dims[2])
    };
    let dirs = if bidirectional { 2 } else { 1 };
    let hidden_size = w_hh.meta.shape()[2];

    let x_shape = if batch_first {
        [batch, seq_len, input_size]
    } else {
        [seq_len, batch, input_size]
    };
    let out_shape = if batch_first {
        [batch, seq_len, dirs * hidden_size]
    } else {
        [seq_len, batch, dirs * hidden_size]
    };
    let z_mult = if reset_after { 4 } else { 3 };
    let z_shape = [seq_len, batch, dirs * z_mult * hidden_size];
    let w_ih_shape = [dirs, 3 * hidden_size, input_size];
    let w_hh_shape = [dirs, 3 * hidden_size, hidden_size];
    let b_shape = [dirs, 3 * hidden_size];
    let h0_shape = [dirs, batch, hidden_size];

    if !fits_mps_int32(&x_shape)
        || !fits_mps_int32(&out_shape)
        || !fits_mps_int32(&z_shape)
        || !fits_mps_int32(&w_ih_shape)
        || !fits_mps_int32(&w_hh_shape)
        || !fits_mps_int32(&h0_shape)
    {
        return None;
    }

    let needs_zero_offset = !ffi::supports_ndarray_buffer_offset();
    let x_c = ensure_mps_compatible(x.clone(), needs_zero_offset);
    let w_ih_c = ensure_mps_compatible(w_ih.clone(), needs_zero_offset);
    let w_hh_c = ensure_mps_compatible(w_hh.clone(), needs_zero_offset);
    let h0_c = ensure_mps_compatible(h0.clone(), needs_zero_offset);
    let out_fwd_c = ensure_mps_compatible(output_fwd.clone(), needs_zero_offset);
    let z_c = ensure_mps_compatible(z_state.clone(), needs_zero_offset);
    let grad_out_c = ensure_mps_compatible(grad_output.clone(), needs_zero_offset);
    let b_ih_c = has_bias.then(|| ensure_mps_compatible(b_ih.clone(), needs_zero_offset));
    let b_hh_c = has_bias.then(|| ensure_mps_compatible(b_hh.clone(), needs_zero_offset));

    let grad_x_t = alloc_output(&x_c, &x_shape, needs_zero_offset);
    let grad_w_ih_t = alloc_output(&x_c, &w_ih_shape, needs_zero_offset);
    let grad_w_hh_t = alloc_output(&x_c, &w_hh_shape, needs_zero_offset);
    let grad_h0_t = alloc_output(&x_c, &h0_shape, needs_zero_offset);
    let b_sec_shape = [dirs, hidden_size];
    let (grad_b_ih_t, grad_b_hh_t, grad_b_sec_t) = if has_bias {
        let gb_ih = alloc_output(&x_c, &b_shape, needs_zero_offset);
        if reset_after {
            let gb_hh = alloc_output(&x_c, &b_shape, needs_zero_offset);
            let gb_sec = alloc_output(&x_c, &b_sec_shape, needs_zero_offset);
            (gb_ih, gb_hh, Some(gb_sec))
        } else {
            (gb_ih.clone(), gb_ih, None)
        }
    } else {
        // Unused by autodiff when biases are absent; return zero-filled placeholders.
        use burn::backend::ops::FloatTensorOps;
        let zeros =
            burn_cubecl::CubeBackend::float_zeros(b_shape.into(), &x_c.device, x_c.dtype.into());
        (zeros.clone(), zeros, None)
    };

    futures_lite::future::block_on(x_c.client.sync()).ok()?;

    let x_res = get_metal_resource(&x_c).ok()?;
    let w_ih_res = get_metal_resource(&w_ih_c).ok()?;
    let w_hh_res = get_metal_resource(&w_hh_c).ok()?;
    let h0_res = get_metal_resource(&h0_c).ok()?;
    let out_fwd_res = get_metal_resource(&out_fwd_c).ok()?;
    let z_res = get_metal_resource(&z_c).ok()?;
    let grad_out_res = get_metal_resource(&grad_out_c).ok()?;
    let b_ih_res = match &b_ih_c {
        Some(t) => Some(get_metal_resource(t).ok()?),
        None => None,
    };
    let b_hh_res = match &b_hh_c {
        Some(t) => Some(get_metal_resource(t).ok()?),
        None => None,
    };

    let grad_x_res = get_metal_resource(&grad_x_t).ok()?;
    let grad_w_ih_res = get_metal_resource(&grad_w_ih_t).ok()?;
    let grad_w_hh_res = get_metal_resource(&grad_w_hh_t).ok()?;
    let grad_h0_res = get_metal_resource(&grad_h0_t).ok()?;
    let grad_b_ih_res = if has_bias {
        Some(get_metal_resource(&grad_b_ih_t).ok()?)
    } else {
        None
    };
    let grad_b_hh_res = if has_bias && reset_after {
        Some(get_metal_resource(&grad_b_hh_t).ok()?)
    } else {
        None
    };
    let grad_b_sec_res = match &grad_b_sec_t {
        Some(t) => Some(get_metal_resource(t).ok()?),
        None => None,
    };

    let mtl_device = x_res.resource().buffer().device();
    let key = BackwardGraphKey {
        device_id: mtl_device.registryID(),
        dtype: mps_dtype,
        seq_len,
        batch,
        input_size,
        hidden_size,
        batch_first,
        reset_after,
        bidirectional,
        has_bias,
    };

    let graph_entry = {
        let cache = BWD_GRAPH_CACHE.get_or_init(|| Mutex::new(GraphCache::new()));
        let mut guard = cache.lock().expect("MPS backward graph cache poisoned");
        guard.get_or_insert_with(key.clone(), || {
            autoreleasepool(|_| build_backward_graph(&key, &mtl_device))
        })
    };

    let ok = autoreleasepool(|_| -> Option<()> {
        let x_td = wrap_resource(&x_res, &x_shape, mps_dtype)?;
        let w_ih_td = wrap_resource(&w_ih_res, &w_ih_shape, mps_dtype)?;
        let w_hh_td = wrap_resource(&w_hh_res, &w_hh_shape, mps_dtype)?;
        let h0_td = wrap_resource(&h0_res, &h0_shape, mps_dtype)?;
        let out_fwd_td = wrap_resource(&out_fwd_res, &out_shape, mps_dtype)?;
        let z_td = wrap_resource(&z_res, &z_shape, mps_dtype)?;
        let grad_out_td = wrap_resource(&grad_out_res, &out_shape, mps_dtype)?;
        let b_ih_td = match &b_ih_res {
            Some(r) => Some(wrap_resource(r, &b_shape, mps_dtype)?),
            None => None,
        };
        let b_hh_td = match &b_hh_res {
            Some(r) => Some(wrap_resource(r, &b_shape, mps_dtype)?),
            None => None,
        };

        let grad_x_td = wrap_resource(&grad_x_res, &x_shape, mps_dtype)?;
        let grad_w_ih_td = wrap_resource(&grad_w_ih_res, &w_ih_shape, mps_dtype)?;
        let grad_w_hh_td = wrap_resource(&grad_w_hh_res, &w_hh_shape, mps_dtype)?;
        let grad_h0_td = wrap_resource(&grad_h0_res, &h0_shape, mps_dtype)?;
        let grad_b_ih_td = match &grad_b_ih_res {
            Some(r) => Some(wrap_resource(r, &b_shape, mps_dtype)?),
            None => None,
        };
        let grad_b_sec_td = match &grad_b_sec_res {
            Some(r) => Some(wrap_resource(r, &b_sec_shape, mps_dtype)?),
            None => None,
        };

        let queue = command_queue_for(&mtl_device);

        let mut logical_inputs: Vec<&Obj> = vec![
            &x_td,
            &w_ih_td,
            &w_hh_td,
            &h0_td,
            &out_fwd_td,
            &z_td,
            &grad_out_td,
        ];
        if let (Some(bih), Some(bhh)) = (&b_ih_td, &b_hh_td) {
            logical_inputs.push(bih);
            logical_inputs.push(bhh);
        }

        let mut results: Vec<&Obj> = vec![&grad_x_td, &grad_w_ih_td, &grad_w_hh_td, &grad_h0_td];
        if let Some(ref td) = grad_b_ih_td {
            results.push(td);
        }
        if let Some(ref td) = grad_b_sec_td {
            results.push(td);
        }

        let cached = graph_entry
            .lock()
            .expect("MPS backward graph lock poisoned");
        let ordered_inputs: Vec<&Obj> = cached
            .feed_order
            .iter()
            .map(|&slot| logical_inputs[slot])
            .collect();

        run_executable_with_results(&cached.executable, &queue, &ordered_inputs, &results);

        // Assemble `grad_b_hh[d] = [grad_b_ih[d, 0..2H], grad_b_sec[d, 0..H]]` directly in
        // shared unified memory now that the MPSGraph execution has completed.
        if let (Some(bih_r), Some(bhh_r), Some(sec_r)) =
            (&grad_b_ih_res, &grad_b_hh_res, &grad_b_sec_res)
        {
            let elem_bytes = x_c.dtype.size();
            let rz_bytes = 2 * hidden_size * elem_bytes;
            let n_bytes = hidden_size * elem_bytes;
            let dir_bytes = 3 * hidden_size * elem_bytes;
            unsafe {
                let bih_base = (bih_r.resource().buffer().contents().as_ptr() as *const u8)
                    .add(bih_r.resource().offset());
                let sec_base = (sec_r.resource().buffer().contents().as_ptr() as *const u8)
                    .add(sec_r.resource().offset());
                let bhh_base = (bhh_r.resource().buffer().contents().as_ptr() as *mut u8)
                    .add(bhh_r.resource().offset());
                for d in 0..dirs {
                    let dst = bhh_base.add(d * dir_bytes);
                    std::ptr::copy_nonoverlapping(bih_base.add(d * dir_bytes), dst, rz_bytes);
                    std::ptr::copy_nonoverlapping(
                        sec_base.add(d * n_bytes),
                        dst.add(rz_bytes),
                        n_bytes,
                    );
                }
            }
        }
        Some(())
    });

    ok?;
    Some((
        grad_x_t,
        grad_w_ih_t,
        grad_w_hh_t,
        grad_b_ih_t,
        grad_b_hh_t,
        grad_h0_t,
    ))
}
