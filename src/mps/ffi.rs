//! Thin Objective-C FFI wrappers over Apple's `MetalPerformanceShaders` and
//! `MetalPerformanceShadersGraph` frameworks.
//!
//! This module intentionally depends only on `objc2`, `objc2-foundation`, and
//! `objc2-metal` (the exact crates already used by `cubecl-metal`), linking the
//! system Apple frameworks directly so downstream workspaces do not need extra
//! `objc2-metal-performance-shaders*` crates.

use objc2::rc::{Allocated, Retained};
use objc2::runtime::{AnyClass, AnyObject, Bool, ProtocolObject};
use objc2::{msg_send, sel};
use objc2_foundation::{NSArray, NSInteger, NSNumber, NSString, NSUInteger};
use objc2_metal::{MTLBuffer, MTLCommandQueue, MTLDevice};
use std::ffi::CStr;
use std::ptr;

#[link(name = "MetalPerformanceShaders", kind = "framework")]
unsafe extern "C" {}

#[link(name = "MetalPerformanceShadersGraph", kind = "framework")]
unsafe extern "C" {}

/// `MPSDataType` values from `MPSCore/MPSCoreTypes.h`.
pub const MPS_DATA_TYPE_FLOAT32: u32 = 0x1000_0000 | 32;
pub const MPS_DATA_TYPE_FLOAT16: u32 = 0x1000_0000 | 16;
pub const MPS_DATA_TYPE_BFLOAT16: u32 = 0x8000_0000 | MPS_DATA_TYPE_FLOAT16;

/// `MPSGraphOptionsNone` from `MetalPerformanceShadersGraph/MPSGraph.h`.
/// Disables discrete-GPU CPU synchronize blits on Apple Silicon unified memory.
pub const MPS_GRAPH_OPTIONS_NONE: u64 = 0;

/// Thread-safe holder for a retained Objective-C object.
///
/// Safety of concurrent use is enforced by the caller (e.g. guarding graph
/// execution with a mutex).
#[derive(Clone, Debug)]
pub struct Obj(pub Retained<AnyObject>);

// SAFETY: Objective-C retain/release is atomic; callers synchronize mutable or
// non-reentrant operations (such as MPSGraph construction/execution) externally.
unsafe impl Send for Obj {}
unsafe impl Sync for Obj {}

impl Obj {
    #[inline]
    pub fn as_ptr(&self) -> *const AnyObject {
        Retained::as_ptr(&self.0)
    }

    #[inline]
    pub fn as_ref(&self) -> &AnyObject {
        &self.0
    }
}

fn class_or_panic(name: &CStr) -> &'static AnyClass {
    AnyClass::get(name).unwrap_or_else(|| {
        panic!(
            "Objective-C class `{}` not found; MetalPerformanceShadersGraph requires macOS 13+",
            name.to_string_lossy()
        )
    })
}

/// Returns whether `MPSGraphGRUDescriptor` is available on this macOS version (macOS 13.0+).
pub fn is_mpsgraph_gru_available() -> bool {
    AnyClass::get(c"MPSGraphGRUDescriptor").is_some() && AnyClass::get(c"MPSGraph").is_some()
}

/// Returns whether `MPSNDArray -initWithBuffer:offset:descriptor:` is available (macOS 15.0+).
pub fn supports_ndarray_buffer_offset() -> bool {
    let Some(cls) = AnyClass::get(c"MPSNDArray") else {
        return false;
    };
    unsafe {
        let ok: Bool = msg_send![
            cls,
            instancesRespondToSelector: sel!(initWithBuffer:offset:descriptor:)
        ];
        ok.as_bool()
    }
}

/// Builds an `NSArray<NSNumber *>` representing a row-major `MPSShape`.
pub fn mps_shape(dims: &[usize]) -> Retained<NSArray<NSNumber>> {
    let nums: Vec<Retained<NSNumber>> = dims
        .iter()
        .map(|&d| NSNumber::new_isize(d as isize))
        .collect();
    NSArray::from_retained_slice(&nums)
}

/// Creates a new `MPSGraph` with `MPSGraphOptionsNone`.
pub fn new_graph() -> Obj {
    let cls = class_or_panic(c"MPSGraph");
    let graph: Retained<AnyObject> = unsafe { msg_send![cls, new] };
    unsafe {
        let _: () = msg_send![&*graph, setOptions: MPS_GRAPH_OPTIONS_NONE];
    }
    Obj(graph)
}

/// Creates an `MPSGraphGRUDescriptor` configured for Burn / PyTorch GRU semantics.
///
/// Gate ordering is `[r, z, n]` (`resetGateFirst = YES`), matching PyTorch `nn.GRU`.
/// `flipZ = NO` produces `h_t = (1 - z_t) * n_t + z_t * h_{t-1}`.
pub fn new_gru_descriptor(bidirectional: bool, training: bool, reset_after: bool) -> Obj {
    let cls = class_or_panic(c"MPSGraphGRUDescriptor");
    let desc: Retained<AnyObject> = unsafe { msg_send![cls, descriptor] };
    unsafe {
        let _: () = msg_send![&*desc, setBidirectional: Bool::new(bidirectional)];
        let _: () = msg_send![&*desc, setTraining: Bool::new(training)];
        let _: () = msg_send![&*desc, setResetGateFirst: Bool::YES];
        let _: () = msg_send![&*desc, setResetAfter: Bool::new(reset_after)];
        let _: () = msg_send![&*desc, setFlipZ: Bool::NO];
    }
    Obj(desc)
}

pub fn placeholder(graph: &Obj, dims: &[usize], data_type: u32) -> Obj {
    let shape = mps_shape(dims);
    let nil_name: *const NSString = ptr::null();
    let tensor: Retained<AnyObject> = unsafe {
        msg_send![
            graph.as_ref(),
            placeholderWithShape: &*shape,
            dataType: data_type,
            name: nil_name
        ]
    };
    Obj(tensor)
}

pub fn reshape(graph: &Obj, tensor: &Obj, dims: &[usize]) -> Obj {
    let shape = mps_shape(dims);
    let nil_name: *const NSString = ptr::null();
    let out: Retained<AnyObject> = unsafe {
        msg_send![
            graph.as_ref(),
            reshapeTensor: tensor.as_ref(),
            withShape: &*shape,
            name: nil_name
        ]
    };
    Obj(out)
}

pub fn transpose(graph: &Obj, tensor: &Obj, dim0: usize, dim1: usize) -> Obj {
    let nil_name: *const NSString = ptr::null();
    let out: Retained<AnyObject> = unsafe {
        msg_send![
            graph.as_ref(),
            transposeTensor: tensor.as_ref(),
            dimension: dim0 as NSUInteger,
            withDimension: dim1 as NSUInteger,
            name: nil_name
        ]
    };
    Obj(out)
}

pub fn slice(graph: &Obj, tensor: &Obj, dim: usize, start: isize, length: isize) -> Obj {
    let nil_name: *const NSString = ptr::null();
    let out: Retained<AnyObject> = unsafe {
        msg_send![
            graph.as_ref(),
            sliceTensor: tensor.as_ref(),
            dimension: dim as NSUInteger,
            start: start as NSInteger,
            length: length as NSInteger,
            name: nil_name
        ]
    };
    Obj(out)
}

pub fn squeeze(graph: &Obj, tensor: &Obj, axis: isize) -> Obj {
    let nil_name: *const NSString = ptr::null();
    let out: Retained<AnyObject> = unsafe {
        msg_send![
            graph.as_ref(),
            squeezeTensor: tensor.as_ref(),
            axis: axis as NSInteger,
            name: nil_name
        ]
    };
    Obj(out)
}

pub fn concat(graph: &Obj, a: &Obj, b: &Obj, dim: isize) -> Obj {
    let nil_name: *const NSString = ptr::null();
    let out: Retained<AnyObject> = unsafe {
        msg_send![
            graph.as_ref(),
            concatTensor: a.as_ref(),
            withTensor: b.as_ref(),
            dimension: dim as NSInteger,
            name: nil_name
        ]
    };
    Obj(out)
}

pub fn add(graph: &Obj, a: &Obj, b: &Obj) -> Obj {
    let nil_name: *const NSString = ptr::null();
    let out: Retained<AnyObject> = unsafe {
        msg_send![
            graph.as_ref(),
            additionWithPrimaryTensor: a.as_ref(),
            secondaryTensor: b.as_ref(),
            name: nil_name
        ]
    };
    Obj(out)
}

pub fn tensor_shape(tensor: &Obj) -> Vec<usize> {
    let shape: Option<Retained<NSArray<NSNumber>>> = unsafe { msg_send![tensor.as_ref(), shape] };
    let Some(shape) = shape else {
        return Vec::new();
    };
    (0..shape.count())
        .map(|i| shape.objectAtIndex(i).integerValue() as usize)
        .collect()
}

/// Calls `-[MPSGraph GRUWithSourceTensor:recurrentWeight:inputWeight:bias:initState:mask:secondaryBias:descriptor:name:]`.
#[allow(clippy::too_many_arguments)]
pub fn gru_op(
    graph: &Obj,
    source: &Obj,
    recurrent_weight: &Obj,
    input_weight: &Obj,
    bias: Option<&Obj>,
    init_state: &Obj,
    secondary_bias: Option<&Obj>,
    descriptor: &Obj,
) -> Vec<Obj> {
    let bias_ptr = bias.map_or(ptr::null(), Obj::as_ptr);
    let mask_ptr: *const AnyObject = ptr::null();
    let sec_bias_ptr = secondary_bias.map_or(ptr::null(), Obj::as_ptr);
    let nil_name: *const NSString = ptr::null();

    let arr: Retained<AnyObject> = unsafe {
        msg_send![
            graph.as_ref(),
            GRUWithSourceTensor: source.as_ref(),
            recurrentWeight: recurrent_weight.as_ref(),
            inputWeight: input_weight.as_ref(),
            bias: bias_ptr,
            initState: init_state.as_ref(),
            mask: mask_ptr,
            secondaryBias: sec_bias_ptr,
            descriptor: descriptor.as_ref(),
            name: nil_name
        ]
    };
    nsarray_to_vec(&arr)
}

/// Calls `-[MPSGraph GRUGradientsWithSourceTensor:...]`.
#[allow(clippy::too_many_arguments)]
pub fn gru_gradients_op(
    graph: &Obj,
    source: &Obj,
    recurrent_weight: &Obj,
    source_gradient: &Obj,
    z_state: &Obj,
    output_fwd: &Obj,
    input_weight: &Obj,
    bias: Option<&Obj>,
    init_state: &Obj,
    secondary_bias: Option<&Obj>,
    descriptor: &Obj,
) -> Vec<Obj> {
    let state_grad_ptr: *const AnyObject = ptr::null();
    let bias_ptr = bias.map_or(ptr::null(), Obj::as_ptr);
    let mask_ptr: *const AnyObject = ptr::null();
    let sec_bias_ptr = secondary_bias.map_or(ptr::null(), Obj::as_ptr);
    let nil_name: *const NSString = ptr::null();

    let arr: Retained<AnyObject> = unsafe {
        msg_send![
            graph.as_ref(),
            GRUGradientsWithSourceTensor: source.as_ref(),
            recurrentWeight: recurrent_weight.as_ref(),
            sourceGradient: source_gradient.as_ref(),
            zState: z_state.as_ref(),
            outputFwd: output_fwd.as_ref(),
            stateGradient: state_grad_ptr,
            inputWeight: input_weight.as_ref(),
            bias: bias_ptr,
            initState: init_state.as_ref(),
            mask: mask_ptr,
            secondaryBias: sec_bias_ptr,
            descriptor: descriptor.as_ref(),
            name: nil_name
        ]
    };
    nsarray_to_vec(&arr)
}

fn nsarray_to_vec(arr: &AnyObject) -> Vec<Obj> {
    let count: NSUInteger = unsafe { msg_send![arr, count] };
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let elem: Retained<AnyObject> = unsafe { msg_send![arr, objectAtIndex: i] };
        out.push(Obj(elem));
    }
    out
}

/// Wraps an `MTLBuffer` slice as a zero-copy `MPSGraphTensorData`.
///
/// - When `offset == 0`, wraps the `MTLBuffer` directly (macOS 13+).
/// - When `offset > 0`, wraps via `MPSNDArray initWithBuffer:offset:descriptor:`
///   with `preferPackedRows = YES` (macOS 15+).
pub fn tensor_data_from_buffer(
    buffer: &ProtocolObject<dyn MTLBuffer>,
    offset: usize,
    dims: &[usize],
    data_type: u32,
) -> Option<Obj> {
    let td_cls = class_or_panic(c"MPSGraphTensorData");
    let shape = mps_shape(dims);

    if offset == 0 {
        let allocated: Allocated<AnyObject> = unsafe { msg_send![td_cls, alloc] };
        let td: Option<Retained<AnyObject>> = unsafe {
            msg_send![
                allocated,
                initWithMTLBuffer: buffer,
                shape: &*shape,
                dataType: data_type
            ]
        };
        return td.map(Obj);
    }

    if !supports_ndarray_buffer_offset() {
        return None;
    }

    let desc_cls = class_or_panic(c"MPSNDArrayDescriptor");
    let desc: Retained<AnyObject> = unsafe {
        msg_send![
            desc_cls,
            descriptorWithDataType: data_type,
            shape: &*shape
        ]
    };
    unsafe {
        let _: () = msg_send![&*desc, setPreferPackedRows: Bool::YES];
    }

    let ndarray_cls = class_or_panic(c"MPSNDArray");
    let allocated_nd: Allocated<AnyObject> = unsafe { msg_send![ndarray_cls, alloc] };
    let ndarray: Option<Retained<AnyObject>> = unsafe {
        msg_send![
            allocated_nd,
            initWithBuffer: buffer,
            offset: offset as NSUInteger,
            descriptor: &*desc
        ]
    };
    let ndarray = ndarray?;

    let allocated_td: Allocated<AnyObject> = unsafe { msg_send![td_cls, alloc] };
    let td: Option<Retained<AnyObject>> = unsafe {
        msg_send![
            allocated_td,
            initWithMPSNDArray: &*ndarray
        ]
    };
    td.map(Obj)
}

/// Builds an `NSMutableDictionary` from `(MPSGraphTensor, MPSGraphTensorData)` pairs.
pub fn tensor_data_dict(entries: &[(&Obj, &Obj)]) -> Obj {
    let cls = class_or_panic(c"NSMutableDictionary");
    let dict: Retained<AnyObject> =
        unsafe { msg_send![cls, dictionaryWithCapacity: entries.len() as NSUInteger] };
    for (key, value) in entries {
        unsafe {
            let _: () = msg_send![&*dict, setObject: value.as_ref(), forKey: key.as_ref()];
        }
    }
    Obj(dict)
}

/// Creates an `MPSGraphDevice` wrapping `device`.
pub fn graph_device(device: &ProtocolObject<dyn MTLDevice>) -> Obj {
    let cls = class_or_panic(c"MPSGraphDevice");
    let dev: Retained<AnyObject> = unsafe { msg_send![cls, deviceWithMTLDevice: device] };
    Obj(dev)
}

/// Creates an `MPSGraphShapedType` for `(dims, data_type)`.
pub fn shaped_type(dims: &[usize], data_type: u32) -> Obj {
    let cls = class_or_panic(c"MPSGraphShapedType");
    let shape = mps_shape(dims);
    let allocated: Allocated<AnyObject> = unsafe { msg_send![cls, alloc] };
    let st: Retained<AnyObject> = unsafe {
        msg_send![
            allocated,
            initWithShape: &*shape,
            dataType: data_type
        ]
    };
    Obj(st)
}

/// Builds an `NSArray` from object references.
pub fn nsarray_from_objs(items: &[&Obj]) -> Obj {
    let cls = class_or_panic(c"NSMutableArray");
    let arr: Retained<AnyObject> =
        unsafe { msg_send![cls, arrayWithCapacity: items.len() as NSUInteger] };
    for item in items {
        unsafe {
            let _: () = msg_send![&*arr, addObject: item.as_ref()];
        }
    }
    Obj(arr)
}

/// Compiles `graph` once into a reusable `MPSGraphExecutable` with `MPSGraphOptionsNone`.
///
/// Returns `(executable, feed_order)` where `feed_order[i]` is the index in `feeds`
/// corresponding to `executable.feedTensors[i]`.
pub fn compile_executable(
    graph: &Obj,
    device: &ProtocolObject<dyn MTLDevice>,
    feeds: &[(&Obj, &[usize], u32)],
    targets: &[&Obj],
) -> (Obj, Vec<usize>) {
    let mps_dev = graph_device(device);
    let shaped_types: Vec<Obj> = feeds
        .iter()
        .map(|(_, dims, dt)| shaped_type(dims, *dt))
        .collect();
    let feed_pairs: Vec<(&Obj, &Obj)> = feeds
        .iter()
        .zip(shaped_types.iter())
        .map(|((ph, _, _), st)| (*ph, st))
        .collect();
    let feeds_dict = tensor_data_dict(&feed_pairs);
    let targets_arr = nsarray_from_objs(targets);
    let nil_ops: *const AnyObject = ptr::null();
    let nil_desc: *const AnyObject = ptr::null();

    let exec: Retained<AnyObject> = unsafe {
        msg_send![
            graph.as_ref(),
            compileWithDevice: mps_dev.as_ref(),
            feeds: feeds_dict.as_ref(),
            targetTensors: targets_arr.as_ref(),
            targetOperations: nil_ops,
            compilationDescriptor: nil_desc
        ]
    };
    unsafe {
        let _: () = msg_send![&*exec, setOptions: MPS_GRAPH_OPTIONS_NONE];
    }

    // `compileWithDevice:feeds:` builds `feedTensors` from an unordered dictionary, so
    // record the exact mapping from `exec.feedTensors[i]` back to `feeds[slot]`.
    let feed_tensors_arr: Retained<AnyObject> = unsafe { msg_send![&*exec, feedTensors] };
    let feed_tensors = nsarray_to_vec(&feed_tensors_arr);
    assert_eq!(
        feed_tensors.len(),
        feeds.len(),
        "MPSGraphExecutable feedTensors count mismatch"
    );
    let feed_order: Vec<usize> = feed_tensors
        .iter()
        .map(|ft| {
            feeds
                .iter()
                .position(|(ph, _, _)| ph.as_ptr() == ft.as_ptr())
                .expect("MPSGraphExecutable feedTensor not found in feeds")
        })
        .collect();

    (Obj(exec), feed_order)
}

/// Executes a precompiled `MPSGraphExecutable` synchronously on `command_queue`,
/// writing directly into the preallocated `results` buffers.
pub fn run_executable_with_results(
    executable: &Obj,
    command_queue: &ProtocolObject<dyn MTLCommandQueue>,
    inputs: &[&Obj],
    results: &[&Obj],
) {
    let inputs_arr = nsarray_from_objs(inputs);
    let results_arr = nsarray_from_objs(results);
    let nil_desc: *const AnyObject = ptr::null();
    let _out: Retained<AnyObject> = unsafe {
        msg_send![
            executable.as_ref(),
            runWithMTLCommandQueue: command_queue,
            inputsArray: inputs_arr.as_ref(),
            resultsArray: results_arr.as_ref(),
            executionDescriptor: nil_desc
        ]
    };
}

/// Creates a new `MTLCommandQueue` on `device`.
pub fn new_command_queue(
    device: &ProtocolObject<dyn MTLDevice>,
) -> Retained<ProtocolObject<dyn MTLCommandQueue>> {
    device
        .newCommandQueue()
        .expect("Metal device failed to create MTLCommandQueue")
}
