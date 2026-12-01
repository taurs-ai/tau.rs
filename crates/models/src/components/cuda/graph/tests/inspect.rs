//! Device storage and CUDA graph node inspection for tests.

use super::super::*;
use candle::cuda_backend::cudarc::driver::DevicePtr;
use candle::{DType, Storage, Tensor};
use std::collections::HashMap;

/// Reads the actual CUDA allocation address for retained activation or metadata
/// slots. Graph lifetime tests compare these identities without copying data.
pub(crate) fn address(tensor: &Tensor) -> u64 {
    let (storage, _) = tensor.storage_and_layout();
    let Storage::Cuda(storage) = &*storage else {
        panic!("expected CUDA storage")
    };
    let stream = storage.device.cuda_stream();
    let (pointer, _guard) = match tensor.dtype() {
        DType::BF16 => storage
            .as_cuda_slice::<half::bf16>()
            .unwrap()
            .device_ptr(&stream),
        DType::U32 => storage.as_cuda_slice::<u32>().unwrap().device_ptr(&stream),
        dtype => panic!("unsupported graph address dtype {dtype:?}"),
    };
    pointer
}

/// Inspects the actual graph, rather than inferring replay from output alone.
pub(crate) fn node_types<F>(
    graph: &CapturedGraph<F>,
) -> HashMap<sys::CUgraphNodeType, usize>
where
    F: FnMut() -> Result<()>,
{
    let nodes = graph_nodes(graph);
    let mut types = HashMap::new();
    for node in nodes {
        let mut kind = sys::CUgraphNodeType::CU_GRAPH_NODE_TYPE_EMPTY;
        // SAFETY: Node belongs to the retained graph.
        unsafe { sys::cuGraphNodeGetType(node, &mut kind) }
            .result()
            .unwrap();
        *types.entry(kind).or_default() += 1;
    }
    types
}

/// Returns live graph nodes for test-only type and launch-geometry inspection.
fn graph_nodes<F: FnMut() -> Result<()>>(
    graph: &CapturedGraph<F>,
) -> Vec<sys::CUgraphNode> {
    let mut count = graph.graph.node_count().unwrap();
    let mut nodes = vec![ptr::null_mut(); count];
    // SAFETY: The graph is live on this thread and both output buffers are sized.
    unsafe {
        sys::cuGraphGetNodes(graph.graph.graph, nodes.as_mut_ptr(), &mut count)
            .result()
            .unwrap();
    }
    nodes
}

/// Reads actual grid/block dimensions of captured kernels. Attention tuning
/// compares these receipts with requested tiles before timing, so a silently
/// ignored profile cannot appear qualified just by producing the same output.
pub(crate) fn kernel_dimensions<F: FnMut() -> Result<()>>(
    graph: &CapturedGraph<F>,
) -> Vec<([u32; 3], [u32; 3])> {
    let mut dimensions = Vec::new();
    for node in graph_nodes(graph) {
        let mut kind = sys::CUgraphNodeType::CU_GRAPH_NODE_TYPE_EMPTY;
        // SAFETY: The node belongs to this retained graph on its owning thread.
        unsafe {
            sys::cuGraphNodeGetType(node, &mut kind).result().unwrap();
        }
        if kind == sys::CUgraphNodeType::CU_GRAPH_NODE_TYPE_KERNEL {
            // SAFETY: The driver initializes all fields of this output packet.
            let mut p: sys::CUDA_KERNEL_NODE_PARAMS = unsafe { std::mem::zeroed() };
            // SAFETY: The retained node is a kernel and p has the declared ABI.
            unsafe {
                sys::cuGraphKernelNodeGetParams_v2(node, &mut p)
                    .result()
                    .unwrap();
            }
            dimensions.push((
                [p.gridDimX, p.gridDimY, p.gridDimZ],
                [p.blockDimX, p.blockDimY, p.blockDimZ],
            ));
        }
    }
    dimensions
}

/// CUDA graph-pool backing pages can remain in use after graph destruction.
pub(in crate::components) fn used_graph_memory(device: &Device) -> u64 {
    let stream = device.as_cuda_device().unwrap().cuda_stream();
    stream.synchronize().unwrap();
    let mut bytes = 0_u64;
    // SAFETY: The context is active and the attribute writes one u64 value.
    unsafe {
        sys::cuDeviceGetGraphMemAttribute(
            stream.context().cu_device(),
            sys::CUgraphMem_attribute::CU_GRAPH_MEM_ATTR_USED_MEM_CURRENT,
            (&mut bytes as *mut u64).cast(),
        )
    }
    .result()
    .unwrap();
    bytes
}
