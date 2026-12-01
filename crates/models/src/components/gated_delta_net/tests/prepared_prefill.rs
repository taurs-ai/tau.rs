//! Prepared GDN operator contracts for gate production, recurrence and norm.

mod norm;
mod producers;
mod recurrence;

use crate::components::cuda::program::test_support::exact;
use crate::components::gated_delta_net::cuda::{BlockDecay, prefill_convolution_cuda};
use crate::components::{PreparedProgram, ProgramBuffers, ProgramResources};
use candle::{DType, Tensor};
