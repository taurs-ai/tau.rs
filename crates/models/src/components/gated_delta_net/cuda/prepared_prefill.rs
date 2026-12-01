//! Prepared GDN CUDA registration by stage.

mod direct_storage;
mod flashinfer;
mod producers;
mod recurrence;

pub(crate) use recurrence::BlockDecay;
