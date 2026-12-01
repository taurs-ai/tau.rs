//! Reserved tensor and native scratch for one prepared prefill region.
//! Planning may grow capacities; smaller live plans only create tensor views.

use candle::{DType, Device, Result, Shape, Tensor};
use std::{any::Any, cell::RefCell, rc::Rc};

/// One typed ordinal in the shared temporary-tensor bank. ProgramBuffers::tensor
/// matches dtype and registration number so independently prepared layers reuse
/// compatible storage without aliasing two live slots within one region. The retained
/// tensor owns capacity; live operations borrow prefix views of it.
struct TensorSlot {
    dtype: DType,
    number: usize,
    value: Tensor,
}

/// Cold-prepared storage for one serialized prefill region. It retains a device, a
/// shared typed tensor bank, region-local native scratch and cursors describing the
/// order in which builders request those objects. It stores reusable allocations rather
/// than a token history or executable graph.
///
/// new starts an allocation-planning bank; regions gives sequential decoder layers a
/// shared tensor bank with separate native resources. rewind restarts registration and
/// selects planning versus sealed reuse. tensor may grow storage only while planning;
/// resource reuses a typed native object at its recorded ordinal.
///
/// PreparedPrefill reserves the largest chunk/context before binding live plans. Those
/// plans retain stable views and may share this bank only under stream serialization.
/// Layer outputs and KV/GDN state have independent owners because they must outlive
/// temporary reuse. Diagnostic accounting methods identify shared banks and inspect
/// tensor bytes/addresses; opaque native scratch is separate.
pub(crate) struct ProgramBuffers {
    device: Device,
    tensors: Rc<RefCell<Vec<TensorSlot>>>,
    resources: Vec<Rc<dyn Any>>,
    tensor_cursor: Vec<(DType, usize)>,
    resource_cursor: usize,
    planning: bool,
}

impl ProgramBuffers {
    /// Starts an empty bank on the model device. Builders visit maximum
    /// chunk/context geometry during planning before sealing live-plan reuse.
    pub fn new(device: &Device) -> Rc<RefCell<Self>> {
        Rc::new(RefCell::new(Self {
            device: device.clone(),
            tensors: Rc::new(RefCell::new(Vec::new())),
            resources: Vec::new(),
            tensor_cursor: Vec::new(),
            resource_cursor: 0,
            planning: true,
        }))
    }

    /// Shares temporary tensors across sequential layers. Native workspace and
    /// layout words remain region-local; layer outputs and GDN/KV state stay
    /// outside the bank. These regions must not execute concurrently.
    pub fn regions(device: &Device, count: usize) -> Vec<Rc<RefCell<Self>>> {
        let bank = Rc::new(RefCell::new(Vec::new()));
        (0..count)
            .map(|_| {
                Rc::new(RefCell::new(Self {
                    device: device.clone(),
                    tensors: Rc::clone(&bank),
                    resources: Vec::new(),
                    tensor_cursor: Vec::new(),
                    resource_cursor: 0,
                    planning: true,
                }))
            })
            .collect()
    }

    /// Rewinds registration order without freeing data. Sealing the allocation
    /// pass makes an underestimated reservation an explicit preparation error.
    pub fn rewind(&mut self, planning: bool) {
        self.tensor_cursor.clear();
        self.resource_cursor = 0;
        self.planning = planning;
    }

    /// Makes a contiguous prefix view. Only planning may create/grow storage.
    pub(super) fn tensor(&mut self, shape: Shape, dtype: DType) -> Result<Tensor> {
        let entry = match self.tensor_cursor.iter().position(|(d, _)| *d == dtype) {
            Some(i) => i,
            None => {
                self.tensor_cursor.push((dtype, 0));
                self.tensor_cursor.len() - 1
            }
        };
        let number = self.tensor_cursor[entry].1;
        self.tensor_cursor[entry].1 += 1;
        let count = shape.elem_count();
        if count == 0 || i32::try_from(count).is_err() {
            candle::bail!("invalid prepared prefill buffer size")
        }
        let mut tensors = self.tensors.borrow_mut();
        let slot = tensors
            .iter()
            .position(|s| s.dtype == dtype && s.number == number);
        let enough = slot.is_some_and(|i| tensors[i].value.elem_count() >= count);
        if !enough {
            if !self.planning {
                let reserved = slot.map(|i| tensors[i].value.elem_count());
                candle::bail!(
                    "prepared prefill tensor reservation is insufficient: \
                     dtype={dtype:?}, ordinal={number}, requested={count}, \
                     reserved={reserved:?}"
                )
            }
            let value = Tensor::zeros(count, dtype, &self.device)?;
            match slot {
                Some(i) => tensors[i].value = value,
                None => tensors.push(TensorSlot {
                    dtype,
                    number,
                    value,
                }),
            }
        }
        let slot = slot.unwrap_or(tensors.len() - 1);
        tensors[slot].value.narrow(0, 0, count)?.reshape(shape)
    }

    /// Retains native component scratch in matching registration order.
    /// Builders separately validate live dimensions against this cached object.
    pub(super) fn resource<T: 'static>(
        &mut self,
        create: impl FnOnce() -> Result<T>,
    ) -> Result<Rc<T>> {
        let slot = self.resource_cursor;
        self.resource_cursor += 1;
        if slot == self.resources.len() {
            if !self.planning {
                candle::bail!("prepared prefill native scratch was not reserved")
            }
            self.resources.push(Rc::new(create()?));
        }
        Rc::clone(&self.resources[slot])
            .downcast::<T>()
            .map_err(|_| {
                candle::Error::Msg(
                    "prepared prefill scratch registration changed".to_owned(),
                )
            })
    }

    /// Counts tensor bytes separately from opaque native scratch/process peak.
    pub fn tensor_bytes(&self) -> usize {
        self.tensors
            .borrow()
            .iter()
            .map(|s| s.value.elem_count() * s.dtype.size_in_bytes())
            .sum()
    }

    /// Supplies storage identities for reservation/rebuild lifecycle gates.
    #[cfg(test)]
    pub fn identities(&self) -> Vec<candle::TensorId> {
        self.tensors.borrow().iter().map(|s| s.value.id()).collect()
    }

    /// Identifies a shared bank so diagnostics count its storage once.
    #[cfg(test)]
    pub fn bank_id(&self) -> usize {
        Rc::as_ptr(&self.tensors) as usize
    }
}
