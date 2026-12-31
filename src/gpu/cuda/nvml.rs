//! What NVIDIA's management library tells of a GPU. It comes with the driver and is loaded once it is first asked;
//! what its version or the GPU does not tell is none.
//!
//! The reasons that hold the clocks down are asked as those in force: driver 620's counts of the time under each stood
//! still or jumped back on cards at their power limit.

#[cfg(test)]
mod tests;

use crate::gpu::clocks::{Celsius, Held, Limits, Megahertz, Reason, Values, Watts};
use crate::gpu::{Bytes, Connected};
use nvml_wrapper::bitmasks::device::ThrottleReasons;
use nvml_wrapper::enum_wrappers::device::{Clock, TemperatureSensor};
use nvml_wrapper::enums::device::{SampleValue, UsedGpuMemory};
use nvml_wrapper::error::{Bits, NvmlError};
use nvml_wrapper::structs::device::FieldId;
use nvml_wrapper::sys_exports::field_id;
use nvml_wrapper::{Device as Handle, Nvml};
use std::process;
use std::sync::OnceLock;

/// A GPU as the library knows it.
pub(in crate::gpu) struct Device {
    handle: Handle<'static>,
    /// The bits of the reasons that the GPU tells of.
    reasons: u64,
}

/// The power at the moment: the library's plain call gives the mean of a second from Ampere on.
const POWER: FieldId = FieldId(field_id::NVML_FI_DEV_POWER_INSTANT);

impl Reason {
    /// The library's bit for it, of its `nvmlClocksEventReasons`.
    const fn bit(self) -> u64 {
        match self {
            Self::Idle => 1,
            Self::ClocksSet => 1 << 1,
            Self::PowerLimit => 1 << 2,
            Self::Slowdown => 1 << 3,
            Self::SyncBoost => 1 << 4,
            Self::Heat => 1 << 5,
            Self::HeatSlowdown => 1 << 6,
            Self::PowerBrake => 1 << 7,
            Self::Display => 1 << 8,
            Self::BoardLimit => 1 << 9,
            Self::Reliability => 1 << 10,
        }
    }
}

/// All bits of what the library told, where its wrapper refuses those that it has no name for.
fn bits(told: &Result<ThrottleReasons, NvmlError>) -> Option<u64> {
    match *told {
        Ok(ref reasons) => Some(reasons.bits()),
        Err(NvmlError::IncorrectBits(Bits::U64(bits))) => Some(bits),
        Err(_) => None,
    }
}

/// What the `bits` of the reasons in force tell of each, where the GPU tells of those in `known`.
pub(super) fn held(bits: Option<u64>, known: u64) -> Held {
    Reason::ALL.map(|reason| {
        let bits = bits.filter(|_| known & reason.bit() != 0)?;
        Some(bits & reason.bit() != 0)
    })
}

fn watts(milliwatts: u32) -> Watts {
    Watts(f64::from(milliwatts) / 1e3)
}

/// The library, where the system has it.
fn library() -> Option<&'static Nvml> {
    static LIBRARY: OnceLock<Option<Nvml>> = OnceLock::new();
    let open = || {
        Nvml::init()
            .inspect_err(|error| tracing::info!(%error, "the GPUs' clocks and power stay unknown"))
            .ok()
    };
    LIBRARY.get_or_init(open).as_ref()
}

impl Device {
    /// The GPU at `address` on the PCI bus: the library numbers GPUs in an order of its own.
    pub(super) fn at(address: String) -> Option<Self> {
        let handle = library()?
            .device_by_pci_bus_id(address)
            .inspect_err(|error| tracing::info!(%error, "a GPU's clocks and power stay unknown"))
            .ok()?;
        let reasons = bits(&handle.supported_throttle_reasons_strict()).unwrap_or(u64::MAX);
        Some(Self { handle, reasons })
    }

    pub(in crate::gpu) fn limits(&self) -> Limits {
        let most = |clock| self.handle.max_clock_info(clock).ok().map(Megahertz);
        let default_power = self.handle.power_management_limit_default();
        Limits {
            sm: most(Clock::SM),
            memory: most(Clock::Memory),
            power: self.handle.enforced_power_limit().ok().map(watts),
            default_power: default_power.ok().map(watts),
        }
    }

    pub(in crate::gpu) fn connected(&self) -> Connected {
        let compute = self.handle.running_compute_processes();
        let graphics = self.handle.running_graphics_processes();
        Connected {
            most_pcie_generation: self.handle.max_pcie_link_gen().ok(),
            most_pcie_lanes: self.handle.max_pcie_link_width().ok(),
            programs: (compute.ok().zip(graphics.ok()))
                .map(|(compute, graphics)| compute.len() + graphics.len()),
        }
    }

    /// The GPU's memory that this process takes.
    pub(in crate::gpu) fn taken(&self) -> Option<Bytes> {
        let programs = self.handle.running_compute_processes().ok()?;
        let own = programs
            .iter()
            .find(|program| program.pid == process::id())?;
        match own.used_gpu_memory {
            UsedGpuMemory::Used(bytes) => usize::try_from(bytes).ok().map(Bytes),
            UsedGpuMemory::Unavailable => None,
        }
    }

    pub(in crate::gpu) fn power(&self) -> Option<Watts> {
        let told = self.handle.field_values_for(&[POWER]).ok()?.pop()?;
        match told.ok()?.value.ok()? {
            SampleValue::U32(power) => Some(watts(power)),
            _ => None,
        }
    }

    pub(in crate::gpu) fn values(&self) -> Values {
        let clock = |clock| self.handle.clock_info(clock).ok().map(Megahertz);
        let temperature = self.handle.temperature(TemperatureSensor::Gpu);
        let reasons = bits(&self.handle.current_throttle_reasons_strict());
        Values {
            sm: clock(Clock::SM),
            memory: clock(Clock::Memory),
            temperature: temperature.ok().map(Celsius),
            held: held(reasons, self.reasons),
        }
    }
}
