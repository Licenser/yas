//! What Linux's driver for AMD's cards tells of a GPU, in the files that it keeps for each: what its version or the GPU
//! does not tell is none.

#[cfg(test)]
mod tests;

use crate::gpu::Bytes;
use crate::gpu::clocks::{Celsius, Connected, Limits, Megahertz, Reason, Values, Watts};
use std::path::{Path, PathBuf};
use std::str::FromStr;
use std::{fs, process};

/// Where the driver lists the GPUs that compute, and the programs on them.
const COMPUTE: &str = "/sys/class/kfd/kfd";

/// A GPU as the driver knows it.
pub(in crate::gpu) struct Device {
    /// Its folder among the PCI devices.
    card: PathBuf,
    /// The folder of its sensors.
    sensors: PathBuf,
    /// The driver's number of it among the GPUs that compute.
    compute: Option<u32>,
}

/// The number that the file at `path` holds.
fn number<T: FromStr>(path: &Path) -> Option<T> {
    fs::read_to_string(path).ok()?.trim().parse().ok()
}

/// The fastest of the clocks that `list` gives, a line each, such as `1: 2500Mhz *`.
fn fastest(list: &str) -> Option<Megahertz> {
    let clocks = list.lines().filter_map(|line| {
        let (_, clock) = line.split_once(": ")?;
        let digits = clock.split_once(|c: char| !c.is_ascii_digit())?.0;
        digits.parse().ok().map(Megahertz)
    });
    clocks.max()
}

/// The generation of a PCI Express link of `speed`, such as `16.0 GT/s PCIe`.
fn generation(speed: &str) -> Option<u32> {
    let speed: f64 = speed.split_whitespace().next()?.parse().ok()?;
    let of_each = [2.5, 5.0, 8.0, 16.0, 32.0, 64.0];
    let at = of_each.iter().position(|each| (each - speed).abs() < 0.1)?;
    u32::try_from(at + 1).ok()
}

/// Where the driver places the GPU at `address`, such as `0000:03:00.0`: its PCI domain, and its bus, device and
/// function in one number.
fn place(address: &str) -> Option<(u32, u32)> {
    let hex = |digits| u32::from_str_radix(digits, 16).ok();
    let (rest, function) = address.split_once('.')?;
    let mut parts = rest.split(':').map(hex);
    let [domain, bus, device] = [parts.next()??, parts.next()??, parts.next()??];
    Some((domain, bus << 8 | device << 3 | hex(function)?))
}

/// The value of `name` in `properties`, a line each.
fn property(properties: &str, name: &str) -> Option<u32> {
    let lines = properties.lines().filter_map(|line| line.split_once(' '));
    let mut values = lines.filter(|(key, _)| *key == name);
    values.next()?.1.trim().parse().ok()
}

/// The number of the GPU at `address` among those that compute.
fn compute_number(address: &str) -> Option<u32> {
    let place = place(address)?;
    let nodes = fs::read_dir(Path::new(COMPUTE).join("topology/nodes")).ok()?;
    nodes.flatten().find_map(|node| {
        let properties = fs::read_to_string(node.path().join("properties")).ok()?;
        let of = |name| property(&properties, name);
        let here = of("domain")? == place.0 && of("location_id")? == place.1;
        here.then(|| number(&node.path().join("gpu_id")))?
    })
}

fn watts(microwatts: u64) -> Watts {
    #[expect(clippy::cast_precision_loss, reason = "a card's power")]
    Watts(microwatts as f64 / 1e6)
}

impl Device {
    /// The GPU at `address` on the PCI bus.
    pub(super) fn at(address: &str) -> Option<Self> {
        Self::within(Path::new("/sys/bus/pci/devices"), address)
    }

    /// The GPU whose folder in `devices` is `address`.
    fn within(devices: &Path, address: &str) -> Option<Self> {
        let card = devices.join(address);
        let mut sensors = fs::read_dir(card.join("hwmon")).ok()?.flatten();
        let sensors = sensors.find(|folder| folder.path().join("name").exists())?;
        Some(Self {
            sensors: sensors.path(),
            compute: compute_number(address),
            card,
        })
    }

    /// The number of the sensor `name`.
    fn sensor<T: FromStr>(&self, name: &str) -> Option<T> {
        number(&self.sensors.join(name))
    }

    /// The clock that the sensor `name` gives in hertz.
    fn clock(&self, name: &str) -> Option<Megahertz> {
        let hertz: u64 = self.sensor(name)?;
        u32::try_from(hertz / 1_000_000).ok().map(Megahertz)
    }

    pub(in crate::gpu) fn limits(&self) -> Limits {
        let most = |list| fastest(&fs::read_to_string(self.card.join(list)).ok()?);
        Limits {
            sm: most("pp_dpm_sclk"),
            memory: most("pp_dpm_mclk"),
            power: self.sensor("power1_cap").map(watts),
            default_power: self.sensor("power1_cap_default").map(watts),
        }
    }

    /// The link that the slot gives the card: the slowest from the processor to the GPU, as the card has links of its
    /// own behind it.
    pub(in crate::gpu) fn connected(&self) -> Connected {
        let card = fs::canonicalize(&self.card).unwrap_or_default();
        let links = || {
            card.ancestors()
                .take_while(|on| on.join("max_link_speed").exists())
        };
        let speed = |on: &Path| generation(&fs::read_to_string(on.join("max_link_speed")).ok()?);
        Connected {
            most_pcie_generation: links().filter_map(speed).min(),
            most_pcie_lanes: links()
                .filter_map(|on| number(&on.join("max_link_width")))
                .filter(|&lanes| lanes > 0)
                .min(),
            // TODO: count the programs that compute or draw on it, once it is known which files tell both.
            programs: None,
        }
    }

    /// The GPU's memory that this process takes.
    pub(in crate::gpu) fn taken(&self) -> Option<Bytes> {
        let own = format!("proc/{}/vram_{}", process::id(), self.compute?);
        number(&Path::new(COMPUTE).join(own)).map(Bytes)
    }

    /// The power at the moment, or the mean of a while where the card tells only that.
    pub(in crate::gpu) fn power(&self) -> Option<Watts> {
        let power = self.sensor("power1_input");
        power.or_else(|| self.sensor("power1_average")).map(watts)
    }

    pub(in crate::gpu) fn values(&self) -> Values {
        let temperature: Option<u32> = self.sensor("temp1_input");
        Values {
            sm: self.clock("freq1_input"),
            memory: self.clock("freq2_input"),
            temperature: temperature.map(|thousandths| Celsius(thousandths / 1000)),
            // TODO: read what holds the clocks down from `gpu_metrics`, whose layout differs by version.
            held: [None; Reason::ALL.len()],
        }
    }
}
