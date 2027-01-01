use super::{Device, fastest, generation, place, property};
use crate::gpu::clocks::{Celsius, Megahertz, Watts};
use std::fs;

/// The driver's texts give the fastest clock, the link's generation, and the GPU's place as the compute driver has it.
#[test]
fn the_drivers_texts_are_read() {
    assert_eq!(fastest("0: 500Mhz *\n1: 2615Mhz\n"), Some(Megahertz(2615)));
    assert_eq!(fastest("0: 2482Mhz *\n1: 500Mhz\n"), Some(Megahertz(2482)));
    assert_eq!(fastest(""), None);
    assert_eq!(generation("16.0 GT/s PCIe\n"), Some(4));
    assert_eq!(generation("2.5 GT/s PCIe\n"), Some(1));
    assert_eq!(generation("Unknown\n"), None);
    assert_eq!(place("0000:03:00.0"), Some((0, 0x300)));
    assert_eq!(place("0001:c1:02.1"), Some((1, 0xc111)));
    assert_eq!(place("03:00"), None);
    let properties = "cpu_cores_count 0\nlocation_id 768\ndomain 0\n";
    assert_eq!(property(properties, "location_id"), Some(768));
    assert_eq!(property(properties, "location"), None);
}

/// A card's folder gives its clocks in megahertz, its power in watts and its temperature in degrees, and nothing where a
/// file is missing.
#[test]
fn a_cards_folder_tells_its_values() {
    let devices = tempfile::tempdir().unwrap();
    let sensors = devices.path().join("0000:03:00.0/hwmon/hwmon4");
    fs::create_dir_all(&sensors).unwrap();
    for (name, text) in [
        ("name", "amdgpu"),
        ("freq1_input", "2371000000"),
        ("freq2_input", "1249000000"),
        ("power1_average", "212000000"),
        ("power1_cap", "303000000"),
        ("temp1_input", "57000"),
    ] {
        fs::write(sensors.join(name), format!("{text}\n")).unwrap();
    }
    let device = Device::within(devices.path(), "0000:03:00.0").unwrap();
    let values = device.values();
    assert_eq!(values.sm, Some(Megahertz(2371)));
    assert_eq!(values.memory, Some(Megahertz(1249)));
    assert_eq!(values.temperature, Some(Celsius(57)));
    assert_eq!(device.power(), Some(Watts(212.0)));
    let limits = device.limits();
    assert_eq!(limits.power, Some(Watts(303.0)));
    assert_eq!((limits.sm, limits.default_power), (None, None));
    assert!(Device::within(devices.path(), "0000:04:00.0").is_none());
}
