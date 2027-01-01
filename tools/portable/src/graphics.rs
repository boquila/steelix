//! Adapter inventory for the isolated driver probe. Never open a logical GPU
//! device or expose a hardware serial number while identifying adapters.

use crate::{Unavailable, V};
use anyhow::{Result, ensure};
use serde_json::json;

#[cfg(any(windows, target_os = "linux"))]
pub use vulkan_probe::vulkan;

#[cfg(any(windows, target_os = "linux"))]
mod vulkan_probe {
    use super::*;
    use anyhow::anyhow;
    use ash::vk;

    fn create_error(code: vk::Result) -> anyhow::Error {
        let message = format!("vkCreateInstance failed ({})", code.as_raw());
        if code == vk::Result::ERROR_INCOMPATIBLE_DRIVER {
            Unavailable(message).into()
        } else {
            anyhow!(message)
        }
    }

    fn adapter(
        info: &vk::PhysicalDeviceProperties,
        memory: &vk::PhysicalDeviceMemoryProperties,
    ) -> Result<V> {
        let name = info.device_name_as_c_str()?.to_string_lossy();
        ensure!(!name.is_empty(), "Vulkan adapter has no name");
        let kind = match info.device_type {
            vk::PhysicalDeviceType::INTEGRATED_GPU => "integrated",
            vk::PhysicalDeviceType::DISCRETE_GPU => "discrete",
            vk::PhysicalDeviceType::VIRTUAL_GPU => "virtual",
            vk::PhysicalDeviceType::CPU => "cpu",
            _ => "other",
        };
        let api = info.api_version;
        let heaps = memory
            .memory_heaps
            .get(..memory.memory_heap_count as usize)
            .ok_or_else(|| anyhow!("Invalid Vulkan heap count"))?;
        let local = heaps
            .iter()
            .filter(|heap| heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
            .try_fold(0u64, |sum, heap| sum.checked_add(heap.size))
            .ok_or_else(|| anyhow!("Invalid Vulkan heap sizes"))?;
        Ok(json!({
            "name": name,
            "type": kind,
            "vendor_id": format!("{:#x}", info.vendor_id),
            "device_id": format!("{:#x}", info.device_id),
            "vulkan_api": format!("{}.{}.{}", vk::api_version_major(api),
                vk::api_version_minor(api), vk::api_version_patch(api)),
            "driver_version_raw": info.driver_version,
            "device_local_heap_bytes": local
        }))
    }

    fn inventory(instance: &ash::Instance) -> Result<V> {
        // SAFETY: Instance is live throughout. Each physical device handle is
        // queried only through the instance that returned it.
        let devices = unsafe { instance.enumerate_physical_devices() }
            .map_err(|e| anyhow!("vkEnumeratePhysicalDevices failed ({})", e.as_raw()))?;
        if devices.is_empty() {
            return Err(Unavailable("no Vulkan adapters".into()).into());
        }
        let mut adapters = Vec::with_capacity(devices.len());
        for device in devices {
            let (info, memory) = unsafe {
                (
                    instance.get_physical_device_properties(device),
                    instance.get_physical_device_memory_properties(device),
                )
            };
            adapters.push(adapter(&info, &memory)?);
        }
        Ok(V::Array(adapters))
    }

    pub fn vulkan() -> Result<V> {
        let loader = crate::hardware::driver("vulkan-1.dll", "libvulkan.so.1")?;
        // SAFETY: The system loader exports this exact Vulkan function. Keep it
        // loaded until all instance calls (including destruction) are finished.
        let entry = unsafe {
            let get = loader
                .get::<vk::PFN_vkGetInstanceProcAddr>(b"vkGetInstanceProcAddr\0")
                .map_err(|_| anyhow!("Vulkan loader lacks vkGetInstanceProcAddr"))?;
            ash::Entry::from_static_fn(ash::StaticFn {
                get_instance_proc_addr: *get,
            })
        };
        // SAFETY: The default Vulkan 1.0 instance requests no extensions,
        // layers, or custom allocator. No child resources need destruction.
        let instance = unsafe { entry.create_instance(&vk::InstanceCreateInfo::default(), None) }
            .map_err(create_error)?;
        let found = inventory(&instance);
        unsafe { instance.destroy_instance(None) };
        found
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn incompatible_driver_is_distinct_from_failed_probe() {
            let absent = create_error(vk::Result::ERROR_INCOMPATIBLE_DRIVER);
            assert!(absent.is::<Unavailable>());
            assert_eq!(absent.to_string(), "vkCreateInstance failed (-9)");
            let failed = create_error(vk::Result::ERROR_DEVICE_LOST);
            assert!(!failed.is::<Unavailable>());
            assert_eq!(failed.to_string(), "vkCreateInstance failed (-4)");
        }

        #[test]
        fn vulkan_reports_only_device_local_heaps() {
            let info = vk::PhysicalDeviceProperties::default()
                .device_type(vk::PhysicalDeviceType::CPU)
                .device_name(c"test adapter")
                .unwrap()
                .driver_version(99)
                .api_version(vk::make_api_version(0, 1, 3, 250))
                .vendor_id(0x10de)
                .device_id(0x1234);
            let gpu = vk::MemoryHeap::default().flags(vk::MemoryHeapFlags::DEVICE_LOCAL);
            let memory = vk::PhysicalDeviceMemoryProperties::default().memory_heaps(&[
                gpu.size(1 << 33),
                vk::MemoryHeap::default().size(512),
                gpu.size(128),
            ]);
            assert_eq!(
                adapter(&info, &memory).unwrap(),
                json!({
                    "name":"test adapter", "type":"cpu", "vendor_id":"0x10de",
                    "device_id":"0x1234", "vulkan_api":"1.3.250", "driver_version_raw":99,
                    "device_local_heap_bytes":(1u64 << 33) + 128
                })
            );
        }
    }
}

#[cfg(not(any(windows, target_os = "linux")))]
pub fn vulkan() -> Result<V> {
    Err(Unavailable("Vulkan requires Windows or Linux".into()).into())
}

#[cfg(any(target_os = "macos", test))]
fn metal_adapter(name: &str, unified: bool, working_set: u64) -> Result<V> {
    ensure!(!name.is_empty(), "Metal adapter has no name");
    let kind = if name.to_ascii_lowercase().contains("paravirtual") {
        "virtual"
    } else if unified {
        "integrated"
    } else {
        "discrete"
    };
    Ok(json!({
        "name": name, "api": "Metal", "type": kind, "unified_memory": unified,
        "recommended_working_set_bytes": working_set
    }))
}

#[cfg(target_os = "macos")]
pub fn metal() -> Result<V> {
    use objc2_metal::{MTLCopyAllDevices, MTLDevice};
    let devices = MTLCopyAllDevices();
    if devices.count() == 0 {
        return Err(Unavailable("no Metal adapters".into()).into());
    }
    let mut adapters = Vec::with_capacity(devices.count());
    for index in 0..devices.count() {
        let device = devices.objectAtIndex(index);
        adapters.push(metal_adapter(
            &device.name().to_string(),
            device.hasUnifiedMemory(),
            device.recommendedMaxWorkingSetSize(),
        )?);
    }
    Ok(V::Array(adapters))
}

#[cfg(not(target_os = "macos"))]
pub fn metal() -> Result<V> {
    Err(Unavailable("Metal requires macOS".into()).into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unified_memory_does_not_hide_virtual_metal_devices() {
        let a = metal_adapter("Apple Paravirtual Device", true, 1234).unwrap();
        assert_eq!(a["type"], "virtual");
        assert_eq!(a["recommended_working_set_bytes"], 1234);
        assert_eq!(
            metal_adapter("Test", true, 0).unwrap()["type"],
            "integrated"
        );
        assert_eq!(metal_adapter("Test", false, 0).unwrap()["type"], "discrete");
        assert!(metal_adapter("", true, 0).is_err());
    }
}
