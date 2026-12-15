//! Public API and global state, mirroring v3.1_src/lsfg.cpp.

use std::collections::HashMap;
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::{Mutex, OnceLock};

use ash::vk;

use crate::core::Instance;
use crate::error::{CoreError, VulkanError};
use crate::vulkan::Vulkan;
use super::Context;

struct State {
    instance: Option<Instance>,
    device: Option<Vulkan>,
    contexts: HashMap<i32, Context>,
}

impl State {
    fn new() -> Self {
        Self {
            instance: None,
            device: None,
            contexts: HashMap::new(),
        }
    }
}

fn state() -> &'static Mutex<State> {
    static STATE: OnceLock<Mutex<State>> = OnceLock::new();
    STATE.get_or_init(|| Mutex::new(State::new()))
}

fn next_context_id() -> i32 {
    static NEXT_ID: AtomicI32 = AtomicI32::new(1);
    NEXT_ID.fetch_add(1, Ordering::Relaxed)
}

pub fn initialize(
    device_uuid: u64,
    is_hdr: bool,
    flow_scale: f32,
    generation_count: u64,
    loader: impl Fn(&str) -> Vec<u8> + Send + Sync + 'static,
) -> Result<(), CoreError> {
    let mut guard = state().lock().unwrap();
    let st = &mut *guard;
    if st.instance.is_some() || st.device.is_some() {
        return Ok(());
    }
    let instance = Instance::new()?;
    let device = crate::core::Device::new(&instance, device_uuid)?;
    let vk = Vulkan::new(device, generation_count, flow_scale, is_hdr, loader)?;
    st.instance = Some(instance);
    st.device = Some(vk);
    st.contexts.clear();
    Ok(())
}

pub fn create_context(
    in0: i32,
    in1: i32,
    out_n: &[i32],
    extent: vk::Extent2D,
    format: vk::Format,
) -> Result<i32, CoreError> {
    let mut guard = state().lock().unwrap();
    let State { instance, device, contexts } = &mut *guard;
    if instance.is_none() || device.is_none() {
        return Err(VulkanError::new(
            vk::Result::ERROR_INITIALIZATION_FAILED,
            "LSFG not initialized",
        )
        .into());
    }
    let vk = device.as_ref().unwrap();
    let ctx = Context::new(vk, in0, in1, out_n, extent, format)?;
    let id = next_context_id();
    contexts.insert(id, ctx);
    Ok(id)
}

#[cfg(target_os = "android")]
pub fn create_context_from_ahb(
    in0: *mut vk::AHardwareBuffer,
    in1: *mut vk::AHardwareBuffer,
    out_n: &[*mut vk::AHardwareBuffer],
    extent: vk::Extent2D,
    format: vk::Format,
) -> Result<i32, CoreError> {
    let mut guard = state().lock().unwrap();
    let State { instance, device, contexts } = &mut *guard;
    if instance.is_none() || device.is_none() {
        return Err(VulkanError::new(
            vk::Result::ERROR_INITIALIZATION_FAILED,
            "LSFG not initialized",
        )
        .into());
    }
    let vk = device.as_ref().unwrap();
    let ctx = Context::new_with_ahb(vk, in0, in1, out_n, extent, format)?;
    let id = next_context_id();
    contexts.insert(id, ctx);
    Ok(id)
}

pub fn present_context(id: i32, in_sem: i32, out_sem: &[i32]) -> Result<(), CoreError> {
    let mut guard = state().lock().unwrap();
    let State { instance, device, contexts } = &mut *guard;
    if instance.is_none() || device.is_none() {
        return Err(VulkanError::new(
            vk::Result::ERROR_INITIALIZATION_FAILED,
            "LSFG not initialized",
        )
        .into());
    }
    let vk = device.as_ref().unwrap();
    let ctx = contexts.get_mut(&id).ok_or_else(|| {
        CoreError::Vulkan(VulkanError::new(vk::Result::ERROR_UNKNOWN, "Context not found"))
    })?;
    ctx.present(vk, in_sem, out_sem)
}

pub fn delete_context(id: i32) -> Result<(), CoreError> {
    let mut guard = state().lock().unwrap();
    let State { instance, device, contexts } = &mut *guard;
    if instance.is_none() || device.is_none() {
        return Err(VulkanError::new(
            vk::Result::ERROR_INITIALIZATION_FAILED,
            "LSFG not initialized",
        )
        .into());
    }
    if !contexts.contains_key(&id) {
        return Err(VulkanError::new(vk::Result::ERROR_DEVICE_LOST, "No such context").into());
    }
    let vk = device.as_ref().unwrap();
    unsafe { vk.device.ash_device().device_wait_idle() }
        .map_err(|res| VulkanError::new(res, "Failed to wait for device idle"))?;
    contexts.remove(&id);
    Ok(())
}

pub fn finalize() {
    let mut guard = state().lock().unwrap();
    let st = &mut *guard;
    if st.instance.is_none() || st.device.is_none() {
        return;
    }
    if let Some(vk) = st.device.as_ref() {
        let _ = unsafe { vk.device.ash_device().device_wait_idle() };
    }
    st.contexts.clear();
    st.device = None;
    st.instance = None;
}

#[cfg(target_os = "android")]
pub fn wait_idle() {
    let guard = state().lock().unwrap();
    if let Some(vk) = guard.device.as_ref() {
        let _ = unsafe { vk.device.ash_device().device_wait_idle() };
    }
}