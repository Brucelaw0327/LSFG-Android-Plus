use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Arc;

use ash::vk;

use crate::error::{CoreError, VulkanError};
use super::device::{Device, DeviceCore};
use super::{CommandPool, Fence, Semaphore};

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CommandBufferState {
    Invalid = 0,
    Empty = 1,
    Recording = 2,
    Full = 3,
    Submitted = 4,
}

impl CommandBufferState {
    fn from_raw(raw: u8) -> Self {
        match raw {
            0 => Self::Invalid,
            1 => Self::Empty,
            2 => Self::Recording,
            3 => Self::Full,
            4 => Self::Submitted,
            _ => Self::Invalid,
        }
    }
}

struct CommandBufferInner {
    core: Arc<DeviceCore>,
    pool: CommandPool,
    command_buffer: vk::CommandBuffer,
    state: AtomicU8,
}

impl Drop for CommandBufferInner {
    fn drop(&mut self) {
        unsafe {
            self.core
                .ash_device()
                .free_command_buffers(self.pool.handle(), &[self.command_buffer]);
        }
    }
}

#[derive(Clone)]
pub struct CommandBuffer {
    inner: Arc<CommandBufferInner>,
}

impl CommandBuffer {
    pub fn new(device: &Device, pool: &CommandPool) -> Result<Self, VulkanError> {
        let core = device.core_arc();
        let desc = vk::CommandBufferAllocateInfo {
            command_pool: pool.handle(),
            level: vk::CommandBufferLevel::PRIMARY,
            command_buffer_count: 1,
            ..Default::default()
        };
        let buffers = unsafe { core.ash_device().allocate_command_buffers(&desc) }
            .map_err(|res| VulkanError::new(res, "Unable to allocate command buffer"))?;
        let Some(command_buffer) = buffers.first().copied() else {
            return Err(VulkanError::new(vk::Result::ERROR_UNKNOWN, "Unable to allocate command buffer"));
        };
        if command_buffer == vk::CommandBuffer::null() {
            return Err(VulkanError::new(vk::Result::ERROR_UNKNOWN, "Unable to allocate command buffer"));
        }
        Ok(Self {
            inner: Arc::new(CommandBufferInner {
                core,
                pool: pool.clone(),
                command_buffer,
                state: AtomicU8::new(CommandBufferState::Empty as u8),
            }),
        })
    }

    pub fn begin(&self) -> Result<(), CoreError> {
        if self.get_state() != CommandBufferState::Empty {
            return Err(CoreError::Logic("Command buffer is not in Empty state"));
        }
        let begin_info = vk::CommandBufferBeginInfo {
            flags: vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT,
            ..Default::default()
        };
        unsafe { self.inner.core.ash_device().begin_command_buffer(self.inner.command_buffer, &begin_info) }
            .map_err(|res| VulkanError::new(res, "Unable to begin command buffer"))?;
        self.set_state(CommandBufferState::Recording);
        Ok(())
    }

    pub fn dispatch(&self, x: u32, y: u32, z: u32) -> Result<(), CoreError> {
        if self.get_state() != CommandBufferState::Recording {
            return Err(CoreError::Logic("Command buffer is not in Recording state"));
        }
        unsafe {
            self.inner
                .core
                .ash_device()
                .cmd_dispatch(self.inner.command_buffer, x, y, z);
        }
        Ok(())
    }

    pub fn end(&self) -> Result<(), CoreError> {
        if self.get_state() != CommandBufferState::Recording {
            return Err(CoreError::Logic("Command buffer is not in Recording state"));
        }
        unsafe { self.inner.core.ash_device().end_command_buffer(self.inner.command_buffer) }
            .map_err(|res| VulkanError::new(res, "Unable to end command buffer"))?;
        self.set_state(CommandBufferState::Full);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn submit(
        &self,
        queue: vk::Queue,
        fence: Option<&Fence>,
        wait_semaphores: &[Semaphore],
        wait_semaphore_values: Option<&[u64]>,
        signal_semaphores: &[Semaphore],
        signal_semaphore_values: Option<&[u64]>,
    ) -> Result<(), CoreError> {
        if self.get_state() != CommandBufferState::Full {
            return Err(CoreError::Logic("Command buffer is not in Full state"));
        }

        let wait_stages = vec![vk::PipelineStageFlags::TOP_OF_PIPE; wait_semaphores.len()];
        let wait_handles: Vec<vk::Semaphore> =
            wait_semaphores.iter().map(|s| s.handle()).collect();
        let signal_handles: Vec<vk::Semaphore> =
            signal_semaphores.iter().map(|s| s.handle()).collect();

        let mut timeline_info = vk::TimelineSemaphoreSubmitInfo::default();
        if let Some(values) = wait_semaphore_values {
            timeline_info.wait_semaphore_value_count = values.len() as u32;
            timeline_info.p_wait_semaphore_values = values.as_ptr();
        }
        if let Some(values) = signal_semaphore_values {
            timeline_info.signal_semaphore_value_count = values.len() as u32;
            timeline_info.p_signal_semaphore_values = values.as_ptr();
        }
        let has_timeline =
            wait_semaphore_values.is_some() || signal_semaphore_values.is_some();

        let command_buffer = self.inner.command_buffer;
        let submit_info = vk::SubmitInfo {
            p_next: if has_timeline {
                &timeline_info as *const _ as *const c_void
            } else {
                ptr::null()
            },
            wait_semaphore_count: wait_handles.len() as u32,
            p_wait_semaphores: wait_handles.as_ptr(),
            p_wait_dst_stage_mask: wait_stages.as_ptr(),
            command_buffer_count: 1,
            p_command_buffers: &command_buffer,
            signal_semaphore_count: signal_handles.len() as u32,
            p_signal_semaphores: signal_handles.as_ptr(),
            ..Default::default()
        };

        let fence_handle = fence
            .map(|f| f.handle())
            .unwrap_or(vk::Fence::null());
        unsafe {
            self.inner
                .core
                .ash_device()
                .queue_submit(queue, &[submit_info], fence_handle)
        }
        .map_err(|res| VulkanError::new(res, "Unable to submit command buffer"))?;
        self.set_state(CommandBufferState::Submitted);
        Ok(())
    }

    pub fn get_state(&self) -> CommandBufferState {
        CommandBufferState::from_raw(self.inner.state.load(Ordering::SeqCst))
    }

    fn set_state(&self, state: CommandBufferState) {
        self.inner.state.store(state as u8, Ordering::SeqCst);
    }

    pub fn handle(&self) -> vk::CommandBuffer {
        self.inner.command_buffer
    }

    pub(crate) fn core_arc(&self) -> Arc<DeviceCore> {
        self.inner.core.clone()
    }
}